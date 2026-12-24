"""Memory-safety contracts for the served trade frame.

The Render container has 512MB. Two properties keep it there, and both are
easy to break silently:

* the trade frame is cached per column set, so a dashboard request never
  parses (or keeps) the 86 columns it does not read;
* the cached frame is shared, never copied, so no caller may assign columns on
  it. These tests fail loudly if an endpoint starts mutating the cache again.
"""
import json

import pandas as pd
import pytest


def _write_trade_parquet(path):
    """A small frame with the columns the dashboard endpoints read."""
    rows = []
    for year in (2020, 2021, 2022):
        rows.append(dict(partnerCode="643", cmdCode="27", period=year, primaryValue=5.0e9,
                         flowCode="X", partnerDesc="Russian Federation",
                         partner2Code=0, customsCode="C00", motCode=0,
                         cmdDesc="Mineral Fuels"))
        rows.append(dict(partnerCode="842", cmdCode="30", period=year, primaryValue=3.0e9,
                         flowCode="X", partnerDesc="USA",
                         partner2Code=0, customsCode="C00", motCode=0,
                         cmdDesc="Pharmaceuticals"))
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_load_parquet_reads_only_the_requested_columns(tmp_path):
    from src.utils import data_cache

    path = _write_trade_parquet(tmp_path / "trade_features.parquet")
    frame = data_cache.load_parquet(path, columns=["partnerCode", "primaryValue"])

    assert list(frame.columns) == ["partnerCode", "primaryValue"]


def test_load_parquet_caches_per_column_set(tmp_path):
    from src.utils import data_cache

    path = _write_trade_parquet(tmp_path / "trade_features.parquet")
    narrow = data_cache.load_parquet(path, columns=["partnerCode"])
    narrow_again = data_cache.load_parquet(path, columns=["partnerCode"])
    wide = data_cache.load_parquet(path, columns=["partnerCode", "primaryValue"])

    assert narrow is narrow_again, "an identical request must hit the cache, not re-parse"
    assert wide is not narrow
    assert list(wide.columns) == ["partnerCode", "primaryValue"]


def test_endpoints_never_add_columns_to_the_cached_frame(tmp_path, monkeypatch):
    """The no-copy path is only safe while no caller writes to the frame."""
    from src.backend.api import forecast as forecast_mod
    from src.utils import data_cache

    path = _write_trade_parquet(tmp_path / "trade_features.parquet")
    monkeypatch.setenv("CANDIDATE_TRADE_FEATURES", str(path))
    monkeypatch.setattr(forecast_mod, "combo_cache", None, raising=False)

    forecast_mod.get_valid_combinations()
    forecast_mod.get_partner_signature("643")
    forecast_mod.get_global_history()
    forecast_mod.get_year_breakdown(2022, "partner")
    forecast_mod.get_country_series("643")
    forecast_mod.get_data_quality()
    forecast_mod.get_latest_trade_value("643", "27")

    assert data_cache._cache, "no frame was cached; the test proved nothing"
    for (cached_path, columns, _kwargs), (_sig, frame) in data_cache._cache.items():
        assert cached_path == str(path)
        assert set(frame.columns) == set(columns), (
            f"cached frame for {columns} gained columns {set(frame.columns) - set(columns)}; "
            "an endpoint mutated the shared cache"
        )


def test_preflight_refuses_missing_model_inputs_before_loading_the_model(tmp_path, monkeypatch):
    from src.backend.api import forecast as forecast_mod

    dataset = _write_trade_parquet(tmp_path / "trade_features.parquet")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({
        "feature_names": ["partnerCode", "primaryValue", "netWgt_rolling_3y_mean"],
        "validation_status": "not_validated",
    }))

    monkeypatch.setenv("CANDIDATE_TRADE_FEATURES", str(dataset))
    monkeypatch.setattr(forecast_mod, "MODEL_META_PATH", str(meta))

    with pytest.raises(forecast_mod.HTTPException) as excinfo:
        forecast_mod._preflight_feature_contract()

    assert excinfo.value.status_code == 503
    assert "netWgt_rolling_3y_mean" in excinfo.value.detail


def test_preflight_allows_a_dataset_that_can_serve_the_model(tmp_path, monkeypatch):
    from src.backend.api import forecast as forecast_mod

    dataset = _write_trade_parquet(tmp_path / "trade_features.parquet")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"feature_names": ["partnerCode", "primaryValue"]}))

    monkeypatch.setenv("CANDIDATE_TRADE_FEATURES", str(dataset))
    monkeypatch.setattr(forecast_mod, "MODEL_META_PATH", str(meta))

    forecast_mod._preflight_feature_contract()  # must not raise


def test_preflight_defers_to_the_model_for_past_only_contracts(tmp_path, monkeypatch):
    from src.backend.api import forecast as forecast_mod

    dataset = _write_trade_parquet(tmp_path / "trade_features.parquet")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({
        "feature_names": ["netWgt_rolling_3y_mean"],
        "feature_contract": "past_only_calendar_lags_v1",
    }))

    monkeypatch.setenv("CANDIDATE_TRADE_FEATURES", str(dataset))
    monkeypatch.setattr(forecast_mod, "MODEL_META_PATH", str(meta))

    forecast_mod._preflight_feature_contract()  # past-only models build inputs from history


def test_preflight_defers_when_the_dataset_schema_is_unreadable(tmp_path, monkeypatch):
    from src.backend.api import forecast as forecast_mod

    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"feature_names": ["anything"]}))

    monkeypatch.setenv("CANDIDATE_TRADE_FEATURES", str(tmp_path / "missing.parquet"))
    monkeypatch.setattr(forecast_mod, "MODEL_META_PATH", str(meta))

    forecast_mod._preflight_feature_contract()  # falls through to the loaded model's check
