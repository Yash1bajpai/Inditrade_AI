import pandas as pd
import pytest

from scripts.refresh_monthly_2026_test import (
    annualize_monthly_rows,
    combine_test_input_rows,
)
from src.data_ingestion import un_downloader
from src.feature_engineering.trade_features import build_trade_features


def test_fetch_slice_uses_monthly_frequency_for_yyyymm(monkeypatch):
    monkeypatch.setattr(un_downloader, "get_api_keys", lambda: ["test-key"])
    captured = {}

    def fake_get_final_data(**kwargs):
        captured.update(kwargs)
        return pd.DataFrame(
            {
                "period": [202601],
                "partnerCode": [842],
                "flowCode": ["M"],
                "cmdCode": ["01"],
                "partner2Code": ["0"],
                "customsCode": ["C00"],
                "motCode": ["0"],
            }
        )

    monkeypatch.setattr(un_downloader.comtradeapicall, "getFinalData", fake_get_final_data)
    result, status = un_downloader.ComtradeFetcher().fetch_slice(
        partner_code="842", year="202601", flow_code="M", freq_code="M"
    )

    assert status == "SUCCESS"
    assert len(result) == 1
    assert captured["freqCode"] == "M"
    assert captured["period"] == "202601"


def test_annualize_monthly_rows_sums_values_into_2026():
    monthly = pd.DataFrame(
        {
            "period": [202601, 202602],
            "partnerCode": [842, 842],
            "partner2Code": [0, 0],
            "cmdCode": ["01", "01"],
            "flowCode": ["M", "M"],
            "freqCode": ["M", "M"],
            "primaryValue": [10.0, 20.0],
            "netWgt": [1.5, 2.5],
        }
    )

    annual = annualize_monthly_rows(monthly, 2026)

    assert len(annual) == 1
    assert annual.loc[0, "period"] == 2026
    assert annual.loc[0, "freqCode"] == "A"
    assert annual.loc[0, "primaryValue"] == 30.0
    assert annual.loc[0, "netWgt"] == 4.0


def test_feature_builder_includes_annualized_monthly_trade_rows(tmp_path):
    monthly = pd.DataFrame(
        {
            "period": [202601, 202602],
            "partnerCode": [842, 842],
            "partner2Code": [0, 0],
            "cmdCode": ["01", "01"],
            "flowCode": ["M", "M"],
            "freqCode": ["M", "M"],
            "primaryValue": [10.0, 20.0],
            "netWgt": [1.5, 2.5],
            "flowDesc": ["Import", "Import"],
        }
    )
    annual = annualize_monthly_rows(monthly, 2026)
    base = pd.DataFrame(
        {
            "period": ["2025"],
            "partnerCode": [842],
            "partner2Code": [0],
            "cmdCode": ["01"],
            "flowCode": ["M"],
            "primaryValue": [8.0],
            "netWgt": [1.0],
            "flowDesc": ["Import"],
        }
    )
    raw_path = tmp_path / "raw.parquet"
    output_path = tmp_path / "features.parquet"
    macro_dir = tmp_path / "macro"
    macro_dir.mkdir()
    pd.DataFrame(
        {
            "Date": [f"{year}-01-01" for year in range(2015, 2027)],
            "Close": [float(year) for year in range(2015, 2027)],
        }
    ).to_csv(macro_dir / "usdinr.csv", index=False)
    combined = combine_test_input_rows(base, annual)
    assert str(combined["period"].dtype) == "int64"
    combined.to_parquet(raw_path, index=False)

    matrix = build_trade_features(
        comtrade_parquet=str(raw_path),
        forex_dir=str(macro_dir),
        output_parquet=str(output_path),
    )

    rows_2026 = matrix[pd.to_numeric(matrix["period"]).astype(int) == 2026]
    assert len(rows_2026) == 1
    assert rows_2026.iloc[0]["primaryValue"] == 30.0
    assert output_path.exists()


def test_combine_test_input_rows_normalizes_mixed_period_types_for_parquet(tmp_path):
    base = pd.DataFrame({"period": ["2025"], "partnerCode": [842]})
    annualized = pd.DataFrame({"period": [2026], "partnerCode": [842]})

    combined = combine_test_input_rows(base, annualized)

    assert str(combined["period"].dtype) == "int64"
    output_path = tmp_path / "combined.parquet"
    combined.to_parquet(output_path, index=False)
    restored = pd.read_parquet(output_path)
    assert restored["period"].tolist() == [2025, 2026]
    assert str(restored["period"].dtype) == "int64"


def test_annualize_monthly_rows_rejects_other_years():
    monthly = pd.DataFrame(
        {
            "period": [202512],
            "partnerCode": [842],
            "partner2Code": [0],
            "cmdCode": ["01"],
            "flowCode": ["M"],
            "primaryValue": [10.0],
            "netWgt": [1.0],
        }
    )

    with pytest.raises(ValueError, match="outside 2026"):
        annualize_monthly_rows(monthly, 2026)
