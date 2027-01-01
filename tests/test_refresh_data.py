import pandas as pd
import pytest

from scripts import refresh_data


def complete_year(year):
    return pd.DataFrame(
        {
            "period": [year, year, year, year],
            "partnerCode": [1, 1, 2, 2],
            "flowCode": ["M", "X", "M", "X"],
            "primaryValue": [10.0, 11.0, 12.0, 13.0],
        }
    )


def test_incomplete_just_ended_year_falls_back_to_last_complete_year(monkeypatch):
    monkeypatch.setattr(refresh_data, "TOP_20_PARTNERS", {"1": "One", "2": "Two"})
    monkeypatch.setattr(refresh_data, "MIN_COMTRADE_YEAR", 2025)
    monkeypatch.setattr(refresh_data, "align_new_rows_to_existing", lambda old, new: new)
    calls = []

    def fetch(year, append):
        calls.append((year, append))
        return pd.DataFrame(
            {"period": [year], "partnerCode": [1], "flowCode": ["M"], "primaryValue": [14.0]}
        )

    monkeypatch.setattr(refresh_data, "run_refresh_loop", fetch)
    selected, year, changed = refresh_data._refresh_latest_complete_year(complete_year(2025), 2026)

    assert calls == [(2026, False)]
    assert year == 2025
    assert not changed
    assert set(selected.period.astype(int)) == {2025}


def test_new_year_is_selected_only_after_all_partner_flow_slices_are_present(monkeypatch):
    monkeypatch.setattr(refresh_data, "TOP_20_PARTNERS", {"1": "One", "2": "Two"})
    monkeypatch.setattr(refresh_data, "MIN_COMTRADE_YEAR", 2025)
    monkeypatch.setattr(refresh_data, "align_new_rows_to_existing", lambda old, new: new)
    monkeypatch.setattr(refresh_data, "run_refresh_loop", lambda year, append: complete_year(year))

    selected, year, changed = refresh_data._refresh_latest_complete_year(complete_year(2025), 2026)

    assert year == 2026
    assert changed
    assert set(selected.period.astype(int)) == {2025, 2026}
    assert refresh_data._coverage(selected, year) == {
        ("1", "M"), ("1", "X"), ("2", "M"), ("2", "X")
    }


def test_no_complete_year_fails_closed(monkeypatch):
    monkeypatch.setattr(refresh_data, "TOP_20_PARTNERS", {"1": "One", "2": "Two"})
    monkeypatch.setattr(refresh_data, "MIN_COMTRADE_YEAR", 2024)
    monkeypatch.setattr(refresh_data, "align_new_rows_to_existing", lambda old, new: new)
    partial = pd.DataFrame(
        {"period": [2025], "partnerCode": [1], "flowCode": ["M"], "primaryValue": [14.0]}
    )
    monkeypatch.setattr(refresh_data, "run_refresh_loop", lambda year, append: partial.assign(period=year))
    raw = pd.DataFrame(
        {"period": [2024], "partnerCode": [1], "flowCode": ["M"], "primaryValue": [9.0]}
    )

    with pytest.raises(RuntimeError, match="No complete annual trade coverage"):
        refresh_data._refresh_latest_complete_year(raw, 2025)


def test_comtrade_refresh_error_fails_closed(monkeypatch):
    monkeypatch.setattr(refresh_data, "TOP_20_PARTNERS", {"1": "One", "2": "Two"})
    monkeypatch.setattr(refresh_data, "MIN_COMTRADE_YEAR", 2025)
    monkeypatch.setattr(refresh_data, "run_refresh_loop", lambda year, append: None)
    raw = pd.DataFrame(
        {"period": [2025], "partnerCode": [1], "flowCode": ["M"], "primaryValue": [9.0]}
    )

    with pytest.raises(RuntimeError, match="Annual trade refresh for 2026 failed"):
        refresh_data._refresh_latest_complete_year(raw, 2026)
