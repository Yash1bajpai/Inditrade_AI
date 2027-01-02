"""Branch-only integration test for monthly UN Comtrade records in 2026.

This deliberately leaves the annual refresh script unchanged. Monthly trade
records are annualized into an isolated input parquet so the existing feature
builder can show whether they enter the 2026 feature rows. Nothing is published.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import urllib3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_ingestion.un_downloader import (
    ComtradeFetcher,
    OUTPUT_PARQUET,
    TOP_20_PARTNERS,
)
from src.feature_engineering.trade_features import build_trade_features

YEAR = 2026
SLEEP_SECONDS = 1.5
SUM_COLUMNS = ("primaryValue", "cifvalue", "fobvalue", "netWgt", "grossWgt", "qty", "altQty")


def probe_monthly_count(fetcher: ComtradeFetcher, partner_code: str, period: str, flow_code: str) -> tuple[int, int | None]:
    """Read the exact monthly slice's raw HTTP status and count after an empty data result."""
    response = urllib3.PoolManager().request(
        "GET",
        "https://comtradeapi.un.org/data/v1/get/C/M/HS",
        fields={
            "reportercode": "699",
            "flowCode": flow_code,
            "period": period,
            "cmdCode": "AG2",
            "partnerCode": str(partner_code),
            "partner2Code": "0",
            "customsCode": "C00",
            "motCode": "0",
            "countOnly": "true",
            "subscription-key": fetcher.get_active_key(),
        },
        timeout=30,
    )
    count = None
    try:
        payload = json.loads(response.data.decode("utf-8"))
        if isinstance(payload, dict) and "count" in payload:
            count = int(payload["count"])
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return int(response.status), count


def create_test_macro_fixture(directory: str) -> None:
    """Make a temporary macro input solely to exercise the existing feature builder."""
    macro_dir = Path(directory)
    macro_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "Date": [f"{year}-01-01" for year in range(2015, YEAR + 1)],
            "Close": [float(year - 2014) for year in range(2015, YEAR + 1)],
        }
    ).to_csv(macro_dir / "monthly_test_macro.csv", index=False)


def annualize_monthly_rows(monthly_rows: pd.DataFrame, year: int = YEAR) -> pd.DataFrame:
    """Sum monthly HS-2 values into annual-shaped rows for the feature builder."""
    if monthly_rows.empty:
        return pd.DataFrame()

    required = {"period", "partnerCode", "partner2Code", "cmdCode", "flowCode", "primaryValue", "netWgt"}
    missing = required - set(monthly_rows.columns)
    if missing:
        raise ValueError(f"Monthly Comtrade response is missing required columns: {sorted(missing)}")

    frame = monthly_rows.copy()
    numeric_period = pd.to_numeric(frame["period"], errors="coerce")
    expected_year = numeric_period // 100
    if numeric_period.isna().any() or not expected_year.eq(int(year)).all():
        raise ValueError(f"Monthly response contained a period outside {year}")

    partner2 = frame["partner2Code"].astype(str).str.replace(r"\.0$", "", regex=True)
    if not partner2.eq("0").all():
        raise ValueError("Monthly response contains non-total partner2 rows")

    for column in SUM_COLUMNS:
        if column not in frame.columns:
            continue
        converted = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].notna() & converted.isna()
        if invalid.any():
            raise ValueError(f"Monthly Comtrade column {column} contains non-numeric values")
        frame[column] = converted

    frame["period"] = int(year)
    keys = ["partnerCode", "cmdCode", "flowCode", "period"]
    sums = [column for column in SUM_COLUMNS if column in frame.columns]
    firsts = [column for column in frame.columns if column not in keys + sums]
    aggregation = {column: "sum" for column in sums}
    aggregation.update({column: "first" for column in firsts})
    annual = frame.groupby(keys, as_index=False).agg(aggregation)

    # These fields describe the annualized test rows, not any one source month.
    if "freqCode" in annual.columns:
        annual["freqCode"] = "A"
    if "refYear" in annual.columns:
        annual["refYear"] = int(year)
    if "refMonth" in annual.columns:
        annual["refMonth"] = 52
    if "refPeriodId" in annual.columns:
        annual["refPeriodId"] = int(year) * 10000 + 101
    if "flowDesc" not in annual.columns:
        annual["flowDesc"] = annual["flowCode"].map({"M": "Import", "X": "Export"})
    return annual


def combine_test_input_rows(base: pd.DataFrame, annualized: pd.DataFrame) -> pd.DataFrame:
    """Concatenate test inputs and normalize period for a stable parquet schema."""
    combined = pd.concat([base, annualized], ignore_index=True, sort=False)
    period = pd.to_numeric(combined["period"], errors="raise")
    if period.isna().any():
        raise ValueError("Combined test input contains a missing period")
    if not period.mod(1).eq(0).all():
        raise ValueError("Combined test input contains a non-integer period")
    combined["period"] = period.astype("int64")
    return combined


def fetch_monthly_year(year: int = YEAR) -> pd.DataFrame:
    """Fetch every 2026 month for India's top-20 partner/flow slices."""
    fetcher = ComtradeFetcher()
    periods = [f"{year}{month:02d}" for month in range(1, 13)]
    request_count = len(TOP_20_PARTNERS) * len(periods) * 2
    completed = 0
    frames = []
    rows_returned = 0
    first_empty_probe = None

    print(f"=== MONTHLY COMTRADE FETCH: {year} (20 partners x 2 flows x 12 months) ===")
    for partner_code, partner_name in TOP_20_PARTNERS.items():
        for flow in ("M", "X"):
            for period in periods:
                data, status = fetcher.fetch_slice(
                    partner_code=partner_code,
                    year=period,
                    flow_code=flow,
                    freq_code="M",
                )
                completed += 1
                if data is None or status != "SUCCESS":
                    raise RuntimeError(
                        f"Monthly Comtrade fetch failed for {partner_name} {period} {flow}: {status}"
                    )

                count = len(data)
                rows_returned += count
                print(
                    f"[{completed:03d}/{request_count}] {partner_name} ({partner_code}) "
                    f"| {period} | {flow} | Rows: {count} | Status: {status}"
                )
                if count == 0 and first_empty_probe is None:
                    raw_status, raw_count = probe_monthly_count(fetcher, partner_code, period, flow)
                    first_empty_probe = (period, flow, raw_status, raw_count)
                    print(
                        f"First empty monthly slice count response: period={period} flow={flow} "
                        f"| HTTP status: {raw_status} | API count: {raw_count}"
                    )
                    if raw_status != 200 or raw_count is None:
                        raise RuntimeError(
                            f"Could not verify empty monthly response for {period} {flow}: "
                            f"HTTP {raw_status}, API count {raw_count}"
                        )
                if count:
                    observed_periods = pd.to_numeric(data["period"], errors="coerce").dropna().astype(int).unique()
                    if set(observed_periods) != {int(period)}:
                        raise ValueError(f"API returned unexpected periods for request {period}: {observed_periods.tolist()}")
                    frames.append(data)

                if completed < request_count:
                    time.sleep(SLEEP_SECONDS)

    monthly = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    months = sorted({int(period) for period in pd.to_numeric(monthly.get("period", pd.Series(dtype=int)), errors="coerce").dropna().astype(int)})
    print(f"Monthly requests completed: {completed}/{request_count}")
    print(f"Monthly Comtrade data rows returned: {rows_returned}")
    print(f"2026 months with rows: {months}")
    if rows_returned == 0 and first_empty_probe is not None:
        period, flow, raw_status, raw_count = first_empty_probe
        print(
            f"Empty-result verification: exact {period} {flow} monthly count query "
            f"returned HTTP {raw_status}, API count {raw_count}."
        )
    return monthly


def run_monthly_feature_test(year: int = YEAR) -> tuple[int, int, int]:
    """Build an isolated feature matrix with available monthly data annualized."""
    monthly = fetch_monthly_year(year)
    annualized = annualize_monthly_rows(monthly, year)

    base_path = Path(OUTPUT_PARQUET)
    base = pd.read_parquet(base_path)
    before_rows = len(base)
    before_periods = sorted(pd.to_numeric(base["period"]).astype(int).unique().tolist())
    base = base[pd.to_numeric(base["period"]).astype(int) != int(year)].copy()
    combined = combine_test_input_rows(base, annualized)

    test_raw_path = Path("data/raw/un_comtrade/monthly_2026_test_input.parquet")
    test_raw_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(test_raw_path, index=False)

    feature_path = Path("data/processed/trade_features.parquet")
    with tempfile.TemporaryDirectory(prefix="monthly-comtrade-macro-") as macro_dir:
        create_test_macro_fixture(macro_dir)
        matrix = build_trade_features(
            comtrade_parquet=str(test_raw_path),
            forex_dir=macro_dir,
            output_parquet=str(feature_path),
        )
    feature_2026 = matrix[pd.to_numeric(matrix["period"]).astype(int) == int(year)]
    annual_rows = len(annualized)
    feature_rows = len(feature_2026)

    print("=== MONTHLY COMTRADE FEATURE TEST SUMMARY ===")
    print(f"Annual Comtrade input rows before test: {before_rows}")
    print(f"Annual Comtrade years before test: {before_periods}")
    print(f"Monthly rows returned by Comtrade API: {len(monthly)}")
    print(f"Annualized 2026 trade rows added to test input: {annual_rows}")
    print(f"2026 trade rows in rebuilt feature matrix: {feature_rows}")
    print(f"Feature matrix total rows: {len(matrix)}")
    print("No repository release or production publish is performed by this test script.")
    return len(monthly), annual_rows, feature_rows


if __name__ == "__main__":
    run_monthly_feature_test()
