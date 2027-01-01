"""Refresh real inputs before training. Fail closed, never generate seed data."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.data_ingestion.forex_macro_fetcher import fetch_and_verify_all
from src.data_ingestion.un_downloader import (
    OUTPUT_PARQUET,
    TOP_20_PARTNERS,
    align_new_rows_to_existing,
    run_refresh_loop,
)
from src.feature_engineering.trade_features import build_trade_features

MIN_COMTRADE_YEAR = 2015


def _coverage(frame, year):
    annual = frame[frame.period.astype(int) == int(year)]
    return {(str(int(row.partnerCode)), str(row.flowCode)) for row in annual.itertuples()}


def _refresh_latest_complete_year(raw, latest_candidate_year):
    """Fetch the newest fully covered Comtrade year without keeping partial-year rows."""
    need = {(str(int(partner)), flow) for partner in TOP_20_PARTNERS for flow in ("M", "X")}

    for year in range(int(latest_candidate_year), MIN_COMTRADE_YEAR - 1, -1):
        candidate = raw
        if not need.issubset(_coverage(raw, year)):
            new_rows = run_refresh_loop(year=year, append=False)
            if new_rows is None:
                raise RuntimeError(f"Annual trade refresh for {year} failed")
            if not new_rows.empty:
                aligned = align_new_rows_to_existing(raw, new_rows.drop_duplicates())
                candidate = pd.concat([raw, aligned], ignore_index=True)

        missing = need - _coverage(candidate, year)
        if not missing:
            selected = candidate[candidate.period.astype(int) <= year].copy()
            return selected, year, not selected.equals(raw)

        print(
            f"Comtrade coverage for {year} is incomplete "
            f"({len(missing)} of {len(need)} partner/flow slices); checking an earlier year."
        )

    raise RuntimeError(
        f"No complete annual trade coverage found from {latest_candidate_year} "
        f"through {MIN_COMTRADE_YEAR}"
    )


def refresh_training_inputs():
    fetch_and_verify_all()
    latest_candidate_year = datetime.now(timezone.utc).year - 1
    raw = pd.read_parquet(OUTPUT_PARQUET)
    raw, target, changed = _refresh_latest_complete_year(raw, latest_candidate_year)
    if changed:
        Path(OUTPUT_PARQUET).parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(OUTPUT_PARQUET, index=False)

    build_trade_features()
    features = Path("data/processed/trade_features.parquet")
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "annual_trade_latest_year": target,
        "feature_sha256": hashlib.sha256(features.read_bytes()).hexdigest(),
        "macro_latest_dates": {
            path.stem: str(pd.to_datetime(pd.read_csv(path).Date).max().date())
            for path in Path("data/raw/forex_macro").glob("*.csv")
        },
    }
    Path("data/cache/data_freshness_meta.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    refresh_training_inputs()
