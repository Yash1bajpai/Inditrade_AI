"""
IndiTrade AI - UN Comtrade HS 2-Digit Data Ingestion Module
Fetches bilateral trade flows (Imports 'M' & Exports 'X') between India (699)
and its top 20 trade partners using Comtrade statistical partner-area codes for years 2015-2025 (refreshable via --mode refresh).

Features:
- Dual API Key Rotation & Quota Management (COMTRADE_API_KEY1, COMTRADE_API_KEY2).
- Strict 401 / 403 / 429 error handling: rotates to the next key, and STOPS when every key fails without synthetic substitution.
- 1.5s sleep interval between requests to honor API rate limits.
- Test mode: Fetches strictly 1 partner and 1 year first for user approval before full 400-iteration loop.
- Refresh mode: --mode refresh --year YYYY fetches one extra year and appends to the parquet (idempotent, safe to re-run).
"""

import argparse
import os
import time
import pandas as pd
from dotenv import load_dotenv
import comtradeapicall
import urllib3

load_dotenv()

def get_api_keys():
    keys = []
    k1 = os.getenv("COMTRADE_API_KEY1")
    k2 = os.getenv("COMTRADE_API_KEY2")
    k_single = os.getenv("COMTRADE_API_KEY")

    if k1 and k1 != "your_comtrade_api_key_here":
        keys.append(k1.strip())
    if k2 and k2 != "your_comtrade_api_key_here" and k2.strip() not in keys:
        keys.append(k2.strip())
    if k_single and k_single != "your_comtrade_api_key_here" and k_single.strip() not in keys:
        keys.append(k_single.strip())

    if not keys:
        raise ValueError("[ERROR] No valid UN Comtrade API keys found in .env file.")
    return keys

REPORTER_INDIA = "699"

# These statistical areas are not interchangeable with ISO/M49 country IDs.
PARTNER_SCOPE_NOTES = {
    "251": "France includes Monaco",
    "757": "Switzerland includes Liechtenstein",
}


TOP_20_PARTNERS = {
    "842": "USA",
    "156": "China",
    "784": "United Arab Emirates",
    "682": "Saudi Arabia",
    "368": "Iraq",
    "702": "Singapore",
    "344": "Hong Kong",
    "360": "Indonesia",
    "410": "South Korea",
    "036": "Australia",
    "276": "Germany",
    "392": "Japan",
    "757": "Switzerland",
    "458": "Malaysia",
    "826": "United Kingdom",
    "643": "Russian Federation",
    "528": "Netherlands",
    "056": "Belgium",
    "251": "France",
    "704": "Vietnam"
}

OUTPUT_PARQUET = os.path.join("data", "raw", "un_comtrade", "india_trade_hs2_2015_2024.parquet")

class ComtradeFetcher:
    def __init__(self):
        self.keys = get_api_keys()
        self.current_key_idx = 0
        self.exhausted_keys = set()
        print(f"[INIT] Loaded {len(self.keys)} UN Comtrade API Key(s) for rotation/redundancy.")

    def get_active_key(self):
        if len(self.exhausted_keys) >= len(self.keys):
            return None
        return self.keys[self.current_key_idx]

    def rotate_key(self, reason="Rate/Quota limit hit"):
        old_idx = self.current_key_idx
        self.exhausted_keys.add(old_idx)
        print(f"\n[KEY ROTATION] Key #{old_idx+1} hit issue ({reason}). Rotating to next key...")

        for idx in range(len(self.keys)):
            if idx not in self.exhausted_keys:
                self.current_key_idx = idx
                print(f"[KEY ROTATION] Switched to Key #{self.current_key_idx+1}.")
                return self.keys[self.current_key_idx]

        print("\n[CRITICAL ERROR / STOPPING] All available UN Comtrade API keys are exhausted, invalid, or rate limited (401/403/429)!")
        return None

    def _probe_status(self):
        """
        Direct HTTP status probe for the canonical get endpoint with the ACTIVE key.
        comtradeapicall prints non-200 bodies and returns None instead of raising,
        so a swallowed 401/403/429 is indistinguishable from real empty data without this.
        """
        http = urllib3.PoolManager()
        resp = http.request(
            "GET",
            "https://comtradeapi.un.org/data/v1/get/C/A/HS",
            fields={
                "reportercode": REPORTER_INDIA, "flowCode": "M", "period": "2024",
                "cmdCode": "AG2", "partnerCode": "842", "partner2Code": "0",
                "motCode": "0", "customsCode": "C00", "countOnly": "true",
                "subscription-key": self.get_active_key(),
            },
            timeout=30,
        )
        return int(resp.status)

    def _rotate_on_auth_or_limit(self, detail):
        """Rotate on 401/403/429. Returns the next key, or None when every key is exhausted."""
        print(f"\n[API AUTH/LIMIT DETECTED] {detail}")
        return self.rotate_key(reason=detail)

    def count_slice(self, partner_code, year, flow_code):
        """Independent count for detecting truncated canonical refetches."""
        while True:
            result = comtradeapicall.getFinalData(
                subscription_key=self.get_active_key(), typeCode="C", freqCode="A", clCode="HS",
                period=str(year), reporterCode=REPORTER_INDIA, cmdCode="AG2", flowCode=flow_code,
                partnerCode=str(partner_code), partner2Code="0", customsCode="C00", motCode="0", countOnly=True)
            if isinstance(result, pd.DataFrame) and len(result) == 1 and "count" in result:
                return int(result["count"].iloc[0])
            try:
                status = self._probe_status()
            except Exception as e:
                raise ValueError(f"Source count unavailable; status probe failed ({e}); completeness cannot be verified")
            if status in (401, 403, 429):
                if self._rotate_on_auth_or_limit(f"HTTP {status} on count probe"):
                    continue
                raise ValueError(f"Source count unavailable; all API keys failed (HTTP {status})")
            raise ValueError(f"Source count unavailable (probe HTTP {status}); completeness cannot be verified")

    def fetch_slice(self, partner_code, year, flow_code, freq_code="A"):
        """
        Fetch one HS-2 slice. Annual callers pass YYYY; monthly callers pass YYYYMM
        and freq_code="M". The default stays annual for the existing refresh path.
        """
        key = self.get_active_key()
        if not key:
            return None, "ALL_KEYS_EXHAUSTED"

        try:

            df = comtradeapicall.getFinalData(
                subscription_key=key,
                typeCode="C",
                freqCode=freq_code,
                clCode="HS",
                period=str(year),
                reporterCode=REPORTER_INDIA,
                cmdCode="AG2",
                flowCode=flow_code,
                partnerCode=str(partner_code),
                partner2Code="0",
                customsCode="C00",
                motCode="0",
                maxRecords=500
            )

            if isinstance(df, pd.DataFrame):
                if not df.empty:
                    required = {"partner2Code": "0", "customsCode": "C00", "motCode": "0"}
                    for column, expected in required.items():
                        if column not in df:
                            raise ValueError(f"Missing grain dimension: {column}")
                        actual = df[column].astype(str).str.replace(r"\.0$", "", regex=True)
                        if not actual.eq(expected).all():
                            raise ValueError(f"Unexpected non-total trade grain: {column}")
                    if df.duplicated(["period", "partnerCode", "flowCode", "cmdCode"]).any():
                        raise ValueError("Duplicate canonical commodity totals in response")
                return df, "SUCCESS"
            else:
                # comtradeapicall swallows non-200 responses (prints body, returns None).
                # Probe the real status so an invalid key rotates instead of looking like empty data.
                try:
                    status = self._probe_status()
                except Exception as e:
                    return None, f"ERROR: Comtrade status probe failed ({e})"
                if status in (401, 403, 429):
                    new_key = self._rotate_on_auth_or_limit(f"HTTP {status} (swallowed by comtradeapicall)")
                    if new_key:
                        return self.fetch_slice(partner_code, year, flow_code)
                    return None, f"AUTH/RATE_EXHAUSTED: HTTP {status} on every key"
                return pd.DataFrame(), f"ERROR: Comtrade get failed with HTTP {status}"

        except Exception as e:
            err_str = str(e)
            if ("401" in err_str or "403" in err_str or "429" in err_str
                or "Unauthorized" in err_str or "Quota" in err_str or "Rate limit" in err_str):
                print(f"\n[API LIMIT DETECTED] Error: {err_str}")
                new_key = self.rotate_key(reason=err_str)
                if new_key:

                    return self.fetch_slice(partner_code, year, flow_code)
                else:
                    return None, f"403/429_EXHAUSTED: {err_str}"
            else:
                print(f"[FETCH ERROR] Partner {partner_code} ({TOP_20_PARTNERS.get(str(partner_code), '')}) | Period {year} | Flow {flow_code} -> {err_str}")
                return pd.DataFrame(), f"ERROR: {err_str}"

def run_test_fetch(partner_code="842", year="2023", flow_code="M"):
    """
    Test fetch for strictly 1 partner and 1 year as requested before full 400-iteration loop.
    Prints exact df.shape and verification details for user approval.
    """
    print(f"\n=== UN COMTRADE TEST FETCH (Strictly 1 Partner, 1 Year) ===")
    partner_name = TOP_20_PARTNERS.get(str(partner_code), "Unknown")
    print(f"Target: India (699) <-> {partner_name} (M49: {partner_code}) | Year: {year} | Flow: {flow_code} | HS 2-Digit")

    fetcher = ComtradeFetcher()
    df, status = fetcher.fetch_slice(partner_code=partner_code, year=year, flow_code=flow_code)

    if df is None:
        print(f"\n[STOPPED ON ERROR] Test fetch stopped due to API exhaustion/error: {status}")
        return None

    print(f"\n[TEST FETCH RESULT] Status: {status}")
    print(f"[df.shape] EXACT SHAPE: {df.shape} (Rows: {df.shape[0]}, Columns: {df.shape[1]})")

    if not df.empty:
        print("\n--- SAMPLE DATA (First 5 Rows, Key Columns) ---")
        display_cols = [c for c in ["period", "reporterCode", "reporterDesc", "partnerCode", "partnerDesc", "flowCode", "flowDesc", "cmdCode", "cmdDesc", "primaryValue"] if c in df.columns]
        if display_cols:
            print(df[display_cols].head(5).to_string(index=False))
        else:
            print(df.head(5).to_string(index=False))
    else:
        print("[NOTICE] Returned dataframe is empty.")

    return df

def run_full_loop():
    """
    Runs the full 400-iteration loop:
    20 partners * 10 years (2015-2024) * 2 flows ('M', 'X') = 400 iterations.
    Sleeps 1.5s between calls to strictly respect API rate limits.
    Stops immediately on 403/429 without synthetic data substitution.
    """
    print("\n=== STARTING FULL 400-ITERATION UN COMTRADE FETCH LOOP ===")
    fetcher = ComtradeFetcher()

    all_dfs = []
    iteration = 0
    total_iterations = len(TOP_20_PARTNERS) * 10 * 2
    stopped_early = False

    os.makedirs(os.path.dirname(OUTPUT_PARQUET), exist_ok=True)

    for partner_code, partner_name in TOP_20_PARTNERS.items():
        if stopped_early:
            break
        for year in range(2015, 2025):
            if stopped_early:
                break
            for flow in ["M", "X"]:
                iteration += 1
                flow_label = "Import (M)" if flow == "M" else "Export (X)"
                print(f"[{iteration:03d}/{total_iterations}] Fetching India <-> {partner_name:<20} ({partner_code}) | {year} | {flow_label}...", end=" ", flush=True)

                df, status = fetcher.fetch_slice(partner_code=partner_code, year=year, flow_code=flow)

                if df is None:

                    print(f"\n[CRITICAL STOP] API Rate/Quota Exceeded ({status}). Stopping full loop cleanly.")
                    stopped_early = True
                    break

                row_count = len(df)
                print(f"Rows: {row_count:<4} | Status: {status}")

                if not df.empty:
                    all_dfs.append(df)

                time.sleep(1.5)

    if all_dfs:
        final_df = pd.concat(all_dfs, ignore_index=True)
        final_df.to_parquet(OUTPUT_PARQUET, index=False)
        print(f"\n=== FULL FETCH SAVED ===")
        print(f"File: {OUTPUT_PARQUET}")
        print(f"Total Combined Rows: {len(final_df)} | Columns: {len(final_df.columns)}")
    else:
        print("\n[WARNING] No data was fetched across the iterations.")

def align_new_rows_to_existing(existing, new_df):
    """
    Give freshly fetched rows the dtypes of the stored raw parquet, deliberately.

    A slice can arrive with an all-null or mixed-type column (for example cifvalue as
    object). Concatenating that would silently change the dtype of the stored column.
    Numeric columns are converted only when every non-null value is numeric; any
    non-numeric value raises instead of being coerced away. Existing rows are never
    modified, and the integrity assertion in run_refresh_loop stays in place.
    """
    new_df = new_df.copy()
    for col in existing.columns:
        if col not in new_df.columns:
            continue
        target = existing[col].dtype
        if new_df[col].dtype == target or not pd.api.types.is_numeric_dtype(target):
            continue
        if pd.api.types.is_bool_dtype(target):
            continue
        raw = new_df[col]
        converted = pd.to_numeric(raw, errors="coerce")
        bad = raw.notna() & converted.isna()
        if bad.any():
            sample = raw[bad].astype(str).head(3).tolist()
            raise ValueError(f"Non-numeric values in fetched column {col!r} (stored dtype {target}): {sample}")
        if pd.api.types.is_integer_dtype(target):
            if converted.isna().any() or (converted % 1 != 0).any():
                raise ValueError(f"Fetched column {col!r} cannot be stored as {target} without changing values")
        new_df[col] = converted.astype(target)
    return new_df

def run_refresh_loop(year, append=True):
    """
    Fetches one additional year for all 20 partners x 2 flows (40 calls),
    then appends to the raw parquet. Skips partners already present for the
    year so a re-run after a partial failure never duplicates rows.
    """
    print(f"\n=== REFRESH FETCH: YEAR {year} (20 partners x 2 flows) ===")
    fetcher = ComtradeFetcher()

    existing = pd.read_parquet(OUTPUT_PARQUET)
    print(f"Existing raw parquet: {len(existing)} rows, years {sorted(existing['period'].unique().tolist())}")

    have = set()
    if not existing.empty and int(year) in existing["period"].astype(int).unique():
        have = set(zip(
            existing[existing["period"].astype(int) == int(year)]["partnerCode"].astype(int).astype(str),
            existing[existing["period"].astype(int) == int(year)]["flowCode"].astype(str),
        ))
        print(f"Year {year} already partially present: {len(have)} (partner, flow) slices — they will be skipped.")

    all_dfs = []
    stopped_early = False
    iteration = 0
    total_iterations = len(TOP_20_PARTNERS) * 2

    for partner_code, partner_name in TOP_20_PARTNERS.items():
        if stopped_early:
            break
        for flow in ["M", "X"]:
            iteration += 1
            if (str(int(partner_code)), flow) in have:
                print(f"[{iteration:02d}/{total_iterations}] India <-> {partner_name:<20} | {year} | {flow} — already present, skipping")
                continue
            flow_label = "Import (M)" if flow == "M" else "Export (X)"
            print(f"[{iteration:02d}/{total_iterations}] Fetching India <-> {partner_name:<20} ({partner_code}) | {year} | {flow_label}...", end=" ", flush=True)

            df, status = fetcher.fetch_slice(partner_code=partner_code, year=year, flow_code=flow)
            if df is None:
                print(f"\n[CRITICAL STOP] API Rate/Quota Exceeded ({status}). Partial data kept, nothing written for the missing slices.")
                stopped_early = True
                break
            print(f"Rows: {len(df):<4} | Status: {status}")
            if not df.empty:
                all_dfs.append(df)
            time.sleep(1.5)

    if stopped_early and not all_dfs:
        print("[ABORT] Nothing new fetched; raw parquet left untouched.")
        return None

    new_df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    if append and not new_df.empty:
        # Only missing slices were fetched. Preserve every existing raw row,
        # including legitimate customs/mode splits; aggregate in feature engineering.
        new_df = align_new_rows_to_existing(existing, new_df.drop_duplicates())
        deduped = pd.concat([existing, new_df], ignore_index=True)
        pd.testing.assert_frame_equal(existing.reset_index(drop=True), deduped.iloc[:len(existing)].reset_index(drop=True))
        actual_pre = int((existing["period"].astype(int) != int(year)).sum())
        deduped.to_parquet(OUTPUT_PARQUET, index=False)
        print(f"\n=== REFRESH SAVED (pre-{year} rows preserved: {actual_pre}) ===")
        print(f"File: {OUTPUT_PARQUET}")
        print(f"New rows: {len(new_df)} | Total rows now: {len(deduped)} | Years: {sorted(deduped['period'].astype(int).unique().tolist())}")
    elif new_df.empty:
        print("[NOTICE] No new rows fetched.")
    return new_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UN Comtrade HS-2 ingestion")
    parser.add_argument("--mode", choices=["test", "full", "refresh"], default="test")
    parser.add_argument("--year", type=int, default=2025, help="Year for refresh mode")
    args = parser.parse_args()

    if args.mode == "test":
        run_test_fetch(partner_code="842", year=str(2023), flow_code="M")
    elif args.mode == "full":
        run_full_loop()
    elif args.mode == "refresh":
        run_refresh_loop(year=args.year)
