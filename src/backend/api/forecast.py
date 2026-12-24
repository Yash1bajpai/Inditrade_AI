from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import logging
from typing import Optional
import math
import os
import json
import hashlib
from pathlib import Path
import pandas as pd

from src.utils.data_cache import load_parquet

logger = logging.getLogger("api.forecast")
router = APIRouter()

# Column sets per read path. The trade frame carries 96 columns; the dashboard
# endpoints read a handful of them, so asking pyarrow for only those keeps the
# cached frame small (see src/utils/data_cache.py).
TRADE_DATASET = "data/processed/trade_features.parquet"
MODEL_META_PATH = "models/xgboost_trade_forecast_meta.json"

COLS_QUALITY = ["partnerCode", "flowCode", "period", "partner2Code", "customsCode", "motCode"]
COLS_COMBINATIONS = ["partnerCode", "cmdCode", "period", "primaryValue"]
COLS_SIGNATURE = ["partnerCode", "cmdCode", "primaryValue"]
COLS_HISTORY = ["partnerCode", "cmdCode", "period", "primaryValue", "flowCode"]
COLS_YEAR_BREAKDOWN = ["partnerCode", "cmdCode", "period", "primaryValue"]
COLS_COUNTRY_SERIES = ["partnerCode", "cmdCode", "period", "primaryValue", "flowCode"]


def _trade_dataset_path():
    return os.getenv("CANDIDATE_TRADE_FEATURES") or TRADE_DATASET


def _partner_key(series):
    """'251.0' / 251 -> '251', matching the partner codes used in the API."""
    return series.apply(lambda x: str(x).split('.')[0])


def _commodity_key(series):
    """'1' / 1.0 -> '01', matching the zero-padded HS codes used in the API."""
    return series.apply(lambda x: str(x).split('.')[0].zfill(2))


def _served_dataset_columns():
    """Column names of the served parquet without reading its rows.

    Returns None when the schema cannot be read (missing or unreadable file), so
    callers fall back to the loaded model's own check.
    """
    path = _trade_dataset_path()
    try:
        import pyarrow.parquet as pq
        return list(pq.read_schema(path).names)
    except Exception as e:
        logger.warning(f"Could not read the trade dataset schema at {path}: {e}")
        return None


def _declared_model_contract():
    """(feature_names, feature_contract) from the model metadata sidecar.

    Reading the small JSON costs nothing next to unpickling the 93MB XGBoost
    model, and it is what load_model() itself attaches as xgboost_model['meta']
    and what the training run wrote next to the pickle.
    """
    try:
        with open(MODEL_META_PATH, "r") as f:
            meta = json.load(f)
        features = [str(f) for f in (meta.get("feature_names") or [])]
        if not features:
            return None
        return features, meta.get("feature_contract")
    except Exception as e:
        logger.warning(f"Model metadata unavailable for the serving pre-flight ({e}).")
        return None


def _refuse_missing_model_inputs(absent):
    logger.error(f"Forecast refused: loaded data lacks model features {absent}")
    raise HTTPException(
        status_code=503,
        detail="Forecast unavailable: the loaded model has not been validated on the repaired dataset "
               f"(missing model inputs: {', '.join(absent)}).",
    )


def _preflight_feature_contract():
    """Refuse a forecast the loaded dataset cannot serve, before loading the model.

    The same refusal already exists further down using the model's own feature
    list; this cheap pre-check reads the metadata sidecar and the parquet schema
    so a request that is going to 503 never pins ~93MB of XGBoost in the
    container. Past-only models build their inputs from history instead, so
    they are left to the in-body check.
    """
    contract = _declared_model_contract()
    if contract is None:
        return
    features, feature_contract = contract
    if feature_contract == "past_only_calendar_lags_v1":
        return
    columns = _served_dataset_columns()
    if columns is None:
        return
    absent = [feat for feat in features if feat not in columns]
    if absent:
        _refuse_missing_model_inputs(absent)


class ForecastRequest(BaseModel):
    usd_inr: float
    crude_price: float
    year: int
    partner_code: str
    commodity_code: str

xgboost_model = None

def load_model():
    global xgboost_model
    if xgboost_model is None:
        try:
            import joblib
            logger.info("Lazy-loading XGBoost forecast model...")
            xgboost_model = joblib.load("models/xgboost_trade_forecast.pkl")
            try:
                import json
                with open("models/xgboost_trade_forecast_meta.json", "r") as f:
                    xgboost_model["meta"] = json.load(f)
            except Exception as e:
                # Do NOT fabricate a metric here. An absent meta file means the
                # metrics are genuinely unknown; returning a hardcoded R² would
                # show the UI a score that no training run actually produced.
                logger.warning(f"Model meta JSON unavailable ({e}); metrics will be empty.")
                xgboost_model["meta"] = {"metrics": {}}
            logger.info("XGBoost model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load XGBoost model: {e}")
            xgboost_model = "FAILED"

PARTNER_MAP = {'36': 'Australia', '56': 'Belgium', '156': 'China', '276': 'Germany', '344': 'Hong Kong', '360': 'Indonesia', '368': 'Iraq', '392': 'Japan', '410': 'South Korea', '458': 'Malaysia', '528': 'Netherlands', '643': 'Russia', '682': 'Saudi Arabia', '702': 'Singapore', '704': 'Vietnam', '784': 'UAE', '826': 'UK', '842': 'USA', '251': 'France', '757': 'Switzerland'}
CMD_MAP = {'01': 'Live Animals', '02': 'Meat', '03': 'Fish', '04': 'Dairy', '05': 'Animal Products', '06': 'Trees/Plants', '07': 'Vegetables', '08': 'Fruits/Nuts', '09': 'Coffee/Tea/Spices', '10': 'Cereals', '11': 'Milling Products', '12': 'Oil Seeds', '13': 'Gums/Resins', '14': 'Vegetable Plaiting', '15': 'Fats/Oils', '16': 'Prepared Meat/Fish', '17': 'Sugars', '18': 'Cocoa', '19': 'Cereal Preps', '20': 'Vegetable/Fruit Preps', '21': 'Misc Edibles', '22': 'Beverages', '23': 'Food Waste/Fodder', '24': 'Tobacco', '25': 'Salt/Earths/Stone', '26': 'Ores/Slag/Ash', '27': 'Mineral Fuels', '28': 'Inorganic Chemicals', '29': 'Organic Chemicals', '30': 'Pharmaceuticals', '31': 'Fertilizers', '32': 'Tanning/Dyes', '33': 'Essential Oils/Cosmetics', '34': 'Soap/Waxes', '35': 'Albuminoids', '36': 'Explosives', '37': 'Photographic Goods', '38': 'Misc Chemicals', '39': 'Plastics', '40': 'Rubber', '41': 'Raw Hides/Skins', '42': 'Leather Articles', '43': 'Furskins', '44': 'Wood', '45': 'Cork', '46': 'Straw/Esparto', '47': 'Wood Pulp', '48': 'Paper/Paperboard', '49': 'Printed Books', '50': 'Silk', '51': 'Wool', '52': 'Cotton', '53': 'Vegetable Textile Fibers', '54': 'Man-made Filaments', '55': 'Man-made Staple Fibers', '56': 'Wadding/Felt/Yarn', '57': 'Carpets', '58': 'Special Woven Fabrics', '59': 'Impregnated Fabrics', '60': 'Knitted Fabrics', '61': 'Knitted Apparel', '62': 'Non-knitted Apparel', '63': 'Other Textiles', '64': 'Footwear', '65': 'Headgear', '66': 'Umbrellas', '67': 'Prepared Feathers', '68': 'Stone/Plaster Articles', '69': 'Ceramics', '70': 'Glass', '71': 'Precious Stones/Metals', '72': 'Iron/Steel', '73': 'Articles of Iron/Steel', '74': 'Copper', '75': 'Nickel', '76': 'Aluminum', '78': 'Lead', '79': 'Zinc', '80': 'Tin', '81': 'Other Base Metals', '82': 'Tools/Cutlery', '83': 'Misc Base Metal Articles', '84': 'Nuclear Reactors/Boilers/Machinery', '85': 'Electrical Machinery', '86': 'Railway/Tramway', '87': 'Vehicles', '88': 'Aircraft/Spacecraft', '89': 'Ships/Boats', '90': 'Optical/Medical Instruments', '91': 'Clocks/Watches', '92': 'Musical Instruments', '93': 'Arms/Ammunition', '94': 'Furniture', '95': 'Toys/Sports', '96': 'Misc Manufactured', '97': 'Works of Art', '98': 'Special Classification', '99': 'Special Classification'}

combo_cache = None

@router.get("/data_quality")
def get_data_quality():
    """Measured dataset coverage; do not infer freshness from a successful job."""
    try:
        candidate_path = os.getenv("CANDIDATE_TRADE_FEATURES")
        df = load_parquet(candidate_path or TRADE_DATASET, columns=COLS_QUALITY)
        manifest = None
        if candidate_path:
            manifest = json.loads(Path(os.environ["CANDIDATE_COVERAGE_MANIFEST"]).read_text())
            if manifest['feature_sha256'] != hashlib.sha256(Path(candidate_path).read_bytes()).hexdigest():
                raise ValueError('Candidate features do not match coverage manifest')
        years = pd.to_numeric(df.period, errors="coerce")
        latest = 2025
        canonical = pd.to_numeric(df.get("partner2Code", pd.Series(index=df.index, dtype=float)), errors="coerce").eq(0)
        canonical &= df.get("customsCode", pd.Series(index=df.index, dtype=str)).eq("C00")
        canonical &= pd.to_numeric(df.get("motCode", pd.Series(index=df.index, dtype=float)), errors="coerce").eq(0)
        latest_rows = df.loc[years.eq(latest) & canonical]
        have = {(str(int(r.partnerCode)), str(r.flowCode)) for r in latest_rows.itertuples()}
        missing = [{"partner": str(int(p)), "flow": f, "year": latest} for p in PARTNER_MAP for f in ("M", "X") if (str(int(p)), f) not in have]
        if manifest:
            known = {(g['year'], str(int(g['partner'])), g['flow']): g for g in manifest['missing_slices']}
            known.update({(g['year'], g['partner'], g['flow']): g for g in missing})
            missing = list(known.values())
        mixed = int((~canonical).sum())
        return {"status": "repair_required" if mixed else "partial" if missing else "coverage_checks_passed",
                "rows": len(df), "years": [int(years.min()), int(years.max())],
                "mixed_grain_rows": mixed, "missing_slices": missing,
                "coverage_scope": manifest.get("scope") if manifest else "2025 top-20 partner M/X slice presence and grain only",
                "partner_scope_notes": {"251": "France includes Monaco", "757": "Switzerland includes Liechtenstein"},
                "forecast_validation": "not_validated",
                "note": "Coverage checks are not model validation or source freshness verification."}
    except Exception:
        logger.exception("Data quality check failed")
        return {"status": "unknown", "forecast_validation": "not_validated", "note": "Data checks unavailable; do not assume complete coverage."}

@router.get("/valid_combinations")
def get_valid_combinations():
    global combo_cache
    if combo_cache is not None:
        return combo_cache
        
    try:
        df = load_parquet(_trade_dataset_path(), columns=COLS_COMBINATIONS)
        MIN_COMBO_TOTAL_USD = 50_000_000
        MIN_COMBO_YEARS = 3

        p_str = _partner_key(df['partnerCode'])
        c_str = _commodity_key(df['cmdCode'])

        # Exclude India 356/699. Work on a narrow frame: the cached trade frame
        # is shared across requests and must never be assigned to.
        keep = ~p_str.isin(['356', '699'])
        work = pd.DataFrame({
            'pStr': p_str[keep],
            'cStr': c_str[keep],
            'primaryValue': df.loc[keep, 'primaryValue'],
            'period': df.loc[keep, 'period'],
        })

        grouped = work.groupby(['pStr', 'cStr']).agg(
            total_usd=('primaryValue', 'sum'),
            years_count=('period', 'nunique')
        ).reset_index()

        valid = grouped[(grouped['total_usd'] >= MIN_COMBO_TOTAL_USD) & (grouped['years_count'] >= MIN_COMBO_YEARS)]
        valid_map = {}
        for _, row in valid.iterrows():
            valid_map.setdefault(row['pStr'], []).append(row['cStr'])

        partners_set = set(valid_map.keys())
        partner_totals = work[work['pStr'].isin(partners_set)].groupby('pStr')['primaryValue'].sum().reset_index()
        partner_totals = partner_totals.sort_values(by='primaryValue', ascending=False)

        partners = []
        for _, row in partner_totals.iterrows():
            c = row['pStr']
            partners.append({"code": c, "name": PARTNER_MAP.get(c, c)})
            
        combo_cache = {"partners": partners, "map": valid_map}
        return combo_cache
    except Exception as e:
        logger.error(f"Failed to build valid combinations: {e}")
        return {"partners": [], "map": {}}

def get_latest_trade_value(partner_code: str, commodity_code: str) -> float:
    """
    Returns the most recent recorded trade value (USD) for a (partner, commodity)
    pair, or 0.0 when the pair has no history at all.

    Used by the POST / pre-flight check to distinguish "this pair is genuinely
    untraded, refuse to forecast" from "this pair is thin but real". Returning
    0.0 on any failure is deliberate: a missing parquet or an unknown pair should
    both route into the HTTP 400 explanation path, never a 500.
    """
    try:
        df = load_parquet(_trade_dataset_path(), columns=COLS_COMBINATIONS)
    except Exception as e:
        logger.warning(f"get_latest_trade_value: could not read trade features: {e}")
        return 0.0

    try:
        p_code = str(partner_code).split('.')[0]
        c_code = str(commodity_code).split('.')[0].zfill(2)

        pStr = _partner_key(df['partnerCode'])
        cStr = _commodity_key(df['cmdCode'])

        matched = df[(pStr == p_code) & (cStr == c_code)]
        if matched.empty:
            return 0.0

        latest_period = matched['period'].max()
        latest_value = matched[matched['period'] == latest_period]['primaryValue'].sum()

        if pd.isna(latest_value) or not math.isfinite(float(latest_value)):
            return 0.0
        return float(latest_value)
    except Exception as e:
        logger.warning(f"get_latest_trade_value({partner_code}, {commodity_code}) failed: {e}")
        return 0.0

ALIAS_MAP = {
    "united states of america": "842",
    "united states": "842",
    "usa": "842",
    "us": "842",
    "840": "842",
    "russian federation": "643",
    "russia": "643",
    "united arab emirates": "784",
    "uae": "784",
    "u.a.e.": "784",
    "united kingdom": "826",
    "uk": "826",
    "u.k.": "826",
    "great britain": "826",
    "south korea": "410",
    "korea, republic of": "410",
    "republic of korea": "410",
    "korea": "410",
    "hong kong": "344",
    "hong kong sar": "344",
    "china": "156",
    "germany": "276",
    "australia": "36",
    "belgium": "56",
    "indonesia": "360",
    "iraq": "368",
    "japan": "392",
    "malaysia": "458",
    "netherlands": "528",
    "saudi arabia": "682",
    "singapore": "702",
    "vietnam": "704",
}

def resolve_partner_code(code: str) -> str:
    raw = str(code).strip()
    c = raw.split('.')[0]
    if c in ALIAS_MAP:
        return ALIAS_MAP[c]
    raw_lower = raw.lower()
    if raw_lower in ALIAS_MAP:
        return ALIAS_MAP[raw_lower]
    if not c.isdigit():
        rev_map = {v.lower(): k for k, v in PARTNER_MAP.items()}
        c = rev_map.get(raw_lower, c)
    return c

@router.get("/partner_signature")
def get_partner_signature(partner_code: str):
    try:
        p_code_str = resolve_partner_code(partner_code)
        df = load_parquet(_trade_dataset_path(), columns=COLS_SIGNATURE)
        p_str = _partner_key(df['partnerCode'])
        c_str = _commodity_key(df['cmdCode'])

        keep = p_str == p_code_str
        if not keep.any():
            return []

        work = pd.DataFrame({
            'cStr': c_str[keep],
            'primaryValue': df.loc[keep, 'primaryValue'],
        })
        top = work.groupby('cStr')['primaryValue'].sum().reset_index()
        top = top.sort_values(by='primaryValue', ascending=False).head(5)
        
        res = []
        for _, row in top.iterrows():
            c = row['cStr']
            res.append({"code": c, "name": CMD_MAP.get(c, c), "value_billions": float(row['primaryValue']/1e9)})
        return res
    except Exception as e:
        logger.error(f"Failed to fetch partner signature: {e}")
        return []

@router.get("/history")
def get_global_history(partner_code: Optional[str] = None, commodity_code: Optional[str] = None):
    try:
        df = load_parquet(_trade_dataset_path(), columns=COLS_HISTORY)
    except Exception as e:
        # Distinguish "the dataset is missing/unreadable" (a server fault) from
        # "the query matched no rows" (a valid empty result).
        logger.error(f"history: trade features parquet unavailable: {e}")
        raise HTTPException(status_code=503, detail="Historical trade dataset is unavailable.")

    try:
        if partner_code:
            df = df[df['partnerCode'].astype(str).str.split('.').str[0] == str(partner_code).split('.')[0]]
        if commodity_code:
            df = df[df['cmdCode'].astype(str).str.split('.').str[0].str.zfill(2) == str(commodity_code).split('.')[0].zfill(2)]
            
        if df.empty:
            return {"history": []}
            
        df = df[df['flowCode'] == 'X']
            
        yearly_vol = df.groupby("period")["primaryValue"].sum().reset_index().sort_values(by="period")
        recent = yearly_vol.tail(4)
        return {"history": [{"year": str(int(r["period"])), "value": float(r["primaryValue"] / 1e9)} for _, r in recent.iterrows()]}
    except Exception as e:
        logger.error(f"history: failed to aggregate: {e}")
        return {"history": []}

MIN_DATA_YEAR = 1990
MAX_DATA_YEAR = 2100
VALID_GROUP_BY = ("partner", "commodity")

@router.get("/year_breakdown")
def get_year_breakdown(year: int, group_by: str, partner_code: Optional[str] = None, commodity_code: Optional[str] = None):
    # Reject bad input explicitly instead of returning [] — an empty list is
    # indistinguishable from "valid query, no matching rows".
    if not (MIN_DATA_YEAR <= year <= MAX_DATA_YEAR):
        raise HTTPException(
            status_code=422,
            detail=f"year must be between {MIN_DATA_YEAR} and {MAX_DATA_YEAR}; got {year}."
        )
    if group_by not in VALID_GROUP_BY:
        raise HTTPException(
            status_code=422,
            detail=f"group_by must be one of {list(VALID_GROUP_BY)}; got {group_by!r}."
        )

    try:
        df = load_parquet(_trade_dataset_path(), columns=COLS_YEAR_BREAKDOWN)
        df = df[df['period'] == year]
        if partner_code:
            p_code_str = resolve_partner_code(partner_code)
            df = df[df['partnerCode'].astype(str).str.split('.').str[0] == p_code_str]
        if commodity_code:
            df = df[df['cmdCode'].astype(str).str.split('.').str[0].str.zfill(2) == str(commodity_code).split('.')[0].zfill(2)]
            
        if df.empty: return []
        
        work = pd.DataFrame({
            'pStr': _partner_key(df['partnerCode']),
            'cStr': _commodity_key(df['cmdCode']),
            'primaryValue': df['primaryValue'],
        })
            
        if group_by == 'partner':
            group_col, map_dict = 'pStr', PARTNER_MAP
        else:
            group_col, map_dict = 'cStr', CMD_MAP
            
        agg = work.groupby(group_col)['primaryValue'].sum().reset_index()
        agg = agg.sort_values(by='primaryValue', ascending=False).head(10)
        
        res = []
        for _, row in agg.iterrows():
            c = row[group_col]
            res.append({"code": c, "name": map_dict.get(c, c), "value_billions": float(row['primaryValue']/1e9)})
        return res
    except Exception as e:
        logger.error(f"Failed to fetch year breakdown: {e}")
        return []

@router.get("/country_series")
def get_country_series(partner_code: str):
    try:
        p_code_str = resolve_partner_code(partner_code)
        df = load_parquet(_trade_dataset_path(), columns=COLS_COUNTRY_SERIES)
        keep = _partner_key(df['partnerCode']) == p_code_str
        if not keep.any():
            return {"yearly": [], "top_commodities": []}

        df = df.loc[keep]
        c_str = _commodity_key(df['cmdCode'])
        
        flow_col = next((c for c in df.columns if c.lower() in ['flowcode', 'tradeflow', 'flow']), None)
        
        yearly_rows = []
        for period, group in df.groupby("period"):
            tot_val = float(group["primaryValue"].sum() / 1e9)
            item = {"year": str(int(period)), "value_billions": tot_val}
            if flow_col:
                imp_mask = group[flow_col].isin(['M', 'Import'])
                exp_mask = group[flow_col].isin(['X', 'Export'])
                item["import_billions"] = float(group[imp_mask]["primaryValue"].sum() / 1e9)
                item["export_billions"] = float(group[exp_mask]["primaryValue"].sum() / 1e9)
            yearly_rows.append(item)
            
        yearly_res = sorted(yearly_rows, key=lambda x: int(x["year"]))
            
        top = pd.DataFrame({
            'cStr': c_str,
            'primaryValue': df['primaryValue'],
        }).groupby("cStr")["primaryValue"].sum().reset_index().sort_values(by="primaryValue", ascending=False).head(5)
        top_cmds = [{"code": r["cStr"], "name": CMD_MAP.get(r["cStr"], r["cStr"]), "value_billions": float(r["primaryValue"]/1e9)} for _, r in top.iterrows()]
        
        return {"yearly": yearly_res, "top_commodities": top_cmds}
    except Exception as e:
        logger.error(f"country_series err: {e}")
        return {"yearly": [], "top_commodities": []}

@router.post("/")
def get_forecast(req: ForecastRequest):
    # Cheap pre-flight first. The combo check and the dataset/model feature
    # contract can refuse a request without unpickling the ~93MB model into a
    # container that only has 512MB in total.
    global combo_cache
    if combo_cache is None:
        get_valid_combinations()
        
    p_code = str(req.partner_code).split('.')[0]
    c_code = str(req.commodity_code).split('.')[0].zfill(2)
    
    if p_code not in combo_cache.get("map", {}) or c_code not in combo_cache["map"].get(p_code, []):
        suggested = []
        if p_code in combo_cache.get("map", {}):
            valid_cmds = combo_cache["map"][p_code]
            try:
                df = load_parquet(_trade_dataset_path(), columns=COLS_SIGNATURE)
                p_str = _partner_key(df['partnerCode'])
                c_str = _commodity_key(df['cmdCode'])
                keep = (p_str == p_code) & (c_str.isin(valid_cmds))
                df_filt = pd.DataFrame({
                    'cStr': c_str[keep],
                    'primaryValue': df.loc[keep, 'primaryValue'],
                })
                top_for_partner = df_filt.groupby('cStr')['primaryValue'].sum().sort_values(ascending=False).head(3)
                suggested = [{"code": c, "name": CMD_MAP.get(c, c)} for c in top_for_partner.index]
            except Exception as e:
                logger.warning(f"Could not build commodity suggestions for partner {p_code}: {e}")
        
        latest_val = get_latest_trade_value(p_code, c_code)
        if latest_val < 10000:
            p_name = PARTNER_MAP.get(p_code, p_code)
            c_name = CMD_MAP.get(c_code, c_code)
            return JSONResponse(
                status_code=400,
                content={
                    "detail": f"India-{p_name} has no meaningful historical trade in {c_name}; forecast unreliable here.",
                    "suggested_commodities": suggested
                }
            )

    # Same refusal as the in-body feature check below, taken from the model's
    # metadata sidecar and the parquet schema, so a doomed request never loads
    # the model.
    _preflight_feature_contract()

    load_model()
    if xgboost_model == "FAILED":
        raise HTTPException(status_code=503, detail="Forecast model is unavailable.")

    try:
        import numpy as np

        expected_features = xgboost_model['features']
        # Contract detection must come from the model's own training metadata:
        # the legacy leaky model ALSO lists primaryValue_lag_1y, so a feature
        # name check misclassifies it. Anything without the declared contract
        # takes the legacy template path (and its fail-closed feature check).
        past_only = (xgboost_model.get('meta') or {}).get('feature_contract') == 'past_only_calendar_lags_v1'
        # Past-only models are trained with NaN for missing history; feeding 0.0
        # would be a fabricated value outside the validated contract.
        input_data = {feat: (float('nan') if past_only else 0.0) for feat in expected_features}

        df_hist = load_parquet(_trade_dataset_path())
        p_str = _partner_key(df_hist['partnerCode'])
        c_str = _commodity_key(df_hist['cmdCode'])

        df_filtered = df_hist[(p_str == p_code) & (c_str == c_code)]
        if df_filtered.empty:
            raise HTTPException(status_code=400, detail="No historical data for this combination, try another")

        if past_only:
            # Serving must follow the training contract: a forecast for year Y
            # is built from values of years < Y. Copying the latest stored row
            # feeds lags stale by (req.year - latest_year), so construct the
            # target-year inputs from history instead.
            from src.feature_engineering.forecast_features import HorizonError, build_inference_frame
            try:
                inf = build_inference_frame(df_hist, req.year, series=(int(p_code), int(c_code)))
            except HorizonError as e:
                # Out-of-range year is a client input problem, consistent with
                # the 422 the year_breakdown endpoint returns for bad years.
                raise HTTPException(status_code=422, detail=str(e))
            except ValueError as e:
                # Ambiguous grain or missing raw columns is a server-side data
                # fault, not a bad request.
                logger.error(f"Forecast refused: cannot build serving features: {e}")
                raise HTTPException(status_code=503, detail="Forecast unavailable: the loaded dataset failed serving validation.")
            absent = [feat for feat in expected_features if feat not in inf.columns]
            if absent:
                logger.error(f"Forecast refused: could not build model features {absent}")
                raise HTTPException(
                    status_code=503,
                    detail="Forecast unavailable: the loaded model has not been validated on the repaired dataset "
                           f"(missing model inputs: {', '.join(absent)}).",
                )
            pair = inf[(inf.partnerCode == int(p_code)) & (inf.cmdCode == int(c_code))]
            if pair.empty:
                raise HTTPException(status_code=400, detail="No historical data for this combination, try another")
            # The request carries no flow direction and a pair can trade both
            # ways. The forecast chart plots the prediction against this
            # endpoint's history, which is export-only (get_forecast_history
            # filters flowCode == 'X'), so serve the export series to keep the
            # number consistent with what is displayed. REVIEW: the product
            # never defines which flow a forecast represents; this choice is
            # grounded in the chart's data source, not in an owner decision.
            rows = pair[pair.flowCode == 'X']
            if rows.empty:
                raise HTTPException(status_code=400, detail="No export history for this combination; forecast unavailable.")
            row = rows.iloc[0]
            for feat in expected_features:
                val = row.get(feat)
                if val is not None and pd.notna(val):
                    try:
                        input_data[feat] = float(val)
                    except (TypeError, ValueError):
                        logger.warning(
                            f"Feature '{feat}' has non-numeric value {val!r}; leaving as NaN"
                        )
        else:
            # Fail closed: never let a missing model feature silently become 0.0.
            # The repaired dataset dropped leaky predictors the legacy model was
            # trained on, so a forecast from it would be a number nobody validated.
            absent = [feat for feat in expected_features if feat not in df_hist.columns]
            if absent:
                _refuse_missing_model_inputs(absent)
                
            latest_row = df_filtered.sort_values(by="period").iloc[-1]
            
            for feat in expected_features:
                if feat in latest_row:
                    val = latest_row[feat]
                    if pd.notna(val):
                        try:
                            input_data[feat] = float(val)
                        except (TypeError, ValueError):
                            logger.warning(
                                f"Feature '{feat}' has non-numeric value {val!r}; defaulting to 0.0"
                            )

        # The request's usd_inr/crude_price are user-typed SCENARIO assumptions
        # (frontend: "Macro inputs are editable assumptions"). The legacy model
        # has same-year slots for them. The past-only contract has only lag_1y
        # macro slots, and mapping a forecast-year assumption onto a
        # previous-year observation changes the input semantics - UNRESOLVED,
        # held for review, so scenario values are NOT fed to past-only models.
        if "usdinr_mean" in input_data: input_data["usdinr_mean"] = float(req.usd_inr)
        if "brent_crude_mean" in input_data: input_data["brent_crude_mean"] = float(req.crude_price)
        if "period" in input_data: input_data["period"] = float(req.year)
        # The latest historical row is the feature template, so without this
        # override a 2026 forecast would inherit 2025's tariff-shock flag.
        # The flag must reflect the year being predicted, not the template's
        # year. POLICY_EVENT_YEARS is owned by the feature pipeline so
        # training and inference can never drift apart.
        from src.feature_engineering.trade_features import POLICY_EVENT_YEARS
        if "policy_event_flag" in input_data:
            input_data["policy_event_flag"] = 1.0 if int(req.year) in POLICY_EVENT_YEARS else 0.0

        df = pd.DataFrame([input_data])
        prediction_log = xgboost_model['model'].predict(df)[0]
        actual_prediction_usd = float(np.expm1(prediction_log))
        
        if not math.isfinite(actual_prediction_usd):
            raise HTTPException(status_code=500, detail="Model returned an invalid prediction")

        try:
            importances = xgboost_model['model'].feature_importances_
            feat_imp = sorted(zip(expected_features, importances), key=lambda x: x[1], reverse=True)[:5]
            feature_importance = [{"feature": f, "importance": float(i)} for f, i in feat_imp]
        except Exception as e:
            logger.warning(f"Could not extract feature importances: {e}")
            feature_importance = []

        return {
            "year": req.year,
            "forecasted_trade_value_usd": actual_prediction_usd,
            "forecasted_trade_value_billions": actual_prediction_usd / 1e9,
            "feature_importance": feature_importance,
            # The deployed legacy model contains current-target/same-year
            # predictors. Do not expose its retrospective R2 as forecast accuracy.
            "metrics": {} if "primaryValue_yoy_growth_rate" in expected_features else xgboost_model.get("meta", {}).get("metrics", {}),
            "validation_status": "legacy_model_leakage_not_validated" if "primaryValue_yoy_growth_rate" in expected_features else xgboost_model.get("meta", {}).get("validation_status", "pending_validation"),
            "status": "success"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="An internal error occurred while generating the forecast.")
