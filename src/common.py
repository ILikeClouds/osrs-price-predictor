"""
common.py
─────────
Shared building blocks for the pipeline: data fetching, feature engineering,
training-window weights and evaluation helpers.  Every other script imports from
here so feature lists and constants can't drift out of sync.

Modelling approach
──────────────────
For each horizon h = 1..7 we predict the h-day-ahead *return* from the most
recent known day:

    target_ret_h(t) = price(t + h) / price(t) - 1
    forecast(t + h) = price(t) * (1 + predicted_ret_h)

Every forecast is anchored on the latest observed price, and every feature is
scale-free, so the same feature table feeds both the item-specific model and
the cross-item global model.
"""

import json
import time

import numpy as np
import pandas as pd
import requests

USER_AGENT = 'osrs-price-predictor (github.com/ILikeClouds/osrs-price-predictor)'
HEADERS    = {'User-Agent': USER_AGENT, 'Accept': 'application/json'}

HORIZONS = list(range(1, 8))
TARGETS  = [f'target_ret_{h}' for h in HORIZONS]

FEATURES = [
    'ret_1d', 'ret_3d', 'ret_7d', 'ret_14d', 'ret_30d',
    'lag_ret_1', 'lag_ret_2', 'lag_ret_3', 'lag_ret_4',
    'lag_ret_5', 'lag_ret_6',
    'pct_vs_7ma', 'pct_vs_30ma', 'pct_vs_90ma', 'pct_vs_365ma',
    'ema_crossover', 'vol_7d', 'vol_30d', 'rsi_14',
    'range_pos_7d', 'range_pos_30d',
    'log_vol_vs_7ma', 'log_vol_vs_30ma',
    'dow',
]

# ── Training window ────────────────────────────────────────────────────────────
# Models train on up to TRAIN_DAYS of history.  Instead of cutting the window
# at detected "regime breaks" (which fired too often and left most items with
# ~90 days of data), older rows are down-weighted: a row HALF_LIFE_DAYS old
# counts half as much as today's.
TRAIN_DAYS     = 5 * 365
HALF_LIFE_DAYS = 365

# ── Evaluation settings ────────────────────────────────────────────────────────
EVAL_DAYS       = 365    # walk-forward backtest origins (12 months)
REFIT_EVERY     = 28     # refit the backtest model every 4 weeks
BASELINE_MARGIN = 0.98   # a model must beat naive MAPE by >= 2% to be used
SHRINK_GRID     = np.round(np.arange(0.0, 1.0001, 0.05), 2)  # candidate shrink factors
CONF_TOLERANCE  = 0.02   # confidence = share of backtest forecasts within ±2% of actual
MARGIN_COVERAGE = 0.80   # error margin = range that held the real price 80% of the time

ITEM_MODEL_PARAMS = {
    'n_estimators':     200,
    'min_samples_leaf': 5,
    'max_features':     0.5,
    'n_jobs':           -1,
    'random_state':     42,
}


# ── Data fetching ──────────────────────────────────────────────────────────────

def _get_json(url: str, retries: int = 3, timeout: int = 30):
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:          # network errors, bad JSON, 5xx
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")


def fetch_weirdgloop(item_id: int) -> pd.DataFrame:
    """
    Full daily history (back to 2015 for most items) from Weird Gloop, the
    data behind the OSRS Wiki's GE price charts.  Volume is available from
    roughly 2018 onward.
    """
    url  = f"https://api.weirdgloop.org/exchange/history/osrs/all?id={item_id}"
    data = _get_json(url)
    rows = data.get(str(item_id)) or []
    if not rows:
        raise RuntimeError(f"Weird Gloop returned no rows for item {item_id}")
    df = pd.DataFrame(rows)
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms').dt.normalize()
    return df[['date', 'price', 'volume']]


def fetch_wiki_timeseries(item_id: int) -> pd.DataFrame:
    """
    Fallback: one year of daily data from the OSRS Wiki real-time API.
    The endpoint now takes `lookback` (the old `timestep` parameter is
    deprecated).  Price is the high/low mid-point.
    """
    url  = (f"https://prices.runescape.wiki/api/v1/osrs/timeseries"
            f"?lookback=1y&id={item_id}")
    df = pd.DataFrame(_get_json(url)['data'])
    df = df.dropna(subset=['avgHighPrice', 'avgLowPrice'])
    df['date']   = pd.to_datetime(df['timestamp'], unit='s').dt.normalize()
    df['price']  = (df['avgHighPrice'] + df['avgLowPrice']) / 2
    df['volume'] = df['highPriceVolume'].fillna(0) + df['lowPriceVolume'].fillna(0)
    return df[['date', 'price', 'volume']]


def fetch_history(item_id: int) -> tuple:
    """Return (daily DataFrame[date, price, volume], source_name)."""
    try:
        df, source = fetch_weirdgloop(item_id), 'weirdgloop'
    except Exception as e:
        print(f"⚠  Weird Gloop fetch failed ({e}); falling back to OSRS Wiki (1 year).")
        df, source = fetch_wiki_timeseries(item_id), 'osrs-wiki'
    return clean_daily(df), source


def clean_daily(df: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day, small gaps forward-filled."""
    df = (df.dropna(subset=['price'])
            .sort_values('date')
            .drop_duplicates('date', keep='last')
            .set_index('date'))
    df = df[df['price'] > 0]
    full = pd.date_range(df.index.min(), df.index.max(), freq='D')
    df = df.reindex(full)
    df['price']  = df['price'].ffill(limit=7)
    df.index.name = 'date'
    return df.dropna(subset=['price']).reset_index()


# ── Feature engineering ────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add scale-free FEATURES and h-day-ahead return TARGETS."""
    df  = df.copy()
    p   = df['price'].astype(float)
    eps = 1e-10

    for n in (1, 3, 7, 14, 30):
        df[f'ret_{n}d'] = p.pct_change(n)
    r1 = p.pct_change(1)
    for k in range(1, 7):
        df[f'lag_ret_{k}'] = r1.shift(k)

    for n in (7, 30, 90, 365):
        ma = p.rolling(n, min_periods=max(5, n // 2)).mean()
        df[f'pct_vs_{n}ma'] = p / (ma + eps) - 1

    ema7  = p.ewm(span=7,  adjust=False).mean()
    ema14 = p.ewm(span=14, adjust=False).mean()
    df['ema_crossover'] = ema7 / (ema14 + eps) - 1
    df['vol_7d']  = r1.rolling(7).std()
    df['vol_30d'] = r1.rolling(30).std()

    delta = p.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df['rsi_14'] = 100 - 100 / (1 + gain / (loss + eps))

    for n in (7, 30):
        hi, lo = p.rolling(n).max(), p.rolling(n).min()
        df[f'range_pos_{n}d'] = (p - lo) / (hi - lo + eps)

    # Volume relative to its own history; 0 means "normal" (also used when
    # volume is missing — Weird Gloop has none before ~2018).
    v = df['volume'].astype(float)
    for n in (7, 30):
        ma = v.rolling(n, min_periods=3).mean()
        df[f'log_vol_vs_{n}ma'] = np.log((v + 1) / (ma + 1))
    df[['log_vol_vs_7ma', 'log_vol_vs_30ma']] = (
        df[['log_vol_vs_7ma', 'log_vol_vs_30ma']]
        .replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )

    df['dow'] = pd.to_datetime(df['date']).dt.dayofweek

    for h in HORIZONS:
        df[f'target_ret_{h}'] = p.shift(-h) / p - 1

    # Rows before the rolling features are populated are unusable
    return df.dropna(subset=[c for c in FEATURES]).reset_index(drop=True)


# ── Training window ────────────────────────────────────────────────────────────

def training_set(df: pd.DataFrame, origin: pd.Timestamp, h: int) -> tuple:
    """
    Rows usable to train an h-day model as of `origin`: within TRAIN_DAYS and
    with a target that had already resolved by `origin` (no look-ahead).
    Returns (rows, recency weights).
    """
    lo = origin - pd.Timedelta(days=TRAIN_DAYS)
    tr = df[(df['date'] >= lo) &
            (df['date'] <= origin - pd.Timedelta(days=h))].dropna(subset=[f'target_ret_{h}'])
    age = (origin - tr['date']).dt.days.values
    return tr, 0.5 ** (age / HALF_LIFE_DAYS)


# ── Shrinkage ──────────────────────────────────────────────────────────────────
# Models call direction better than chance but overstate how far prices move.
# Multiplying the predicted return by k in [0, 1] pulls the forecast toward
# "no change"; k is learned from backtest predictions.

def ape(pred_ret: np.ndarray, actual_ret: np.ndarray) -> np.ndarray:
    """Absolute % error of the implied prices (the anchor price cancels out)."""
    return np.abs(pred_ret - actual_ret) / (1 + actual_ret)


def best_shrink(pred_ret: np.ndarray, actual_ret: np.ndarray) -> float:
    errs = [np.mean(ape(k * pred_ret, actual_ret)) for k in SHRINK_GRID]
    return float(SHRINK_GRID[int(np.argmin(errs))])


def crossfit_shrink(pred_ret: np.ndarray, actual_ret: np.ndarray) -> tuple:
    """
    Honest out-of-sample shrinkage for scoring: k for the first half of the
    backtest is learned on the second half and vice versa.  Returns
    (shrunk predictions for scoring, k fitted on everything for live use).
    """
    n   = len(pred_ret)
    mid = n // 2
    out = np.empty(n)
    out[:mid] = best_shrink(pred_ret[mid:], actual_ret[mid:]) * pred_ret[:mid]
    out[mid:] = best_shrink(pred_ret[:mid], actual_ret[:mid]) * pred_ret[mid:]
    return out, best_shrink(pred_ret, actual_ret)


# ── Error margins (expected vs actual) ─────────────────────────────────────────
# From the backtest we know how far the real price landed from each forecast.
# The margin for a forecast day is the range that held the real price
# MARGIN_COVERAGE of the time.  Two ways to size it are compared out-of-sample:
#   fixed — the same % band every day
#   vol   — band scaled by the item's recent volatility (wider in choppy weeks)

def margin_scale(vol_30d: np.ndarray, h: int) -> np.ndarray:
    return np.maximum(np.nan_to_num(vol_30d, nan=0.0), 1e-3) * np.sqrt(h)


def _interval_score(lo, hi, y, alpha):
    """Winkler score: band width plus a penalty for every miss (lower is better)."""
    return np.mean((hi - lo) + (2 / alpha) * np.maximum(lo - y, 0)
                   + (2 / alpha) * np.maximum(y - hi, 0))


def error_margin(pred_ret: np.ndarray, actual_ret: np.ndarray,
                 vol_30d: np.ndarray, h: int) -> dict:
    """
    Fit the error band for one horizon.  Returns the chosen method, its
    residual quantiles (fitted on the whole backtest, for live use) and its
    out-of-sample coverage / width (each half's band fitted on the other half).
    """
    alpha = 1 - MARGIN_COVERAGE
    q_lo, q_hi = alpha / 2, 1 - alpha / 2
    resid = actual_ret - pred_ret
    n, mid = len(resid), len(resid) // 2
    halves = [(slice(mid, n), slice(0, mid)), (slice(0, mid), slice(mid, n))]

    best = None
    for method in ('fixed', 'vol'):
        s = np.ones(n) if method == 'fixed' else margin_scale(vol_30d, h)
        z = resid / s
        lo, hi = np.empty(n), np.empty(n)
        for fit_on, apply_to in halves:
            lo[apply_to] = np.quantile(z[fit_on], q_lo) * s[apply_to]
            hi[apply_to] = np.quantile(z[fit_on], q_hi) * s[apply_to]
        cand = {
            'method':           method,
            'z_low':            float(np.quantile(z, q_lo)),
            'z_high':           float(np.quantile(z, q_hi)),
            'oos_coverage_pct': round(float(np.mean((resid >= lo) & (resid <= hi)) * 100), 1),
            'oos_width_pct':    round(float(np.mean(hi - lo) * 100), 2),
            '_score':           _interval_score(lo, hi, resid, alpha),
        }
        if best is None or cand['_score'] < best['_score']:
            best = cand
    best.pop('_score')
    best['coverage_target_pct'] = round(MARGIN_COVERAGE * 100)
    # typical miss, for a plain "usually within ±X%" line
    best['median_abs_error_pct'] = round(float(np.median(np.abs(resid) / (1 + actual_ret)) * 100), 2)
    return best


def margin_prices(anchor: float, pred_ret: float, margin: dict,
                  vol_30d: float, h: int) -> tuple:
    s = 1.0 if margin['method'] == 'fixed' else float(margin_scale(np.array([vol_30d]), h)[0])
    lo = anchor * (1 + pred_ret + margin['z_low'] * s)
    hi = anchor * (1 + pred_ret + margin['z_high'] * s)
    return int(round(max(lo, 1))), int(round(hi))


# ── Evaluation helpers ─────────────────────────────────────────────────────────

def score(pred_ret: np.ndarray, actual_ret: np.ndarray, anchor: np.ndarray) -> dict:
    """MAPE / MAE / directional accuracy for return forecasts on anchor prices."""
    pred_p   = anchor * (1 + pred_ret)
    actual_p = anchor * (1 + actual_ret)
    ape      = np.abs(pred_p - actual_p) / actual_p * 100
    moved    = np.sign(actual_ret) != 0
    called   = np.sign(pred_ret)   != 0
    both     = moved & called
    direction = (float(np.mean(np.sign(pred_ret[both]) == np.sign(actual_ret[both])) * 100)
                 if both.any() else None)
    return {
        'n':               int(len(ape)),
        'mape_pct':        round(float(np.mean(ape)), 3),
        'mae_gp':          int(round(float(np.mean(np.abs(pred_p - actual_p))))),
        'directional_pct': None if direction is None else round(direction, 1),
        # share of forecasts that landed within ±CONF_TOLERANCE of the actual price
        'within_tol_pct':  round(float(np.mean(ape <= CONF_TOLERANCE * 100 + 1e-9) * 100), 1),
    }


def load_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default
