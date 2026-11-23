"""
common.py
─────────
Shared building blocks for the pipeline: data fetching, feature engineering,
regime detection and evaluation helpers.  Every other script imports from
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

# ── Regime / window settings ───────────────────────────────────────────────────
MIN_WINDOW_DAYS = 90     # never train an item model on less than this
MAX_WINDOW_DAYS = 730    # default look-back when no regime break is found

# ── Evaluation settings ────────────────────────────────────────────────────────
EVAL_DAYS       = 56     # walk-forward backtest origins (8 weeks)
REFIT_EVERY     = 7      # refit the backtest model once a week
BASELINE_MARGIN = 0.98   # a model must beat naive MAPE by >= 2% to be used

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


# ── Regime detection ───────────────────────────────────────────────────────────

def detect_regime_start(df: pd.DataFrame,
                        pre: int = 60,
                        post: int = 14,
                        min_shift: float = 0.15,
                        k: float = 3.0,
                        search_days: int = MAX_WINDOW_DAYS) -> tuple:
    """
    Find the most recent *sustained* level shift.

    A day t is a break candidate when the median log-price over the next
    `post` days differs from the median over the previous `pre` days by more
    than max(min_shift, k · σ_daily · √post), AND the level since t still
    differs from the pre-break level by at least half that amount — so a
    one-day spike, or a two-week spike that reverts, is not a regime change.
    Within a run of consecutive candidates the day with the largest shift is
    taken as the break.

    Returns (break_date or None, train_start) where train_start is clamped so
    the training window is between MIN_WINDOW_DAYS and MAX_WINDOW_DAYS.
    """
    s     = df.set_index('date')['price'].astype(float)
    lp    = np.log(s)
    end   = s.index.max()

    pre_med  = lp.rolling(pre, min_periods=pre // 2).median().shift(1)
    post_med = lp[::-1].rolling(post, min_periods=post).median()[::-1]
    sigma    = lp.diff().rolling(pre, min_periods=pre // 2).std().shift(1)
    thresh   = np.maximum(np.log1p(min_shift), k * sigma * np.sqrt(post))
    shift    = post_med - pre_med

    cand = (shift.abs() > thresh) & (s.index >= end - pd.Timedelta(days=search_days))

    break_date = None
    if cand.any():
        flagged = cand[cand].index
        # group consecutive candidate days (gaps of <= 3 days join a run)
        runs, cur = [], [flagged[0]]
        for d in flagged[1:]:
            if (d - cur[-1]).days <= 3:
                cur.append(d)
            else:
                runs.append(cur)
                cur = [d]
        runs.append(cur)

        for run in reversed(runs):                       # most recent first
            t = shift.loc[run].abs().idxmax()
            since = lp.loc[t:].median() - pre_med.loc[t]
            if (np.sign(since) == np.sign(shift.loc[t])
                    and abs(since) > 0.5 * thresh.loc[t]):
                break_date = t
                break

    start = break_date if break_date is not None else end - pd.Timedelta(days=MAX_WINDOW_DAYS)
    start = min(start, end - pd.Timedelta(days=MIN_WINDOW_DAYS))
    start = max(start, s.index.min())
    return break_date, start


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
    }


def load_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default
