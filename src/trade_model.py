"""
trade_model.py
──────────────
Nightly forecast of the *real trade price* (mid-point of the average
instant-buy and instant-sell prices, as shown by GE tracker sites) for every
item with enough trading, 1–7 days ahead.

Each forecast day is ONE number: the price the actual trade price most often
lands on (within ±2%, or the same whole GP for cheap items), and a confidence
score that is simply how often that number was right.

Pipeline
  1. Daily table from the 6-hour trade store (trade_store.py): buy/sell price
     and volume per item per day, plus the last window of the day (18–24 UTC)
     as fresh "same-day" information.
  2. Scale-free features computed on (dates × items) matrices — fast for
     thousands of items.
  3. One shared HistGradientBoosting model per horizon, trained on all
     eligible items, recent days weighted more (HALF_LIFE_DAYS).
  4. Walk-forward backtest over the most recent EVAL_DAYS only (no look-ahead).
     From it, out-of-sample:
       - how much of the predicted move to keep, and a small shift, both chosen
         to make the forecast land on the actual price as often as possible
         (each half of the window tuned on the other half);
       - per item and day: use the model only if it hit more often than the
         flat "price stays the same" forecast;
       - confidence = hit rate of the chosen forecast.
  5. Accuracy tracking: every night's forecasts are logged (forecast_log.csv.gz
     in the store) and scored against actual trade prices once they happen.
  6. JSON per item + index.json + summary.json.

Items without enough recent trading get `insufficient_data: true` and no
forecast, so the plugin can say so instead of guessing.

Usage:
  python src/trade_model.py --store store --out site
"""

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZONS        = list(range(1, 8))
EVAL_DAYS       = 63      # backtest only the recent period (≈ since the 3-hourly guide change)
REFIT_EVERY     = 21
HALF_LIFE_DAYS  = 90      # training weight halves every 90 days
TARGET_CLIP     = 0.5     # ignore absurd moves from one-off thin trades when training
HIT_TOLERANCE   = 0.02    # a forecast "hits" if within ±2% of the actual trade price ...
HIT_MIN_GP      = 0.5     # ... or rounds to the same whole GP (cheap items)
MIN_EXTRA_HITS  = 0.02    # model must hit >= 2% more often than flat to be used
CONF_PRIOR_N    = 20      # blend item hit rate with similar items' (pseudo-count)
SHRINK_GRID     = np.round(np.arange(0.0, 1.0001, 0.05), 2)
SHIFT_GRID      = np.round(np.arange(-0.03, 0.03001, 0.001), 3)
MIN_OBS_SHARE   = 0.6     # item must have traded (both sides) on >= 60% of the last 30 days
MIN_DAILY_VOL   = 10      # and a median of >= 10 units/day
FFILL_DAYS      = 3
HISTORY_DAYS    = 90      # actual trade prices published for the chart
TRACK_DAYS      = 60      # past forecast-vs-actual points published per item
LOG_KEEP_DAYS   = 150     # forecast log retention

MODEL_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                    min_samples_leaf=500, l2_regularization=1.0, random_state=42)

FEATURES = [
    'ret_1d', 'ret_3d', 'ret_7d', 'ret_14d', 'ret_30d',
    'lag_ret_1', 'lag_ret_2', 'lag_ret_3',
    'pct_vs_7ma', 'pct_vs_30ma', 'pct_vs_90ma',
    'vol_7d', 'vol_30d', 'rsi_14', 'range_pos_7d', 'range_pos_30d',
    'spread', 'spread_vs_30d', 'buy_share', 'buy_share_vs_7d',
    'log_volume', 'vol_vs_7d', 'vol_vs_30d',
    'late_vs_day', 'late_buy_share',
    'log_price', 'log_volume_30d', 'obs_share_30d', 'dow',
]


# ── 1. Daily table ─────────────────────────────────────────────────────────────

def _wavg(price, vol):
    w = vol.fillna(0)
    num = (price * w).groupby(level=[0, 1]).sum(min_count=1)
    den = w.groupby(level=[0, 1]).sum()
    plain = price.groupby(level=[0, 1]).mean()
    return (num / den.replace(0, np.nan)).fillna(plain)


def daily_table(raw: pd.DataFrame) -> tuple:
    """Return dict of (dates × items) matrices and the last complete date."""
    raw = raw.copy()
    raw['dt'] = pd.to_datetime(raw['ts'], unit='s')
    raw['date'] = raw['dt'].dt.normalize()
    latest_window = raw['dt'].max()
    last_date = (latest_window.normalize() if latest_window.hour == 18
                 else latest_window.normalize() - pd.Timedelta(days=1))
    raw = raw[raw['date'] <= last_date]
    r = raw.set_index(['date', 'id'])

    buy  = _wavg(r['avgHighPrice'], r['highPriceVolume'])
    sell = _wavg(r['avgLowPrice'], r['lowPriceVolume'])
    bvol = r['highPriceVolume'].fillna(0).groupby(level=[0, 1]).sum()
    svol = r['lowPriceVolume'].fillna(0).groupby(level=[0, 1]).sum()
    late = raw[raw['dt'].dt.hour == 18].set_index(['date', 'id'])
    late_mid = (late['avgHighPrice'] + late['avgLowPrice']) / 2
    late_bs  = late['highPriceVolume'] / (late['highPriceVolume'] + late['lowPriceVolume']).replace(0, np.nan)

    dates = pd.date_range(raw['date'].min(), last_date, freq='D')
    wide = lambda s: s.unstack('id').reindex(dates).astype('float64')
    m = {'buy': wide(buy), 'sell': wide(sell), 'bvol': wide(bvol), 'svol': wide(svol),
         'late_mid': wide(late_mid), 'late_bs': wide(late_bs)}
    items = m['buy'].columns.union(m['sell'].columns)
    for k in m:
        m[k] = m[k].reindex(columns=items)
    m['mid'] = (m['buy'] + m['sell']) / 2                      # NaN unless both sides traded
    m['vol'] = m['bvol'].fillna(0) + m['svol'].fillna(0)
    return m, last_date


# ── 2. Features ────────────────────────────────────────────────────────────────

def build_features(m: dict) -> pd.DataFrame:
    mid = m['mid']
    p   = mid.ffill(limit=FFILL_DAYS)
    eps = 1e-10
    f = {}
    for n in (1, 3, 7, 14, 30):
        f[f'ret_{n}d'] = p / p.shift(n) - 1
    r1 = p / p.shift(1) - 1
    for k in (1, 2, 3):
        f[f'lag_ret_{k}'] = r1.shift(k)
    for n in (7, 30, 90):
        f[f'pct_vs_{n}ma'] = p / (p.rolling(n, min_periods=max(3, n // 3)).mean() + eps) - 1
    f['vol_7d']  = r1.rolling(7, min_periods=4).std()
    f['vol_30d'] = r1.rolling(30, min_periods=10).std()
    d = p.diff()
    gain = d.clip(lower=0).rolling(14, min_periods=7).mean()
    loss = (-d.clip(upper=0)).rolling(14, min_periods=7).mean()
    f['rsi_14'] = 100 - 100 / (1 + gain / (loss + eps))
    for n in (7, 30):
        hi = p.rolling(n, min_periods=3).max(); lo = p.rolling(n, min_periods=3).min()
        f[f'range_pos_{n}d'] = (p - lo) / (hi - lo + eps)
    spread = (m['buy'] - m['sell']) / (mid + eps)
    f['spread'] = spread
    f['spread_vs_30d'] = spread - spread.rolling(30, min_periods=5).median()
    bs = m['bvol'] / (m['vol'].replace(0, np.nan))
    f['buy_share'] = bs
    f['buy_share_vs_7d'] = bs - bs.rolling(7, min_periods=3).mean()
    lv = np.log10(m['vol'] + 1)
    f['log_volume'] = lv
    f['vol_vs_7d']  = lv - lv.rolling(7, min_periods=3).mean()
    f['vol_vs_30d'] = lv - lv.rolling(30, min_periods=10).mean()
    f['late_vs_day'] = m['late_mid'] / (mid + eps) - 1
    f['late_buy_share'] = m['late_bs']
    f['log_price'] = np.log10(p.clip(lower=1))
    f['log_volume_30d'] = np.log10(m['vol'].rolling(30, min_periods=10).median() + 1)
    obs = mid.notna().astype(float)
    f['obs_share_30d'] = obs.rolling(30, min_periods=1).mean()
    f['dow'] = pd.DataFrame(np.repeat(mid.index.dayofweek.values[:, None], mid.shape[1], 1),
                            index=mid.index, columns=mid.columns).astype(float)
    for h in HORIZONS:
        f[f'target_{h}'] = mid.shift(-h) / p - 1            # NaN if no real trade that day
    f['price'] = p
    f['eligible'] = ((f['obs_share_30d'] >= MIN_OBS_SHARE) &
                     (m['vol'].rolling(30, min_periods=10).median() >= MIN_DAILY_VOL) &
                     p.notna()).astype(float)

    long = pd.concat({k: v.stack(future_stack=True) for k, v in f.items()}, axis=1)
    long.index.names = ['date', 'id']
    long = long.reset_index()
    long[FEATURES] = long[FEATURES].astype('float32')
    return long


# ── 3. Model and walk-forward backtest ─────────────────────────────────────────

def fit(train: pd.DataFrame, h: int, ref: pd.Timestamp):
    y = train[f'target_{h}'].clip(-TARGET_CLIP, TARGET_CLIP)
    w = 0.5 ** ((ref - train['date']).dt.days.values / HALF_LIFE_DAYS)
    m = HistGradientBoostingRegressor(**MODEL_PARAMS)
    m.fit(train[FEATURES], y, sample_weight=w)
    return m


def backtest(df: pd.DataFrame, last_date: pd.Timestamp) -> pd.DataFrame:
    usable = df[df['eligible'] == 1]
    start = last_date - pd.Timedelta(days=EVAL_DAYS + max(HORIZONS) - 1)
    out = []
    for r0 in pd.date_range(start, last_date, freq=f'{REFIT_EVERY}D'):
        t0 = time.time()
        block = usable[(usable['date'] >= r0) & (usable['date'] < r0 + pd.Timedelta(days=REFIT_EVERY))]
        for h in HORIZONS:
            b = block.dropna(subset=[f'target_{h}'])
            if b.empty:
                continue
            train = usable[usable['date'] <= r0 - pd.Timedelta(days=h)].dropna(subset=[f'target_{h}'])
            m = fit(train, h, r0)
            out.append(pd.DataFrame({'date': b['date'].values, 'id': b['id'].values, 'h': h,
                                     'pred': m.predict(b[FEATURES]),
                                     'actual': b[f'target_{h}'].values,
                                     'anchor': b['price'].values,
                                     'vol_30d': b['vol_30d'].values}))
        print(f'  backtest refit {r0.date()}  {len(train):,} rows  {time.time() - t0:.0f}s', flush=True)
    return pd.concat(out, ignore_index=True)


# ── 4. Most-likely price, model-vs-flat choice, confidence ────────────────────

def hits(pred_ret, actual_ret, anchor):
    """Did the forecast (rounded to whole GP) land on the actual trade price?"""
    predicted = np.round(anchor * (1 + pred_ret))
    actual = anchor * (1 + actual_ret)
    return np.abs(predicted - actual) <= np.maximum(HIT_TOLERANCE * actual, HIT_MIN_GP)


def best_k(p, a, anc):
    rates = [hits(k * p, a, anc).mean() for k in SHRINK_GRID]
    return float(SHRINK_GRID[int(np.argmax(rates))])


def best_shift(base, a, anc):
    rates = [hits(base + s, a, anc).mean() for s in SHIFT_GRID]
    return float(SHIFT_GRID[int(np.argmax(rates))])


def calibrate(bt: pd.DataFrame) -> tuple:
    """Tune the forecast to land on the actual price as often as possible, out-of-sample."""
    dates = np.sort(bt['date'].unique())
    bt['first'] = bt['date'] < dates[len(dates) // 2]
    bt['vb'] = pd.qcut(bt['vol_30d'].fillna(0).rank(method='first'), 5, labels=False)
    edges = bt.groupby('vb')['vol_30d'].max().values

    bt['scored'] = np.nan
    live = {}                                                   # h -> (k, {vb: shift})
    for h in HORIZONS:
        sh = bt['h'] == h
        for part, other in ((True, False), (False, True)):      # each half tuned on the other
            tune = bt[sh & (bt['first'] == other)]
            k = best_k(tune['pred'].values, tune['actual'].values, tune['anchor'].values)
            for vb in range(5):
                t = tune[tune['vb'] == vb]
                s = best_shift(k * t['pred'].values, t['actual'].values, t['anchor'].values) if len(t) else 0.0
                rows = sh & (bt['first'] == part) & (bt['vb'] == vb)
                bt.loc[rows, 'scored'] = k * bt.loc[rows, 'pred'] + s
        alld = bt[sh]
        k = best_k(alld['pred'].values, alld['actual'].values, alld['anchor'].values)
        live[h] = (k, {vb: best_shift(k * alld.loc[alld['vb'] == vb, 'pred'].values,
                                      alld.loc[alld['vb'] == vb, 'actual'].values,
                                      alld.loc[alld['vb'] == vb, 'anchor'].values)
                       for vb in range(5)})

    bt['hit_model'] = hits(bt['scored'].values, bt['actual'].values, bt['anchor'].values).astype(float)
    bt['hit_flat'] = hits(np.zeros(len(bt)), bt['actual'].values, bt['anchor'].values).astype(float)
    per = bt.groupby(['id', 'h']).agg(n=('hit_flat', 'size'), r_model=('hit_model', 'mean'),
                                     r_flat=('hit_flat', 'mean')).reset_index()
    per['use_model'] = ((per['n'] >= 20) & (per['r_model'] > per['r_flat']) &
                        (per['r_model'] >= per['r_flat'] * (1 + MIN_EXTRA_HITS)))
    bt = bt.merge(per[['id', 'h', 'use_model']], on=['id', 'h'])
    bt['final'] = np.where(bt['use_model'], bt['scored'], 0.0)
    bt['hit'] = np.where(bt['use_model'], bt['hit_model'], bt['hit_flat'])
    pp = np.round(bt['anchor'] * (1 + bt['final']))
    ap = bt['anchor'] * (1 + bt['actual'])
    bt['miss'] = np.abs(pp - ap) / ap
    bt['miss_flat'] = np.abs(np.round(bt['anchor']) - ap) / ap
    bt['pred_price'], bt['actual_price'] = pp, ap

    prior = bt.groupby(['h', 'vb'])['hit'].mean()
    stats = bt.groupby(['id', 'h']).agg(n=('hit', 'size'), hits=('hit', 'sum'),
                                       flat_rate=('hit_flat', 'mean'), mape=('miss', 'mean'),
                                       mape_flat=('miss_flat', 'mean'), med_miss=('miss', 'median'),
                                       vb=('vb', 'median'), use_model=('use_model', 'first')).reset_index()
    stats['vb'] = stats['vb'].round().astype(int)
    stats['hit_rate'] = stats['hits'] / stats['n']
    stats['conf'] = [(r.hits + CONF_PRIOR_N * prior.loc[(r.h, r.vb)]) / (r.n + CONF_PRIOR_N) * 100
                     for r in stats.itertuples()]
    return bt, stats, live, edges


# ── 5. Live accuracy: log tonight's forecasts, score past ones ────────────────

def update_forecast_log(store: str, today_rows: pd.DataFrame, mid: pd.DataFrame,
                        last_date: pd.Timestamp) -> pd.DataFrame:
    path = os.path.join(store, 'forecast_log.csv.gz')
    log = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(
        columns=['made', 'id', 'h', 'target', 'predicted', 'confidence'])
    log = pd.concat([log, today_rows], ignore_index=True)
    log = log.drop_duplicates(['made', 'id', 'h'], keep='last')
    log = log[pd.to_datetime(log['made']) >= last_date - pd.Timedelta(days=LOG_KEEP_DAYS)]
    log.to_csv(path, index=False, compression='gzip')

    # score forecasts whose target day has happened
    actual = mid.stack().rename('actual').reset_index()
    actual.columns = ['target', 'id', 'actual']
    actual['target'] = actual['target'].dt.strftime('%Y-%m-%d')
    scored = log.merge(actual, on=['target', 'id'], how='inner')
    scored['hit'] = (np.abs(scored['predicted'] - scored['actual']) <=
                     np.maximum(HIT_TOLERANCE * scored['actual'], HIT_MIN_GP)).astype(float)
    return scored


# ── 6. Publish ─────────────────────────────────────────────────────────────────

def label(pct):
    return 'High' if pct >= 70 else 'Medium' if pct >= 40 else 'Low'


def ival(x):
    return None if x is None or pd.isna(x) else int(round(float(x)))


def main(store: str, out: str):
    t_start = time.time()
    raw = pd.read_csv(os.path.join(store, 'wiki_6h.csv.gz'))
    mapping = {m['id']: m for m in json.load(open(os.path.join(store, 'mapping.json')))}
    m, last_date = daily_table(raw)
    df = build_features(m)
    print(f'Daily table: {m["mid"].shape[1]} items x {m["mid"].shape[0]} days, '
          f'last complete day {last_date.date()}', flush=True)

    bt = backtest(df, last_date)
    bt, stats, live, edges = calibrate(bt)

    # ── final models on everything known today ───────────────────────────────
    usable = df[df['eligible'] == 1]
    today = df[(df['date'] == last_date) & (df['eligible'] == 1)].set_index('id')
    raw_pred = {}
    for h in HORIZONS:
        train = usable.dropna(subset=[f'target_{h}'])
        raw_pred[h] = pd.Series(fit(train, h, last_date + pd.Timedelta(days=1)).predict(today[FEATURES]),
                                index=today.index)
    print(f'Final models trained ({len(today)} items forecast)', flush=True)

    stats_i = stats.set_index(['id', 'h'])
    now = datetime.now(timezone.utc)
    gen, stale = now.strftime('%Y-%m-%dT%H:%M:%SZ'), (now + timedelta(hours=30)).strftime('%Y-%m-%dT%H:%M:%SZ')
    made = last_date.strftime('%Y-%m-%d')

    # current / buy / sell from the same day: the latest day (within FFILL_DAYS)
    # on which the item traded on both sides
    recent = m['mid'].iloc[-(FFILL_DAYS + 1):]
    last_row = recent.notna()[::-1].idxmax()
    has_mid = recent.notna().any()
    pick = lambda mat: pd.Series({i: mat.at[last_row[i], i] if has_mid[i] else np.nan for i in mat.columns})
    latest_mid, latest_buy, latest_sell = pick(m['mid']), pick(m['buy']), pick(m['sell'])
    vol_30 = m['vol'].rolling(30, min_periods=1).median().iloc[-1]
    hist = m['mid'].iloc[-HISTORY_DAYS:]
    hist_start = hist.index[0].strftime('%Y-%m-%d')

    # ── build every item's forecast first (needed for the log) ───────────────
    forecasts, log_rows = {}, []
    for iid in today.index:
        if not all((iid, h) in stats_i.index for h in HORIZONS):
            continue
        row = today.loc[iid]
        anchor = float(row['price'])
        vol = float(row['vol_30d']) if not pd.isna(row['vol_30d']) else 0.0
        vb = int(np.clip(np.searchsorted(edges, vol, side='left'), 0, len(edges) - 1))
        days = []
        for h in HORIZONS:
            st = stats_i.loc[(iid, h)]
            k, shifts = live[h]
            r = k * raw_pred[h][iid] + shifts[vb] if st['use_model'] else 0.0
            p = int(round(anchor * (1 + r)))
            days.append({'date': (last_date + pd.Timedelta(days=h)).strftime('%Y-%m-%d'),
                         'predicted_price': p, 'change_from_now': p - int(round(anchor)),
                         'source': 'Global' if st['use_model'] else 'Naive',
                         'confidence_pct': round(float(st['conf']), 1),
                         'confidence_label': label(st['conf']),
                         'typical_error_gp': int(round(anchor * st['med_miss'])),
                         'typical_error_pct': round(float(st['med_miss']) * 100, 2)})
            log_rows.append({'made': made, 'id': iid, 'h': h, 'target': days[-1]['date'],
                             'predicted': p, 'confidence': round(float(st['conf']), 1)})
        forecasts[iid] = days

    scored = update_forecast_log(store, pd.DataFrame(log_rows), m['mid'], last_date)
    live_by_item = {i: g for i, g in scored.groupby('id')} if len(scored) else {}
    live_by_h = scored.groupby('h')['hit'].agg(['size', 'mean']) if len(scored) else pd.DataFrame()

    # ── write files ──────────────────────────────────────────────────────────
    pred_dir = os.path.join(out, 'predictions')
    os.makedirs(pred_dir, exist_ok=True)
    track_bt = bt[bt['h'] == 1].sort_values('date')
    track_bt = {i: g.tail(TRACK_DAYS) for i, g in track_bt.groupby('id')}
    index, n_fc = [], 0

    for iid, meta in mapping.items():
        name = meta.get('name')
        doc = {'item_id': iid, 'item_name': name, 'generated_at': gen, 'stale_after': stale,
               'data_source': 'osrs-wiki-trades', 'price_type': 'trade', 'price_date': made,
               'current_price': ival(latest_mid.get(iid)), 'buy_price': ival(latest_buy.get(iid)),
               'sell_price': ival(latest_sell.get(iid)), 'daily_volume': ival(vol_30.get(iid)),
               'regime_days': int((last_date - df['date'].min()).days)}
        if iid in hist.columns:
            doc['history'] = {'start': hist_start, 'prices': [ival(v) for v in hist[iid].values]}

        if iid not in forecasts:
            doc.update({'insufficient_data': True, 'model_tier': 'Not enough data', 'forecast': [],
                        'insufficient_reason': (f'Needs trades on both sides on {int(MIN_OBS_SHARE * 100)}% '
                                                f'of the last 30 days and ~{MIN_DAILY_VOL}+ units/day')})
        else:
            per_h = []
            for h in HORIZONS:
                st = stats_i.loc[(iid, h)]
                lv = live_by_item.get(iid)
                lv = lv[lv['h'] == h] if lv is not None else None
                per_h.append({'horizon': h, 'source': 'Global' if st['use_model'] else 'Naive',
                              'hit_pct': round(float(st['hit_rate']) * 100, 1),
                              'flat_hit_pct': round(float(st['flat_rate']) * 100, 1),
                              'confidence_pct': round(float(st['conf']), 1), 'n': int(st['n']),
                              'mape_pct': round(float(st['mape']) * 100, 3),
                              'baseline_mape_pct': round(float(st['mape_flat']) * 100, 3),
                              'live_n': 0 if lv is None else int(len(lv)),
                              'live_hit_pct': None if lv is None or not len(lv) else round(float(lv['hit'].mean()) * 100, 1)})
            track = []
            if iid in track_bt:
                for r in track_bt[iid].itertuples():
                    track.append({'date': (r.date + pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                                  'predicted': int(r.pred_price), 'actual': ival(r.actual_price),
                                  'kind': 'backtest'})
            lv = live_by_item.get(iid)
            if lv is not None and len(lv):
                seen = {t['date'] for t in track}
                for r in lv[lv['h'] == 1].sort_values('target').itertuples():
                    entry = {'date': r.target, 'predicted': int(r.predicted), 'actual': ival(r.actual), 'kind': 'live'}
                    track = [t for t in track if t['date'] != r.target] + [entry] if r.target in seen else track + [entry]
                track = sorted(track, key=lambda t: t['date'])[-TRACK_DAYS:]
            mape = np.mean([x['mape_pct'] for x in per_h]); base = np.mean([x['baseline_mape_pct'] for x in per_h])
            doc.update({'insufficient_data': False,
                        'model_tier': 'Global' if any(x['source'] == 'Global' for x in per_h) else 'Naive',
                        'forecast': forecasts[iid],
                        'accuracy': {'window_start': bt['date'].min().strftime('%Y-%m-%d'),
                                     'window_end': bt['date'].max().strftime('%Y-%m-%d'),
                                     'tolerance_pct': HIT_TOLERANCE * 100,
                                     'per_horizon': per_h},
                        'track_record': track,
                        # kept for older plugin builds
                        'realized_accuracy': {'eval_window_days': EVAL_DAYS,
                                              'mape_pct': round(float(mape), 3),
                                              'baseline_mape_pct': round(float(base), 3),
                                              'directional_pct': None, 'beats_baseline': bool(mape < base),
                                              'confidence_tolerance_pct': HIT_TOLERANCE * 100,
                                              'per_horizon': per_h}})
            n_fc += 1

        with open(os.path.join(pred_dir, f'{iid}.json'), 'w') as f:
            json.dump(doc, f, separators=(',', ':'))
        index.append({'id': iid, 'name': name, 'current_price': doc['current_price'],
                      'model_tier': doc['model_tier'], 'generated_at': gen, 'stale_after': stale})

    with open(os.path.join(out, 'index.json'), 'w') as f:
        json.dump({'generated_at': gen, 'item_count': len(index), 'forecast_count': n_fc,
                   'price_type': 'trade', 'items': index}, f, separators=(',', ':'))

    # ── summary ──────────────────────────────────────────────────────────────
    print(f'\nPublished {len(index)} items ({n_fc} with forecasts) in {time.time() - t_start:.0f}s')
    print(f'Backtest {bt["date"].min().date()} to {bt["date"].max().date()}, {bt["id"].nunique()} items')
    print('Hit = forecast within +-2% (or same whole GP) of the actual trade price')
    print('day  hit(chosen)  hit(flat)  confidence  model used   live hit (n)')
    summary = {'generated_at': gen, 'last_date': made, 'items': len(index), 'forecast': n_fc,
               'shrink_and_shift': {h: {'k': live[h][0], 'shift_by_volatility_bucket': live[h][1]} for h in HORIZONS},
               'by_horizon': {}}
    for h in HORIZONS:
        s = stats[stats['h'] == h]
        lh = (live_by_h.loc[h] if len(live_by_h) and h in live_by_h.index else None)
        row = {'hit_pct': float(s['hit_rate'].mean() * 100), 'flat_hit_pct': float(s['flat_rate'].mean() * 100),
               'confidence_pct': float(s['conf'].mean()), 'model_items': int(s['use_model'].sum()),
               'items': int(len(s)), 'live_n': 0 if lh is None else int(lh['size']),
               'live_hit_pct': None if lh is None else float(lh['mean'] * 100)}
        summary['by_horizon'][h] = row
        live_txt = '-' if lh is None else f"{row['live_hit_pct']:.1f}% ({row['live_n']})"
        print(f"{h:>3}    {row['hit_pct']:5.1f}%     {row['flat_hit_pct']:5.1f}%     {row['confidence_pct']:5.1f}%"
              f"    {row['model_items']:>5}/{row['items']}   {live_txt}")
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', default='store')
    ap.add_argument('--out', default='site')
    a = ap.parse_args()
    main(a.store, a.out)
