"""
trade_model.py
──────────────
Nightly forecast of the *real trade price* (mid-point of the average
instant-buy and instant-sell prices, as shown by GE tracker sites) for every
item with enough trading, 1–7 days ahead.

Pipeline
  1. Daily table from the 6-hour trade store (trade_store.py): buy/sell price
     and volume per item per day, plus the last window of the day (18–24 UTC)
     as fresh "same-day" information.
  2. Scale-free features computed on (dates × items) matrices — fast for
     thousands of items.
  3. One shared HistGradientBoosting model per horizon, trained on all
     eligible items, recent days weighted more (HALF_LIFE_DAYS).
  4. Walk-forward backtest over the most recent EVAL_DAYS only (no look-ahead),
     used for: shrinking predicted moves toward "no change", deciding per item
     and horizon whether the model beats the flat forecast, confidence scores
     and error ranges.
  5. JSON per item (same layout the RuneLite plugin already reads) + index.json.

Items without enough recent trading get a JSON with `insufficient_data: true`
and no forecast, so the plugin can say so instead of guessing.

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
EVAL_DAYS       = 63      # backtest only on the recent period (≈ since the 3-hourly guide change)
REFIT_EVERY     = 21
HALF_LIFE_DAYS  = 90      # training weight halves every 90 days
TARGET_CLIP     = 0.5     # ignore absurd moves from one-off thin trades when training
BASELINE_MARGIN = 0.98    # model must beat the flat forecast by >= 2% to be used
CONF_TOLERANCE  = 0.02    # confidence = share of backtest forecasts within ±2% of actual
CONF_PRIOR_N    = 20      # blend item confidence with similar items' (pseudo-count)
MARGIN_COVERAGE = 0.80
SHRINK_GRID     = np.round(np.arange(0.0, 1.0001, 0.05), 2)
MIN_OBS_SHARE   = 0.6     # item must have traded (both sides) on >= 60% of the last 30 days
MIN_DAILY_VOL   = 10      # and a median of >= 10 units/day
FFILL_DAYS      = 3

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


# ── 3–4. Model, backtest, shrink, confidence, ranges ──────────────────────────

def ape(pred, actual):
    return np.abs(pred - actual) / (1 + actual)


def best_shrink(pred, actual):
    errs = [np.mean(ape(k * pred, actual)) for k in SHRINK_GRID]
    return float(SHRINK_GRID[int(np.argmin(errs))])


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
                                     'vol_30d': b['vol_30d'].values}))
        print(f'  backtest refit {r0.date()}  {len(train):,} rows  {time.time() - t0:.0f}s', flush=True)
    return pd.concat(out, ignore_index=True)


def calibrate(bt: pd.DataFrame) -> tuple:
    """Shrink factors, per-item source choice, confidence and range parameters."""
    dates = np.sort(bt['date'].unique())
    mid = dates[len(dates) // 2]
    first = bt['date'] < mid

    shrink, bt['scored'] = {}, np.nan
    for h in HORIZONS:
        s = bt['h'] == h
        a, p = bt.loc[s, 'actual'].values, bt.loc[s, 'pred'].values
        f = first[s].values
        scored = np.empty_like(p)
        scored[f]  = best_shrink(p[~f], a[~f]) * p[f]          # each half's factor from the other half
        scored[~f] = best_shrink(p[f], a[f]) * p[~f]
        bt.loc[s, 'scored'] = scored
        shrink[h] = best_shrink(p, a)

    bt['e_model'] = ape(bt['scored'], bt['actual'])
    bt['e_naive'] = ape(0.0, bt['actual'])
    g = bt.groupby(['id', 'h'])
    per = g.agg(n=('actual', 'size'), mape_model=('e_model', 'mean'), mape_naive=('e_naive', 'mean'),
                vol=('vol_30d', 'median')).reset_index()
    per['use_model'] = (per['n'] >= 20) & (per['mape_model'] <= BASELINE_MARGIN * per['mape_naive'])
    bt = bt.merge(per[['id', 'h', 'use_model']], on=['id', 'h'])
    first = bt['date'] < mid                                   # re-align after the merge
    bt['final'] = np.where(bt['use_model'], bt['scored'], 0.0)
    bt['e_final'] = ape(bt['final'], bt['actual'])
    bt['hit'] = (bt['e_final'] <= CONF_TOLERANCE + 1e-12).astype(float)
    bt['up_ok'] = np.where((bt['final'] != 0) & (bt['actual'] != 0),
                           (np.sign(bt['final']) == np.sign(bt['actual'])).astype(float), np.nan)

    # volatility buckets give similar items' behaviour as a prior for thin samples
    bt['vb'] = pd.qcut(bt['vol_30d'].rank(method='first'), 5, labels=False)
    bucket_edges = bt.groupby('vb')['vol_30d'].max().values
    prior = bt.groupby(['h', 'vb'])['hit'].mean()

    stats = bt.groupby(['id', 'h']).agg(n=('hit', 'size'), hits=('hit', 'sum'),
                                       mape=('e_final', 'mean'), mape_naive=('e_naive', 'mean'),
                                       med_err=('e_final', 'median'), dir_pct=('up_ok', 'mean'),
                                       vb=('vb', 'median'), use_model=('use_model', 'first')).reset_index()
    stats['vb'] = stats['vb'].round().astype(int)
    stats['conf'] = [(r.hits + CONF_PRIOR_N * prior.loc[(r.h, r.vb)]) / (r.n + CONF_PRIOR_N) * 100
                     for r in stats.itertuples()]

    # error ranges: residual / (recent volatility × √h), quantiles per horizon and volatility bucket
    bt['z'] = (bt['actual'] - bt['final']) / (np.maximum(bt['vol_30d'].fillna(0), 1e-3) * np.sqrt(bt['h']))
    lo_q, hi_q = (1 - MARGIN_COVERAGE) / 2, 1 - (1 - MARGIN_COVERAGE) / 2
    zq = bt.groupby(['h', 'vb'])['z'].quantile([lo_q, hi_q]).unstack()
    zq.columns = ['z_low', 'z_high']

    # out-of-sample coverage check: band sized on the first half, applied to the second
    zq_first = bt[first.values].groupby(['h', 'vb'])['z'].quantile([lo_q, hi_q]).unstack()
    zq_first.columns = ['z_low', 'z_high']
    second = bt[~first.values].join(zq_first, on=['h', 'vb'])
    cov = ((second['z'] >= second['z_low']) & (second['z'] <= second['z_high'])).groupby(second['h']).mean() * 100

    return bt, shrink, stats, zq, bucket_edges, cov


# ── 5. Publish ─────────────────────────────────────────────────────────────────

def label(pct):
    return 'High' if pct >= 70 else 'Medium' if pct >= 40 else 'Low'


def main(store: str, out: str):
    t_start = time.time()
    raw = pd.read_csv(os.path.join(store, 'wiki_6h.csv.gz'))
    mapping = {m['id']: m for m in json.load(open(os.path.join(store, 'mapping.json')))}
    m, last_date = daily_table(raw)
    df = build_features(m)
    print(f'Daily table: {m["mid"].shape[1]} items x {m["mid"].shape[0]} days, last complete day {last_date.date()}',
          flush=True)

    bt = backtest(df, last_date)
    bt, shrink, stats, zq, edges, cov = calibrate(bt)

    # ── final models on everything known today ───────────────────────────────
    usable = df[df['eligible'] == 1]
    today = df[(df['date'] == last_date) & (df['eligible'] == 1)].copy()
    preds = {}
    for h in HORIZONS:
        train = usable.dropna(subset=[f'target_{h}'])
        preds[h] = shrink[h] * fit(train, h, last_date + pd.Timedelta(days=1)).predict(today[FEATURES])
    print(f'Final models trained ({len(today)} items forecast)', flush=True)

    stats_i = stats.set_index(['id', 'h'])
    now = datetime.now(timezone.utc)
    gen, stale = now.strftime('%Y-%m-%dT%H:%M:%SZ'), (now + timedelta(hours=30)).strftime('%Y-%m-%dT%H:%M:%SZ')
    pred_dir = os.path.join(out, 'predictions')
    os.makedirs(pred_dir, exist_ok=True)

    # current / buy / sell all come from the same day: the latest day (within
    # FFILL_DAYS) on which the item traded on both sides
    recent = m['mid'].iloc[-(FFILL_DAYS + 1):]
    last_row = recent.notna()[::-1].idxmax()                   # per item: newest date with a mid
    has_mid = recent.notna().any()
    pick = lambda mat: pd.Series({i: mat.at[last_row[i], i] if has_mid[i] else np.nan for i in mat.columns})
    latest_mid, latest_buy, latest_sell = pick(m['mid']), pick(m['buy']), pick(m['sell'])
    vol_30      = m['vol'].rolling(30, min_periods=1).median().iloc[-1]
    index, n_fc = [], 0
    today_i = today.set_index('id')

    for iid, meta in mapping.items():
        name = meta.get('name')
        cur = latest_mid.get(iid, np.nan)
        doc = {'item_id': iid, 'item_name': name, 'generated_at': gen, 'stale_after': stale,
               'data_source': 'osrs-wiki-trades', 'price_type': 'trade',
               'price_date': last_date.strftime('%Y-%m-%d'),
               'current_price': None if pd.isna(cur) else int(round(cur)),
               'buy_price': None if pd.isna(latest_buy.get(iid, np.nan)) else int(round(latest_buy[iid])),
               'sell_price': None if pd.isna(latest_sell.get(iid, np.nan)) else int(round(latest_sell[iid])),
               'daily_volume': None if pd.isna(vol_30.get(iid, np.nan)) else int(vol_30[iid]),
               'regime_days': int((last_date - df['date'].min()).days)}

        if iid not in today_i.index or not all((iid, h) in stats_i.index for h in HORIZONS):
            doc.update({'insufficient_data': True, 'model_tier': 'Not enough data', 'forecast': [],
                        'insufficient_reason': (f'Needs trades on both sides on {int(MIN_OBS_SHARE * 100)}% '
                                                f'of the last 30 days and ~{MIN_DAILY_VOL}+ units/day')})
        else:
            row = today_i.loc[iid]
            anchor = float(row['price'])
            vol = max(float(row['vol_30d']) if not pd.isna(row['vol_30d']) else 0.0, 1e-3)
            vb = int(np.clip(np.searchsorted(edges, vol, side='left'), 0, len(edges) - 1))
            forecast, per_h = [], []
            for h in HORIZONS:
                st = stats_i.loc[(iid, h)]
                r = float(preds[h][today_i.index.get_loc(iid)]) if st['use_model'] else 0.0
                p = int(round(anchor * (1 + r)))
                zl, zh = zq.loc[(h, vb)]
                s = vol * np.sqrt(h)
                lo, hi = int(round(max(anchor * (1 + r + zl * s), 1))), int(round(anchor * (1 + r + zh * s)))
                src = 'Global' if st['use_model'] else 'Naive'
                forecast.append({
                    'date': (last_date + pd.Timedelta(days=h)).strftime('%Y-%m-%d'),
                    'predicted_price': p, 'change_from_now': p - int(round(anchor)), 'source': src,
                    'confidence_pct': round(float(st['conf']), 1), 'confidence_label': label(st['conf']),
                    'range_low': min(lo, p), 'range_high': max(hi, p),
                    'range_coverage_pct': int(MARGIN_COVERAGE * 100),
                    'typical_error_gp': int(round(anchor * st['med_err'])),
                    'typical_error_pct': round(float(st['med_err']) * 100, 2)})
                per_h.append({'horizon': h, 'source': src, 'mape_pct': round(float(st['mape']) * 100, 3),
                              'baseline_mape_pct': round(float(st['mape_naive']) * 100, 3),
                              'directional_pct': None if pd.isna(st['dir_pct']) else round(float(st['dir_pct']) * 100, 1),
                              'confidence_pct': round(float(st['conf']), 1), 'n': int(st['n']),
                              'shrink': shrink[h] if st['use_model'] else None})
            mape = np.mean([x['mape_pct'] for x in per_h]); base = np.mean([x['baseline_mape_pct'] for x in per_h])
            dirs = [x['directional_pct'] for x in per_h if x['directional_pct'] is not None]
            doc.update({'insufficient_data': False,
                        'model_tier': 'Global' if any(x['source'] == 'Global' for x in per_h) else 'Naive',
                        'forecast': forecast,
                        'realized_accuracy': {
                            'eval_window_days': EVAL_DAYS,
                            'eval_start': bt['date'].min().strftime('%Y-%m-%d'),
                            'eval_end': bt['date'].max().strftime('%Y-%m-%d'),
                            'mape_pct': round(float(mape), 3), 'baseline_mape_pct': round(float(base), 3),
                            'directional_pct': round(float(np.mean(dirs)), 1) if dirs else None,
                            'beats_baseline': bool(mape < base),
                            'confidence_tolerance_pct': CONF_TOLERANCE * 100,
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
    print('day  conf   err/flat  items using model  range held (out-of-sample)')
    for h in HORIZONS:
        s = stats[stats['h'] == h]
        print(f'{h:>3}  {s["conf"].mean():5.1f}%  {(s["mape"] / s["mape_naive"]).mean():.3f}   '
              f'{int(s["use_model"].sum()):>5}/{len(s)}          {cov.get(h, np.nan):.1f}%')
    summary = {'generated_at': gen, 'last_date': str(last_date.date()), 'items': len(index), 'forecast': n_fc,
               'shrink': shrink, 'by_horizon': {h: {'conf': float(stats[stats['h'] == h]['conf'].mean()),
                                                    'err_vs_flat': float((stats[stats['h'] == h]['mape'] /
                                                                          stats[stats['h'] == h]['mape_naive']).mean()),
                                                    'model_items': int(stats[stats['h'] == h]['use_model'].sum()),
                                                    'range_coverage': float(cov.get(h, np.nan))}
                                                for h in HORIZONS}}
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', default='store')
    ap.add_argument('--out', default='site')
    a = ap.parse_args()
    main(a.store, a.out)
