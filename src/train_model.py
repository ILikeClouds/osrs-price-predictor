"""
train_model.py
──────────────
Walk-forward backtest that decides, per horizon, which forecaster to trust.

For each of the last EVAL_DAYS forecast origins (refitting once a week) we
score three forecasters on the h-day-ahead price:

  naive          — price stays where it is today (the baseline to beat)
  item-specific  — Random Forest trained on this item's own window
  global         — the cross-item model's *eval* copy, which was trained
                   only on data before the backtest period (no leakage)

A model is used for horizon h only if its MAPE is at least 2% lower than the
naive baseline's (BASELINE_MARGIN); otherwise the forecast falls back to naive.

Outputs:
  data/backtest.json         — per-horizon scores + chosen source (read by predict_trends.py)
  output/metrics_{id}.csv    — one row per horizon, merged into data/history/metrics_log.csv
"""

import csv
import json
import os
import pickle
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from common import (BASELINE_MARGIN, EVAL_DAYS, FEATURES, HORIZONS,
                    ITEM_MODEL_PARAMS, MAX_WINDOW_DAYS, MIN_WINDOW_DAYS,
                    REFIT_EVERY, TARGETS, load_json, score)

METRICS_HEADER = ['date', 'item', 'item_id', 'horizon', 'source',
                  'naive_mape', 'item_mape', 'global_mape',
                  'naive_dir', 'item_dir', 'global_dir',
                  'eval_days', 'regime_days', 'regime_start']


def train_window_start(origin: pd.Timestamp, regime_start: pd.Timestamp,
                       first_date: pd.Timestamp) -> pd.Timestamp:
    """Same window rule as production, evaluated as of `origin`."""
    lo = max(regime_start, origin - pd.Timedelta(days=MAX_WINDOW_DAYS))
    lo = min(lo, origin - pd.Timedelta(days=MIN_WINDOW_DAYS))
    return max(lo, first_date)


def backtest_item_model(df: pd.DataFrame, origins: pd.DataFrame,
                        regime_start: pd.Timestamp) -> dict:
    """Return {h: predicted returns aligned with `origins`}."""
    preds = {h: np.full(len(origins), np.nan) for h in HORIZONS}
    first_date = df['date'].min()

    for start in range(0, len(origins), REFIT_EVERY):
        block  = origins.iloc[start:start + REFIT_EVERY]
        origin = block['date'].iloc[0]
        lo     = train_window_start(origin, regime_start, first_date)
        for h in HORIZONS:
            # only rows whose h-day target was already known at `origin`
            tr = df[(df['date'] >= lo) &
                    (df['date'] <= origin - pd.Timedelta(days=h))].dropna(subset=[f'target_ret_{h}'])
            if len(tr) < 30:
                continue
            m = RandomForestRegressor(**ITEM_MODEL_PARAMS)
            m.fit(tr[FEATURES], tr[f'target_ret_{h}'])
            preds[h][start:start + len(block)] = m.predict(block[FEATURES])
    return preds


def backtest_global_model(bundle: dict, origins: pd.DataFrame) -> dict:
    """Use the eval copy of the global model; skip if it could have seen the test period."""
    if not bundle or 'eval_models' not in bundle:
        return {}
    cutoff = pd.to_datetime(bundle['eval_cutoff'])
    if cutoff >= origins['date'].min():
        print(f"  Global eval model cutoff {cutoff.date()} overlaps the backtest — skipping.")
        return {}
    return {h: bundle['eval_models'][h].predict(origins[FEATURES]) for h in HORIZONS}


if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir     = os.path.join(project_root, 'data')
    models_dir   = os.path.join(project_root, 'models')
    output_dir   = os.path.join(project_root, 'output')
    os.makedirs(output_dir, exist_ok=True)

    config       = load_json(os.path.join(project_root, 'config.json'), {})
    item_id      = config.get('item_id', 0)
    item_name    = config.get('item_name', 'Unknown')
    regime_start = pd.to_datetime(config['regime_start'])

    df = pd.read_csv(os.path.join(data_dir, 'features.csv'), parse_dates=['date'])
    complete = df.dropna(subset=TARGETS)
    origins  = complete.tail(EVAL_DAYS).reset_index(drop=True)
    print(f"Item        : {item_name}")
    print(f"Backtest    : {len(origins)} origins "
          f"({origins['date'].min().date()} → {origins['date'].max().date()}), "
          f"refit every {REFIT_EVERY} days")

    bundle = None
    bundle_path = os.path.join(models_dir, 'global_model.pkl')
    if os.path.exists(bundle_path):
        with open(bundle_path, 'rb') as f:
            bundle = pickle.load(f)

    item_preds   = backtest_item_model(df, origins, regime_start)
    global_preds = backtest_global_model(bundle, origins)

    anchor  = origins['price'].values.astype(float)
    results = {}
    print(f"\n{'h':>2}  {'naive':>7}  {'item':>7}  {'global':>7}  → source")
    for h in HORIZONS:
        actual = origins[f'target_ret_{h}'].values
        res = {'naive': score(np.zeros_like(actual), actual, anchor)}

        if not np.isnan(item_preds[h]).any():
            res['item'] = score(item_preds[h], actual, anchor)
        if h in global_preds:
            res['global'] = score(global_preds[h], actual, anchor)

        naive_mape = res['naive']['mape_pct']
        models = {k: v['mape_pct'] for k, v in res.items() if k != 'naive'}
        best   = min(models, key=models.get) if models else None
        chosen = best if best and models[best] <= BASELINE_MARGIN * naive_mape else 'naive'
        res['chosen'] = chosen
        results[h] = res

        fmt = lambda k: f"{res[k]['mape_pct']:6.2f}%" if k in res else "    n/a"
        print(f"{h:>2}  {fmt('naive')}  {fmt('item')}  {fmt('global')}  → {chosen}")

    backtest = {
        'eval_start': origins['date'].min().strftime('%Y-%m-%d'),
        'eval_end':   origins['date'].max().strftime('%Y-%m-%d'),
        'eval_days':  len(origins),
        'horizons':   {str(h): r for h, r in results.items()},
    }
    with open(os.path.join(data_dir, 'backtest.json'), 'w') as f:
        json.dump(backtest, f, indent=2)

    # ── Per-horizon metrics rows for the cumulative log ─────────────────────
    def g(r, k, field):
        return r[k][field] if k in r and r[k][field] is not None else ''

    metrics_path = os.path.join(output_dir, f'metrics_{item_id}.csv')
    with open(metrics_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(METRICS_HEADER)
        for h, r in results.items():
            w.writerow([date.today(), item_name, item_id, h, r['chosen'],
                        g(r, 'naive', 'mape_pct'), g(r, 'item', 'mape_pct'),
                        g(r, 'global', 'mape_pct'),
                        g(r, 'naive', 'directional_pct'), g(r, 'item', 'directional_pct'),
                        g(r, 'global', 'directional_pct'),
                        len(origins), config.get('regime_days', ''),
                        config.get('regime_start', '')])
    print(f"\nMetrics → {metrics_path}")
