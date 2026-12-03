"""
build_global_model.py
─────────────────────
Train the cross-item model: one gradient-boosted regressor per horizon on
the pooled, scale-free feature history of every tracked item.

Two copies are saved for each horizon:
  models[h]       — trained on everything; used for live forecasts
  eval_models[h]  — trained only on targets that resolved before
                    `eval_cutoff`, so tomorrow's per-item backtest can score
                    the global model without it having seen the test period

Run by the workflow's commit-results job after all per-item jobs.  Reads the
per-item history CSVs from work/history/ (CI artifacts) — falls back to
data/history/ for local runs.  Exits cleanly when there isn't enough data.
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from common import EVAL_DAYS, FEATURES, HALF_LIFE_DAYS, HORIZONS, TARGETS, TRAIN_DAYS

MIN_ITEMS = 2
MIN_ROWS  = 500

GLOBAL_PARAMS = {
    'loss':             'absolute_error',
    'learning_rate':    0.05,
    'max_iter':         300,
    'max_leaf_nodes':   15,
    'min_samples_leaf': 100,
    'l2_regularization': 1.0,
    'random_state':     42,
}


def load_histories(history_dir: str):
    if not os.path.isdir(history_dir):
        print(f"History directory not found: {history_dir}")
        return None
    frames = []
    for fname in sorted(os.listdir(history_dir)):
        if not fname.endswith('.csv') or not fname[:-4].isdigit():
            continue
        df = pd.read_csv(os.path.join(history_dir, fname), parse_dates=['date'])
        missing = [c for c in FEATURES + TARGETS if c not in df.columns]
        if missing:
            print(f"  Skipping {fname}: missing {missing[:3]}...")
            continue
        frames.append(df)
    if len(frames) < MIN_ITEMS:
        print(f"Only {len(frames)} usable item file(s) (need ≥ {MIN_ITEMS}).")
        return None
    combined = pd.concat(frames, ignore_index=True).dropna(subset=FEATURES + TARGETS)
    # Drop extreme moves (crashes, data glitches) that would dominate the fit
    combined = combined[(combined[TARGETS].abs() < 0.5).all(axis=1)]
    if len(combined) < MIN_ROWS:
        print(f"Only {len(combined)} usable rows (need ≥ {MIN_ROWS}).")
        return None
    print(f"Loaded {len(combined):,} rows from {len(frames)} items "
          f"({combined['date'].min().date()} → {combined['date'].max().date()}).")
    return combined


def fit(df: pd.DataFrame, h: int, ref_date: pd.Timestamp):
    """Fit on up to TRAIN_DAYS before ref_date, recency-weighted like the item models."""
    df  = df[df['date'] >= ref_date - pd.Timedelta(days=TRAIN_DAYS)]
    age = (ref_date - df['date']).dt.days.values
    m = HistGradientBoostingRegressor(**GLOBAL_PARAMS)
    m.fit(df[FEATURES], df[f'target_ret_{h}'], sample_weight=0.5 ** (age / HALF_LIFE_DAYS))
    return m


if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument('--history-dir', default=None)
    args = parser.parse_args()

    history_dir = args.history_dir or os.path.join(project_root, 'work', 'history')
    if not os.path.isdir(history_dir):
        history_dir = os.path.join(project_root, 'data', 'history')
    models_dir = os.path.join(project_root, 'models')
    os.makedirs(models_dir, exist_ok=True)

    combined = load_histories(history_dir)
    if combined is None:
        print("Global model not built this run.")
        raise SystemExit(0)

    max_date    = combined['date'].max()
    eval_cutoff = max_date - pd.Timedelta(days=EVAL_DAYS)

    models, eval_models, holdout = {}, {}, {}
    for h in HORIZONS:
        models[h] = fit(combined, h, max_date)
        resolved  = combined['date'] + pd.Timedelta(days=h) <= eval_cutoff
        eval_models[h] = fit(combined[resolved], h, eval_cutoff)

        # quick sanity check: eval copy vs naive on the held-out period
        test = combined[combined['date'] > eval_cutoff]
        if len(test):
            y   = test[f'target_ret_{h}'].values
            p   = eval_models[h].predict(test[FEATURES])
            mae = np.mean(np.abs(p - y)) * 100
            nai = np.mean(np.abs(y)) * 100
            holdout[h] = (round(mae, 3), round(nai, 3))
            print(f"  h={h}: holdout MAE {mae:.3f}% vs naive {nai:.3f}%")

    bundle = {
        'models':           models,
        'eval_models':      eval_models,
        'eval_cutoff':      eval_cutoff.strftime('%Y-%m-%d'),
        'trained_through':  max_date.strftime('%Y-%m-%d'),
        'features':         FEATURES,
        'items_trained_on': int(combined['item_id'].nunique()),
        'rows_trained_on':  int(len(combined)),
        'holdout_mae_pct':  holdout,
    }
    path = os.path.join(models_dir, 'global_model.pkl')
    with open(path, 'wb') as f:
        pickle.dump(bundle, f)
    print(f"\nGlobal model saved → {path} ({os.path.getsize(path) / 1e6:.1f} MB) | "
          f"{bundle['items_trained_on']} items, {bundle['rows_trained_on']:,} rows, "
          f"eval cutoff {bundle['eval_cutoff']}")
