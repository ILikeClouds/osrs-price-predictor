"""
predict_trends.py
─────────────────
Produce the 7-day forecast, anchored on the latest known price.

For each horizon h the source picked by train_model.py's backtest is used:
  item    — item-specific Random Forest, retrained on the recency-weighted window
  global  — the cross-item model (full copy)
  naive   — today's price (when no model beat the baseline)

Model moves are multiplied by the backtest's shrink factor, and every day
carries a confidence score: how often, over the last 12 months of backtesting,
that day's forecast landed within ±2% of the real price.  Each day also has
an error margin: the low–high range that held the real price 80% of the
time in backtesting, plus the typical (median) miss.

Writes output/{item_id}.json (moved to docs/predictions/ by the workflow)
and output/price_trend_forecast.png.
"""

import json
import os
import pickle
from collections import Counter
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from common import (CONF_TOLERANCE, FEATURES, HORIZONS, ITEM_MODEL_PARAMS,
                    load_json, margin_prices, training_set)

TIER_LABELS = {'item': 'Item-specific', 'global': 'Global', 'naive': 'Naive'}


def confidence_label(pct: float) -> str:
    if pct >= 70:
        return 'High'
    if pct >= 40:
        return 'Medium'
    return 'Low'


def summarise_accuracy(backtest: dict, sources: dict) -> dict:
    """Average the backtest scores of the sources actually used, plus the baseline."""
    used, base, dirs = [], [], []
    per_h = []
    for h in HORIZONS:
        r   = backtest['horizons'][str(h)]
        src = sources[h]
        s   = r[src]
        used.append((s['mape_pct'], s['mae_gp']))
        base.append(r['naive']['mape_pct'])
        if s['directional_pct'] is not None:
            dirs.append(s['directional_pct'])
        per_h.append({
            'horizon':         h,
            'source':          TIER_LABELS[src],
            'mape_pct':        s['mape_pct'],
            'baseline_mape_pct': r['naive']['mape_pct'],
            'directional_pct': s['directional_pct'],
            'confidence_pct':  r['confidence_pct'],
            'margin':          r.get('margin'),
            'shrink':          r.get('shrink', {}).get(src),
        })
    mape = float(np.mean([u[0] for u in used]))
    bmape = float(np.mean(base))
    return {
        'eval_window_days':  backtest['eval_days'],
        'eval_start':        backtest['eval_start'],
        'eval_end':          backtest['eval_end'],
        'mae_gp':            int(round(np.mean([u[1] for u in used]))),
        'mape_pct':          round(mape, 2),
        'directional_pct':   round(float(np.mean(dirs)), 1) if dirs else None,
        'baseline_mape_pct': round(bmape, 2),
        'beats_baseline':    mape < bmape,
        'confidence_tolerance_pct': round(CONF_TOLERANCE * 100, 1),
        'per_horizon':       per_h,
    }


if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir     = os.path.join(project_root, 'data')
    models_dir   = os.path.join(project_root, 'models')
    output_dir   = os.path.join(project_root, 'output')
    os.makedirs(output_dir, exist_ok=True)

    config = load_json(os.path.join(project_root, 'config.json'))
    if not config:
        raise FileNotFoundError("config.json not found. Run preprocess.py first.")
    backtest = load_json(os.path.join(data_dir, 'backtest.json'))
    if not backtest:
        raise FileNotFoundError("data/backtest.json not found. Run train_model.py first.")

    item_id      = config['item_id']
    item_name    = config['item_name']

    df     = pd.read_csv(os.path.join(data_dir, 'features.csv'), parse_dates=['date'])
    latest = df.iloc[[-1]]
    anchor = float(latest['price'].iloc[0])
    last_date = latest['date'].iloc[0]

    sources = {h: backtest['horizons'][str(h)]['chosen'] for h in HORIZONS}

    bundle = None
    if 'global' in sources.values():
        with open(os.path.join(models_dir, 'global_model.pkl'), 'rb') as f:
            bundle = pickle.load(f)

    pred_ret = {}
    for h in HORIZONS:
        src = sources[h]
        k   = backtest['horizons'][str(h)].get('shrink', {}).get(src, 1.0)
        if src == 'item':
            # last_date + 1 day so rows whose target resolved today are included
            tr, w = training_set(df, last_date + pd.Timedelta(days=1), h)
            m = RandomForestRegressor(**ITEM_MODEL_PARAMS)
            m.fit(tr[FEATURES], tr[f'target_ret_{h}'], sample_weight=w)
            pred_ret[h] = k * float(m.predict(latest[FEATURES])[0])
        elif src == 'global':
            pred_ret[h] = k * float(bundle['models'][h].predict(latest[FEATURES])[0])
        else:
            pred_ret[h] = 0.0

    current_price = int(round(anchor))
    forecast = []
    for h in HORIZONS:
        p    = int(round(anchor * (1 + pred_ret[h])))
        conf = backtest['horizons'][str(h)]['confidence_pct']
        mg   = backtest['horizons'][str(h)]['margin']
        lo, hi = margin_prices(anchor, pred_ret[h], mg,
                               float(latest['vol_30d'].iloc[0]), h)
        lo, hi = min(lo, p), max(hi, p)
        typical = int(round(anchor * mg['median_abs_error_pct'] / 100))
        forecast.append({
            'date':             (last_date + pd.Timedelta(days=h)).strftime('%Y-%m-%d'),
            'predicted_price':  p,
            'change_from_now':  p - current_price,
            'source':           TIER_LABELS[sources[h]],
            'confidence_pct':   conf,
            'confidence_label': confidence_label(conf),
            'range_low':        lo,
            'range_high':       hi,
            'range_coverage_pct': mg['coverage_target_pct'],
            'typical_error_gp': typical,
            'typical_error_pct': mg['median_abs_error_pct'],
        })

    model_sources = [s for s in sources.values() if s != 'naive']
    tier_key   = Counter(model_sources).most_common(1)[0][0] if model_sources else 'naive'
    tier_label = TIER_LABELS[tier_key]
    accuracy   = summarise_accuracy(backtest, sources)

    print(f"\n=== 7-DAY FORECAST: {item_name.upper()} (anchor {last_date.date()}: "
          f"{current_price:,} GP) ===")
    for f_ in forecast:
        print(f"  {f_['date']}: {f_['predicted_price']:>14,} GP  "
              f"({f_['change_from_now']:+,})  [{f_['source']}]  "
              f"conf {f_['confidence_pct']:.0f}% ({f_['confidence_label']})  "
              f"range {f_['range_low']:,}–{f_['range_high']:,}  ±{f_['typical_error_gp']:,} typical")
    print(f"Backtest MAPE {accuracy['mape_pct']}% vs naive {accuracy['baseline_mape_pct']}%")

    # ── Prediction JSON (schema is backwards-compatible with the plugin) ────
    now_utc = datetime.now(timezone.utc)
    prediction_doc = {
        'item_id':           item_id,
        'item_name':         item_name,
        'generated_at':      now_utc.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'stale_after':       (now_utc + timedelta(hours=29)).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'data_source':       config.get('data_source'),
        'price_date':        last_date.strftime('%Y-%m-%d'),
        'regime_start':      config['regime_start'],
        'regime_days':       config['regime_days'],
        'model_tier':        tier_label,
        'current_price':     current_price,
        'realized_accuracy': accuracy,
        'forecast':          forecast,
    }
    json_path = os.path.join(output_dir, f"{item_id}.json")
    with open(json_path, 'w') as f:
        json.dump(prediction_doc, f, indent=2)
    print(f"Prediction JSON saved → {json_path}")

    # ── Chart ───────────────────────────────────────────────────────────────
    recent = df[df['date'] >= last_date - pd.Timedelta(days=120)]
    pred_dates  = [last_date] + [last_date + pd.Timedelta(days=h) for h in HORIZONS]
    pred_prices = [current_price] + [f_['predicted_price'] for f_ in forecast]

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(recent['date'], recent['price'], label='Actual price', color='black', linewidth=2)
    ax.plot(pred_dates, pred_prices, label=f'7-day forecast ({tier_label})',
            color='blue', linestyle='--', linewidth=2, marker='o')
    ax.fill_between(pred_dates,
                    [current_price] + [f_['range_low'] for f_ in forecast],
                    [current_price] + [f_['range_high'] for f_ in forecast],
                    color='blue', alpha=0.12,
                    label=f"Error margin ({forecast[0]['range_coverage_pct']}% of past outcomes)")
    ax.axvspan(last_date, pred_dates[-1], alpha=0.05, color='blue')
    ax.annotate(
        f"Backtest ({accuracy['eval_window_days']}d): MAPE {accuracy['mape_pct']:.2f}% "
        f"vs naive {accuracy['baseline_mape_pct']:.2f}%\n"
        f"Direction: {accuracy['directional_pct'] if accuracy['directional_pct'] is not None else 'n/a'}%",
        xy=(0.02, 0.97), xycoords='axes fraction', fontsize=8, va='top',
        bbox=dict(boxstyle='round,pad=0.4', fc='lightyellow', alpha=0.85))
    ax.set_title(f"OSRS Grand Exchange Forecast: {item_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (GP)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.tight_layout()
    trend_path = os.path.join(output_dir, 'price_trend_forecast.png')
    plt.savefig(trend_path)
    print(f"Chart saved → {trend_path}")
