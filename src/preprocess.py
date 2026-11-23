"""
preprocess.py
─────────────
Fetch the item's full daily price history, build scale-free features and
h-day-ahead return targets, and pick the item-model training window.

Outputs (ephemeral, used within the same CI job):
  data/features.csv      — every day with features + targets (all history)
  config.json            — item id/name, regime break, training window
  output/{item_id}.csv   — recent feature history for the global model
                           (uploaded as an artifact; not committed)
"""

import argparse
import json
import os

import pandas as pd
import requests

from common import (FEATURES, HEADERS, MAX_WINDOW_DAYS, TARGETS,
                    build_features, detect_regime_start, fetch_history)

GLOBAL_HISTORY_DAYS = 3 * 365   # how much history each item contributes to the global model


def lookup_item(item_name: str) -> dict:
    mapping = requests.get("https://prices.runescape.wiki/api/v1/osrs/mapping",
                           headers=HEADERS, timeout=30).json()

    query   = item_name.lower().strip()
    exact   = [i for i in mapping if i['name'].lower() == query]
    partial = [i for i in mapping if query in i['name'].lower()]
    matches = exact or partial

    if not matches:
        raise ValueError(f"No OSRS item found matching '{item_name}'.")
    if len(matches) > 1 and not exact:
        names = [m['name'] for m in matches[:8]]
        extra = f" (+{len(matches) - 8} more)" if len(matches) > 8 else ""
        raise ValueError(f"'{item_name}' matched {len(matches)} items. Be more specific.\n"
                         f"Candidates: {', '.join(names)}{extra}")

    best = matches[0]
    print(f"Item resolved: '{best['name']}' (ID: {best['id']})")
    return {'item_id': best['id'], 'item_name': best['name']}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OSRS Price Predictor — Preprocessing")
    parser.add_argument("--item-name", type=str, default=None)
    parser.add_argument("--item-id",   type=int, default=None,
                        help="Skip the name lookup (use with --item-name for the label)")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir     = os.path.join(project_root, 'data')
    output_dir   = os.path.join(project_root, 'output')
    config_path  = os.path.join(project_root, 'config.json')
    os.makedirs(data_dir,   exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    config = {}
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)

    if args.item_id is not None:
        item_info = {'item_id': args.item_id,
                     'item_name': args.item_name or str(args.item_id)}
    elif args.item_name:
        item_info = lookup_item(args.item_name)
    elif 'item_id' in config:
        item_info = {'item_id': config['item_id'], 'item_name': config['item_name']}
        print(f"Re-using saved item: '{item_info['item_name']}' (ID: {item_info['item_id']})")
    else:
        print("No item specified. Defaulting to Dragon bones.")
        item_info = lookup_item("Dragon bones")

    print(f"\nFetching price history for: {item_info['item_name']}...")
    raw, source = fetch_history(item_info['item_id'])
    print(f"  {len(raw):,} days from {source} "
          f"({raw['date'].min().date()} → {raw['date'].max().date()})")

    feats = build_features(raw)
    break_date, train_start = detect_regime_start(feats)
    last_date   = feats['date'].max()
    window_days = (last_date - train_start).days

    if break_date is not None:
        print(f"Sustained regime break on {break_date.date()}.")
    else:
        print(f"No sustained regime break in the last {MAX_WINDOW_DAYS} days.")
    print(f"Item-model training window: {train_start.date()} → {last_date.date()} "
          f"({window_days} days)")

    # Keep only item identity + window info (model params live in common.py)
    config = {
        **item_info,
        'data_source':  source,
        'last_date':    last_date.strftime('%Y-%m-%d'),
        'regime_break': break_date.strftime('%Y-%m-%d') if break_date is not None else None,
        'regime_start': train_start.strftime('%Y-%m-%d'),
        'regime_days':  window_days,
    }
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Config updated → {config_path}")

    feats.to_csv(os.path.join(data_dir, 'features.csv'), index=False)

    # Recent history for the global model (rows with all targets known)
    cutoff = last_date - pd.Timedelta(days=GLOBAL_HISTORY_DAYS)
    hist = feats[feats['date'] >= cutoff].dropna(subset=TARGETS).copy()
    hist.insert(0, 'item_id', item_info['item_id'])
    hist = hist[['item_id', 'date', 'price'] + FEATURES + TARGETS]
    hist_path = os.path.join(output_dir, f"{item_info['item_id']}.csv")
    hist.to_csv(hist_path, index=False, float_format='%.6g')
    print(f"Global-model history → {hist_path} ({len(hist):,} rows)")
