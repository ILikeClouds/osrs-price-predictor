"""
trade_store.py
──────────────
Keeps a local store of real Grand Exchange trade data for *every* item,
built from the OSRS Wiki real-time prices API's bulk endpoints:

  /6h?timestamp=T  — average instant-buy (high) / instant-sell (low) prices
                     and volumes for all items over one 6-hour window
  /mapping         — item names, buy limits, members flag

One request covers all items, so a year of history is ~1,460 requests
(done once) and each nightly run only fetches the few new windows.

Store layout (directory given by --store):
  wiki_6h.csv.gz   ts, id, avgHighPrice, highPriceVolume, avgLowPrice, lowPriceVolume
  mapping.json     item metadata

Usage:
  python src/trade_store.py --store store            # update (backfills if empty)
  python src/trade_store.py --store store --days 365
"""

import argparse
import json
import os
import time

import pandas as pd
import requests

API        = 'https://prices.runescape.wiki/api/v1/osrs'
USER_AGENT = 'osrs-price-predictor (github.com/ILikeClouds/osrs-price-predictor)'
STEP       = 6 * 3600
COLS       = ['ts', 'id', 'avgHighPrice', 'highPriceVolume', 'avgLowPrice', 'lowPriceVolume']

session = requests.Session()
session.headers.update({'User-Agent': USER_AGENT})


def get(path: str, retries: int = 4):
    last = None
    for attempt in range(retries):
        try:
            r = session.get(f'{API}/{path}', timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f'GET {path} failed: {last}')


def fetch_window(ts: int) -> pd.DataFrame:
    data = get(f'6h?timestamp={ts}').get('data', {})
    if not data:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame.from_dict(data, orient='index')
    df.index = df.index.astype(int)
    df = df.rename_axis('id').reset_index()
    df['ts'] = ts
    for c in COLS:
        if c not in df:
            df[c] = pd.NA
    return df[COLS]


def load(store: str) -> pd.DataFrame:
    path = os.path.join(store, 'wiki_6h.csv.gz')
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=COLS)


def update(store: str, days: int, sleep: float) -> pd.DataFrame:
    os.makedirs(store, exist_ok=True)
    have = load(store)
    latest = int(get('6h')['timestamp'])          # newest complete window
    first  = latest - (days * 86400 // STEP) * STEP
    wanted = set(range(first, latest + 1, STEP))
    missing = sorted(wanted - set(have['ts'].astype(int).unique()))
    print(f'Store has {have["ts"].nunique()} windows; fetching {len(missing)} '
          f'(newest {pd.to_datetime(latest, unit="s")} UTC)', flush=True)

    new = []
    for i, ts in enumerate(missing, 1):
        new.append(fetch_window(ts))
        if i % 100 == 0:
            print(f'  {i}/{len(missing)}', flush=True)
        time.sleep(sleep)

    df = pd.concat([have] + new, ignore_index=True) if new else have
    df = (df[df['ts'] >= first - 30 * 86400]           # keep a little slack
            .drop_duplicates(['ts', 'id'], keep='last')
            .sort_values(['ts', 'id']))
    df.to_csv(os.path.join(store, 'wiki_6h.csv.gz'), index=False, compression='gzip')

    mapping = get('mapping')
    with open(os.path.join(store, 'mapping.json'), 'w') as f:
        json.dump(mapping, f)
    print(f'Store: {df["ts"].nunique()} windows, {df["id"].nunique()} items, '
          f'{len(df):,} rows; mapping {len(mapping)} items', flush=True)
    return df


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', default='store')
    ap.add_argument('--days', type=int, default=365)
    ap.add_argument('--sleep', type=float, default=0.6)
    a = ap.parse_args()
    update(a.store, a.days, a.sleep)
