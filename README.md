# OSRS Price Predictor

Nightly 1–7 day forecasts of **real Grand Exchange trade prices** for every
tradeable Old School RuneScape item that trades often enough to forecast,
published as static JSON on GitHub Pages for the
[RuneLite plugin](https://github.com/ILikeClouds/osrs-price-predictor-plugin).

"Trade price" is the mid-point of the average instant-buy and instant-sell
prices from the [OSRS Wiki real-time prices API](https://prices.runescape.wiki/),
the same numbers GE tracker sites show. (The official guide price now updates
every 3 hours and follows these trades.)

## How it works

| Step | Script | What it does |
|---|---|---|
| 1 | `src/trade_store.py` | Keeps a year of 6-hour trade windows for **all items**, fetched from the Wiki's bulk `/6h?timestamp=` endpoint (one request covers every item). The first run backfills ~1,460 windows; each night adds the newest few. Stored as a release asset (`trade-store`), not in git. |
| 2 | `src/trade_model.py` | Builds daily buy/sell prices and volumes, scale-free features (recent moves, moving averages, volatility, buy/sell spread and pressure, late-day trades), and trains **one shared model per forecast day** on every eligible item. |
| 3 | `src/trade_model.py` | Walk-forward backtest over the **most recent 63 days only**, then per item and day: whether the model beats "price stays flat" by ≥2%, a confidence score, an error range, and the typical miss. |
| 4 | workflow | Publishes `index.json` and `predictions/{item_id}.json` to GitHub Pages. |

### Modelling choices

- **Shared model:** one `HistGradientBoostingRegressor` per horizon over all
  items scales to thousands of items in minutes; per-item models don't.
  Settings favour smooth fits (large leaves, regularisation).
- **Recent data first:** training weight halves every 90 days; confidence,
  ranges and model-vs-flat decisions use only the last 63 days.
- **Shrinkage:** predicted moves are scaled toward "no change" by a per-day
  factor learned in the backtest (each half of the window sized from the other).
- **Confidence:** share of backtest forecasts within ±2% of the actual trade
  price, blended with similar-volatility items so thin samples stay sensible.
  High ≥ 70, Medium ≥ 40, Low below.
- **Likely range:** where the real trade price landed 80% of the time, scaled
  by the item's recent volatility and √days.
- **Not enough data:** items that traded on both sides on fewer than 60% of
  the last 30 days, or under ~10 units/day, get `insufficient_data: true` and
  no forecast.

Tested and dropped (no measurable gain): game-update calendar features,
market-wide features, day-old Wiki data, per-item tuning.

## Output

`predictions/{item_id}.json` keeps the fields the plugin already reads
(`current_price`, `forecast[]` with `predicted_price`, `confidence_pct`,
`range_low`/`range_high`, `typical_error_gp`, …) and adds `price_type`,
`buy_price`, `sell_price`, `daily_volume` and `insufficient_data`.
`summary.json` has the night's backtest scores by horizon.

## Running locally

```bash
pip install -r requirements.txt
python src/trade_store.py --store store     # first run takes ~30 min
python src/trade_model.py --store store --out site
```

## Setup note

The workflow deploys with GitHub Actions Pages: **Settings → Pages → Source:
"GitHub Actions"**. The old `docs/` folder is no longer updated.
