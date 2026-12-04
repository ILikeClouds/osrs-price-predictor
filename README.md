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
| 3 | `src/trade_model.py` | Walk-forward backtest over the **most recent 63 days only**; tunes each day's forecast to land on the actual price as often as possible, picks model vs. flat per item and day, and scores confidence. |
| 4 | workflow | Publishes `index.json` and `predictions/{item_id}.json` to GitHub Pages. |

### Modelling choices

- **One number per day:** each forecast day is the single trade price the
  actual price most often lands on. A forecast "hits" if it is within ±2% of
  the actual trade price (or the same whole GP for cheap items). The share of
  the predicted move to keep, plus a small shift per volatility group, are
  tuned in the backtest to maximise hits (each half of the window tuned on
  the other half, so the scores stay out-of-sample).
- **Model or flat, per item and day:** the model is used only where it hit
  more often than "price stays the same" in the backtest.
- **Confidence** = that hit rate, blended with similar-volatility items so
  thin samples stay sensible. High ≥ 70, Medium ≥ 40, Low below — the plugin
  colours each day green / yellow / red.
- **Shared model:** one `HistGradientBoostingRegressor` per horizon over all
  items scales to thousands of items; settings favour smooth fits.
- **Recent data first:** training weight halves every 90 days; the backtest
  only covers the last 63 days.
- **Not enough data:** items that traded on both sides on fewer than 60% of
  the last 30 days, or under ~10 units/day, get `insufficient_data: true` and
  no forecast.

### Checking forecasts against what actually happened

- `track_record` in each item's JSON: the last 60 next-day forecasts (from the
  out-of-sample backtest at first, then live ones) next to the actual trade
  price, drawn as dots on the plugin's chart.
- `forecast_log.csv.gz` (in the `trade-store` release): every night's
  forecasts. Each run scores the ones whose day has passed; live hit rates
  appear as `live_hit_pct` per item and day, and in `summary.json`.

Tested and dropped (no measurable gain): game-update calendar features,
market-wide features, day-old Wiki data, per-item tuning.

## Output

`predictions/{item_id}.json`: `current_price` (latest trade price),
`buy_price`, `sell_price`, `daily_volume`, `history` (90 days of actual
trade prices), `forecast[]` (`predicted_price`, `confidence_pct`,
`confidence_label`, `source`), `accuracy` (hit rates per day vs. the flat
forecast, backtest and live), `track_record`, and `insufficient_data`.
`summary.json` has the night's hit rates by horizon.

## Running locally

```bash
pip install -r requirements.txt
python src/trade_store.py --store store     # first run takes ~30 min
python src/trade_model.py --store store --out site
```

## Setup note

The workflow deploys with GitHub Actions Pages: **Settings → Pages → Source:
"GitHub Actions"**. The old `docs/` folder is no longer updated.
