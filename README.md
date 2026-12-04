# osrs-price-predictor
7-day Grand Exchange price forecasts, published daily to GitHub Pages for the
[RuneLite plugin](https://github.com/ILikeClouds/osrs-price-predictor-plugin).

## How it works
- **Data:** full daily price + volume history from the
  [Weird Gloop exchange API](https://api.weirdgloop.org/exchange/history/osrs/all?id=536)
  (back to 2015 for most items). Falls back to one year from the OSRS Wiki
  real-time API if Weird Gloop is unavailable.
- **Targets:** one model per horizon (1–7 days), each predicting the return
  from the *latest* known price.
- **Training window:** up to 5 years of history, with older days
  down-weighted (a day from a year ago counts half as much as today). This
  replaced regime-break detection, which fired so often that most items
  trained on ~90 days.
- **Model choice per horizon:** a walk-forward backtest over the last 12
  months (refit every 4 weeks, using only data known at each test day)
  compares the item model, the cross-item global model and the naive "price
  stays flat" baseline. A model is only used if it beats the baseline's MAPE
  by at least 2%; otherwise that horizon falls back to naive.
- **Shrinkage:** models call direction better than chance but overstate how
  far prices move, so each horizon's predicted move is multiplied by a factor
  between 0 and 1 learned from the backtest. Backtest scores use a factor
  learned on the *other* half of the year, so they stay out-of-sample.
- **Confidence:** every forecast day has `confidence_pct` — how often that
  day's backtest forecasts landed within ±2% of the real price — and a
  `confidence_label` (High ≥ 70, Medium ≥ 40, Low below). It falls off
  with the horizon, so later days read as a rough guide rather than a promise.
- **Error margins (expected vs actual):** every forecast day also has
  `range_low`/`range_high` — the range that held the real price 80% of the
  time around the expected price in the backtest — plus `typical_error_gp`
  (the median miss). Each horizon picks between a fixed-% band and one
  scaled by recent volatility, whichever scored better out-of-sample; the
  chosen method and its measured coverage are in `realized_accuracy.per_horizon[].margin`.

Each `docs/predictions/{item_id}.json` carries the backtest scores under
`realized_accuracy` (including `baseline_mape_pct` and `per_horizon`), and
every forecast day says which `source` produced it. Daily per-horizon scores
accumulate in `data/history/metrics_log.csv`.

## Scripts (`src/`)
| Script | Role |
|---|---|
| `common.py` | data fetching, features, training weights, shrinkage, scoring |
| `preprocess.py` | fetch history, build features, record training window |
| `train_model.py` | 12-month walk-forward backtest, pick source, shrink factor and confidence per horizon |
| `predict_trends.py` | final forecast JSON + chart |
| `build_global_model.py` | cross-item model (runs once after all items) |
| `commit_output.py` | writes `docs/index.json` |
