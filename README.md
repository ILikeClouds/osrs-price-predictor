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
- **Training window:** cut at the most recent *sustained* level shift
  (≥15% and well outside normal volatility, still in effect today), with a
  90-day floor and a 2-year default.
- **Model choice per horizon:** a weekly-refit walk-forward backtest over the
  last 56 days compares the item model, the cross-item global model and the
  naive "price stays flat" baseline. A model is only used if it beats the
  baseline's MAPE by at least 2%; otherwise that horizon falls back to naive.

Each `docs/predictions/{item_id}.json` carries the backtest scores under
`realized_accuracy` (including `baseline_mape_pct` and `per_horizon`), and
every forecast day says which `source` produced it. Daily per-horizon scores
accumulate in `data/history/metrics_log.csv`.

## Scripts (`src/`)
| Script | Role |
|---|---|
| `common.py` | data fetching, features, regime detection, scoring |
| `preprocess.py` | fetch history, build features, choose training window |
| `train_model.py` | walk-forward backtest, pick source per horizon |
| `predict_trends.py` | final forecast JSON + chart |
| `build_global_model.py` | cross-item model (runs once after all items) |
| `commit_output.py` | writes `docs/index.json` |
