# petrolML: UK petrol price trend models

Predicts whether UK forecourt petrol prices (DESNZ weekly average) will rise over the next **week**, **2 weeks** and **month** (4 weeks), by how much, and whether the move is **big enough to act on**: should you fill up now, wait, or does it not matter?

`petrolml predict` shows, for each horizon:
- the expected change in pump pence;
- a likely range that should contain the real change 80% of the time;
- the chance of a rise, and of a fall, of at least `advice.move_threshold_ppl` (default 2p, about £1 on a 50 l tank);
- a verdict: **Fill up now**, **Wait if you can** or **No real difference**. It fires when a big-move chance over the next 1–2 weeks reaches `advice.alert_probability` (default 35%).

## Run
```powershell
uv sync                     # install dependencies
uv run petrolml ingest      # DESNZ pump prices + FRED market data -> data/petrol.duckdb
uv run petrolml features    # weekly feature/target tables
uv run petrolml train       # trial all models, walk-forward CV, MLflow, reports/leaderboard.csv
uv run petrolml analyse     # reports/analysis.md (pass-through, lags, rockets & feathers)
uv run petrolml predict     # outlook and fill-up advice
uv run petrolml all         # everything above in order
uv run petrolml ui          # MLflow web UI at http://127.0.0.1:5000 (watch training live)
uv run pytest
```
`uv run petrolml train --models lightgbm,xgboost` trials a subset. Subset runs write their own `leaderboard_<models>.csv` and leave the saved production models alone.

## Data sources (free, no API keys)
- **DESNZ weekly road fuel prices**: ULSP/ULSD pump price, duty and VAT, weekly since June 2003. The CSV URLs change every week, so they're discovered through the gov.uk Content API.
- **FRED**: Brent (`DCOILBRENTEU`), WTI (`DCOILWTICO`), NY Harbor gasoline (`DGASNYH`) and heating oil (`DHOILNYH`), GBP/USD (`DEXUSUK`).
- **Yahoo** (`sources.yahoo.enabled`): Brent, RBOB and heating oil futures, plus same-day GBP/USD and EUR/USD. Install with `uv sync --extra yahoo`.
- **EU Weekly Oil Bulletin** (`sources.eu_oil_bulletin`): euro-area, Dutch and German pre-tax pump prices, weekly since 2005.

No free source publishes UK or Northwest European wholesale gasoline prices (Argus/Platts are paid, and Yahoo has no ICE gasoil or Eurobob contracts). NY Harbor gasoline and the EU pre-tax prices are the closest free signals. Adding a paid feed means writing a new module in `src/petrolml/sources/` that returns `(series_id, date, value)` rows.

## Design notes
- Targets use the **pre-tax** price by default, so scheduled duty and VAT changes aren't treated as market moves. Set `target.basis: pump` to use the raw pump price.
- Features for Monday `t` only use market data that had been **published** before `t`. Each source has a `publication_lag_days` setting (FRED 10, EU bulletin 4, Yahoo 0), and tests cover both rules. The trend report uses observation dates instead.
- `evaluation.recency_halflife_years` trials recency weighting of training rows as an extra grid setting.
- Validation: expanding-window walk-forward CV with a gap equal to the horizon, plus a 104-week holdout that's scored only for the selected model and the baselines.
- To add a model: put a factory in `src/petrolml/models.py` and a param grid in `config/pipeline.yaml`.
- **Big moves** (`rise`/`fall` tasks, grid under `models.moves`): the pump-pence change is the pre-tax change with today's VAT added back, so announced duty changes are left out. Models are selected on average precision, which suits rare events. Their scores are then Platt-scaled on walk-forward out-of-fold predictions, so a stated 30% means roughly 3 weeks in 10. The scaling is recency-weighted (`advice.calibration_halflife_weeks`, 104), so the chances follow a calmer or more volatile market. Holdout metrics include `alert_precision` (how often a warning was right) and `alert_recall` (share of big moves warned about) at the alert probability.
- **Price range**: conformalized quantile regression from [MAPIE](https://github.com/scikit-learn-contrib/MAPIE), using LightGBM quantile models. The models are fitted on older weeks, then the range is sized on the newest `advice.conformalize_weeks` (26) so it tracks current volatility and covers the real change `advice.interval_confidence` of the time. The holdout `coverage` metric checks this.
- **Run weekly.** The chances and ranges adapt only when retrained, so run `petrolml all` after each Monday's DESNZ release. `predict` warns when the saved models are 2 or more weeks behind the data. The holdout test re-fits both adaptive steps every week, using only outcomes known by then, to match that routine.
- **Automatic weekly run.** `.github/workflows/weekly-forecast.yml` runs the tests and `petrolml all` on GitHub Actions every Tuesday and Wednesday at 14:00 UTC (and on demand from the Actions tab). It keeps the DuckDB database in the Actions cache between runs and commits `forecast/data.json`.
- **Android widget.** `petrolml widget-data` (also the last step of `all`) writes `forecast/data.json`: price, verdict, per-horizon expected change and big-move chances, and 26 weeks of history. The home screen widget fetches that file from the repository's raw URL.
