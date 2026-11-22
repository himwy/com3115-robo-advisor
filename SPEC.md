# SPEC: Harbour robo-advisor (COM3115 Track 2)

This is the interface contract every workstream builds against. The body describes the code as it is now (design v3, frozen). The change log at the end keeps the history. If you need to change an interface, change it here and in every consumer.

Product: **Harbour**, a robo-advisor and portfolio optimisation dashboard for Hong Kong retail investors (educational prototype). A user answers a suitability questionnaire, gets a risk profile, and receives an optimised multi-asset ETF portfolio built with Modern Portfolio Theory, Black-Litterman and machine-learning forecasts, plus a walk-forward backtest that shows how the method would have behaved since 2012.

## Repository layout

```
backend/robo/          Python package (pip install -e backend)
  config.py            Universe, paths, constants. Do not edit without updating SPEC.
  data.py              Yahoo Finance download, CSV snapshot, loaders.
  risk_profile.py      questionnaire and scoring
  optimizer.py         mean-variance optimisation, Ledoit-Wolf, Black-Litterman
  forecast.py          ML volatility and return forecasting, walk-forward evaluation
  construction.py      the one place Harbour weights are built (core, skill-scaled views, overlay, band)
  backtest.py          walk-forward backtest of strategies
  advisor.py           builds a recommendation for the API and keeps the audit log (uses all of the above)
  api.py               FastAPI app
backend/tests/         pytest (run from repo root: .venv/Scripts/python -m pytest)
data/                  prices.csv, macro.csv, meta.json (snapshot, committed)
data/cache/            backtest.json, model_eval.json (committed, rebuilt by `python -m robo.backtest` and `python -m robo.forecast`);
                       advice_log.jsonl (the audit log, written by the API, not committed)
analysis/              Jupyter notebooks (executed, outputs kept), notebook_src/ (their source), build_notebooks.py, README.md
docs/                  report, architecture, regulatory analysis (REGULATORY.md), demo script, figures/, screenshots/
frontend/              Vite + React + TypeScript dashboard
scripts/               demo.sh and demo.ps1 (build the front end if needed, start the single-process server), screenshots.py
```

Python: `.venv/Scripts/python.exe` at repo root (Windows). All modules runnable as `python -m robo.<module>` (`data`, `forecast`, `backtest`, `api`).

## config.py constants

| Constant | Value | Meaning |
|---|---|---|
| `START_DATE` | 2006-03-01 | first date of the price snapshot (DBC, the youngest ETF, starts in February 2006) |
| `TRADING_DAYS`, `MONTHS` | 252, 12 | annualisation |
| `SEED` | 42 | every random draw is seeded with it |
| `MAX_WEIGHT` | 0.35 | cap per ETF in the strategic core |
| `TRANSACTION_COST_BPS` | 10 | cost per unit of value traded in the backtest |
| `REFERENCE_WEIGHTS` | 14 weights | global multi-asset proxy used to back out equilibrium returns |
| `RISK_AVERSION` | 2.5 | delta in pi = delta x C x w_ref |
| `BL_TAU` | 0.05 | Black-Litterman uncertainty in the prior |
| `VIEW_CONFIDENCE` | 0.25 | Idzorek-style confidence in the ML views (0 = ignore them) |
| `COV_LOOKBACK_DAYS` | 756 | three years of daily returns for the Ledoit-Wolf covariance |
| `SAMPLE_MEAN_LOOKBACK_MONTHS` | 60 | window of the classic Markowitz benchmark |
| `MIN_TRAIN_MONTHS`, `RETRAIN_EVERY_MONTHS` | 60, 12 | walk-forward: first forecast after five years, refit once a year |
| `BACKTEST_START` | 2012-03-31 | first rebalance = first out-of-sample ML forecast (252-day feature warm-up, then `MIN_TRAIN_MONTHS`) |
| `PROJECTION_YEARS`, `PROJECTION_PATHS` | 10, 5000 | Monte Carlo fan chart |
| `REBALANCE_BAND` | 0.05 | trade only when an asset is more than 5 percentage points off target |
| `OVERLAY_ASSET` | SHY | cash-like ETF that absorbs the risk overlay's de-risking |
| `MODEL_VERSION` | 3.0.0 | reported by `/api/health`, `method.model_version` and the audit log |

## Data

- `load_prices()`: daily adjusted close, DatetimeIndex `date`, columns = `config.TICKERS` (14 ETFs), 2006-03-01 onward, no NaN.
- `load_macro()`: columns `IRX` (13-week T-bill yield, %), `TNX` (10y yield, %), `VIX` (index level). Same index as prices.
- `daily_returns`, `daily_log_returns`, `monthly_returns` (month-end "ME"), `risk_free_daily`, `risk_free_annual_latest`, `load_meta`, `refresh_snapshot`.
- Annualisation: daily x 252, monthly x 12; volatility daily x sqrt(252), monthly x sqrt(12).

## Conventions

- Expected returns and covariances passed between modules are **annualised**, as `pd.Series` / `pd.DataFrame` indexed by ticker in `config.TICKERS` order.
- Weights: `pd.Series` indexed by ticker, non-negative, sum to 1 (tolerance 1e-6), each <= `config.MAX_WEIGHT` (0.35) unless the caller passes other bounds. The one exception is the overlay asset (SHY), which may exceed the cap only through the risk overlay.
- Black-Litterman works in **excess** returns over the risk-free rate; convert to total by adding rf.
- Randomness: always seeded with `config.SEED`.
- No look-ahead: anything computed "as of" date T uses only data with index <= T.
- Panel and forecast dates are calendar month-end labels (the same labels as `data.monthly_returns`); a label may fall on a weekend. The backtest looks forecasts up by the label of the month of the rebalance date.

## risk_profile.py

```python
QUESTIONS: list[dict]   # [{"id", "text", "help", "dimension": "capacity"|"willingness", "options": [{"value": int, "label": str, "points": int}]}]
PROFILES: list[dict]    # 5 items: {"level": 1..5, "name", "target_vol", "description", "typical_mix"}
def score_answers(answers: dict[str, int]) -> dict   # raises ValueError on missing/unknown id or invalid value
def profile_for_level(level: int) -> dict            # copy of PROFILES[level - 1]; ValueError unless a whole number from 1 to 5
```

Questions (ids fixed): capacity = `age`, `horizon`, `income`, `emergency_fund`, `share_of_assets`; willingness = `objective`, `drawdown_reaction`, `loss_tolerance`, `experience`. The scoring `points` stay on the server (`/api/questionnaire` omits them).

Profiles and target annual volatility: 1 Conservative 0.04, 2 Moderately Conservative 0.07, 3 Balanced 0.10, 4 Growth 0.13, 5 Aggressive 0.16.

Scoring: each dimension's points scaled to 0-100; level = 1 + min(4, floor(score / 20)). Final level = min(capacity level, willingness level) (the lower of the two binds, standard suitability practice). Hard caps: horizon under 2 years -> max level 1; no emergency fund -> max level 2; no investment experience -> max level 3. A cap is reported only when it lowers the result. Warnings: capacity and willingness levels differ by 2 or more (inconsistent answers, adviser follow-up); age 65+ with horizon under 5 years or no experience (potentially vulnerable client).

`score_answers` returns (the `/api/profile` response adds `profile_id`, see the API section):
```json
{"level": 3,
 "profile": {"level": 3, "name": "Balanced", "target_vol": 0.10, "description": "...", "typical_mix": "..."},
 "capacity": {"score": 62.5, "level": 4},
 "willingness": {"score": 55.0, "level": 3},
 "binding": "capacity" | "willingness" | "both" | "rule",
 "caps_applied": ["Your horizon is under two years, so the profile is limited to Conservative."],
 "reasons": ["plain-English drivers of the result"],
 "warnings": ["..."]}
```

## optimizer.py

```python
def sample_cov(returns: pd.DataFrame, periods_per_year: int) -> pd.DataFrame
def ledoit_wolf_cov(returns: pd.DataFrame, periods_per_year: int) -> pd.DataFrame
def cov_from_vol_and_corr(vol: pd.Series, corr: pd.DataFrame) -> pd.DataFrame
def portfolio_stats(w: pd.Series, mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0) -> dict  # {"return","volatility","sharpe"}
def min_variance(cov, bounds=(0.0, MAX_WEIGHT)) -> pd.Series
def max_sharpe(mu, cov, rf=0.0, bounds=(0.0, MAX_WEIGHT)) -> pd.Series
def max_return_for_vol(mu, cov, target_vol, bounds=(0.0, MAX_WEIGHT)) -> pd.Series
    # maximise mu'w s.t. sqrt(w'Cw) <= target_vol. If target below the min-variance vol, return min-variance.
    # If above the vol of the max-return portfolio, return the max-return portfolio.
def efficient_frontier(mu, cov, n_points=40, bounds=(0.0, MAX_WEIGHT)) -> list[dict]  # [{"volatility","return","weights": pd.Series}] ascending vol
def risk_contributions(w, cov) -> pd.Series   # w_i (C w)_i / (w'Cw); sums to 1
def implied_equilibrium_returns(cov, w_ref: pd.Series, risk_aversion: float) -> pd.Series   # excess: delta * C w_ref
def black_litterman(prior: pd.Series, cov, views: pd.Series, confidence: float, tau: float = BL_TAU) -> pd.Series
    # P = identity (one absolute view per asset). Omega_ii = ((1-c)/c) * tau * Sigma_ii (Idzorek-style).
    # confidence c in [0, 1]; c == 0 returns the prior unchanged; c == 1 is capped at 0.999.
    # posterior = [(tau C)^-1 + Omega^-1]^-1 [(tau C)^-1 prior + Omega^-1 views]
```

Solver: `scipy.optimize.minimize(method="SLSQP")` with analytic gradients where practical; deterministic starting point (equal weight). Must be robust (never return NaN; fall back to min-variance with a logged warning if SLSQP fails).

## forecast.py (machine learning)

Monthly panel (one row per month-end t and ticker). Features use only data up to and including t. Target is realised over the next calendar month (t, t+1]. Rows whose target month has not finished are dropped.

- Volatility target: `rv_next` = std of daily log returns in month t+1 x sqrt(252). Models predict `log(rv_next)`; convert back with exp. Candidates (`VOL_CANDIDATES`): `naive` (last month's realised vol), `ewma` (RiskMetrics lambda 0.94 on daily returns at t), `har` (OLS on log rv_1w, log rv_1m, log rv_3m), `ridge` (all features, standardised), `random_forest`, `hgb` (`HistGradientBoostingRegressor`). Features at least: log rv over 5, 21, 63, 252 days; downside semivol 21d; abs and signed 1m return; log VIX; VIX 1m change; asset-class one-hot. Metrics on the vol scale: RMSE, MAE, out-of-sample R^2, QLIKE (`rv/pred - log(rv/pred) - 1`, mean), and the Diebold-Mariano t-statistic against `naive` (QLIKE gains averaged across assets within each month, Newey-West with 3 lags; positive means the model beats naive).
- Return target: `ret_next` = next-month simple return minus the month's risk-free return. Candidates (`RET_CANDIDATES`): `hist_mean` (expanding per-asset mean, baseline), `ridge`, `hgb`. Features at least: momentum 1, 3, 6, 12-1 months; rv_1m; rv_3m; VIX; term spread TNX-IRX; 12m drawdown; asset-class one-hot. Metrics: out-of-sample R^2 versus `hist_mean` (Campbell-Thompson 2008), mean monthly cross-sectional Spearman IC and its t-stat, hit rate of sign.
- Walk-forward: expanding window, first forecast after `MIN_TRAIN_MONTHS`, refit every `RETRAIN_EVERY_MONTHS`. To predict at month T, train only on rows with t < T (their targets end by T). This is the leakage rule; test it. The walk-forward is the slow step and is cached per panel (content hash), so the evaluation, the backtest and the live forecast share one run.

```python
def build_panel(prices, macro) -> pd.DataFrame        # MultiIndex (date, ticker); feature columns + "rv_next", "ret_next"
def features_asof(prices, macro, asof) -> pd.DataFrame  # one feature row per ticker at any date (same code path as build_panel: no train/serve skew)
def walk_forward_candidates(panel, *, min_train_months=MIN_TRAIN_MONTHS, retrain_every_months=RETRAIN_EVERY_MONTHS) -> pd.DataFrame
    # index (date, ticker); columns "vol_<key>" for every vol candidate, "ret_<key>" for every return candidate, plus "rv_next" and "ret_next".
    # Strictly out-of-sample predictions of ALL candidates (a copy of the cached walk-forward); used by the evaluation notebook and the tests.
def walk_forward_predictions(panel, *, min_train_months=..., retrain_every_months=...) -> pd.DataFrame
    # index (date, ticker); columns "vol_pred" (annualised), "ret_pred" (monthly excess), from the SELECTED models, strictly out-of-sample.
    # The choice of model uses the whole evaluation period (the written rule), so it is not free of selection bias.
def walk_forward_predictions_nested(panel, *, min_train_months=..., retrain_every_months=..., min_history_months=NESTED_MIN_HISTORY_MONTHS) -> NestedPredictions
    # the model choice is also out of sample; reused by backtest.py
@dataclass(frozen=True)
class NestedPredictions:
    predictions: pd.DataFrame   # same layout as walk_forward_predictions
    selection: list[dict]       # [{"from": "YYYY-MM-DD", "vol": key, "ret": key}], one per annual refit; "from" is the month-end label
    skill: pd.Series            # "ic", indexed by month-end label: mean rank IC of the return model in force at that label, over its
                                # out-of-sample forecasts dated strictly before the label; 0 until NESTED_MIN_HISTORY_MONTHS months exist
def known_ic(monthly_ic: pd.Series, min_history: int = NESTED_MIN_HISTORY_MONTHS) -> pd.Series
    # the IC track record known at each label: mean of the months strictly before it, 0 until min_history months exist
def walk_forward_evaluate(panel, *, min_train_months=..., retrain_every_months=...) -> dict   # the model_eval.json payload below
def fit_models(panel, asof: pd.Timestamp, selected: dict[str, str] | None = None) -> FittedModels
    # fits the selected vol and return models on rows whose target month ended on or before asof; if `selected` ({"vol","ret"}) is given,
    # the choice is not repeated. FittedModels has .asof, .vol_key, .ret_key and .predict(features) -> DataFrame with columns "vol", "ret".
def return_model_ic(panel, asof: pd.Timestamp, key: str) -> float
    # live counterpart of known_ic: mean monthly rank IC of return model `key` over the walk-forward knowable at asof;
    # equals the "ic_mean" of that model in model_eval.json (KeyError for an unknown key)
def forecast(prices, macro, asof: pd.Timestamp | None = None, models=None) -> dict
    # {"asof": Timestamp, "vol": Series (annualised, ML), "vol_hist": Series (trailing 1y realised),
    #  "views": Series (RAW annualised excess-return forecast = 12 x monthly prediction), "selected": {"vol": key, "ret": key}}
    # "views" is not what enters Black-Litterman: construction.skill_scaled_views turns it into the views used.
```

`python -m robo.forecast` writes `data/cache/model_eval.json` (floats rounded to 6 decimals, NaN as null):
```json
{"generated_at_utc": "...", "eval_start": "YYYY-MM-DD", "eval_end": "YYYY-MM-DD", "n_obs": 0,
 "volatility": {"target": "...", "selected": "ridge",
   "models": [{"key": "naive", "label": "Last month (naive)", "rmse": 0, "mae": 0, "r2": 0, "qlike": 0, "dm_t_vs_naive": null}],
   "feature_importance": [{"feature": "...", "importance": 0}],
   "by_asset": [{"ticker": "SPY", "r2_selected": 0, "r2_naive": 0}],
   "sample": {"ticker": "SPY", "dates": [], "actual": [], "predicted": [], "naive": []}},
 "returns": {"target": "...", "selected": "hgb",
   "models": [{"key": "hist_mean", "label": "Historical mean", "r2_oos": 0, "ic_mean": 0, "ic_tstat": 0, "hit_rate": 0}],
   "note": "plain-English interpretation"}}
```
`dm_t_vs_naive` is null for `naive` itself. `feature_importance` is the permutation importance (rise in QLIKE when a feature is shuffled) of the selected volatility model over the last three walk-forward blocks, the asset-class columns shuffled together. `returns.note` states the selected model's IC and t-stat, whether it beats the historical mean out of sample, and how Harbour uses the forecasts: it keeps their ranking, sets the tilt from the measured IC (alpha = IC x volatility x score), and then applies Black-Litterman at `VIEW_CONFIDENCE`.

Model selection rule (decided before looking at test results and stated in the report): the selected vol model is the one with the lowest QLIKE over the walk-forward period; the selected return model is the one with the highest IC. The return forecasts then enter the portfolio only as skill-scaled views (`construction.skill_scaled_views`, sized by the measured IC) through Black-Litterman at `VIEW_CONFIDENCE`, so weak return skill cannot dominate the allocation.

Nested selection (used by the backtest, because the rule above picks a model with results from the whole period, which would leak the future into a backtest): at each annual refit date T the models are chosen again with the same rule (lowest QLIKE, highest mean IC) using only out-of-sample predictions dated before T, and only once at least `NESTED_MIN_HISTORY_MONTHS` = 24 months of them exist. Before that the theory-based defaults apply (`NESTED_DEFAULT_MODELS`): `har` for volatility (the standard econometric benchmark) and `hist_mean` for returns (the conservative baseline).

## construction.py (portfolio construction v3: the single source of truth for Harbour weights)

The advisor (a fresh recommendation) and the backtest both call `harbour_construction`, so the backtest tests the portfolio the app recommends. The design has three layers and one rule for the return views. It is **frozen**: nothing below was tuned after the v3 result existed, and whatever the design produces is reported.

**Why v2.** The first design (v1) re-optimised every month with the ML covariance inside both the equilibrium prior and the volatility constraint. In the backtest that produced 25-45% one-way turnover per month (about 2% with the Ledoit-Wolf covariance): month-to-month changes in the forecast covariance flip the corner solution of the max-return-at-target-volatility problem, the classic instability of Markowitz optimisation, and costs ate the returns (Balanced: Sharpe 0.22 against 0.49 without ML). v2 gave each estimate the job it is good at: the slow, shrunk Ledoit-Wolf covariance sets the strategic mix, and the ML volatility forecast, which is genuinely predictive, controls risk.

**Why v3.** The v2 backtest isolated one remaining error: the ML return forecasts entered Black-Litterman at face value (12 x the monthly prediction; mean |view| 5.9% a year against a mean |prior| of 2.0%), although the return model's out-of-sample R^2 versus the historical mean is negative. A 25% blend of such views still moved expected returns by more than the prior itself, so the optimiser kept jumping between corner solutions (31% monthly turnover) and the no-views ablation beat the product. The textbook remedy is to convert forecasts into expected-return tilts in proportion to demonstrated skill, Grinold and Kahn's rule "alpha = IC x volatility x score" (Active Portfolio Management, 2nd ed., 2000). The rule was fixed before any v3 result existed.

```python
VIEW_SCORE_CLIP = 3.0   # a signal more than three standard deviations out is treated as three

@dataclass(frozen=True)
class Construction:
    weights: pd.Series          # final target weights (after the overlay)
    core: pd.Series             # strategic core before the overlay
    prior: pd.Series            # equilibrium excess returns (Ledoit-Wolf)
    posterior: pd.Series        # Black-Litterman excess returns
    core_forecast_vol: float    # sqrt(core' C_risk core): the forecast volatility of the core under the overlay covariance (ML by default)
    scale: float                # overlay scale k in (0, 1]; weights = k x core, plus (1 - k) in OVERLAY_ASSET

def equilibrium_prior(cov: pd.DataFrame) -> pd.Series
    # pi = RISK_AVERSION x cov x REFERENCE_WEIGHTS (excess, annual); the one place the prior is computed
def skill_scaled_views(prior: pd.Series, ret_pred: pd.Series, vol: pd.Series, ic: float) -> pd.Series
    # prior: equilibrium excess returns (annual); ret_pred: monthly excess-return predictions; vol: annual ML vols
    # score_i = 12 * ret_pred_i / vol_i  (predicted Sharpe-like signal)
    # z = cross-sectional z-score of score (population std), clipped to [-3, 3]; all zeros if std == 0
    # alpha_i = max(ic, 0) * vol_i * z_i                     (annual)
    # returns views = prior + alpha; ValueError if ic is not finite or a forecast is missing or a vol is not positive
def harbour_construction(lw_cov, ml_cov, views, confidence, target_vol, overlay_vol_cov=None) -> Construction
def apply_band(target: pd.Series, current: pd.Series, band: float = REBALANCE_BAND) -> tuple[pd.Series, bool]
    # returns (weights to hold afterwards, whether a trade took place): (target, True) if some asset is more than `band` away, else (current, False)
def overlay_scale(core: pd.Series, cov: pd.DataFrame, target_vol: float, cash_asset: str = OVERLAY_ASSET) -> float
```

1. **Return views.** The score is the forecast as a signal, the z-score makes it comparable across assets, and `vol` puts the tilt back into units of return. A forecaster with IC 0.05 moves an asset's expected return by 5% of its volatility per standard deviation of signal, however large its raw forecast looks. Zero or negative skill gives no tilt (views = prior).
   - **Skill (IC).** Backtest: at each rebalance date T, `ic` is the mean monthly cross-sectional Spearman IC of the return model in force, computed only from its out-of-sample predictions dated before T, and only once `NESTED_MIN_HISTORY_MONTHS` (24) months exist (`NestedPredictions.skill`). Before that `ic = 0`, so there are no views until the model has a track record. Live (advisor): `forecast.return_model_ic` of the selected return model, from the walk-forward that selected it, so it always belongs to the model in use and equals that model's `ic_mean` in `model_eval.json`.
2. **Core** (strategic): prior pi = `equilibrium_prior(C_lw)`; posterior = Black-Litterman(pi, C_lw, views, confidence); core = `max_return_for_vol(posterior, C_lw, target_vol)`.
3. **Risk overlay** (ML): core_forecast_vol = sqrt(core' C_ml core) with C_ml = ML vols x Ledoit-Wolf correlation. If core_forecast_vol <= target_vol, k = 1. Otherwise k is the largest value in (0, 1) at which the ML-forecast volatility of the blend k x core + (1 - k) x `OVERLAY_ASSET` (SHY, the cash-like ETF) equals target_vol exactly (a quadratic in k, `construction.overlay_scale`). The shortcut k = target_vol / core_forecast_vol treats SHY as riskless and would leave the blend above the budget, because SHY has small non-zero risk and moves with the core's bonds (in the backtest by 0.03 to 0.11 points of volatility on average and up to 0.5 points for the Conservative profile); it is used only if SHY alone is forecast to be riskier than the budget, when no blend can reach it. The target volatility therefore acts as a **ceiling**: when the model forecasts that risk will exceed the client's budget, the portfolio de-risks; it never levers up. SHY may exceed `MAX_WEIGHT` only through the overlay (the cap applies to the strategic core). `overlay_vol_cov` lets the backtest swap in an EWMA covariance for the ablation.
4. **Rebalancing band** (backtest and live rebalancing; not applied to a fresh recommendation): monthly monitoring; trade to the new target only if some asset is more than `REBALANCE_BAND` = 5 percentage points away from its target, measured against the drifted holdings, otherwise keep the drifted holdings (a common practitioner threshold rule; it trades only when the change matters).

Result on the committed snapshot (2012-03-30 to 2026-10-30), for orientation; the numbers come from `data/cache/backtest.json`. Balanced (`robo_3`): CAGR 5.25%, volatility 9.15%, Sharpe 0.42, max drawdown -21.5%, one-way turnover 22% a month. v2 (`abl_v2`): 4.56%, 0.34, 31%. v1 (`abl_v1`): 3.46%, 0.22, 39%. Without views (`abl_no_views`) the Sharpe is 0.50; equal weight 0.46; 60/40 0.76. The v3 gain over v2 comes from the 24 view-free months of 2012-13; from 2014-03 onwards, with the views active, v3 trails v2. The annual Sharpe ratio has a standard error of about 0.27 over this period, so many gaps are within noise.

## backtest.py

Monthly rebalancing on month-ends from `BACKTEST_START` to the last full month; daily returns between rebalances with weights drifting with prices; cost = `TRANSACTION_COST_BPS`/1e4 x sum |w_target - w_drifted| whenever the portfolio trades. Benchmarks and the ablations without a band trade fully every month; the Harbour strategies apply `construction.apply_band` at each rebalance date, comparing the new target with the DRIFTED holdings (not with the previous target): if no asset is more than `REBALANCE_BAND` away there is no trade and no cost, otherwise the portfolio trades fully to the target. Risk-free from IRX. Everything at rebalance date T uses data <= T; ML forecasts at T come from `forecast.walk_forward_predictions_nested` (models refit every 12 months on rows with t < T, and the model choice made only from out-of-sample results before T), so the backtest carries no model-selection look-ahead. Rebalance dates are the last trading day of each month with a forecast (first 2012-03-30, last 2026-09-30, 175 in all); forecasts and skill are looked up by the calendar month-end label of that day. The test ends on the last trading day of the month after the last forecast (2026-10-30). All optimised strategies share the long-only, `MAX_WEIGHT` constraints. The first purchase is not charged (identical for every strategy), is never subject to the band and is not counted in `avg_turnover`; months without a trade count as zero turnover; cost is charged on the total traded value (buys plus sells), while turnover is one-way, so a rebalance costs 2 x turnover x `TRANSACTION_COST_BPS`/1e4.

```python
snapshot_at(date, prices, macro, predictions, skill) -> Snapshot     # everything a strategy may use at one rebalance date
build_targets(strategies, dates, prices, macro, predictions, skill)  # every strategy's decision at every date
simulate(asset_returns, targets, end, cost_bps, band)                # hold, drift, trade through the band, pay costs
run_backtest(prices, macro, nested, cost_bps) -> Backtest            # nested is a forecast.NestedPredictions
```

`Snapshot` holds `date`, `rf`, `lw_cov` (Ledoit-Wolf over `COV_LOOKBACK_DAYS`), `ml_cov` (ML vols x the Ledoit-Wolf correlation), `ewma_cov` (RiskMetrics EWMA vols, lambda 0.94, squared daily log returns up to T, x the same correlation), `views` (RAW: 12 x the monthly forecast, used by `abl_v1` and `abl_v2`), `ic` (the return model's track record at T, 0 until 24 months), `skilled_views` (prior + alpha from `skill_scaled_views`, used by everything else), `sample_mu` and `sample_cov` (annualised, last `SAMPLE_MEAN_LOOKBACK_MONTHS` monthly returns). `date` must be the last trading day of its month; any other date would pair it with a forecast made from later prices and is refused.

Strategies (key: label; "band" = traded through the 5-point band, "full" = rebalanced fully every month):

| Key | Group | Label | Trading | Overlay fields |
|---|---|---|---|---|
| `equal_weight` | benchmark | Equal weight (1/N) | full | no |
| `sixty_forty` | benchmark | 60/40 (SPY/AGG) | full | no |
| `max_sharpe_sample` | benchmark | Classic Markowitz (sample mean and covariance, max Sharpe) | full | no |
| `min_variance` | benchmark | Minimum variance (Ledoit-Wolf) | full | no |
| `robo_1` ... `robo_5` | robo | Harbour (profile name), v3 at the profile's target volatility | band | yes |
| `abl_v1` | ablation | v1 design: ML covariance, no overlay, no band | full | no |
| `abl_v2` | ablation | v2 design: raw ML views at face value | band | yes |
| `abl_no_overlay` | ablation | No overlay (core only, with band) | band | no |
| `abl_ewma_overlay` | ablation | EWMA overlay instead of ML | band | yes |
| `abl_no_views` | ablation | No return views (confidence 0) | band | yes |
| `abl_no_band` | ablation | No band (rebalance fully every month) | full | yes |
| `abl_conf_100` | ablation | Views at 100% confidence | band | yes |

`robo_1..5` are built by `construction.harbour_construction` at `VIEW_CONFIDENCE` with the skill-scaled views (Ledoit-Wolf covariance over `COV_LOOKBACK_DAYS` for the core, ML volatility x Ledoit-Wolf correlation for the overlay). The ablations run on profile 3 (target 10%) and change one thing at a time, all through `harbour_construction`, so the backtest tests the code the advisor runs:
- `abl_v1`: `harbour_construction(C_ml, C_ml, raw views, ...).core`, the ML covariance in the prior, the posterior and the constraint, no overlay, full monthly rebalancing. It reproduces the recorded v1 results.
- `abl_v2`: raw views at face value, otherwise identical to v3. It reproduces the recorded v2 results.
- `abl_no_overlay`: `.core` only, with the band.
- `abl_ewma_overlay`: `overlay_vol_cov` = RiskMetrics EWMA volatilities x Ledoit-Wolf correlation instead of the ML forecast: does ML beat the simple baseline?
- `abl_no_views`: confidence 0 (equilibrium returns only; overlay and band kept).
- `abl_no_band`: the same targets as `robo_3`, traded fully every month.
- `abl_conf_100`: confidence 1.0 (capped at 0.999 inside Black-Litterman), skill-scaled views.
`abl_v1` and `abl_v2` reproduce the recorded v1 and v2 Balanced results (CAGR 3.46% and 4.56%, volatility 10.08% and 9.26%, Sharpe 0.22 and 0.34); the tests check this as a continuity guarantee.

`python -m robo.backtest` writes `data/cache/backtest.json` (floats rounded to 6 decimals):
```json
{"generated_at_utc": "...", "start": "YYYY-MM-DD", "end": "YYYY-MM-DD", "cost_bps": 10, "view_confidence": 0.25, "rebalance_band": 0.05,
 "dates": ["weekly dates (last trading day of each week, plus the first and last day of the test) shared by all series"],
 "strategies": [{"key": "robo_3", "label": "Harbour Balanced", "group": "benchmark"|"robo"|"ablation", "target_vol": 0.10 | null,
   "description": "one sentence", "overlay_share": 0.19, "avg_scale": 0.97,
   "metrics": {"cagr": 0, "volatility": 0, "sharpe": 0, "sortino": 0, "max_drawdown": 0, "calmar": 0, "var_95": 0, "cvar_95": 0,
               "avg_turnover": 0, "total_return": 0, "best_month": 0, "worst_month": 0},
   "equity": [growth of 1.0, aligned to dates], "drawdown": [aligned to dates, <= 0],
   "weights_last": {"SPY": 0.2}}],
 "risk_targeting": [{"level": 1, "name": "Conservative", "target_vol": 0.04, "realized_vol": 0.0, "ratio": 0.0}],
 "model_selection": [{"from": "2012-03-31", "vol": "har", "ret": "hist_mean"}],
 "view_skill": [{"from": "2012-03-31", "ic": 0.0}]}
```
- `description`: one sentence on what the strategy holds, on every strategy.
- `overlay_share` (fraction of rebalance dates on which the overlay de-risked, k < 1) and `avg_scale` (mean k) appear only on strategies that have a risk overlay: `robo_1..5`, `abl_v2`, `abl_ewma_overlay`, `abl_no_views`, `abl_no_band`, `abl_conf_100`. Not on benchmarks, `abl_v1` or `abl_no_overlay`.
- `rebalance_band`: the band used by the banded strategies (0.05).
- `model_selection`: the nested selection path, the volatility and return model in force from each annual refit date (month-end label) onwards.
- `view_skill`: one entry per monthly rebalance date (175), `from` the month-end label as in `model_selection`, `ic` the track record that sized the views at that date. It is 0 for the first 24 months, so the first views appear at the 2014-03-31 rebalance.
- `weights_last` lists all 14 tickers (zero weights included) and is the target at the last rebalance (the recommendation, which may differ from the drifted holdings of a banded strategy).
- `risk_targeting`: realised volatility of `robo_1..5` against each profile's target; `ratio` = realised / target.
- Ratios whose denominator is zero (no risk, no drawdown) are reported as 0.

Metric definitions: CAGR geometric; volatility = daily std x sqrt(252); Sharpe = mean daily excess return / daily std x sqrt(252); Sortino uses downside deviation of daily excess returns; max drawdown negative fraction; Calmar = CAGR / |max DD|; VaR/CVaR 95% = historical, daily, reported as positive loss fractions; avg_turnover = mean one-way turnover per rebalance date (zero in months without a trade).

## advisor.py

```python
def build_portfolio(level: int | None = None, target_vol: float | None = None, amount: float = 100_000,
                    view_confidence: float = VIEW_CONFIDENCE) -> dict   # the /api/portfolio payload
def market_overview() -> dict                                            # the /api/market payload
def invalidate_cache() -> None                                           # after a data refresh
def warm_up() -> None                                                    # fit the models now (the API does this in a background thread at start-up)
def data_last_date() -> str                                              # "YYYY-MM-DD"
def record_profile(answers, result) -> dict                              # append a profile event to the audit log; the record carries "profile_id"
def record_advice(portfolio, profile_id=None) -> dict                    # append an advice event
def read_audit(limit=20) -> list[dict]                                   # newest first
class DataUnavailable(RuntimeError)                                      # missing or unreadable snapshot (API: 503)
class InvalidRequest(ValueError)                                         # input outside the allowed ranges (API: 422)
```
Limits: `level` 1 to 5; `target_vol` 2% to 25% a year (`MIN_TARGET_VOL`, `MAX_TARGET_VOL`); `amount` 1,000 to 100,000,000; `view_confidence` 0 to 1. A level gives that profile's target unless `target_vol` overrides it; with only a `target_vol` the nearest standard profile supplies `level` and the portfolio is named "Custom target".

Uses the latest snapshot date as `asof`. Caches the loaded data and the fitted models and forecast in memory against the date of the latest data (the first call may take several seconds; later calls must be < 1 s). Steps: forecast with the selected models; Ledoit-Wolf covariance of the last `COV_LOOKBACK_DAYS` days; views = `skill_scaled_views(equilibrium_prior(C_lw), raw forecast / 12, ML vols, ic)` with the live `ic` = `forecast.return_model_ic` of the selected return model; weights from `construction.harbour_construction` (same code as the backtest; no band for a fresh recommendation); weights rounded to 6 decimals by the largest-remainder method so they still sum to exactly 1.

## API (FastAPI, `robo.api:app`, run `uvicorn robo.api:app --port 8000` or `python -m robo.api`)

All JSON, snake_case, strict (NaN and infinity are sent as null). Errors: 422 for validation (Pydantic, or `{"detail": "..."}` from `InvalidRequest` and from `score_answers`), 503 with `{"detail": "..."}` if data is missing or the audit log cannot be written (then no profile or advice is issued). CORS allows `http://localhost:5173` and `http://127.0.0.1:5173`. If `frontend/dist` exists, it is served at `/` (SPA fallback to index.html; unknown `/api` paths and missing files get a plain 404), so one process can run the whole demo. Interactive docs at `/api/docs`.

| Method | Path | Body / query | Response |
|---|---|---|---|
| GET | `/api/health` | | `{"status": "ok", "version": "3.0.0", "data_last_date": "2026-11-20"}` (`version` is `MODEL_VERSION`) |
| GET | `/api/universe` | | `{"assets": [{"ticker","name","asset_class","description"}]}` |
| GET | `/api/questionnaire` | | `{"questions": [{"id","text","help","dimension","options":[{"value","label"}]}], "profiles": [profile]}` |
| POST | `/api/profile` | `{"answers": {"age": 2, ...}}` (whole-number values) | risk_profile result (above) plus `"profile_id": "uuid4"` |
| POST | `/api/portfolio` | `{"level": 3, "amount": 100000, "target_vol": null, "view_confidence": 0.25, "profile_id": null}`; `level` or `target_vol` is required; `profile_id` is a UUID or null | portfolio (below) |
| GET | `/api/backtest` | | `data/cache/backtest.json` |
| GET | `/api/model` | | `data/cache/model_eval.json` |
| GET | `/api/market` | | market overview (below) |
| POST | `/api/refresh` | | `{"ok": true, "meta": {...}}` or `{"ok": false, "error": "...", "meta": {...existing}}` (also `ok: false` if a refresh is already running); on success the caches are dropped and the models refit in the background |
| GET | `/api/audit` | `?limit=20` (1 to 200) | `{"records": [profile or advice records, newest first]}` |

Audit log (record keeping for suitability; see docs/REGULATORY.md): `data/cache/advice_log.jsonl`, one JSON line per event, append-only, never edited by the application, excluded from version control because it holds clients' answers. Every successful `/api/profile` call appends
`{"event": "profile", "profile_id", "timestamp_utc", "answers", "result": {level, capacity, willingness, binding, caps_applied, warnings}}`
and every successful `/api/portfolio` call appends
`{"event": "advice", "advice_id", "profile_id" (or null when a profile was picked manually), "timestamp_utc", "level", "target_vol", "amount", "view_confidence", "method_default": bool, "weights": {ticker: weight}, "overlay_scale", "model_version", "data_asof"}`.
`method_default` is false if the caller changed `view_confidence` or `target_vol` from the firm defaults, or asked for a custom target. `/api/audit` returns both kinds, newest first, and skips lines that are not valid JSON objects.

Portfolio payload:
```json
{"advice_id": "uuid4", "timestamp_utc": "2026-11-22T06:00:00Z", "asof": "2026-11-20", "level": 3, "profile_name": "Balanced", "target_vol": 0.10, "amount": 100000,
 "expected_return": 0.061, "volatility": 0.099, "sharpe": 0.42, "risk_free": 0.041,
 "holdings": [{"ticker","name","asset_class","weight","core_weight","amount","prior_return","ml_alpha","ml_view","posterior_return","ml_vol","hist_vol","risk_contribution"}],
 "by_class": [{"asset_class": "Equity", "weight": 0.45}],
 "frontier": [{"volatility": 0.04, "return": 0.05}],
 "profile_points": [{"level": 1, "name": "Conservative", "volatility": 0.04, "return": 0.05}],
 "asset_points": [{"ticker": "SPY", "volatility": 0.17, "return": 0.08}],
 "projection": {"years": [0,1,...,10], "p5": [], "p25": [], "p50": [], "p75": [], "p95": []},
 "overlay": {"core_forecast_vol": 0.12, "scale": 0.83, "applied": true, "into": "SHY",
             "explanation": "The model forecasts 12.0% volatility for the core mix, above your 10.0% budget, so 17.0% of the portfolio is moved into short-term Treasuries (SHY)."},
 "method": {"covariance": "Strategic core: Ledoit-Wolf (3y). Risk overlay: ML volatility x Ledoit-Wolf correlation",
            "expected_returns": "Black-Litterman: equilibrium prior + skill-scaled ML views (alpha = IC x volatility x score)",
            "view_confidence": 0.25, "view_skill_ic": 0.081, "tau": 0.05, "risk_aversion": 2.5, "max_weight": 0.35,
            "rebalance_band": 0.05, "model_version": "3.0.0"}}
```
Holdings: `weight` is the final weight and `core_weight` the weight before the overlay; `prior_return` is the equilibrium return; `ml_alpha` is the skill-scaled tilt (annual, relative to the prior: IC x volatility x score, zero when the model has shown no skill); `ml_view` is the total-return view handed to Black-Litterman (rf + prior + alpha); `posterior_return` is the blend the core was built from; `ml_vol` is the ML volatility forecast and `hist_vol` the trailing one-year realised volatility; `risk_contribution` is the share of the final portfolio's forecast variance (ML covariance). `holdings` lists all 14 assets sorted by weight descending. `method.view_skill_ic` is the IC that sized the views.

`overlay`: `scale` is the share of the core kept (1 = no de-risking), `applied` is `scale < 1`, `into` is `OVERLAY_ASSET`. When not applied, `explanation` reads "The model forecasts X% volatility for the core mix, within your Y% budget, so no risk overlay is needed."

`volatility` is the ML-forecast volatility of the final weights; `frontier`, `profile_points` and `asset_points` are computed with the Ledoit-Wolf covariance and posterior returns (the strategic view), so a portfolio that holds part of the core in SHY can sit below the frontier. Returns in `holdings`, `frontier`, `profile_points`, `asset_points` and `expected_return` are total (rf added). Projection: Monte Carlo with monthly lognormal steps from the portfolio's expected return and volatility, `PROJECTION_PATHS` paths, seeded; values in currency, starting at `amount`.

Market payload:
```json
{"asof": "2026-11-20", "meta": {"source","fetched_at_utc","first_date","last_date"},
 "macro": {"risk_free": 0.041, "ten_year": 0.049, "vix": 35.9},
 "assets": [{"ticker","name","asset_class","last_price","ret_1m","ret_1y","vol_1y","max_drawdown_1y"}],
 "history": {"dates": ["weekly, last 5 years"], "series": {"SPY": [rebased to 100 at the first date]}},
 "correlation": {"tickers": [], "matrix": [[]]}}
```
`correlation` uses the last 252 daily returns.

## Frontend

Vite + React 19 + TypeScript, in `frontend/`. Dev server on 5173 proxies `/api` to `http://127.0.0.1:8000`. `npm run build` (`tsc -b && vite build`) outputs `frontend/dist`, which FastAPI serves; `npm run typecheck` checks types only. Routing is by URL hash. Design follows the `minimalist-ui` skill: warm monochrome, editorial serif headings, hairline borders, no gradients, no emoji, no cliche copy. Views: Profile (questionnaire), Portfolio, Backtest, Market, Model, Disclosures. The six navigation links sit on one line from 385px width upward and in two rows of three below it, so the navigation does not scroll sideways at 360px.

- `frontend/src/api/types.ts` declares every payload. Fields the server always sends are required (`Holding.core_weight` and `ml_alpha`, `MethodNotes.view_skill_ic` and `rebalance_band`, `PortfolioResponse.overlay` and `timestamp_utc`, `Strategy.description`, `BacktestResponse.rebalance_band`, `model_selection`, `view_skill`); `overlay_share` and `avg_scale` are optional because only strategies with an overlay have them.
- Profile: the `profile_id` of the saved result is sent with `/api/portfolio` (not when a demonstration level is used), and the client's response cache is keyed on it.
- Portfolio: a risk overlay panel (`overlay.explanation`, `scale`, forecast volatility against the budget); core against final weight columns; prior, ML tilt (`ml_alpha`) and posterior, with a sentence on `method.view_skill_ic`; a frontier caption computed from the frontier and the portfolio point. The view-confidence control is labelled as a sensitivity analysis ("the recommendation uses 25%"), offers 0, 25, 50 and 100 per cent, and any value other than 25% shows "This is not Harbour's recommendation; it is recorded as a non-standard run."
- Backtest: every strategy's `description` with `overlay_share` and `avg_scale`; the rebalancing band; the design story v1 to v2 to v3 (`abl_v1`, `abl_v2`, `robo_3`) with sentences computed from the metrics; a split of v2 against v3 at the first rebalance with a positive IC (before it v3 holds no views, so any difference there is not due to the skill-scaled views); the one-ingredient-at-a-time ablations; and the `view_skill` path as a chart.
- Model: the evaluation tables and charts, and the "What this means" callout from `returns.note`.
- Disclosures: written from `docs/REGULATORY.md` (licensing, suitability, the audit log, KYC and AML checks not performed, fully automated operation, rebalancing, model limits, past performance, data source and licence limits, contact).

## Tests and tooling

- `pytest.ini`: `testpaths = backend/tests`, `pythonpath = backend`, `-q`, and the marker `e2e`. Run `.venv/Scripts/python.exe -m pytest` from the repo root.
- `backend/tests/test_e2e.py`: contract tests (every API payload read as its `types.ts` interface through `ts_contract.py`) run with the normal suite. Browser tests marked `e2e` start the real server on a free port with a temporary audit log, answer the questionnaire in Chromium, open every view, check deep links and a 390px layout, and fail on any console error or failed request. They run only with `HARBOUR_E2E=1`, Playwright and Chromium installed (`playwright` is in `requirements.txt`; then `python -m playwright install chromium`) and `frontend/dist` built.
- `scripts/screenshots.py` takes the pictures in `docs/screenshots/` from the running app.
- `analysis/build_notebooks.py` builds and executes the notebooks from `analysis/notebook_src/*.py` and writes the figures to `docs/figures/`; every number in the prose is computed in the notebook and checked against `data/cache/*.json`. `analysis/README.md` lists what each figure shows.

## Change log

- 2026-11-21: initial spec.
- 2026-11-21: `BACKTEST_START` moved to 2012-03-31, the first out-of-sample ML forecast (features need a 252-day warm-up, then `MIN_TRAIN_MONTHS`). Panel dates are calendar month-end labels (may fall on a weekend); look predictions up with an as-of rule, never exact trading-day keys. `risk_profile.profile_for_level(level)` added. `forecast.fit_models` accepts `selected={"vol","ret"}` to skip re-selection. The backtest selects models with nested walk-forward selection (only out-of-sample results dated before each refit), so it carries no model-selection look-ahead.
- 2026-11-21: portfolio construction v2 (`construction.py`: Ledoit-Wolf strategic core + ML volatility overlay + 5-point rebalancing band) after the v1 backtest showed 25-45% monthly turnover; v1 kept as ablation `abl_v1`. New config `REBALANCE_BAND`, `OVERLAY_ASSET`. Portfolio payload gains `overlay` and `holdings[].core_weight`; `/api/profile` returns `profile_id`; audit log records profile events and method deviations.
- 2026-11-21: `forecast.walk_forward_predictions_nested` added (nested model selection with theory-based defaults until 24 months of out-of-sample history exist); `backtest.json` gains `model_selection` (the selection path, `[{"from", "vol", "ret"}]`) and the backtest uses the nested predictions instead of `walk_forward_predictions`. Backtest conventions written into the spec: rebalance on the last trading day of the month, forecasts looked up by calendar month-end label, weekly dates are last trading days of the week, first purchase not charged, turnover one-way.
- 2026-11-21: `construction.py` implemented. The overlay scale solves the blend's forecast volatility exactly (`overlay_scale`) instead of using the riskless-cash shortcut, so the budget is a true ceiling; `abl_*` ablations replaced (`abl_v1`, `abl_no_overlay`, `abl_ewma_overlay`, `abl_no_views`, `abl_no_band`, `abl_conf_100`); `backtest.json` gains top-level `rebalance_band` and per-strategy `description`, `overlay_share`, `avg_scale`; the band is part of the simulation (`simulate(..., band)`), measured against drifted holdings.
- 2026-11-22: v3 amendment (skill-scaled views, alpha = IC x vol x score; no views before 24 months of out-of-sample track record). Design frozen after v3.
- 2026-11-22: v3 implemented as specified; the design is frozen and nothing else was tuned (band, confidence, overlay and profile targets unchanged). Interface additions: `construction.skill_scaled_views` and `construction.equilibrium_prior(cov)` (the one place the Ledoit-Wolf equilibrium prior is computed, used by `harbour_construction` and by every caller that builds views; clip constant `VIEW_SCORE_CLIP = 3`). `forecast.NestedPredictions` gains `.skill`, a Series indexed by month-end label holding the mean rank IC of the return model in force at that label over its out-of-sample forecasts dated strictly before it (0 until `NESTED_MIN_HISTORY_MONTHS` such months exist), built with the new `forecast.known_ic`; `forecast.return_model_ic(panel, asof, key)` gives the live counterpart. Model selection and predictions are unchanged. Backtest: `snapshot_at(date, prices, macro, predictions, skill)` and `build_targets(..., skill)`; the snapshot keeps the raw `views` (12 x the monthly forecast, used by `abl_v1` and `abl_v2`) and adds `ic` and `skilled_views` (prior + alpha, used by everything else); new ablation `abl_v2` (raw views at face value, otherwise identical to v3; strategy order `abl_v1`, `abl_v2`, `abl_no_overlay`, `abl_ewma_overlay`, `abl_no_views`, `abl_no_band`, `abl_conf_100`; `abl_v2` carries `overlay_share` and `avg_scale`). `abl_v1` and `abl_v2` reproduce the recorded v1 and v2 Balanced results (CAGR 3.46% and 4.56%, volatility 10.08% and 9.26%, Sharpe 0.22 and 0.34), which the tests check as a continuity guarantee. `backtest.json` gains the top-level `"view_skill": [{"from": "YYYY-MM-DD", "ic": 0.0}]`, one entry per monthly rebalance date (`from` is the month-end label, as in `model_selection`) giving the IC that sized the views at that date (0 for the first 24 months, so the first views appear at the 2014-03-31 rebalance). Advisor: the live IC is `forecast.return_model_ic` on the walk-forward that selected the return model, so it always belongs to the model in use and equals the `ic_mean` of `model_eval.json` for it (a stored file could be older than a refreshed snapshot); `holdings[].ml_alpha` = views - prior, `ml_view` = rf + prior + alpha, `method.view_skill_ic` and the new `method.expected_returns` text; the audit log and the rest of the payload are unchanged. `frontend/src/api/types.ts` declares `ml_alpha`, `view_skill_ic`, `view_skill` and the backtest fields `description`, `overlay_share`, `avg_scale`, `rebalance_band`. Result on the committed snapshot: Balanced CAGR 5.25%, Sharpe 0.42, turnover 22%, against v2 4.56%, 0.34, 31% and v1 3.46%, 0.22, 39%; v3 still trails the no-views ablation (Sharpe 0.50) and the 60/40 benchmark (0.76), and its gain over v2 comes entirely from the 24 view-free months of 2012-13 (from 2014-03 onwards, with the views active, v3 trails v2: Sharpe 0.34 against 0.44).
- 2026-11-22: integration pass; no change to the API or to `backtest.json`. **Front end.** `types.ts` declares as required every field the server always sends; Backtest view: the old ablation keys (`abl_no_ml`, `abl_vol_only`, `abl_conf_50`) are replaced by the current ones, and the page shows each strategy's `description`, `overlay_share` and `avg_scale`, the rebalancing band, the design story version 1 to 2 to 3, a split of version 2 against version 3 at the first rebalance with a positive IC, the one-ingredient-at-a-time ablations and the `view_skill` path as a chart. Portfolio view: a risk overlay panel, core against final weight columns, prior, ML tilt and posterior with one sentence on `method.view_skill_ic`, and a frontier caption. `profile_id` from the saved profile result is sent with `/api/portfolio`, and the client's response cache is keyed on it. The view-confidence control is a sensitivity analysis with 0, 25, 50 and 100 per cent and a notice for non-standard values. The Disclosures page is rewritten from `docs/REGULATORY.md`. **Tests and tooling.** `backend/tests/test_e2e.py` (contract tests in the normal suite, browser tests marked `e2e`), the `e2e` marker in `pytest.ini`, `scripts/screenshots.py`, `scripts/demo.sh` and `scripts/demo.ps1`. `/api/health` returns `MODEL_VERSION` (3.0.0).
- 2026-11-22: consistency pass. The body above was rewritten to match the code (it still described v1 to v2 in places): construction v3 in one section, the full strategy table with `abl_v1` and `abl_v2`, `backtest.json` with `view_skill` and the per-strategy fields, the portfolio payload with `timestamp_utc`, `ml_alpha` and `method.view_skill_ic`, the audit events, `/api/health` version 3.0.0, `NestedPredictions.skill`, `known_ic`, `return_model_ic`, `fit_models(selected=)`, `dm_t_vs_naive` in `model_eval.json`, the request limits and CORS origins. New public accessor `forecast.walk_forward_candidates` (every candidate's out-of-sample predictions, a copy of the cached walk-forward; the evaluation notebook uses it instead of the private `_walk_forward`; no behaviour change). The `returns.note` in `model_eval.json` now describes v3 (views sized by the measured IC, then Black-Litterman at 25%); `model_eval.json` was rebuilt and every number is unchanged. `playwright` added to `requirements.txt`. At widths under 385px the navigation shows two rows of three links instead of scrolling sideways.
