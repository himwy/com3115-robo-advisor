# Harbour architecture

This document explains how Harbour is put together and why. For exact function signatures and JSON shapes, `SPEC.md` is the contract. For the numbers, see the notebooks in `analysis/`. The version described here is model version 3.0.0 (design frozen).

## 1. System components

The app is one Python process. FastAPI serves both the JSON API and the built React front end, so a demo needs a single command. All the finance and machine-learning code lives in the `robo` package and has no knowledge of HTTP. The API is a thin layer that validates input, calls the advisor, and writes the audit record.

```mermaid
flowchart LR
    subgraph Browser
        SPA["React single-page app<br/>6 views, hash routing<br/>localStorage for the saved profile"]
    end

    subgraph Server["One Python process: python -m robo.api"]
        API["api.py<br/>FastAPI, Pydantic validation,<br/>serves frontend/dist"]
        ADV["advisor.py<br/>recommendation service,<br/>model cache, audit log"]
        CON["construction.py<br/>core + overlay + band"]
        OPT["optimizer.py<br/>Ledoit-Wolf, Black-Litterman,<br/>constrained optimisation"]
        FOR["forecast.py<br/>ML volatility and return models"]
        RP["risk_profile.py<br/>questionnaire and scoring"]
        DAT["data.py<br/>snapshot loaders, refresh"]
    end

    subgraph Offline["Offline scripts (same package)"]
        BT["backtest.py<br/>python -m robo.backtest"]
        FE["forecast.py main<br/>python -m robo.forecast"]
        NB["analysis/build_notebooks.py"]
    end

    subgraph Files["Files on disk"]
        CSV[("data/prices.csv<br/>macro.csv, meta.json")]
        BJ[("data/cache/backtest.json")]
        MJ[("data/cache/model_eval.json")]
        AUD[("data/cache/advice_log.jsonl")]
    end

    YF["Yahoo Finance<br/>via yfinance"]

    SPA -- "JSON over HTTP /api/*" --> API
    API --> ADV
    API --> RP
    ADV --> CON
    ADV --> FOR
    ADV --> OPT
    ADV --> DAT
    CON --> OPT
    FOR --> DAT
    DAT --> CSV
    DAT -. "only on refresh" .-> YF
    ADV -- "append" --> AUD
    API -- "serve as stored" --> BJ
    API -- "serve as stored" --> MJ
    BT --> CON
    BT --> FOR
    BT --> BJ
    FE --> FOR
    FE --> MJ
    NB --> BT
    NB --> FOR
    NB -. "asserts equal" .-> BJ
    NB -. "asserts equal" .-> MJ
```

Two kinds of results reach the screen:

- **Live results** (profile, portfolio, market) are computed per request from the data snapshot. The slow part, fitting the models, happens once per snapshot and is cached.
- **Stored results** (backtest, model evaluation) are computed offline by `python -m robo.backtest` and `python -m robo.forecast`, committed as JSON, and served unchanged. The Backtest and Model pages therefore show exactly what the notebooks analyse, and they load in milliseconds.

## 2. Request flow: POST /api/portfolio

```mermaid
sequenceDiagram
    autonumber
    participant UI as Browser
    participant API as api.py
    participant ADV as advisor.py
    participant ST as Model state cache
    participant CON as construction.py
    participant LOG as advice_log.jsonl

    UI->>API: POST /api/portfolio {level, amount, view_confidence, profile_id}
    API->>API: Pydantic checks types and ranges (422 if invalid)
    API->>ADV: build_portfolio(level, target_vol, amount, view_confidence)
    ADV->>ADV: validate request, resolve profile and volatility target
    ADV->>ST: _state() under the state lock
    alt snapshot unchanged and state cached
        ST-->>ADV: cached forecast, Ledoit-Wolf and ML covariances, skill IC
    else first call after start-up or after a data refresh
        ST->>ST: load snapshot, build_panel, fit_models, forecast, return_model_ic
        ST->>ST: Ledoit-Wolf covariance, then ML vols x LW correlation
        ST-->>ADV: new state (about 10 to 15 s, once)
    end
    ADV->>ADV: skill_scaled_views(prior, ret_pred, ml_vol, ic)
    ADV->>CON: harbour_construction(lw_cov, ml_cov, views, confidence, target)
    CON->>CON: prior, Black-Litterman, max_return_for_vol, overlay_scale
    CON-->>ADV: Construction(weights, core, posterior, scale, core_forecast_vol)
    ADV->>ADV: round weights, stats, holdings, frontier, projection, overlay, method
    ADV-->>API: payload
    API->>LOG: record_advice(payload, profile_id)
    alt log cannot be written
        API-->>UI: 503, no recommendation issued
    else written
        API-->>UI: 200 payload with advice_id
    end
```

Points worth knowing:

- Steps 7 to 9 run only on a cache miss. After that a request takes about 0.2 seconds, because the work left is one constrained optimisation, a frontier of 40 points and a 5,000-path Monte Carlo projection.
- The server starts the model fit in a background thread at launch (the FastAPI lifespan hook), so it accepts requests at once. A portfolio request that arrives during the fit waits for the same single fit instead of starting a second one.
- The audit record is written before the response is returned. If it cannot be written, the client gets a 503 and no recommendation. `POST /api/profile` follows the same rule.

## 3. Machine-learning and backtest pipeline

The pipeline has one rule that everything else depends on: anything computed as of date T uses only data with a date at or before T, and a model used to predict month T is trained only on rows whose target month had finished by T.

```mermaid
flowchart TD
    P["Daily prices and macro series<br/>14 ETFs, IRX, TNX, VIX, 2006-2026"] --> PAN["build_panel<br/>one row per month-end and ticker<br/>trailing features plus next-month targets"]

    PAN --> WF["Expanding-window walk-forward<br/>first forecast after 60 months,<br/>refit every 12 months,<br/>train only on rows with t before T"]

    WF --> CAND["Candidates scored out of sample<br/>6 volatility models, 3 return models<br/>QLIKE, RMSE, R-squared, IC, hit rate"]

    CAND --> WHOLE["Whole-period selection<br/>lowest QLIKE, highest IC<br/>used for the live app and model_eval.json"]
    CAND --> NEST["Nested selection<br/>re-apply the same rule at each refit T<br/>using only results dated before T<br/>defaults har and hist_mean for the first 24 months"]

    WHOLE --> MJ[("model_eval.json<br/>Model page")]
    WHOLE --> LIVE["Live forecast at the last data date<br/>ML vol, raw return views, skill IC"]
    LIVE --> ADV["advisor.build_portfolio"]

    NEST --> PRED["Predictions strictly out of sample<br/>vol_pred, ret_pred per month-end"]
    NEST --> SKILL["IC track record per rebalance date<br/>mean rank IC of the model in force,<br/>from results before that date<br/>zero for the first 24 months"]

    PRED --> SNAP["snapshot_at(T)<br/>cut prices and macro at T<br/>Ledoit-Wolf covariance, 756 days<br/>ML covariance = ML vol x LW correlation<br/>skill-scaled views"]
    SKILL --> SNAP

    SNAP --> HC["harbour_construction<br/>the same function the advisor calls"]
    HC --> BAND["apply_band against drifted holdings<br/>trade fully only if some asset is more than 5 points off"]
    BAND --> SIM["simulate<br/>weights drift with prices,<br/>cost 10 bps per unit traded"]
    SIM --> MET["12 performance measures<br/>risk targeting, ablations, IC path"]
    MET --> BJ[("backtest.json<br/>Backtest page")]
```

Why there are two selection results. `model_eval.json` follows the stated rule over the whole 2012-2026 period (ridge for volatility, gradient boosting for returns), which is the honest way to describe each model's accuracy. A backtest that used that choice would use knowledge from later years at earlier dates. So the backtest picks the models again at each annual refit from earlier results only. That path is har and hist_mean in 2012 and 2013, ewma and hgb in 2014 to 2016, and ridge and hgb from 2017. It costs 0.0011 in QLIKE against choosing with hindsight. The live app also selects using only results that had ended by the snapshot date.

The walk-forward timeline for one refit:

```mermaid
flowchart LR
    A["Rows with t before T<br/>targets ended by T<br/>TRAIN"] --> B["Refit at T"]
    B --> C["Predict the next 12 month-ends<br/>TEST, never seen in training"]
    C --> D["Next refit at T plus 12 months<br/>training window expands"]
```

## 4. How a portfolio is built

`construction.harbour_construction` is the only place Harbour weights are computed. The advisor and the backtest both call it.

```mermaid
flowchart TD
    LW["Ledoit-Wolf covariance<br/>3 years of daily returns"] --> PRI["Equilibrium prior<br/>pi = 2.5 x covariance x reference weights"]
    PRI --> SKV["Skill-scaled views<br/>alpha = max(IC, 0) x vol x z-score of forecast<br/>z clipped to plus or minus 3"]
    SKV --> BL["Black-Litterman<br/>confidence 25%, tau 0.05"]
    PRI --> BL
    BL --> CORE["Strategic core<br/>max expected return subject to<br/>volatility at most the budget,<br/>long only, 35% cap per ETF"]
    LW --> CORE
    MLV["ML volatility forecast<br/>x Ledoit-Wolf correlation"] --> CHK["Forecast volatility of the core<br/>against the budget"]
    CORE --> CHK
    CHK -- "at or below budget" --> OUT1["Final weights = core"]
    CHK -- "above budget" --> OV["Overlay scale k solves the blend's<br/>forecast volatility = budget exactly<br/>weights = k x core + (1 - k) in SHY"]
    OV --> OUT2["Final weights<br/>SHY may exceed 35% only here"]
```

## 5. Module responsibilities

All modules are in `backend/robo/`. Each can be run or tested on its own. Functions starting with an underscore are private and not listed.

| Module | Responsibility | Public functions and classes |
|---|---|---|
| `config.py` | The one place for the ETF universe (14 tickers with asset class), file paths, annualisation, and every constant: 35% cap, 10 bps cost, reference weights, risk aversion 2.5, tau 0.05, view confidence 0.25, 756-day covariance window, 60-month minimum training, 12-month refit, 5-point band, SHY as overlay asset, model version | `UNIVERSE`, `TICKERS`, `ASSET_BY_TICKER`, `Asset`, constants such as `MAX_WEIGHT`, `VIEW_CONFIDENCE`, `REBALANCE_BAND`, `MODEL_VERSION` |
| `data.py` | Download from Yahoo Finance and cache as CSV. Load prices and macro series. Standard transforms | `refresh_snapshot`, `load_prices`, `load_macro`, `load_meta`, `daily_returns`, `daily_log_returns`, `monthly_returns`, `risk_free_daily`, `risk_free_annual_latest` |
| `risk_profile.py` | The nine-question suitability form and its scoring: capacity and willingness scaled to 0-100, lower level binds, three hard caps, two warnings, plain-English reasons. No machine learning, fully deterministic | `QUESTIONS`, `PROFILES`, `score_answers`, `profile_for_level` |
| `optimizer.py` | Covariance estimators, Black-Litterman, and constrained optimisation with SLSQP. Falls back to minimum variance (then equal weight) with a warning rather than ever returning NaN | `sample_cov`, `ledoit_wolf_cov`, `cov_from_vol_and_corr`, `portfolio_stats`, `risk_contributions`, `min_variance`, `max_sharpe`, `max_return_for_vol`, `efficient_frontier`, `implied_equilibrium_returns`, `black_litterman` |
| `forecast.py` | The supervised-learning problem: feature panel, six volatility and three return candidates, walk-forward evaluation, selection rule, nested selection, IC track record, and the live forecast. One feature code path serves training and serving | `build_panel`, `features_asof`, `walk_forward_predictions`, `walk_forward_predictions_nested` (returns `NestedPredictions`), `walk_forward_candidates`, `walk_forward_evaluate`, `select_models`, `known_ic`, `fit_models`, `return_model_ic`, `forecast`, `qlike_loss`, `volatility_metrics`, `return_metrics`. `python -m robo.forecast` writes `model_eval.json` |
| `construction.py` | The single source of truth for Harbour weights: equilibrium prior, skill-scaled views, core, overlay scale, rebalancing band | `Construction`, `equilibrium_prior`, `skill_scaled_views`, `harbour_construction`, `overlay_scale`, `apply_band` |
| `backtest.py` | Walk-forward simulation of 16 strategies: look-ahead-safe snapshots, strategy rules, drifting weights, costs, band, 12 metrics, risk-targeting table. `python -m robo.backtest` writes `backtest.json` | `snapshot_at`, `ewma_volatility`, `build_strategies`, `checked_weights`, `last_trading_days`, `backtest_window`, `build_targets`, `simulate`, `equity_curve`, `drawdown_curve`, `performance_metrics`, `weekly_dates`, `run_backtest`, `build_payload` |
| `advisor.py` | Turns a request into the `/api/portfolio` payload and the market overview. Owns the in-memory model cache and the audit log | `build_portfolio`, `market_overview`, `invalidate_cache`, `warm_up`, `data_last_date`, `public_meta`, `record_profile`, `record_advice`, `read_audit`, `json_safe`, `DataUnavailable`, `InvalidRequest` |
| `api.py` | HTTP layer: validation, error mapping (422, 503), CORS, strict JSON, audit writes, background warm-up, serving `frontend/dist` with a single-page-app fallback | `create_app`, `app`, `main`; endpoints below |

API endpoints (all under `/api`):

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, model version, last data date |
| GET | `/universe` | The 14 ETFs |
| GET | `/questionnaire` | Questions (scoring points stay on the server) and the five profiles |
| POST | `/profile` | Score answers, write a profile record, return the result and a `profile_id` |
| POST | `/portfolio` | Build and return a portfolio, write an advice record |
| GET | `/backtest`, `/model` | Stored results, served as they are |
| GET | `/market` | Latest prices, returns, correlations and macro backdrop |
| POST | `/refresh` | Download fresh data. On failure the old snapshot is kept and the error is reported |
| GET | `/audit` | Latest audit records, newest first |

Front end (`frontend/src/`): `views/` has one file per page (Profile, Portfolio, Backtest, Market, Model, Disclosures), `charts/` has hand-built SVG charts with hover and keyboard readouts, `api/types.ts` mirrors the server payloads, and `api/client.ts` is the only code that calls `fetch`. Routing uses the URL hash. The saved profile uses `localStorage`, with every access wrapped so the app still works if storage is blocked.

## 6. Data contracts

`SPEC.md` is the interface contract, with a change log. Its main conventions:

- Returns and covariances passed between modules are annualised `pandas` objects indexed by ticker in `config.TICKERS` order. Black-Litterman works in excess returns.
- Weights are non-negative, sum to 1 within 1e-6, and each is at most 35%, except that SHY may exceed 35% through the overlay.
- Panel dates are calendar month-end labels. Predictions are looked up by the month-end label of the rebalance day, never by exact trading-day keys.
- Every random number uses seed 42. Two runs of `python -m robo.backtest` give identical JSON apart from the timestamp.
- JSON is strict: non-finite numbers are sent as `null`, never `NaN`.

Where to look in `SPEC.md`: the questionnaire and `/api/profile` result (section `risk_profile.py`), the optimiser signatures, the `model_eval.json` shape (section `forecast.py`), the `backtest.json` shape and strategy list (sections `backtest.py` and the construction amendments), the API table, and the portfolio and market payloads. The change log is the authority for the v3 additions (`ml_alpha`, `view_skill_ic`, `view_skill`, `abl_v2`), because the body text of some sections was written before v3.

The audit log is `data/cache/advice_log.jsonl`, one JSON object per line. A `profile` event holds a random `profile_id`, the questionnaire answers, and the result (level, scores, binding dimension, caps, warnings). An `advice` event holds an `advice_id`, the linked `profile_id` (or null), level, target volatility, amount, view confidence, `method_default`, weights, overlay scale, model version and data date.

## 7. Design decisions and the reasons for them

**One construction function, shared by the backtest and the advisor.** `harbour_construction` builds the weights for the live app and for every Harbour strategy and ablation in the backtest. This matters because the claim "the backtest tests what the app recommends" is only true if both call the same code. A test spies on the advisor's call to confirm it goes through this function, and the ablations `abl_v1` and `abl_v2` reproduce the recorded results of the earlier designs exactly, which the tests check as a continuity guarantee.

**A slow strategic core and a fast risk overlay.** The first design (v1) used the machine-learning covariance everywhere. Month-to-month changes in that covariance flipped the optimiser between corner solutions, giving 39% one-way turnover per month and a Sharpe of 0.22. Version 2 gave each estimate the job it is good at: the shrunk Ledoit-Wolf covariance sets the mix, and the volatility forecast, which is the part of the model with real out-of-sample skill, only decides how much to de-risk. The budget acts as a ceiling, so the overlay never borrows to raise risk.

**Exact overlay scale.** SHY is not riskless. The shortcut k = target / core volatility would leave the portfolio above its budget in 89% of overlay months in the backtest, so `overlay_scale` solves a quadratic for the largest k whose blend lands exactly on the budget. It falls back to the shortcut only if SHY alone is forecast to be riskier than the budget.

**Skill-scaled views.** Version 2 used the return forecast at face value although its out-of-sample R-squared against the historical mean is negative. The raw views moved expected returns by 5.4% a year away from the prior, 2.8 times the size of the prior itself. Version 3 applies Grinold and Kahn's rule, alpha = IC x volatility x score, so a weak forecaster moves expected returns only a little, and zero before the model has a 24-month track record. This was fixed before any v3 result existed. After v3 the design was frozen, and the result is reported as it came out: it did not add value in this sample.

**Nested selection and a stated selection rule.** The rule (lowest QLIKE, highest IC) was written down before the results. The backtest applies it with only earlier results, so model choice carries no look-ahead.

**Data snapshot plus refresh.** The repository ships a CSV snapshot (2006-03-01 to 2026-11-20). Tests, notebooks and the live demo give identical numbers with no network. `POST /api/refresh` downloads new data, and if the download fails the old snapshot is kept and the failure is shown. After a successful refresh the advisor cache is invalidated and the models refit in the background. The stored backtest and model files do not update by themselves, which is why the rebuild order is documented.

**In-memory cache with a lock.** Fitting the models takes 10 to 15 seconds, so it happens once per snapshot. The state is keyed on the snapshot's last date and guarded by a lock held for the whole fit, so a request that arrives during start-up waits for the single fit instead of starting another. This is correct for one process, which is what the demo runs. Several worker processes would each hold their own cache and their own audit lock.

**Audit log as append-only JSON lines.** Suitability rules expect the firm to keep records of the assessment and the advice. Lines can be appended safely, read without a database, and inspected by hand. Writes use one lock, survive a half-written last line, and a failed write blocks the response, because an assessment that cannot be recorded should not be issued. Gaps remain: the log is not tamper-evident, `/api/audit` has no authentication, and it records no disclosures shown or rationale text. These are listed in `docs/REGULATORY.md` sections 5.2 and 10.

**Stored results for backtest and model pages.** Recomputing 16 strategies on every page load would take 30 seconds. Storing the JSON keeps the page instant and makes the notebooks and the app show the same numbers. The notebooks re-run the whole backtest and assert that every metric of every strategy equals the stored file.

**Strict, honest payloads.** Responses never contain NaN. Weights are rounded by largest remainder so they sum to exactly 1. `volatility` on the portfolio page is the machine-learning forecast of the final weights, while the frontier is the strategic Ledoit-Wolf view, so the portfolio point can sit slightly below the frontier when the overlay is active. The page says so.

**No chart library and no router library.** The charts are hand-built SVG with keyboard-accessible readouts, and routing is the URL hash. This keeps the production bundle small (about 98 kB of JavaScript gzipped) and removes dependencies to maintain.

## 8. Known limits of the architecture

- One process, one audit lock. Not designed for several workers.
- `/api/audit` returns questionnaire answers with no authentication. It is acceptable for a local prototype and not for a service.
- The first portfolio request after start-up waits for the model fit (about 10 to 15 seconds). Passing the stored selection into `fit_models` would cut this to about 1 second, but it would use a model choice made with later data, so it is not done.
- The stored backtest and model files can go stale after a data refresh until the two scripts are re-run. A test that compares the live skill IC with `model_eval.json` fails if they disagree.
- Prices are USD ETF prices from one free source. Currency risk is not modelled (the HKD-USD peg is assumed to hold).
