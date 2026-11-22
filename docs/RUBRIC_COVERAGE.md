# Rubric coverage

This document maps the COM3115 Track 2 marking rubric to the evidence in the repository, and says plainly where the evidence is thin. The rubric is in the course brief (Final Group Project Framework, grading rubrics aligned with the MILOs). The "Excellent (A)" wording below is quoted from it.

Numbers were checked against `data/cache/backtest.json`, `data/cache/model_eval.json`, the "Key findings" cells of `analysis/0*.ipynb` and a full test run (593 passed, 7 skipped; 20 passed in the browser-test file with `HARBOUR_E2E=1`).

## Summary

| MILO | Weight | Strongest evidence | Largest honest gap |
|---|---|---|---|
| (a) Foundational concepts | 25% | One construction function used by the app and the backtest; core and overlay design explained by the failures of v1 and v2; nested selection; skill-scaled views | No live trading or broker connection; market data is a daily snapshot with a refresh button, not a real-time feed |
| (b) Technical development | 30% | 600 tests, six-view React app, one-command demo, screenshots, phone layout, no console errors in browser tests | No front-end unit tests; accessibility not checked with a tool or screen reader; audit endpoint has no login |
| (c) Regulatory landscape | 20% | `docs/REGULATORY.md`: activity-to-licence mapping, SFC robo-advice rules, suitability, AML, PDPO, 23-row compliance table; in-app Disclosures page | Several points marked "not verified" (PCPD site, offence provisions, DBC status); questionnaire gaps are documented but not closed |
| (d) Data analytics and AI | 25% | Notebook 01 EDA; notebook 02 leakage-safe walk-forward over 6 + 3 models, QLIKE with Diebold-Mariano tests, nested selection; ablations | The return model is weak (R-squared against the historical mean -0.8%), and the machine-learning overlay only ties an EWMA baseline |

The headline result is deliberately honest: Harbour keeps its risk budgets but, net of costs, Balanced has a Sharpe ratio of 0.42 against 0.76 for 60/40 over 2012 to 2026. An A-grade answer on data and AI needs strong justification, so the repository shows what worked, what did not, and why.

## MILO (a): Foundational concepts (25%)

**A-grade wording.** "Masterful grasp of FinTech concepts; application architecture clearly reflects deep understanding of Web3/DeFi or AI principles."

### Evidence

| Concept | Where it is applied | Where to read it |
|---|---|---|
| Modern Portfolio Theory, efficient frontier, long-only constrained optimisation | `backend/robo/optimizer.py` (`min_variance`, `max_sharpe`, `max_return_for_vol`, `efficient_frontier`); frontier chart on the Portfolio page | `analysis/03_portfolio_and_backtest.ipynb` section 1; `docs/figures/portfolio_efficient_frontiers.png` |
| Estimation error in Markowitz optimisation | Ledoit-Wolf shrinkage; the 35% cap; a 200-resample bootstrap shows classic max-Sharpe portfolios differ by 63% and promise Sharpe 1.06 but deliver 0.42, against 17% and 0.51 for the Harbour core | Notebook 03 section 2; `docs/figures/portfolio_estimation_error.png` |
| Black-Litterman with Idzorek-style confidence | `optimizer.implied_equilibrium_returns`, `optimizer.black_litterman`; reverse optimisation from a reference portfolio | `SPEC.md` (optimizer section); tests in `backend/tests/test_optimizer.py` (58) |
| Skill-scaled forecasts (Grinold and Kahn) | `construction.skill_scaled_views`: alpha = IC x volatility x score; no views until the model has 24 months of track record | `SPEC.md` v3 amendment; notebook 02 section 6; `docs/figures/ml_view_tilt_size.png`, `ml_view_skill_path.png` |
| Volatility targeting and a risk overlay (Moreira and Muir idea) | `construction.overlay_scale` solves the blend's forecast volatility exactly; budget is a ceiling, no borrowing | Notebook 03 sections 3 and 8; `docs/figures/bt_overlay_vs_vix.png` |
| Suitability: capacity against willingness, lower binds, hard caps | `backend/robo/risk_profile.py`; `backend/tests/test_risk_profile.py` (60) | Profile page; `docs/screenshots/02-profile-result.png`; Disclosures page |
| Walk-forward machine learning and look-ahead control | `backend/robo/forecast.py`: expanding window, refit every 12 months, training only on rows with an ended target; nested model selection | Notebook 02 sections 1, 2 and 5; `docs/figures/ml_walk_forward_scheme.png`, `ml_nested_selection.png` |
| Backtest methodology: costs, drift, rebalancing band, ablations | `backend/robo/backtest.py`: 16 strategies, 10 bps per unit traded, 5-point band measured against drifted holdings | Notebook 03 sections 4 to 9; `docs/figures/bt_ablation.png`, `bt_turnover_costs.png` |

### Why the architecture shows understanding rather than assembly

- **The design is driven by evidence.** The first version used machine-learning covariances everywhere and produced 39% monthly turnover and a Sharpe of 0.22. Version 2 separated the roles: a slow Ledoit-Wolf core sets the mix, the volatility forecast (the part with real skill) only decides how much to de-risk. Version 3 sized the return views by measured IC after the backtest showed raw views were 2.8 times the size of the prior. Balanced Sharpe went 0.22, 0.34, 0.42. Each step and its reason is in `docs/ARCHITECTURE.md` section 7 and `docs/TECHNICAL_REPORT.md` sections 6 and 8.
- **One construction function.** `construction.harbour_construction` builds the live portfolio and every Harbour strategy in the backtest, so the backtest tests what the app recommends. A test spies on the advisor's call, and the ablations `abl_v1` and `abl_v2` reproduce the recorded earlier results exactly.
- **Seven ablations on the Balanced profile** isolate what each ingredient adds: `abl_v1`, `abl_v2`, `abl_no_overlay`, `abl_ewma_overlay`, `abl_no_views`, `abl_no_band`, `abl_conf_100`.
- **Diagrams of the architecture, the request flow and the ML pipeline** are in `docs/ARCHITECTURE.md`.

### Honest gaps

- No broker or exchange connection (such as Alpaca), no order execution, no live portfolio tracking. The brief's concept mentions "real-time market data"; Harbour uses a daily Yahoo Finance snapshot with an on-demand refresh, chosen so tests and the demo give identical numbers offline.
- Everything is USD-denominated, and currency risk is assumed away through the HKD-USD peg.
- The ideas are textbook ones (MPT, Black-Litterman, volatility targeting). The contribution is integrating them with a leakage-safe ML pipeline and testing which parts add value, not a new method.
- The three design versions were each a response to the previous backtest on the same history, which is a mild form of data snooping. The final design was frozen before its results were seen.
- Web3 and DeFi are not used. Track 2 does not require them.

## MILO (b): Technical development (30%)

**A-grade wording.** "Flawless execution of smart contracts/backend logic. Seamless UI/UX and frontend integration. Code is clean and well-documented."

### Evidence

**Backend logic.**

- Nine modules in `backend/robo/` (config, data, risk_profile, optimizer, forecast, construction, backtest, advisor, api), each runnable and each with module and function docstrings that explain the why. Responsibilities are tabulated in `docs/ARCHITECTURE.md` section 5.
- Defensive behaviour by design: the optimiser never returns NaN and falls back to minimum variance, then equal weight; JSON is strict (non-finite values become null); weights are rounded by largest remainder to sum to exactly 1; failed refreshes keep the old snapshot; an audit write failure blocks the response with a 503.
- Deterministic: seed 42 everywhere, and two runs of `python -m robo.backtest` give identical JSON apart from the timestamp.
- Performance: portfolio requests take about 0.2 s after the one-off model fit (about 10 to 15 s, started in the background at launch).

**Tests.** 600 tests, 593 run by default.

| File | Tests | Covers |
|---|---|---|
| `test_risk_profile.py` | 60 | Scoring, hard caps, warnings, validation, pinned option labels |
| `test_optimizer.py` | 58 | Frontier, targets hit within 1e-4, Black-Litterman identities, fallbacks, no NaN |
| `test_forecast.py` | 26 | Features, targets, metrics, leakage proofs (cut data, noise after T, scrambled future prices) |
| `test_forecast_nested.py` | 24 | Nested selection, IC track record, no look-ahead |
| `test_construction.py` | 128 | Prior, skill-scaled views, overlay scale, band, invariants |
| `test_backtest.py` | 84 | Look-ahead guard, costs, turnover definition, metrics, continuity of v1 and v2 results |
| `test_advisor.py` | 117 | Payload shape, single call into `harbour_construction`, audit records, cache |
| `test_api.py` | 83 | Endpoints, 422 and 503 paths, CORS, SPA fallback, audit log |
| `test_e2e.py` | 20 | 13 contract tests (every payload read as its TypeScript type) and 7 browser tests, skipped unless `HARBOUR_E2E=1` |

Key tests were mutation-checked: injecting a look-ahead leak, free trading, or non-halved turnover each made 3 to 7 tests fail. Run with `python -m pytest`.

**Front end and integration.**

- Six views (Profile, Portfolio, Backtest, Market, Model, Disclosures) in React 19 and TypeScript in strict mode. `npm run build` compiles with zero type errors; the production bundle is about 98 kB of JavaScript gzipped.
- Charts are hand-built SVG with hover and keyboard readouts. Fonts are self-hosted. Hash routing, so deep links work, and the server falls back to `index.html`.
- The client's types mirror the API; the contract tests fail if either side drifts.
- Responsive: no sideways scroll at 390 px on any view (checked in the browser tests). Screenshots: `docs/screenshots/01` to `08`, including `08-portfolio-phone-390.png`.
- Honest UI: every sentence about performance is computed from the data (for example the version 2 against version 3 split), and the Portfolio page explains why the portfolio can sit below the strategic frontier.
- The browser tests fail on any console error, warning, uncaught exception or HTTP status of 400 or more.

**Run and documentation.** `scripts/demo.ps1` and `scripts/demo.sh` build the front end if needed and start one process. `README.md` gives quick start, tests, rebuild steps and layout. `SPEC.md` is the interface contract with a change log. `docs/ARCHITECTURE.md` has the diagrams. `docs/DEMO_SCRIPT.md` is the live demo plan with fallbacks.

### Honest gaps

- No unit tests for the front end. It is covered by TypeScript checks, the contract tests and the browser tests.
- Accessibility was designed in (labels, focus, keyboard chart readouts) but not run through an automated checker or a screen reader. At 360 px or narrower the top navigation scrolls sideways inside its own box.
- No linter is installed in the virtual environment. Unused imports were checked with an AST scan instead.
- `/api/audit` returns questionnaire answers with no authentication, and the log is a plain file that is not tamper-evident. One process only: the cache and audit lock are per process.
- The first portfolio request after start-up waits about 10 to 15 s for the model fit. Passing the stored model choice would make it about 1 s, but would use a choice made with later data, so it is not done.
- The body of `SPEC.md` is stale in places after v3 (the change log is current), and the version example in the endpoint table says 1.0.0 while the server returns 3.0.0.
- `POST /api/refresh` is covered by monkeypatched tests only. It was not run against the live network during the final test pass, because it would overwrite the committed snapshot.
- The notebooks run a 200-resample bootstrap and a full backtest re-run, so building them takes about two minutes.

## MILO (c): Regulatory landscape (20%)

**A-grade wording.** "Deep, insightful analysis of relevant regulations (e.g., SFC rules, KYC/AML) in the final report. Clear compliance strategy."

### Evidence

`docs/REGULATORY.md` (about 9,600 words including the references and tables, 32 numbered sources, every one opened and read on 21 November 2026 except where it says otherwise). Sections:

| Section | Content |
|---|---|
| Executive summary | Six design issues that matter most, in plain terms |
| 1 Activity mapping and licensing (SFO, Cap. 571) | Each Harbour function mapped to a regulated activity: Type 4 advising on securities, Type 9 asset management, Type 1 dealing; when s.114 and s.115 bite; responsible officers, capital, SFC notification, sandbox; Part IV and overseas ETFs |
| 2 SFC Guidelines on Online Distribution and Advisory Platforms | Six core principles, Chapter 4 robo-advice requirements, what the SFC's 2022 review of online platforms found |
| 3 Suitability and KYC (Code of Conduct) | Duties, questionnaire design rules, inconsistent and vulnerable clients, complex products, and a gap analysis of Harbour's questionnaire (3.5) |
| 4 AML/CFT (AMLO, Cap. 615, and the SFC Guideline) | What it requires, why the prototype is outside it, what a launch needs |
| 5 Personal data (PDPO, Cap. 486) | Principles, the audit log as personal data, PCPD guidance |
| 6 AI governance | SFC and HKMA positions for a model that is not a language model |
| 7 Market data licensing | Yahoo terms against Harbour's use |
| 8 Cross-border comparison | United States (SEC) and Singapore (MAS) |
| 9 Compliance strategy | A 23-row table: requirement, source, what the prototype does today, what a launch adds; then a four-stage sequence (now, before a pilot, before launch, in operation) |
| 10 Residual risks | Eleven open points and five questions for counsel |

**The prototype implements what it can.** These are tested features, not only prose:

- Questionnaire with capacity and willingness scores, lower level binds, three hard caps (horizon under 2 years, no emergency fund, no experience), two warnings, plain-English reasons (`risk_profile.py`, 60 tests).
- Disclosures page, 12 sections written from the regulatory analysis: what Harbour is, what a licensed service would need, how the profile is set and what the questionnaire does not do, records, identity and AML checks not performed, human involvement, method and assumptions, rebalancing, where the method can be wrong, past performance, data licence, contact (`docs/screenshots/07-disclosures.png`).
- Append-only audit log of every profile (answers, scores, caps, warnings) and every recommendation (inputs, weights, overlay scale, view confidence, whether the default method was used, model version, data date). A record that cannot be written blocks the response.
- The model-weight control is labelled a sensitivity analysis, and any non-default value shows a notice and is logged as a non-standard run (tested in `test_api.py`, `test_advisor.py` and the browser tests).
- Disclaimers describe a prototype: not licensed, no trading, no money held, no identity checks. The analysis explains why a launched tool could not rely on a "not advice" disclaimer.

**Report.** `docs/TECHNICAL_REPORT.md` section 10 (regulatory implications and compliance strategy), section 11 (future scalability) and section 12 (limitations) draw on this analysis.

### Honest gaps

- Several points are labelled "not verified" in the document: the PCPD website and e-Legislation would not load (PDPO principles came from a Government reproduction of Schedule 1, and the PCPD AI guidance from the Commissioner's paper to the Legislative Council); the s.114 and s.115 offence provisions and penalties; whether DBC counts as a complex product; whether an asset-class-only tool would escape licensing; any SFC rule on hypothetical performance; whether iAM Smart meets the AML Guideline's exemption; whether Yahoo's terms reach yfinance's unofficial endpoints.
- It is a student analysis of public texts, not legal advice, and it says so. Foreign regimes (US, Singapore) were not re-checked for later updates.
- The questionnaire gaps listed in section 3.5 are real and not closed: no amounts of income or net worth, no knowledge test, no free-text context field, no item-level contradiction check, no knock-out for "I cannot accept any loss", no retake limit (the SFC's 2022 review criticised exactly that).
- The audit log omits the disclosures shown, the rationale text and a client identifier, and is not tamper-evident.
- Length: the document is longer than the 3,000 to 5,000 words a reader might expect. It could be cut by about a third by dropping the detail of sections 2.2, 2.3 and 3.1 to 3.3.
- The 35% cap applies to the strategic core only and SHY can exceed it through the overlay; `docs/REGULATORY.md` describes the cap as a core limit without spelling out that exception.
- The live demo uses US-listed ETFs for a Hong Kong audience, which a launch would have to revisit under Part IV of the SFO.

## MILO (d): Data analytics and AI (25%)

**A-grade wording.** "Robust data processing (EDA) and highly accurate ML application with strong justification."

### Evidence

**Data processing and EDA** (`analysis/01_data_and_eda.ipynb`: 41 cells, ten sections, nine figures `docs/figures/eda_*.png`).

- Data quality: 5,216 trading days, 14 ETFs and 3 macro series, no missing prices, only 2 genuine calendar gaps, and each asset's largest move falls on a stress day (VIX 27 to 83, median 55), so no bad ticks.
- Fat tails: SPY has 38 daily moves beyond 4 standard deviations against 0.3 expected under normality; Jarque-Bera rejects normality for 14 of 14 ETFs; median excess kurtosis 11.0.
- Returns are unpredictable and volatility is not: SPY lag-1 autocorrelation -0.10 for returns and 0.25 for squared returns; pooled monthly R-squared 0.47 for next-month log volatility against 0.002 for next-month return.
- The VIX correlates 0.70 with next-month realised volatility and sits about 3.6 points above it.
- Crisis correlations: average equity-pair correlation 0.80 (full sample), 0.91 (2008-09), 0.92 (Feb to Apr 2020); the SPY and IEF correlation was -0.39 and -0.55 in the first two crises and +0.19 in 2022, when 60/40 lost 15.6%.
- Each finding is tied to a design decision in the notebook's last section ("From evidence to design") and in `docs/TECHNICAL_REPORT.md` section 3.

**ML application** (`analysis/02_ml_forecasting.ipynb`: 53 cells, seven sections, twelve figures `docs/figures/ml_*.png`; `backend/robo/forecast.py`; `data/cache/model_eval.json`).

| Result | Value |
|---|---|
| Evaluation | 2,450 out-of-sample asset-months, March 2012 to September 2026, expanding window, refit every 12 months |
| Volatility: selected model | Ridge. QLIKE 0.0583 against 0.0762 naive (24% lower, Diebold-Mariano t 4.6) and 0.0631 EWMA (8% lower, t 1.6, not significant at 5%) |
| Volatility: R-squared | 0.54 pooled (naive 0.39, EWMA 0.49). Within-asset median 0.21 (naive -0.13). Beats naive for 14 of 14 ETFs |
| What drives it | 3-month realised volatility, permutation importance 0.120, seven times the next feature |
| Stress | Error in VIX-above-25 months is 2.9 times calm-month error, yet the model still cuts naive error by 11% |
| Returns: selected model | Gradient boosting. IC 0.081 (t 2.6), hit rate 54.2%, R-squared against the historical mean -0.8% |
| Nested selection | Costs 0.0011 QLIKE against hindsight. Path: har and hist_mean, then ewma and hgb, then ridge and hgb from 2017 |

**Strong justification.**

- The selection rule (lowest QLIKE for volatility, highest IC for returns) and the hyperparameters were fixed before results were seen. The log-volatility target, the QLIKE loss and the vol-scaled return target are argued in the notebook. One development change is disclosed: the return models were first run on the raw excess return, then switched to a vol-scaled target on a priori grounds, and no other variants were tried.
- The leakage rule is stated and tested: trailing features only, one code path for training and serving, tests that rebuild the data cut at T and that replace the future with noise.
- The notebooks do not only show where ML works. They show what it adds to the portfolio through ablations: the overlay cuts Balanced max drawdown from -31.5% to -21.5%, but an EWMA overlay does the same (Sharpe 0.42 and drawdown -21.1%); the version with no return views has the highest Sharpe (0.50 against 0.42); views at 100% confidence are clearly worse (0.32). `analysis/03_portfolio_and_backtest.ipynb` section 7 and `docs/figures/bt_ablation.png`.
- The notebooks check themselves against the app: notebook 02 reproduces `model_eval.json`, the nested path and the IC path in `backtest.json`, and the live tilts against `/api/portfolio`; notebook 03 re-runs the whole backtest and asserts all 16 strategies times 12 metrics equal `backtest.json`. No number in the notebook prose is typed by hand.

### Honest gaps

- The return model is not accurate in the usual sense: R-squared against the historical mean is negative, and it adds a tilt that the backtest shows costs return. "Highly accurate" holds for volatility only.
- The ML volatility model's QLIKE advantage over EWMA did not become a portfolio advantage. The two overlay scale series correlate at 0.94.
- Most gaps between Harbour variants are within noise: the standard error of an annual Sharpe ratio over 14.6 years is about 0.27. Only the gap to 60/40 (-0.39, 90% bootstrap interval -0.61 to -0.18) and the overlay's drawdown protection are clearly resolvable.
- The v2 to v3 improvement (Sharpe 0.34 to 0.42) comes entirely from the first 24 months, when v3 holds no views. From March 2014, with views active, v3 has a Sharpe of 0.34 against 0.44 for v2.
- The estimation-error bootstrap compares the Harbour core without ML views, because the views need daily features and cannot be bootstrapped monthly. Its out-of-bag months come from the same 20-year history, so it is a cross-validation style check, not a true out-of-sample test.
- The pooled R-squared of 0.54 is inflated by level differences between bonds and equities, which is why the within-asset figure (0.21) is reported alongside it.
- One data source (Yahoo Finance), no alternative data, no hyperparameter search, and no deep-learning candidates, all by choice and argued in the notebooks.
- A few facts in notebook 01 are typed context rather than computed (market closure dates, DBC's launch month, the HKD peg band).
- The notebook prose is written for the committed snapshot. Numbers refill when the notebooks are rebuilt, but qualitative verdicts such as "a tie" must be re-read after any change to the data or design.

## How to check these claims

| Claim | Command or file |
|---|---|
| 593 tests pass, 7 browser tests skipped by default | `python -m pytest` (about two minutes) |
| 20 pass in the browser-test file | `HARBOUR_E2E=1 python -m pytest backend/tests/test_e2e.py` (Playwright and Chromium installed, `frontend/dist` built) |
| Backtest numbers | `data/cache/backtest.json`; the Backtest page; notebook 03 re-runs and asserts them |
| Model numbers | `data/cache/model_eval.json`; the Model page; notebook 02 reproduces them |
| Front end builds with no type errors | `cd frontend && npm run build` |
| Live portfolio numbers | The Portfolio page, or `POST /api/portfolio` with `{"level": 3}` |
| Regulatory content | `docs/REGULATORY.md`, the Disclosures page, `docs/screenshots/07-disclosures.png` |

## Deliverables against the brief's milestones

| Milestone | Deliverable | Where |
|---|---|---|
| 1. Proposal and architecture | Problem statement, audience, stack, architecture diagram | `docs/TECHNICAL_REPORT.md` sections 1 and 2; `docs/ARCHITECTURE.md` |
| 2. MVP and data setup | Data cleaned, preprocessed, EDA completed | `data/`, `backend/robo/data.py`, `analysis/01_data_and_eda.ipynb` |
| 3. System integration and frontend | ML models and optimiser connected to the interface | `backend/robo/advisor.py`, `api.py`, `frontend/`, `docs/screenshots/` |
| 4. Final presentation and code | Live demo, repository, final report on challenges, regulation and scalability | `docs/DEMO_SCRIPT.md`, `README.md`, `docs/TECHNICAL_REPORT.md` sections 8, 10 and 11 |
