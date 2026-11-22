# Harbour

Harbour is a robo-advisor and portfolio-optimisation dashboard for Hong Kong retail investors, built for COM3115 Financial Technology at Hang Seng University of Hong Kong (Track 2, machine learning in FinTech). A person answers a nine-question suitability questionnaire and receives a risk profile. Harbour then builds a long-only portfolio of 14 liquid ETFs sized to that profile's volatility budget. The core mix comes from Modern Portfolio Theory with a Ledoit-Wolf covariance and Black-Litterman returns. Machine-learning forecasts do two jobs: a volatility model triggers a risk overlay that moves money into short-term Treasuries when risk is forecast to exceed the budget, and a return model tilts expected returns in proportion to its measured skill. A walk-forward backtest from 2012 to 2026 tests exactly the code the app runs, and reports the result as it came out, including where Harbour loses to simple benchmarks.

<p align="center">
  <img src="docs/screenshots/03-portfolio.png" alt="The Harbour portfolio page for a Balanced profile: holdings, risk overlay, efficient frontier and 10-year projection" width="760">
</p>

## What it does

1. **Profiles the client.** Nine questions, split into capacity for loss and willingness to take risk. The lower of the two scores sets the level (1 Conservative to 5 Aggressive). Hard rules cap the level for a short horizon, no emergency fund or no experience, and warnings flag inconsistent or vulnerable cases.
2. **Estimates risk and return.** A Ledoit-Wolf covariance over three years of daily returns gives stable correlations. Black-Litterman starts from the returns implied by a global reference portfolio and adds machine-learning views, sized as alpha = IC x volatility x score so that a weak forecaster moves the portfolio only a little.
3. **Builds the portfolio.** It picks the highest expected-return mix whose volatility fits the profile's budget (4%, 7%, 10%, 13% or 16% a year), with at most 35% in any ETF and no short positions.
4. **Applies the risk overlay.** A machine-learning volatility forecast checks the mix. If the model expects more risk than the budget allows, the surplus goes into SHY (1-3 year Treasuries). The overlay only ever lowers risk. It never borrows to raise it.
5. **Tests it honestly.** A monthly walk-forward backtest uses only data available on each date, charges 10 bps per unit traded, trades only when an asset is more than 5 points off target, and picks the machine-learning models again each year from earlier results only.
6. **Explains and records.** Every number on screen comes with its method and its limits. The Disclosures page covers licensing, suitability, KYC/AML and data limits. Each profile and each recommendation is written to an append-only audit log.

## Key results

All figures are net of costs. Backtest window: 30 March 2012 to 30 October 2026, 175 monthly rebalances. The numbers come from `data/cache/backtest.json` and `data/cache/model_eval.json`.

**Risk targeting.** Harbour keeps its risk budgets. Realised volatility stays at or below budget for every profile, and the overlay is the reason the drawdowns stay contained.

| Profile | Target volatility | Realised volatility | Realised / target | Max drawdown |
|---|---|---|---|---|
| 1 Conservative | 4% | 3.94% | 0.99 | -12.6% |
| 2 Moderately Conservative | 7% | 6.40% | 0.91 | -15.9% |
| 3 Balanced | 10% | 9.15% | 0.92 | -21.5% |
| 4 Growth | 13% | 11.82% | 0.91 | -27.8% |
| 5 Aggressive | 16% | 14.12% | 0.88 | -35.0% |

**Harbour Balanced against benchmarks.** Harbour does not beat the best simple strategies in this sample.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | One-way turnover per month |
|---|---|---|---|---|---|
| 60/40 (SPY/AGG) | 9.31% | 10.20% | 0.76 | -21.6% | 0.7% |
| Classic Markowitz (sample inputs) | 6.97% | 8.01% | 0.67 | -17.3% | 6.8% |
| Harbour Balanced with no return views | 5.97% | 9.06% | 0.50 | -19.2% | 5.3% |
| Equal weight (1/N) | 5.27% | 8.17% | 0.46 | -19.8% | 1.1% |
| **Harbour Balanced** | **5.25%** | **9.15%** | **0.42** | **-21.5%** | **22.2%** |
| Minimum variance | 2.32% | 3.39% | 0.19 | -12.8% | 1.4% |

What this says:

- The Sharpe gap to 60/40 (-0.39, 90% bootstrap interval -0.61 to -0.18) is real for this sample. The 2012-2026 window is a long US-equity bull market that suits 60/40.
- The standard error of an annual Sharpe ratio over 14.6 years is about 0.27, so Harbour against equal weight (0.42 against 0.46) is a tie, and so are most gaps between Harbour variants.
- The design went through three versions: Balanced Sharpe 0.22 (v1), 0.34 (v2), 0.42 (v3, frozen). The step from v2 to v3 comes from the first 24 months, when v3 holds no return views because the model has no track record yet. From March 2014, with views active, v3 has a Sharpe of 0.34 against 0.44 for v2.
- The overlay cut Balanced maximum drawdown from -31.5% to -21.5%. A simple EWMA volatility overlay does as well (Sharpe 0.42, drawdown -21.1%), so the machine-learning forecast gave no portfolio edge over the baseline.

**Machine-learning models, out of sample, March 2012 to September 2026 (2,450 asset-months).**

| Volatility model | QLIKE (lower is better) | Pooled R-squared | Diebold-Mariano t against naive |
|---|---|---|---|
| Last month (naive) | 0.0762 | 0.39 | n/a |
| EWMA (RiskMetrics 0.94) | 0.0631 | 0.49 | 6.6 |
| HAR | 0.0659 | 0.51 | 3.4 |
| **Ridge (selected)** | **0.0583** | **0.54** | **4.6** |
| Random forest | 0.0619 | 0.54 | 5.9 |
| Gradient boosting | 0.0650 | 0.52 | 3.8 |

| Return model | Mean rank IC | IC t-statistic | R-squared against historical mean |
|---|---|---|---|
| Historical mean | 0.020 | 0.7 | 0 |
| Ridge | 0.006 | 0.2 | +0.05% |
| **Gradient boosting (selected)** | **0.081** | **2.6** | **-0.8%** |

Volatility is forecastable: ridge cuts the naive QLIKE by 24%, though its gain over EWMA (8%) is not significant at 5% (t = 1.6). Returns are barely forecastable: the selected model ranks assets a little better than chance but does not beat the historical mean on squared error. That is why the return views are sized by skill and blended at 25% confidence.

## Quick start

Needs Python 3.11 or newer and Node.js 20.19 or newer, or 22.12 or newer (tested with Python 3.12 and Node.js 24). Run every command from the repository root. The data snapshot is committed, so no internet access is needed to run the app.

**Windows PowerShell**

```powershell
# 1. Python environment (uv is faster; python -m venv works too)
uv venv .venv
uv pip install -r requirements.txt
uv pip install -e backend
#   or: python -m venv .venv ; .\.venv\Scripts\python.exe -m pip install -r requirements.txt ; .\.venv\Scripts\python.exe -m pip install -e backend

# 2. Front end
cd frontend
npm ci
npm run build
cd ..

# 3. Run the app and the API in one process
.\scripts\demo.ps1
#   or: .\.venv\Scripts\python.exe -m robo.api
```

If PowerShell refuses to run the script, use `powershell -ExecutionPolicy Bypass -File .\scripts\demo.ps1`, or call the Python command directly.

**bash (Linux, macOS, Git Bash)**

```bash
# 1. Python environment
uv venv .venv && source .venv/bin/activate        # Git Bash on Windows: source .venv/Scripts/activate
uv pip install -r requirements.txt
uv pip install -e backend
#   or: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e backend

# 2. Front end
(cd frontend && npm ci && npm run build)

# 3. Run the app and the API in one process
scripts/demo.sh
#   or: python -m robo.api
```

Open <http://127.0.0.1:8000>. The API documentation is at <http://127.0.0.1:8000/api/docs>.

`scripts/demo.ps1` and `scripts/demo.sh` build the front end if `frontend/dist` is missing, refuse to start if port 8000 is busy, and then start the server. The models start fitting in the background at launch, so the first portfolio request can wait about 10 to 15 seconds. Later requests take about 0.2 seconds.

For front-end development, run the API with `python -m robo.api` in one terminal and `cd frontend && npm run dev` in another. The Vite server on <http://localhost:5173> proxies `/api` to port 8000. See `frontend/README.md`.

## Tests

```bash
python -m pytest                      # 593 passed, 7 skipped (the skipped ones are the browser tests)
```

The suite has 600 tests in nine files, covering risk scoring, the optimiser, forecasting (including leakage tests), nested model selection, construction, the backtest (with look-ahead and cost checks), the advisor, the API, and contract tests that read every API payload as its TypeScript type. The network is blocked during tests and the audit log is redirected to a temporary folder.

The 7 browser tests drive the real server in Chromium (questionnaire to portfolio, every view, deep links, 390 px layout) and fail on any console error or failed request. To run them:

```bash
python -m playwright install chromium     # Playwright itself is in requirements.txt
(cd frontend && npm run build)
HARBOUR_E2E=1 python -m pytest backend/tests/test_e2e.py     # 20 passed
```

In PowerShell set the variable first: `$env:HARBOUR_E2E = "1"`. Only these tests and `scripts/screenshots.py` use Playwright.

## Rebuilding the artefacts

The committed results can be rebuilt from the committed data. All of these write into the repository, so they change tracked files.

| Command | What it does | Time | Writes |
|---|---|---|---|
| `python -m robo.forecast` | Walk-forward evaluation of 6 volatility and 3 return models, model selection | about 15 s | `data/cache/model_eval.json` |
| `python -m robo.backtest` | Nested-selection walk-forward backtest of 16 strategies | about 30 s | `data/cache/backtest.json` |
| `python analysis/build_notebooks.py` | Builds and executes the three notebooks, fills in the numbers, redraws the figures | about 2 min | `analysis/*.ipynb`, `docs/figures/*.png` |
| `python -m robo.data` | Downloads fresh prices and macro series from Yahoo Finance (needs internet) | depends on the network | `data/prices.csv`, `data/macro.csv`, `data/meta.json` |
| `python scripts/screenshots.py` | Takes the screenshots (app must be running on port 8000, needs Playwright) | depends on the machine | `docs/screenshots/*.png` |

After a data refresh, run `python -m robo.forecast`, then `python -m robo.backtest`, then `python analysis/build_notebooks.py`, in that order. The notebooks assert that they agree with both caches and fail loudly if they do not. The results are deterministic: all random numbers use seed 42, and two runs give identical JSON apart from the timestamp. The app also has a "Refresh market data" button on the Market page, which does the same download as `python -m robo.data`.

## Repository layout

```
robo-advisor/
  README.md
  SPEC.md                    Interface contract between modules, with a change log
  requirements.txt           Pinned Python dependencies
  pytest.ini                 Test settings (the e2e marker)
  backend/
    pyproject.toml           Installs the robo package (pip install -e backend)
    robo/
      config.py              Universe of 14 ETFs, paths, constants
      data.py                Yahoo download, CSV snapshot, loaders
      risk_profile.py        Questionnaire and suitability scoring
      optimizer.py           Ledoit-Wolf, Black-Litterman, constrained optimisation
      forecast.py            ML volatility and return forecasts, walk-forward, nested selection
      construction.py        The single function that builds Harbour weights; overlay; band
      backtest.py            Walk-forward backtest of 16 strategies
      advisor.py             Recommendation service, model cache, audit log
      api.py                 FastAPI application, also serves the built front end
    tests/                   600 pytest tests (593 run by default)
  frontend/                  Vite, React 19, TypeScript dashboard (six views)
    src/                     views, charts (hand-built SVG), components, API client
  analysis/
    01_data_and_eda.ipynb    Data quality and exploratory analysis
    02_ml_forecasting.ipynb  Forecast models, leakage rule, nested selection
    03_portfolio_and_backtest.ipynb   Construction, backtest, ablations, limits
    build_notebooks.py       Builds and runs the notebooks from notebook_src/
    README.md                Rebuild steps and a one-line meaning for each figure
  data/
    prices.csv, macro.csv, meta.json   Committed market data snapshot (2006-03-01 to 2026-11-20)
    cache/backtest.json, model_eval.json   Committed results
    cache/advice_log.jsonl   Audit log written at run time (not committed)
  docs/
    TECHNICAL_REPORT.md     The final technical report (Milestone 4)
    ARCHITECTURE.md         Components, request flow, ML pipeline, module table, design decisions
    DEMO_SCRIPT.md          Ten-minute demo for four presenters, fallbacks, examiner Q and A
    RUBRIC_COVERAGE.md      Evidence for each marking criterion, and the remaining gaps
    REGULATORY.md           SFC, KYC/AML, PDPO and data-licence analysis
    figures/                32 figures used by the notebooks and the report
    screenshots/            8 screenshots of the running app
  scripts/
    demo.ps1, demo.sh       Build if needed and start the app
    screenshots.py          Drive the app and save the screenshots
```

## Documentation

| Document | Read it for |
|---|---|
| [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) | The final technical report: method, results, challenges, regulation, scalability, limitations |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the pieces fit: diagrams, module responsibilities, design decisions |
| [SPEC.md](SPEC.md) | Exact function signatures, JSON shapes and the change log |
| [docs/REGULATORY.md](docs/REGULATORY.md) | Hong Kong regulation: SFO licensing, SFC robo-advice rules, suitability, KYC/AML, PDPO, data licences |
| [analysis/README.md](analysis/README.md) | The three notebooks and the meaning of every figure |
| [frontend/README.md](frontend/README.md) | Front-end structure and design notes |
| [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) | The live demo, minute by minute, with likely examiner questions |
| [docs/RUBRIC_COVERAGE.md](docs/RUBRIC_COVERAGE.md) | Where each marking criterion is evidenced |

## Disclaimer

Harbour is an educational prototype built for coursework. It is not investment advice and does not recommend that anyone buy or sell any security. Harbour is not licensed by the Securities and Futures Commission of Hong Kong, does not carry on any regulated activity, holds no client money, executes no trades and performs no identity or anti-money-laundering checks. A real service built on this design would need SFC licences (Type 4 for advising on securities, and Type 9 if it rebalanced with discretion), a compliance function and independent validation of its models. See `docs/REGULATORY.md`.

Backtests and projections are simulations. Past performance does not predict future results, and a model that did well or badly on one 14-year history may behave differently on the next.

Market prices come from Yahoo Finance through the `yfinance` package, which Yahoo's terms allow for personal, non-commercial use only. The committed snapshot must not be redistributed or used commercially. A launch would need a licensed data vendor.
