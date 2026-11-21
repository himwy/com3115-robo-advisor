# Harbour analysis notebooks

Three executed notebooks (outputs kept) are the evidence behind the project's data, machine-learning and portfolio claims. They use the `robo` package for every model and number, so what they show is what the app shows; nothing is re-implemented in a notebook.

| Notebook | Question it answers | Key checks it runs |
|---|---|---|
| `01_data_and_eda.ipynb` | What does the data allow? Quality, fat tails, volatility clustering, the VIX, crisis correlations, the 2022 stock-bond regime change, drawdowns, Hong Kong equities | Data quality table; Jarque-Bera and Ljung-Box tests |
| `02_ml_forecasting.ipynb` | Where does machine learning help? Panel and leakage rule, walk-forward and nested selection, six volatility models, three return models, the IC track record that sizes the views | Feature leakage proofs; stored `model_eval.json` reproduced; nested path and IC path equal `backtest.json`; tilts and core equal `/api/portfolio` |
| `03_portfolio_and_backtest.ipynb` | How is the portfolio built, why this design, and what did the backtest find? Frontiers, estimation error, the three design versions, full metrics, risk targeting, ablations, overlay against the VIX, costs, limitations | The whole backtest is re-run and every metric of every strategy equals `backtest.json`; v3 equals the no-views variant before its first views; the v1 rebuild equals `abl_v1` |

Each notebook starts with "Key findings" (4 to 6 numbered, numeric findings) and each analysis section ends with "What this means for Harbour".

## Rebuild

From the repository root, with the project virtual environment (`nbformat`, `nbconvert` and `ipykernel` are in `requirements.txt`):

```
.venv/Scripts/python.exe analysis/build_notebooks.py            # all three, about 2 minutes
.venv/Scripts/python.exe analysis/build_notebooks.py 03         # one, by number
.venv/Scripts/python.exe analysis/build_notebooks.py --no-execute   # write the notebooks without running them
```

The build writes the notebooks, executes each one in a fresh kernel (`jupyter nbconvert --execute --inplace`, falling back to `python -m nbconvert`), keeps the outputs, fills in the numbers of the text cells and rewrites the figures in `docs/figures/`. The kernel is the `python3` kernel of the virtual environment. No network access is needed: the notebooks read the committed snapshot in `data/` and the cached `data/cache/backtest.json` and `model_eval.json`.

If the data snapshot or the design changes, regenerate the caches first (`python -m robo.forecast`, then `python -m robo.backtest`). The notebooks assert that they agree with the caches and fail loudly if they do not.

## How the notebooks are built

* `notebook_src/NN_name.py` holds each notebook as a plain Python file in the "percent" layout: `# %%` starts a code cell, `# %% [markdown]` starts a text cell whose lines are comments. The analysis stays readable, diff-able and runnable as a script.
* `build_notebooks.py` turns each file into a notebook with `nbformat`, executes it, then fills the numbers into the text.
* **No number in the prose is typed by hand.** Text cells contain placeholders such as `[[spy_vol:.1%]]`; the analysis cells compute the value and register it in a dictionary, and the last cell of the notebook publishes it (`style.publish_findings`). After execution the build replaces each placeholder with its value, so the text cannot disagree with the tables and charts above it.
* `style.py` is the one chart style: white background, charcoal text, grey for context and benchmarks, ink blue (#1F6C9F) for Harbour, a muted red reserved for losses, a pale red-white-blue diverging map for correlations, no top or right spines, a light grid, and a headline that states the finding. Figures are saved at 160 dpi by `style.save`.

Random numbers (bootstrap, permutations) are seeded with `config.SEED`, so a rebuild reproduces the numbers.

## Figures

All figures are written to `docs/figures/` at 160 dpi. Prefixes: `eda_` (notebook 01), `ml_` (02), `portfolio_` and `bt_` (03).

### Notebook 01: data and exploratory analysis

| File | What it shows |
|---|---|
| `eda_growth_of_1.png` | Growth of $1 in each of the 14 ETFs since 2006, log scale, with the crisis windows shaded: equities and gold compounded fastest, and every path crosses the same crises |
| `eda_return_distribution.png` | SPY daily-return histogram against a normal curve (log density) and QQ plots for SPY, EWH and AGG: the tails are far fatter than a bell curve allows |
| `eda_volatility_clustering.png` | Autocorrelation of SPY returns, squared returns and absolute returns, and the lag-1 autocorrelation of all ETFs: direction is unpredictable, size is persistent |
| `eda_rolling_vol.png` | Trailing one-year volatility of SPY, EWH, GLD and AGG: risk is not constant, which is why a fixed covariance matrix is not enough |
| `eda_vix_vs_realised.png` | The VIX against SPY's realised volatility over time and as a scatter with the unbiased line: the VIX anticipates next month's volatility but carries a premium |
| `eda_correlation_crisis.png` | The 14 x 14 correlation matrix in the full sample and in the 2008-09, Feb-Apr 2020 and 2022 windows: equities move as one in a crisis and Treasuries stopped hedging in 2022 |
| `eda_stock_bond_correlation.png` | Rolling 126-day correlation of SPY with IEF and AGG: the stock-bond hedge changed sign in 2022 |
| `eda_drawdowns.png` | Fall from the previous peak for SPY, the 14-ETF equal-weight mix and 60/40: diversification lowers but does not remove deep drawdowns |
| `eda_hong_kong.png` | Rolling correlation of EWH with SPY, EEM and AGG, and growth of $1 for SPY, EWH and EEM: Hong Kong equities behave like emerging-market equities, not like a hedge |

### Notebook 02: machine-learning forecasting

| File | What it shows |
|---|---|
| `ml_target_distribution.png` | Next-month volatility and its logarithm: taking logs removes most of the skewness, which is why the models predict log volatility |
| `ml_walk_forward_scheme.png` | The expanding-window walk-forward: each annual refit is trained on earlier rows and tested only on the next 12 months |
| `ml_vol_model_comparison.png` | RMSE, QLIKE and R-squared of the six volatility models, with the baselines and the selected model marked |
| `ml_spy_actual_vs_predicted.png` | SPY's realised monthly volatility against the selected model's forecast and the naive forecast: the model follows the level but cannot see a shock coming |
| `ml_vol_r2_by_asset.png` | Within-asset out-of-sample R-squared of the selected model against the naive forecast, per ETF |
| `ml_feature_importance.png` | Permutation importance of the volatility model's features: three-month realised volatility does most of the work |
| `ml_error_by_regime.png` | Forecast error and bias in calm, normal and stressed VIX regimes for naive, EWMA and the selected model |
| `ml_return_ic.png` | Mean rank IC of the three return models with 95% intervals, and the rolling 36-month IC: return skill is thin and comes and goes |
| `ml_nested_selection.png` | The model in force at each annual refit when the choice is made only from earlier results (nested selection) |
| `ml_view_skill_path.png` | The IC track record known at each rebalance date, which sizes the return views: zero for the first 24 months, then small and positive |
| `ml_view_tilt_size.png` | Average size of the raw views, the skill-scaled tilt and the market-implied prior at each rebalance date: skill scaling brings the tilt below the prior |
| `ml_confidence_tilt.png` | Today's per-ETF return tilt (raw against skill-scaled) and the Balanced core under no views, skill-scaled views and raw views at two confidence levels |

### Notebook 03: portfolio construction and backtest

| File | What it shows |
|---|---|
| `portfolio_efficient_frontiers.png` | Efficient frontiers from sample inputs, sample mean with a Ledoit-Wolf covariance, and Black-Litterman inputs, with the 10%-volatility portfolio under each |
| `portfolio_estimation_error.png` | 200 bootstrap resamples: weight ranges per ETF, how different two portfolios are, and promised against delivered Sharpe ratio for classic optimisation and the Harbour core |
| `portfolio_profiles_today.png` | The five profile portfolios on the last snapshot date and the ML forecast of each core's volatility against its budget (the overlay's trigger) |
| `bt_design_target_weights.png` | Monthly target weights of v1, v2, v3 and the no-views variant: the corner-solution churn of the early designs and the calm of a stable core |
| `bt_design_subperiods.png` | Return in the 24 view-free months and Sharpe ratio in the months with views, by design: where v3's gain over v2 comes from |
| `bt_growth_drawdown.png` | Growth of 1 and fall from the previous peak for Harbour Balanced against 60/40, equal weight, classic Markowitz and minimum variance |
| `bt_profiles_growth.png` | Growth of 1 and drawdowns for the five Harbour profiles against 60/40 |
| `bt_risk_targeting.png` | Realised volatility against each profile's budget for v1 and v3, and worst drawdown by profile |
| `bt_ablation.png` | Sharpe ratio, worst drawdown and turnover for the Balanced portfolio with one component changed at a time |
| `bt_overlay_vs_vix.png` | The VIX and the share of the core the ML and EWMA overlays move into short-term Treasuries at each rebalance, with today's value |
| `bt_turnover_costs.png` | Rolling turnover of the three designs and the no-views variant, and the return lost to trading costs by strategy |
