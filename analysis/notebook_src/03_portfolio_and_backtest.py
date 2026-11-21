# %% [markdown]
# # 03. Portfolio construction and backtest
#
# This notebook shows how Harbour turns forecasts into portfolios, why the design looks the way it does, and what the walk-forward backtest says about it. It is deliberately a story with a verdict, not a showcase: the design went through three versions, each one a response to what the previous backtest showed, and the final numbers are reported as they came out. Everything is computed with the `robo` package, so it matches the app, and the notebook re-runs the whole backtest and checks it against `data/cache/backtest.json` before using it.
#
# ## Key findings
#
# 1. **Harbour keeps its risk promises.** Over [[start_date]] to [[end_date]] ([[n_rebalances:.0f]] monthly rebalances, [[cost_bps:.0f]] bps per unit traded) the realised volatility of the five profiles is between [[ratio_min:.2f]] and [[ratio_max:.2f]] times their budget, and never above it. The overlay cuts the Balanced portfolio's worst drawdown from [[dd_no_overlay:.1%]] to [[dd_balanced:.1%]], and its loss in the 2020 crash window from [[crash_no_overlay:.1%]] to [[crash_balanced:.1%]].
# 2. **It does not beat the best simple benchmarks in this sample.** Balanced earned a Sharpe ratio of [[sharpe_balanced:.2f]] and [[cagr_balanced:.2%]] a year; 60/40 earned [[sharpe_sixty_forty:.2f]] and [[cagr_sixty_forty:.2%]], and equal weight [[sharpe_equal_weight:.2f]]. The sample is a long US-equity bull market that favours 60/40, and the Sharpe gap to 60/40 ([[gap_sixty_forty:+.2f]] with a 90% bootstrap interval of [[gap_sixty_forty_low:+.2f]] to [[gap_sixty_forty_high:+.2f]]) is a feature of this [[years:.1f]]-year sample, not noise (section 10).
# 3. **Each design step helped, by less than the headline suggests.** Balanced went from v1 (Sharpe [[sharpe_v1:.2f]], turnover [[turnover_v1:.0%]] a month, cost drag [[drag_v1:.2f]] points a year) to v2 ([[sharpe_v2:.2f]], [[turnover_v2:.0%]], [[drag_v2:.2f]]) to the frozen v3 ([[sharpe_balanced:.2f]], [[turnover_balanced:.0%]], [[drag_balanced:.2f]]).
# 4. **The gain from v2 to v3 comes from months in which v3 holds no views.** For the first [[n_view_free:.0f]] months the track record is too short and v3 holds no return views: it earned [[warmup_v3:+.1%]] against [[warmup_v2:+.1%]] for v2. Once the views are active, v3 has a Sharpe ratio of [[active_sharpe_v3:.2f]] against [[active_sharpe_v2:.2f]] for v2 and [[active_sharpe_none:.2f]] for the same portfolio without return views. Skill-scaled views fixed the failure they were designed for (oversized views) but did not add value.
# 5. **The machine-learning volatility overlay works as a risk control, but a simple EWMA does as well.** With the ML overlay Balanced has a Sharpe ratio of [[sharpe_balanced:.2f]] and a worst drawdown of [[dd_balanced:.1%]]; with a RiskMetrics EWMA overlay [[sharpe_ewma:.2f]] and [[dd_ewma:.1%]]; the two scale series correlate at [[scale_corr:.2f]]. The better QLIKE of the ML model (notebook 02) did not become a portfolio edge.
# 6. **Classic optimisation is an error maximiser; Harbour's core is not.** In [[n_resamples:.0f]] bootstrap resamples of five years of monthly returns, two classic max-Sharpe portfolios differ by [[classic_distance:.0%]] of the portfolio on average and promise a Sharpe ratio of [[classic_in_sample:.2f]] but deliver [[classic_oob:.2f]] on months they did not see; the Harbour core differs by [[harbour_distance:.0%]] and delivers [[harbour_oob:.2f]].

# %%
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

sys.path.insert(0, str(Path.cwd()))
import style
from robo.advisor import build_portfolio
from robo.backtest import month_label, performance_metrics, run_backtest, simulate, snapshot_at
from robo.config import (CACHE_DIR, COV_LOOKBACK_DAYS, MONTHS, SAMPLE_MEAN_LOOKBACK_MONTHS, SEED, TICKERS, TRADING_DAYS,
                         TRANSACTION_COST_BPS, VIEW_CONFIDENCE)
from robo.construction import equilibrium_prior, harbour_construction, skill_scaled_views
from robo.data import daily_returns, load_macro, load_prices, monthly_returns, risk_free_annual_latest, risk_free_daily
from robo.forecast import build_panel, forecast, return_model_ic, walk_forward_predictions_nested
from robo.optimizer import (black_litterman, efficient_frontier, ledoit_wolf_cov, max_return_for_vol, max_sharpe,
                            portfolio_stats, sample_cov)
from robo.risk_profile import PROFILES

warnings.filterwarnings("ignore", category=FutureWarning)
style.apply()

prices, macro = load_prices(), load_macro()
asset_returns = daily_returns(prices)
stored = json.loads((CACHE_DIR / "backtest.json").read_text(encoding="utf-8"))
stored_by_key = {entry["key"]: entry for entry in stored["strategies"]}
kf: dict[str, float | str] = {}     # every number quoted in the text cells; published by the last cell

# %% [markdown]
# ## 0. Re-running the backtest
#
# The notebook does not just read `backtest.json`: it runs the backtest again from the data snapshot (about half a minute) and asserts that every metric of every strategy equals the stored value. That gives the notebook the full daily paths, the monthly targets and the overlay scales, which the file does not keep, and it proves that the numbers below are the numbers the app shows.
#
# **How a backtest works here.** At the close of the last trading day of each month the strategy sees only data up to that day, builds a target portfolio, and trades to it if the rules say so; the portfolio then drifts with prices until the next month. Every ML forecast comes from models refitted on rows that had finished by then, with the choice of model itself made only from earlier out-of-sample results (notebook 02, nested selection). A trade costs 10 basis points per unit of value bought or sold. All figures are net of costs.

# %%
panel = build_panel(prices, macro)
nested = walk_forward_predictions_nested(panel)
bt = run_backtest(prices, macro, nested)
strategy_by_key = {s.key: s for s in bt.strategies}
net_metrics = {key: performance_metrics(sim.returns, bt.rf_daily, sim.turnover) for key, sim in bt.simulations.items()}
for key, metrics in net_metrics.items():
    for name, value in stored_by_key[key]["metrics"].items():
        assert abs(metrics[name] - value) < 2e-6, (key, name, metrics[name], value)
assert bt.solver_fallbacks == 0
print(f"Check passed: {len(net_metrics)} strategies x {len(metrics)} metrics reproduce data/cache/backtest.json; optimiser fallbacks: {bt.solver_fallbacks}.")

SHORT = {"equal_weight": "Equal weight", "sixty_forty": "60/40", "max_sharpe_sample": "Classic Markowitz", "min_variance": "Minimum variance",
         "robo_1": "Harbour 1 Conservative", "robo_2": "Harbour 2 Mod. Conservative", "robo_3": "Harbour 3 Balanced (v3)",
         "robo_4": "Harbour 4 Growth", "robo_5": "Harbour 5 Aggressive", "abl_v1": "v1: ML covariance, no overlay",
         "abl_v2": "v2: raw views", "abl_no_overlay": "No overlay", "abl_ewma_overlay": "EWMA overlay",
         "abl_no_views": "No return views", "abl_no_band": "No band", "abl_conf_100": "Views at 100% confidence"}
rebalance_dates = bt.targets["robo_3"].index
kf["start_date"], kf["end_date"] = bt.start.strftime("%d %b %Y"), bt.end.strftime("%d %b %Y")
kf["n_rebalances"], kf["cost_bps"] = len(rebalance_dates), bt.cost_bps
kf["years"] = (bt.end - bt.start).days / 365.25

# %% [markdown]
# ## 1. Efficient frontiers: the same assets, three sets of inputs
#
# Modern Portfolio Theory (Markowitz, 1952) chooses weights from two inputs: expected returns and a covariance matrix. Both have to be estimated, and the quality of the answer depends on the quality of the estimates much more than on the optimiser. The chart compares the efficient frontier (the highest expected return for each level of volatility, long-only, at most 35% in one ETF) built from three input sets on the same date:
#
# * **Sample inputs**: the average and covariance of the last 60 monthly returns, the textbook recipe.
# * **Sample mean with a Ledoit-Wolf covariance**: the covariance is shrunk towards a calm, structured target (Ledoit and Wolf, 2004), which removes much of the noise in the correlations.
# * **Black-Litterman returns with a Ledoit-Wolf covariance (Harbour)**: expected returns start from the market-implied equilibrium and are tilted by the skill-scaled ML views (He and Litterman, 1999; Black and Litterman, 1992).

# %%
rf_now = risk_free_annual_latest(macro)
lw_cov = ledoit_wolf_cov(asset_returns.tail(COV_LOOKBACK_DAYS), TRADING_DAYS)
monthly = monthly_returns(prices)
recent = monthly.tail(SAMPLE_MEAN_LOOKBACK_MONTHS)
mu_sample, cov_sample = recent.mean() * MONTHS, sample_cov(recent, MONTHS)
live = forecast(prices, macro)
live_ic = return_model_ic(panel, live["asof"], live["selected"]["ret"])
live_prior = equilibrium_prior(lw_cov)
live_views = skill_scaled_views(live_prior, live["views"] / MONTHS, live["vol"], live_ic)
live_posterior = black_litterman(live_prior, lw_cov, live_views, VIEW_CONFIDENCE)

INPUTS = {"Sample mean and covariance": (mu_sample, cov_sample),
          "Sample mean, Ledoit-Wolf covariance": (mu_sample, lw_cov),
          "Black-Litterman returns, Ledoit-Wolf covariance (Harbour)": (rf_now + live_posterior, lw_cov)}
BALANCED_BUDGET = 0.10
frontiers = {name: efficient_frontier(mu, cov, 40) for name, (mu, cov) in INPUTS.items()}
balanced_core = {name: max_return_for_vol(mu, cov, BALANCED_BUDGET) for name, (mu, cov) in INPUTS.items()}
promised = pd.DataFrame({name: portfolio_stats(balanced_core[name], mu, cov, rf_now) for name, (mu, cov) in INPUTS.items()}).T
promised["Largest weight"] = [float(w.max()) for w in balanced_core.values()]
promised["Effective number of ETFs"] = [float(1.0 / (w ** 2).sum()) for w in balanced_core.values()]
promised["Max-Sharpe ratio"] = [float(portfolio_stats(max_sharpe(mu, cov, rf_now), mu, cov, rf_now)["sharpe"]) for mu, cov in INPUTS.values()]
display(style.table_style(promised.rename(columns={"return": "Promised return", "volatility": "Volatility", "sharpe": "Sharpe at this risk"}),
                          {"Promised return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe at this risk": "{:.2f}", "Largest weight": "{:.0%}",
                           "Effective number of ETFs": "{:.1f}", "Max-Sharpe ratio": "{:.2f}"}))
names = list(INPUTS)
kf["promise_sample"], kf["promise_harbour"] = float(promised.loc[names[0], "return"]), float(promised.loc[names[2], "return"])
kf["max_sharpe_sample"], kf["max_sharpe_harbour"] = float(promised.loc[names[0], "Max-Sharpe ratio"]), float(promised.loc[names[2], "Max-Sharpe ratio"])
kf["effective_n_sample"], kf["effective_n_harbour"] = float(promised.loc[names[0], "Effective number of ETFs"]), float(promised.loc[names[2], "Effective number of ETFs"])
kf["largest_sample"], kf["largest_harbour"] = float(promised.loc[names[0], "Largest weight"]), float(promised.loc[names[2], "Largest weight"])
top_sample = mu_sample.sort_values(ascending=False)
kf["top_sample_asset"], kf["top_sample_return"] = str(top_sample.index[0]), float(top_sample.iloc[0])
kf["second_sample_asset"], kf["second_sample_return"] = str(top_sample.index[1]), float(top_sample.iloc[1])
kf["frontier_asof"] = prices.index[-1].strftime("%d %b %Y")
kf["n_holdings_sample"] = int((balanced_core[names[0]] > 0.01).sum())

# %%
fig, (ax_frontier, ax_weights) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
line_style = {names[0]: (style.BENCH[1], "-"), names[1]: (style.BENCH[0], "--"), names[2]: (style.INK, "-")}
for name, points in frontiers.items():
    colour, dashes = line_style[name]
    ax_frontier.plot([p["volatility"] for p in points], [p["return"] for p in points], color=colour, ls=dashes, lw=2.0 if colour == style.INK else 1.5, label=name)
lw_vol = pd.Series(np.sqrt(np.diag(lw_cov)), index=lw_cov.index)
ax_frontier.scatter(lw_vol, rf_now + live_posterior, s=14, color=style.GREY, zorder=3)
for ticker in ("SPY", "EEM", "TLT", "GLD", "SHY"):
    ax_frontier.annotate(ticker, (lw_vol[ticker], rf_now + live_posterior[ticker]), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=style.GREY)
for profile in PROFILES:
    ax_frontier.axvline(profile["target_vol"], color=style.GRID, lw=0.9, zorder=0)
    ax_frontier.text(profile["target_vol"], 0.015, str(profile["level"]), transform=ax_frontier.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=style.GREY)
style.percent_axis(ax_frontier)
style.percent_axis(ax_frontier, axis="x")
ax_frontier.set_xlabel("Volatility (the five profile budgets are marked 1 to 5)")
ax_frontier.set_ylabel("Expected return")
ax_frontier.set_title(f"Efficient frontiers, long-only, {kf['frontier_asof']}")
ax_frontier.legend(loc="lower right", fontsize=8, bbox_to_anchor=(1.0, 0.04))
weights_table = pd.DataFrame(balanced_core).T.rename(index={names[0]: "Sample mean and covariance", names[1]: "Sample mean,\nLedoit-Wolf covariance",
                                                              names[2]: "Black-Litterman,\nLedoit-Wolf (Harbour)"})
style.stack_weights(ax_weights, weights_table)
ax_weights.set_title("Portfolio with 10% volatility under each set of inputs")
ax_weights.legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, handlelength=1.2, columnspacing=0.9)
style.headline(fig, f"Sample inputs promise {kf['promise_sample']:.1%} at 10% volatility from {kf['n_holdings_sample']:.0f} recent winners; Harbour's inputs promise {kf['promise_harbour']:.1%}")
style.save(fig, "portfolio_efficient_frontiers")
plt.show()

# %% [markdown]
# The sample inputs are dominated by the last five years' winners: [[top_sample_asset]] averaged [[top_sample_return:.1%]] a year and [[second_sample_asset]] [[second_sample_return:.1%]]. With those inputs the best 10%-volatility portfolio promises [[promise_sample:.1%]] a year, holds an effective [[effective_n_sample:.1f]] ETFs (largest weight [[largest_sample:.0%]]) and the maximum-Sharpe portfolio promises a Sharpe ratio of [[max_sharpe_sample:.2f]]. The Harbour inputs promise [[promise_harbour:.1%]], an effective [[effective_n_harbour:.1f]] ETFs and a maximum Sharpe ratio of [[max_sharpe_harbour:.2f]]. These are *promises*: the next section tests how much the sample-input promise is worth.
#
# ### What this means for Harbour
#
# The frontier is only as good as its inputs, so Harbour builds the inputs with care: the covariance is shrunk, the expected returns start from what the market itself implies and receive only a small tilt, and the volatility forecast, which machine learning does well, is used where it helps (the overlay). The five profile budgets (4%, 7%, 10%, 13%, 16%) are points on this frontier, each reached with the highest-return mix the inputs allow.

# %% [markdown]
# ## 2. Estimation error: why classic optimisation is unstable
#
# Michaud (1989) called mean-variance optimisation an *error maximiser*: it puts the most weight on the assets whose estimated return is most overstated, and the estimates are noisy. The experiment: draw 60 months with replacement from the full [[history_years:.0f]]-year history of monthly returns (a bootstrap, [[n_resamples:.0f]] times), as if five years of data had been collected on [[n_resamples:.0f]] parallel Earths, and build portfolios from each resample with three recipes. Months that a resample did not draw are *out of bag* and measure how each portfolio would have done on data it never saw.
#
# * **Classic**: maximum Sharpe ratio from the sample mean and covariance (what the benchmark "Classic Markowitz" in the backtest does).
# * **Sample returns, shrunk covariance**: highest sample-mean return within a 10% volatility budget, Ledoit-Wolf covariance. This isolates the effect of the return input.
# * **Harbour core**: highest return within the 10% budget using the equilibrium prior and the Ledoit-Wolf covariance, without return views (the stable part of the design; the ML views need daily features and cannot be bootstrapped in months).

# %%
N_RESAMPLES, WINDOW_MONTHS = 200, 60
rf_monthly = ((1.0 + risk_free_daily(macro)).resample("ME").prod() - 1.0).reindex(monthly.index).to_numpy()
rng = np.random.default_rng(SEED)
RECIPES = ["Classic max Sharpe", "Sample returns, shrunk covariance", "Harbour core (equilibrium prior)"]
boot_weights: dict[str, list[pd.Series]] = {name: [] for name in RECIPES}
boot_sharpe: dict[str, dict[str, list[float]]] = {name: {"in": [], "out": []} for name in RECIPES}


def monthly_sharpe(weights: pd.Series, rows: np.ndarray) -> float:
    """Annualised Sharpe ratio of a constant-weight portfolio over the given months of the full history."""
    excess = monthly.to_numpy()[rows] @ weights.to_numpy() - rf_monthly[rows]
    return float(excess.mean() / excess.std(ddof=1) * np.sqrt(MONTHS))


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    for _ in range(N_RESAMPLES):
        drawn = rng.integers(0, len(monthly), WINDOW_MONTHS)
        left_out = np.setdiff1d(np.arange(len(monthly)), drawn)
        sample = monthly.iloc[drawn]
        mean_return, shrunk = sample.mean() * MONTHS, ledoit_wolf_cov(sample, MONTHS)
        built = {RECIPES[0]: max_sharpe(mean_return, sample_cov(sample, MONTHS), rf_now),
                 RECIPES[1]: max_return_for_vol(mean_return, shrunk, BALANCED_BUDGET),
                 RECIPES[2]: max_return_for_vol(equilibrium_prior(shrunk), shrunk, BALANCED_BUDGET)}
        for name, weights in built.items():
            boot_weights[name].append(weights)
            boot_sharpe[name]["in"].append(monthly_sharpe(weights, drawn))
            boot_sharpe[name]["out"].append(monthly_sharpe(weights, left_out))
kf["n_resamples"], kf["boot_fallbacks"] = N_RESAMPLES, len(caught)
kf["history_years"] = len(monthly) / MONTHS
print(f"{N_RESAMPLES} resamples of {WINDOW_MONTHS} months, {len(left_out)} months out of bag in the last one; optimiser fallbacks: {len(caught)}")

pair_rng = np.random.default_rng(SEED)
pairs = pair_rng.integers(0, N_RESAMPLES, size=(4000, 2))
pairs = pairs[pairs[:, 0] != pairs[:, 1]]
summary_rows, distances = {}, {}
for name in RECIPES:
    frame = pd.DataFrame(boot_weights[name])
    distances[name] = 0.5 * np.abs(frame.to_numpy()[pairs[:, 0]] - frame.to_numpy()[pairs[:, 1]]).sum(axis=1)
    top_counts = frame.idxmax(axis=1).value_counts(normalize=True)
    summary_rows[name] = {"Weight spread across resamples (sd, points)": float(frame.std().mean()),
                          "Typical distance between two resamples": float(distances[name].mean()),
                          "Resamples with the modal top holding": float(top_counts.iloc[0]),
                          "Different ETFs that are the top holding": int(len(top_counts)),
                          "Sharpe on the months drawn": float(np.mean(boot_sharpe[name]["in"])),
                          "Sharpe on months left out": float(np.mean(boot_sharpe[name]["out"]))}
bootstrap = pd.DataFrame(summary_rows).T
display(style.table_style(bootstrap, {"Weight spread across resamples (sd, points)": "{:.1%}", "Typical distance between two resamples": "{:.0%}",
                                      "Resamples with the modal top holding": "{:.0%}", "Different ETFs that are the top holding": "{:.0f}",
                                      "Sharpe on the months drawn": "{:.2f}", "Sharpe on months left out": "{:.2f}"}))
kf["classic_distance"], kf["harbour_distance"] = float(bootstrap.loc[RECIPES[0], "Typical distance between two resamples"]), float(bootstrap.loc[RECIPES[2], "Typical distance between two resamples"])
kf["shrunk_distance"] = float(bootstrap.loc[RECIPES[1], "Typical distance between two resamples"])
kf["classic_in_sample"], kf["classic_oob"] = float(bootstrap.loc[RECIPES[0], "Sharpe on the months drawn"]), float(bootstrap.loc[RECIPES[0], "Sharpe on months left out"])
kf["harbour_in_sample"], kf["harbour_oob"] = float(bootstrap.loc[RECIPES[2], "Sharpe on the months drawn"]), float(bootstrap.loc[RECIPES[2], "Sharpe on months left out"])
kf["classic_top_changes"], kf["harbour_top_changes"] = int(bootstrap.loc[RECIPES[0], "Different ETFs that are the top holding"]), int(bootstrap.loc[RECIPES[2], "Different ETFs that are the top holding"])
kf["classic_spread"], kf["harbour_spread"] = float(bootstrap.loc[RECIPES[0], "Weight spread across resamples (sd, points)"]), float(bootstrap.loc[RECIPES[2], "Weight spread across resamples (sd, points)"])

# %%
fig, (ax_range, ax_dist, ax_sharpe) = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.5, 1, 1]})
colours = {RECIPES[0]: style.LOSS, RECIPES[1]: style.BENCH[1], RECIPES[2]: style.INK}
position = np.arange(len(TICKERS))
for offset, name in zip((-0.2, 0.0, 0.2), RECIPES):
    frame = pd.DataFrame(boot_weights[name])[list(TICKERS)]
    low, mid, high = frame.quantile(0.05), frame.median(), frame.quantile(0.95)
    ax_range.vlines(position + offset, low, high, color=colours[name], lw=3.0, alpha=0.55)
    ax_range.scatter(position + offset, mid, s=14, color=colours[name], zorder=3, label=name)
ax_range.set_xticks(position, TICKERS, fontsize=8)
style.percent_axis(ax_range)
ax_range.set_title("Weight in each ETF across resamples: median and 5th to 95th percentile")
ax_range.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8)
for name in RECIPES:
    ax_dist.hist(distances[name], bins=np.linspace(0, 1, 26), weights=np.full(len(distances[name]), 1.0 / len(distances[name])), color=colours[name], alpha=0.65, label=name)
style.percent_axis(ax_dist, axis="x")
style.percent_axis(ax_dist)
ax_dist.set_ylabel("Share of pairs of resamples")
ax_dist.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8)
ax_dist.set_xlabel("Share of the portfolio that differs between two resamples")
ax_dist.set_title("How different are two portfolios built from the same world?")
ax_sharpe.bar(np.arange(3) - 0.2, [bootstrap.loc[n, "Sharpe on the months drawn"] for n in RECIPES], width=0.4, color=style.BENCH[2], label="Months the optimiser saw")
ax_sharpe.bar(np.arange(3) + 0.2, [bootstrap.loc[n, "Sharpe on months left out"] for n in RECIPES], width=0.4, color=[colours[n] for n in RECIPES], label="Months left out")
for position, name in enumerate(RECIPES):
    ax_sharpe.text(position - 0.2, bootstrap.loc[name, "Sharpe on the months drawn"], f"{bootstrap.loc[name, 'Sharpe on the months drawn']:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax_sharpe.text(position + 0.2, bootstrap.loc[name, "Sharpe on months left out"], f"{bootstrap.loc[name, 'Sharpe on months left out']:.2f}", ha="center", va="bottom", fontsize=8.5)
ax_sharpe.set_xticks(range(3), ["Classic", "Sample returns,\nshrunk cov.", "Harbour core"], fontsize=8.5)
ax_sharpe.set_title("Sharpe ratio: promised against delivered")
ax_sharpe.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8)
style.headline(fig, f"Two classic portfolios from the same world differ by {kf['classic_distance']:.0%}; Harbour's core by {kf['harbour_distance']:.0%}, and it delivers what it promises")
style.save(fig, "portfolio_estimation_error")
plt.show()

# %% [markdown]
# Classic maximum-Sharpe weights depend heavily on which five years happened to be observed: across resamples the weight of an ETF has a standard deviation of [[classic_spread:.1%]] (against [[harbour_spread:.1%]] for the Harbour core), [[classic_top_changes:.0f]] different ETFs end up as the largest holding (against [[harbour_top_changes:.0f]]), and two portfolios differ by [[classic_distance:.0%]] of their value on average. Shrinking the covariance alone barely helps ([[shrunk_distance:.0%]] against [[classic_distance:.0%]]): the sample-mean return input is the main culprit. The classic portfolio's Sharpe ratio on the months it was fitted to is [[classic_in_sample:.2f]]; on months it did not see it falls to [[classic_oob:.2f]]. The Harbour core promises less and delivers about the same: [[harbour_in_sample:.2f]] on the months drawn and [[harbour_oob:.2f]] on the rest.
#
# ### What this means for Harbour
#
# Estimation error is the central problem of portfolio optimisation, and this experiment is the justification for three design choices: expected returns start from the equilibrium prior instead of historical averages, the covariance is shrunk, and the machine-learning return forecasts only tilt the prior. The same instability returns whenever the *inputs* move month to month, which is the story of the next section.

# %% [markdown]
# ## 3. The five profile portfolios today
#
# The portfolios below are what the app recommends on the last day of the snapshot. They are built by `robo.advisor.build_portfolio`, which calls the same `harbour_construction` as the backtest: a Ledoit-Wolf core with skill-scaled ML views, then the ML volatility overlay.

# %%
portfolios = {profile["level"]: build_portfolio(level=profile["level"]) for profile in PROFILES}
labels_now = {level: f"{level} {p['profile_name']} ({p['target_vol']:.0%})" for level, p in portfolios.items()}
weights_now = pd.DataFrame({labels_now[level]: {h["ticker"]: h["weight"] for h in p["holdings"]} for level, p in portfolios.items()}).T[list(TICKERS)]
now_table = pd.DataFrame({labels_now[level]: {"Expected return": p["expected_return"], "Forecast volatility": p["volatility"], "Sharpe": p["sharpe"],
                                              "Core volatility forecast": p["overlay"]["core_forecast_vol"], "Share of core kept": p["overlay"]["scale"],
                                              "Short-term Treasuries (SHY)": next(h["weight"] for h in p["holdings"] if h["ticker"] == "SHY"),
                                              "Equity and real estate": sum(c["weight"] for c in p["by_class"] if c["asset_class"] in ("Equity", "Real estate"))}
                          for level, p in portfolios.items()}).T
display(style.table_style(now_table, {"Expected return": "{:.2%}", "Forecast volatility": "{:.1%}", "Sharpe": "{:.2f}", "Core volatility forecast": "{:.1%}",
                                      "Share of core kept": "{:.2f}", "Short-term Treasuries (SHY)": "{:.1%}", "Equity and real estate": "{:.1%}"}))
kf["today"] = portfolios[3]["asof"]
kf["vix_today"] = float(macro["VIX"].iloc[-1])
kf["scale_balanced_today"] = float(portfolios[3]["overlay"]["scale"])
kf["core_vol_balanced_today"] = float(portfolios[3]["overlay"]["core_forecast_vol"])
kf["shy_balanced_today"] = float(now_table.iloc[2]["Short-term Treasuries (SHY)"])
kf["return_balanced_today"], kf["sharpe_balanced_today"] = float(portfolios[3]["expected_return"]), float(portfolios[3]["sharpe"])
kf["scale_range_low"], kf["scale_range_high"] = float(now_table["Share of core kept"].min()), float(now_table["Share of core kept"].max())
kf["equity_conservative"], kf["equity_aggressive"] = float(now_table.iloc[0]["Equity and real estate"]), float(now_table.iloc[4]["Equity and real estate"])

# %%
fig, (ax_mix, ax_risk) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
style.stack_weights(ax_mix, weights_now)
ax_mix.set_title(f"Recommended weights, {kf['today']} (target volatility in brackets)")
ax_mix.legend(ncol=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, handlelength=1.2, columnspacing=0.9)
rows = np.arange(len(PROFILES))
ax_risk.barh(rows, now_table["Core volatility forecast"], height=0.55, color=style.BENCH[2], label="ML forecast of the core's volatility")
ax_risk.scatter([p["target_vol"] for p in PROFILES], rows, marker="|", s=420, color=style.INK, linewidths=2.2, zorder=3, label="Client's volatility budget")
ax_risk.set_yticks(rows, [str(level) for level in portfolios], fontsize=9)
ax_risk.set_ylabel("Profile")
ax_risk.invert_yaxis()
style.percent_axis(ax_risk, axis="x")
ax_risk.grid(axis="y", visible=False)
ax_risk.grid(axis="x")
ax_risk.set_title("The overlay acts when the forecast exceeds the budget")
ax_risk.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8)
style.headline(fig, f"With the VIX at {kf['vix_today']:.0f}, every profile keeps only {kf['scale_range_low']:.0%} to {kf['scale_range_high']:.0%} of its core; the rest waits in short-term Treasuries")
style.save(fig, "portfolio_profiles_today")
plt.show()

# %% [markdown]
# On [[today]] the VIX is [[vix_today:.1f]] and the ML model forecasts a volatility of [[core_vol_balanced_today:.1%]] for the Balanced core, against a 10% budget, so the overlay keeps [[scale_balanced_today:.0%]] of the core and parks the rest in SHY, which brings the SHY weight to [[shy_balanced_today:.0%]]. The forecast volatility of the final portfolio equals the budget; expected return is [[return_balanced_today:.2%]] and the Sharpe ratio [[sharpe_balanced_today:.2f]]. The equity and real-estate share rises from [[equity_conservative:.0%]] for the Conservative profile to [[equity_aggressive:.0%]] for Aggressive, and the overlay lowers all five when the forecast says the budget would otherwise be exceeded.

# %% [markdown]
# ## 4. The design story: three versions of Harbour
#
# The final design was not found by one clean idea. It came from running the backtest, reading what it said, and fixing the diagnosed problem, three times. The story is told here with the numbers of each step, because the diagnosis is the real intellectual content, and because a reader should know how much the final design was shaped by the data it is judged on (section 10).
#
# | Version | Idea | What the backtest then showed |
# |---|---|---|
# | **v1** | Re-optimise every month: ML covariance inside the equilibrium prior and the volatility constraint, ML return views at face value, full rebalancing | Churn and costs: one-way turnover of [[turnover_v1:.0%]] a month, Sharpe [[sharpe_v1:.2f]] |
# | **v2** | Give each estimate the job it is good at: slow Ledoit-Wolf core, ML volatility overlay, 5-point rebalancing band | Risk now inside the budget, but raw return views still churn the core: turnover [[turnover_v2:.0%]], Sharpe [[sharpe_v2:.2f]] |
# | **v3** (frozen) | Size the views by demonstrated skill, `alpha = IC x volatility x score`; no views until the model has a 24-month track record | Turnover [[turnover_balanced:.0%]], Sharpe [[sharpe_balanced:.2f]]; the views are no longer oversized, but still do not pay |
#
# The v3 rule was written into the project specification before any v3 result existed, and the design was frozen afterwards: nothing in the table below was tuned after seeing it.

# %%
FIRST_VIEW = nested.skill[nested.skill > 0].index[0]
split_date = next(date for date in rebalance_dates if month_label(date) == FIRST_VIEW)
view_free_dates = rebalance_dates[rebalance_dates < split_date]
kf["n_view_free"] = len(view_free_dates)
kf["first_view_month"] = FIRST_VIEW.strftime("%B %Y")
# Before the split date the IC is zero, so v3 holds no return views: its targets must equal the no-views variant's.
assert float((bt.targets["robo_3"].loc[view_free_dates] - bt.targets["abl_no_views"].loc[view_free_dates]).abs().max().max()) < 1e-9
assert float((bt.targets["robo_3"].loc[split_date:] - bt.targets["abl_no_views"].loc[split_date:]).abs().max().max()) > 0.01
print(f"Check passed: for the first {len(view_free_dates)} rebalances v3 and the no-views variant choose identical portfolios; from {split_date.date()} they differ.")

gross_cagr = {key: performance_metrics(simulate(asset_returns, bt.targets[key], bt.end, 0.0, strategy_by_key[key].band).returns, bt.rf_daily,
                                       bt.simulations[key].turnover)["cagr"] for key in strategy_by_key}
months_traded = {key: float(sim.traded.mean()) for key, sim in bt.simulations.items()}
target_change = {key: float(bt.targets[key].diff().abs().sum(axis=1).iloc[1:].mean() / 2.0) for key in strategy_by_key}
cost_drag = {key: (gross_cagr[key] - net_metrics[key]["cagr"]) * 100.0 for key in strategy_by_key}      # percentage points a year

DESIGNS = ["abl_v1", "abl_v2", "robo_3", "abl_no_views"]
REFERENCE = ["sixty_forty", "equal_weight"]


def design_row(key: str) -> dict[str, float]:
    """One line of the comparison tables: net and gross growth, risk, trading and the overlay."""
    m = net_metrics[key]
    return {"CAGR": m["cagr"], "CAGR before costs": gross_cagr[key], "Cost drag (points)": cost_drag[key], "Volatility": m["volatility"],
            "Sharpe": m["sharpe"], "Sortino": m["sortino"], "Max drawdown": m["max_drawdown"], "Turnover per month": m["avg_turnover"],
            "Months traded": months_traded[key], "Target change per month": target_change[key]}


design_table = pd.DataFrame({SHORT[key]: design_row(key) for key in DESIGNS + REFERENCE}).T
display(style.table_style(design_table, {"CAGR": "{:.2%}", "CAGR before costs": "{:.2%}", "Cost drag (points)": "{:.2f}", "Volatility": "{:.2%}", "Sharpe": "{:.2f}",
                                         "Sortino": "{:.2f}", "Max drawdown": "{:.1%}", "Turnover per month": "{:.1%}", "Months traded": "{:.0%}",
                                         "Target change per month": "{:.1%}"}))
for tag, key in (("v1", "abl_v1"), ("v2", "abl_v2"), ("balanced", "robo_3"), ("none", "abl_no_views"), ("sixty_forty", "sixty_forty"), ("equal_weight", "equal_weight")):
    kf[f"sharpe_{tag}"], kf[f"cagr_{tag}"] = net_metrics[key]["sharpe"], net_metrics[key]["cagr"]
    kf[f"vol_{tag}"], kf[f"dd_{tag}"] = net_metrics[key]["volatility"], net_metrics[key]["max_drawdown"]
    kf[f"turnover_{tag}"], kf[f"drag_{tag}"], kf[f"gross_{tag}"] = net_metrics[key]["avg_turnover"], cost_drag[key], gross_cagr[key]
    kf[f"traded_{tag}"], kf[f"change_{tag}"] = months_traded[key], target_change[key]
kf["sortino_balanced"] = net_metrics["robo_3"]["sortino"]

# %% [markdown]
# ### Step 1: v1, and the diagnosis of corner-solution instability
#
# v1 fed the machine-learning covariance into the optimiser (twice: in the equilibrium prior and in the volatility constraint) and rebalanced fully every month. The first backtest was disappointing for a reason visible in the top row of the chart: the target weights jump from month to month. The portfolio is the solution of "maximise return subject to a volatility ceiling" with a 35% cap, and such a problem has *corner solutions*: whichever few assets look best in this month's estimates receive the cap, the rest receive nothing, and a small change in the estimates (a new covariance forecast every month) moves the corner. Trading from corner to corner cost [[drag_v1:.2f]] points of return a year and, with a turnover of [[turnover_v1:.0%]] a month, left Balanced with a Sharpe ratio of [[sharpe_v1:.2f]] and a volatility of [[vol_v1:.2%]] against a 10% budget. This is Michaud's error maximisation in the time dimension.

# %%
fig, axes = plt.subplots(4, 1, figsize=(11.5, 9.2), sharex=True)
for ax, key in zip(axes, DESIGNS):
    targets = bt.targets[key]
    ax.stackplot(targets.index, [targets[t] for t in TICKERS], colors=[style.ASSET_COLOURS[t] for t in TICKERS], linewidth=0)
    ax.set_ylim(0, 1)
    ax.set_xlim(targets.index[0], targets.index[-1])
    style.percent_axis(ax)
    ax.grid(False)
    ax.set_title(f"{SHORT[key]}: the target moves {target_change[key]:.0%} a month, net Sharpe ratio {net_metrics[key]['sharpe']:.2f}", fontsize=9.5)
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=style.ASSET_COLOURS[t]) for t in TICKERS], labels=list(TICKERS), ncol=14, loc="lower center",
           bbox_to_anchor=(0.5, -0.025), fontsize=8, handlelength=1.0, columnspacing=0.8)
style.headline(fig, f"v1 and v2 jump between corners every month; skill-scaled views settle the core ({kf['change_v1']:.0%} to {kf['change_balanced']:.0%} a month), but only no views keeps it still")
style.save(fig, "bt_design_target_weights")
plt.show()

# %% [markdown]
# ### Step 2: v2, a core that is stable and a risk overlay that works
#
# The diagnosis suggested giving each estimate the job it is good at. The slow, shrunk Ledoit-Wolf covariance sets the strategic mix; the ML volatility forecast, which notebook 02 showed to be genuinely predictive, controls the risk through an overlay that moves money into short-term Treasuries when the forecast exceeds the budget; and a 5-point band stops the portfolio from trading small gaps. Realised volatility fell to [[vol_v2:.2%]], the worst drawdown from [[dd_v1:.1%]] to [[dd_v2:.1%]], and the Sharpe ratio rose from [[sharpe_v1:.2f]] to [[sharpe_v2:.2f]]. But the second row of the chart still shows the corners: turnover was [[turnover_v2:.0%]] a month and the target changed by [[change_v2:.0%]] a month, against [[change_none:.0%]] for the same design without return views (bottom row).
#
# ### Diagnosis 2: views at face value from a model with no out-of-sample edge
#
# The cause was the views. Notebook 02 measured it: raw ML forecasts, 12 times the monthly prediction, sat on average [[bt_mean_abs_raw_tilt:.1%]] a year away from the market-implied returns, [[raw_tilt_to_prior:.1f]] times the size of those returns themselves, although the return model's out-of-sample R-squared against the historical mean is negative. Black-Litterman at 25% confidence was being told to believe noise. The worst case was the first two years, when the default return model is the historical mean: extrapolating past winners put the portfolio into whatever had just gone up. At the end of 2012 the v2 target was [[v2_top3_text]], and in 2013 v2 returned [[ret_2013_v2:+.1%]] against [[ret_2013_none:+.1%]] for the variant without views.

# %%
snapshots = {date: snapshot_at(date, prices, macro, nested.predictions, nested.skill) for date in rebalance_dates}
prior_size = np.mean([equilibrium_prior(s.lw_cov).abs().mean() for s in snapshots.values()])
raw_tilt_size = np.mean([(s.views - equilibrium_prior(s.lw_cov)).abs().mean() for s in snapshots.values()])
kf["bt_mean_abs_raw_tilt"], kf["raw_tilt_to_prior"] = float(raw_tilt_size), float(raw_tilt_size / prior_size)
with_views = [s for s in snapshots.values() if s.ic > 0]
kf["bt_mean_abs_alpha"] = float(np.mean([(s.skilled_views - equilibrium_prior(s.lw_cov)).abs().mean() for s in with_views]))
kf["prior_with_views"] = float(np.mean([equilibrium_prior(s.lw_cov).abs().mean() for s in with_views]))

calendar_keys = ["abl_v1", "abl_v2", "robo_3", "abl_no_views", "sixty_forty", "equal_weight"]
yearly = pd.DataFrame({SHORT[key]: (1.0 + bt.simulations[key].returns).groupby(bt.simulations[key].returns.index.year).prod() - 1.0
                       for key in calendar_keys})
yearly.index.name = "Calendar year (2012 from March, 2026 to October)"
display(style.table_style(yearly, "{:+.1%}"))
kf["ret_2013_v2"], kf["ret_2013_none"] = float(yearly.loc[2013, SHORT["abl_v2"]]), float(yearly.loc[2013, SHORT["abl_no_views"]])
kf["ret_2013_v1"], kf["ret_2013_balanced"] = float(yearly.loc[2013, SHORT["abl_v1"]]), float(yearly.loc[2013, SHORT["robo_3"]])
kf["ret_2022_balanced"], kf["ret_2022_sixty_forty"] = float(yearly.loc[2022, SHORT["robo_3"]]), float(yearly.loc[2022, SHORT["sixty_forty"]])
end_2012 = rebalance_dates[rebalance_dates.to_period("M") == pd.Period("2012-12")][0]
top3 = bt.targets["abl_v2"].loc[end_2012].nlargest(3)
kf["v2_top3_text"] = ", ".join(f"{ticker} {weight:.0%}" for ticker, weight in top3.items())
print(f"v2 target on {end_2012.date()}: {kf['v2_top3_text']} (together {top3.sum():.0%}); v3 target: "
      + ", ".join(f"{t} {w:.0%}" for t, w in bt.targets['robo_3'].loc[end_2012].nlargest(3).items()))

# %% [markdown]
# ### Step 3: v3, skill-scaled views (the frozen design)
#
# The textbook remedy for a forecaster whose size estimates are unreliable but whose ranking is slightly informative is Grinold and Kahn's rule: tilt expected returns by `IC x volatility x score`, where IC is the forecaster's demonstrated rank correlation (notebook 02, section 6). With an IC of about 0.08 the average tilt falls to [[bt_mean_abs_alpha:.2%]] a year, against market-implied returns that average [[prior_with_views:.2%]] in size. And until the model has 24 months of out-of-sample record there are no views at all, which removes the 2012-13 problem by construction. The design was then frozen.
#
# ### Where did v3's gain over v2 come from?
#
# Over the full sample v3 is better than v2 on every measure in the table (Sharpe [[sharpe_v2:.2f]] to [[sharpe_balanced:.2f]], turnover [[turnover_v2:.0%]] to [[turnover_balanced:.0%]], cost drag [[drag_v2:.2f]] to [[drag_balanced:.2f]] points). The decomposition below asks *when* it was better. It splits the backtest at [[first_view_month]], the first rebalance at which v3 holds views. Before it, v3 and the no-views variant are the same portfolio by construction (the code above asserts it).

# %%
def period_returns(key: str, period: str) -> pd.Series:
    """Net daily returns of a strategy in the view-free months (to the split date) or the months with views (after it)."""
    returns = bt.simulations[key].returns
    return returns.loc[:split_date] if period == "view-free" else returns.loc[split_date + pd.Timedelta(days=1):]


def period_stats(key: str, period: str) -> dict[str, float]:
    """Return, Sharpe ratio and worst drawdown of a strategy in one of the two periods.

    The trade into the first portfolio that holds views is charged on the split date and so counted in the
    view-free period; it is a few basis points.
    """
    returns = period_returns(key, period)
    turnover = bt.simulations[key].turnover
    stats = performance_metrics(returns, bt.rf_daily, turnover.loc[returns.index[0]:returns.index[-1]])
    return {"Total return": stats["total_return"], "CAGR": stats["cagr"], "Sharpe": stats["sharpe"], "Max drawdown": stats["max_drawdown"]}


PERIOD_KEYS = DESIGNS + REFERENCE
view_free_stats = pd.DataFrame({SHORT[key]: period_stats(key, "view-free") for key in PERIOD_KEYS}).T
with_views_stats = pd.DataFrame({SHORT[key]: period_stats(key, "with views") for key in PERIOD_KEYS}).T
kf["view_free_start"], kf["view_free_end"] = view_free_dates[0].strftime("%b %Y"), view_free_dates[-1].strftime("%b %Y")
kf["with_views_start"] = split_date.strftime("%b %Y")
print(f"View-free months: {kf['view_free_start']} to {kf['view_free_end']} ({len(view_free_dates)} rebalances); months with views: from {kf['with_views_start']}.")
display(style.table_style(view_free_stats, {"Total return": "{:+.1%}", "CAGR": "{:.2%}", "Sharpe": "{:.2f}", "Max drawdown": "{:.1%}"}))
display(style.table_style(with_views_stats, {"Total return": "{:+.1%}", "CAGR": "{:.2%}", "Sharpe": "{:.2f}", "Max drawdown": "{:.1%}"}))
for tag, key in (("v1", "abl_v1"), ("v2", "abl_v2"), ("v3", "robo_3"), ("none", "abl_no_views"), ("sixty_forty", "sixty_forty")):
    kf[f"warmup_{tag}"] = float(view_free_stats.loc[SHORT[key], "Total return"])
    kf[f"active_sharpe_{tag}"] = float(with_views_stats.loc[SHORT[key], "Sharpe"])
    kf[f"active_cagr_{tag}"] = float(with_views_stats.loc[SHORT[key], "CAGR"])
    kf[f"active_dd_{tag}"] = float(with_views_stats.loc[SHORT[key], "Max drawdown"])
kf["active_months"] = len(rebalance_dates) - len(view_free_dates)

# %%
fig, (ax_free, ax_active) = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1, 1]})
bar_colours = {"abl_v1": style.BENCH[2], "abl_v2": style.BENCH[1], "robo_3": style.INK, "abl_no_views": style.INK_SOFT, "sixty_forty": style.CHARCOAL, "equal_weight": style.BENCH[0]}
order = [SHORT[k] for k in PERIOD_KEYS]
ax_free.barh(range(len(order)), view_free_stats.loc[order, "Total return"], color=[bar_colours[k] for k in PERIOD_KEYS], height=0.62)
for row, value in enumerate(view_free_stats.loc[order, "Total return"]):
    ax_free.text(max(value, 0.0), row, f" {value:+.1%}", va="center", ha="left", fontsize=8.5)
ax_free.set_title(f"Total return in the {kf['n_view_free']:.0f} view-free months ({kf['view_free_start']} to {kf['view_free_end']})")
ax_active.barh(range(len(order)), with_views_stats.loc[order, "Sharpe"], color=[bar_colours[k] for k in PERIOD_KEYS], height=0.62)
for row, value in enumerate(with_views_stats.loc[order, "Sharpe"]):
    ax_active.text(value, row, f" {value:.2f}", va="center", fontsize=8.5)
ax_active.set_title(f"Sharpe ratio in the {kf['active_months']:.0f} months with views (from {kf['with_views_start']})")
for ax in (ax_free, ax_active):
    ax.set_yticks(range(len(order)), order, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=style.CHARCOAL, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
ax_free.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax_active.set_yticklabels([])
style.headline(fig, f"v3 beat v2 because of the {kf['n_view_free']:.0f} months it held no views; once its views are active v3 trails v2 (Sharpe {kf['active_sharpe_v3']:.2f} against {kf['active_sharpe_v2']:.2f})")
style.save(fig, "bt_design_subperiods")
plt.show()

# %% [markdown]
# In the [[n_view_free:.0f]] view-free months v3 returned [[warmup_v3:+.1%]] and v2 [[warmup_v2:+.1%]]; v1 [[warmup_v1:+.1%]]. All of v3's advantage over v2 over the whole sample is there: v2 held the 2013 gold and Treasury concentration produced by the default historical-mean views and v3 did not. From [[with_views_start]] onwards, when the skill-scaled views are active, v3 has a Sharpe ratio of [[active_sharpe_v3:.2f]], v2 [[active_sharpe_v2:.2f]], the same portfolio *without* return views [[active_sharpe_none:.2f]], and 60/40 [[active_sharpe_sixty_forty:.2f]]. The worst drawdown in that period is [[active_dd_v3:.1%]] for v3, [[active_dd_v2:.1%]] for v2 and [[active_dd_none:.1%]] without views.
#
# This is an honest negative result about the views. The skill-scaled rule did what it was designed to do (the tilt is small and the churn is lower than in v2: [[turnover_balanced:.0%]] against [[turnover_v2:.0%]]). But with the views active the portfolio is not better than v2 and is worse than having no views, because a signal as thin as an IC of 0.08 does not pay for the trading it induces: even a tilt that averages under one point a year still moves the optimiser between corners (notebook 02, section 6), and a core that changes by [[change_balanced:.0%]] a month costs [[drag_balanced:.2f]] points a year against [[drag_none:.2f]] without views.
#
# ### What this means for Harbour
#
# The design story is the evidence of understanding that matters for the project: each version was a diagnosis, the diagnoses were right (corner-solution instability, then views that are too large for their skill), and the fixes did what they were meant to do. What the final backtest does *not* support is a claim that the ML return views add value. The product keeps them as a small, visible, adjustable tilt (confidence 25%) and is explicit that the verdict on them is "no measurable benefit in this sample"; the value Harbour demonstrates is in risk control and estimation-error control. A client who sets the confidence to zero gets the best backtested variant.

# %% [markdown]
# ## 5. Full results: all strategies, net of costs

# %%
metric_order = [("CAGR", "cagr", "{:.2%}"), ("Volatility", "volatility", "{:.2%}"), ("Sharpe", "sharpe", "{:.2f}"), ("Sortino", "sortino", "{:.2f}"),
                ("Max drawdown", "max_drawdown", "{:.1%}"), ("Calmar", "calmar", "{:.2f}"), ("VaR 95% (day)", "var_95", "{:.2%}"),
                ("CVaR 95% (day)", "cvar_95", "{:.2%}"), ("Worst month", "worst_month", "{:.1%}"), ("Turnover per month", "avg_turnover", "{:.1%}")]
group_names = {"benchmark": "Benchmark", "robo": "Harbour", "ablation": "Ablation (Balanced)"}
full = pd.DataFrame({(group_names[strategy_by_key[key].group], SHORT[key]): {name: net_metrics[key][field] for name, field, _ in metric_order}
                     for key in strategy_by_key}).T
full["Months traded"] = [months_traded[key] for key in strategy_by_key]
full["Cost drag (points)"] = [cost_drag[key] for key in strategy_by_key]
formats = {name: fmt for name, _, fmt in metric_order} | {"Months traded": "{:.0%}", "Cost drag (points)": "{:.2f}"}
display(style.table_style(full, formats))
risk_rows = pd.DataFrame(stored["risk_targeting"]).set_index("level")
kf["ratio_min"], kf["ratio_max"] = float(risk_rows["ratio"].min()), float(risk_rows["ratio"].max())
kf["cagr_balanced"], kf["sharpe_balanced"] = net_metrics["robo_3"]["cagr"], net_metrics["robo_3"]["sharpe"]
for level in range(1, 6):
    kf[f"dd_profile_{level}"] = net_metrics[f"robo_{level}"]["max_drawdown"]
    kf[f"cagr_profile_{level}"] = net_metrics[f"robo_{level}"]["cagr"]
    kf[f"sharpe_profile_{level}"] = net_metrics[f"robo_{level}"]["sharpe"]

# %%
equity = {key: pd.Series(entry["equity"], index=pd.to_datetime(stored["dates"])) for key, entry in stored_by_key.items()}
drawdown = {key: pd.Series(entry["drawdown"], index=pd.to_datetime(stored["dates"])) for key, entry in stored_by_key.items()}
MAIN = {"robo_3": (style.INK, 2.2), "sixty_forty": (style.CHARCOAL, 1.4), "equal_weight": (style.BENCH[1], 1.2),
        "max_sharpe_sample": (style.BENCH[2], 1.2), "min_variance": ("#CFCDCA", 1.2)}
fig, (ax_growth, ax_dd) = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [2, 1.1]})
ends = {}
for key, (colour, width) in MAIN.items():
    ax_growth.plot(equity[key].index, equity[key], color=colour, lw=width)
    ax_dd.plot(drawdown[key].index, drawdown[key], color=colour, lw=width * 0.8)
    ends[f"{SHORT[key]}  {equity[key].iloc[-1]:.2f}x"] = (float(equity[key].iloc[-1]), colour)
style.label_line_ends(ax_growth, equity["robo_3"].index[-1], ends, min_gap=0.075, pad_days=30)
ax_dd.fill_between(drawdown["robo_3"].index, drawdown["robo_3"], 0, color=style.INK, alpha=0.12, lw=0)
for ax in (ax_growth, ax_dd):
    style.shade_windows(ax, {"COVID": ("2020-02-19", "2020-03-31"), "Rate shock 2022": ("2022-01-01", "2022-12-31")}, label=ax is ax_growth)
ax_growth.set_xlim(equity["robo_3"].index[0], equity["robo_3"].index[-1] + pd.Timedelta(days=560))
ax_growth.set_title("Growth of 1, net of costs")
style.percent_axis(ax_dd)
ax_dd.set_title("Fall from the previous peak")
style.headline(fig, f"Harbour Balanced grew 1 to {equity['robo_3'].iloc[-1]:.2f}, 60/40 to {equity['sixty_forty'].iloc[-1]:.2f}; their worst drawdowns were similar ({kf['dd_balanced']:.0%} and {kf['dd_sixty_forty']:.0%})")
style.save(fig, "bt_growth_drawdown")
plt.show()

# %%
LEVEL_COLOURS = ["#B7D0E3", "#8DB3CF", "#4B8DB8", style.INK, "#0E3248"]
fig, (ax_growth, ax_dd) = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [2, 1.1]})
ends = {}
for level, colour in zip(range(1, 6), LEVEL_COLOURS):
    key = f"robo_{level}"
    ax_growth.plot(equity[key].index, equity[key], color=colour, lw=1.7)
    ax_dd.plot(drawdown[key].index, drawdown[key], color=colour, lw=1.2)
    ends[f"{level} {PROFILES[level - 1]['name']}  {equity[key].iloc[-1]:.2f}x"] = (float(equity[key].iloc[-1]), colour)
ax_growth.plot(equity["sixty_forty"].index, equity["sixty_forty"], color=style.CHARCOAL, lw=1.2, ls="--")
ends[f"60/40  {equity['sixty_forty'].iloc[-1]:.2f}x"] = (float(equity["sixty_forty"].iloc[-1]), style.CHARCOAL)
style.label_line_ends(ax_growth, equity["robo_3"].index[-1], ends, min_gap=0.08, pad_days=30)
ax_growth.set_xlim(equity["robo_3"].index[0], equity["robo_3"].index[-1] + pd.Timedelta(days=620))
ax_growth.set_title("Growth of 1 by risk profile, net of costs")
style.percent_axis(ax_dd)
ax_dd.set_title("Fall from the previous peak")
style.headline(fig, f"Higher profiles took more drawdown ({kf['dd_profile_1']:.0%} to {kf['dd_profile_5']:.0%}) for a return that stopped rising after Growth")
style.save(fig, "bt_profiles_growth")
plt.show()

# %% [markdown]
# Two readings. First, Harbour Balanced and 60/40 had almost the same worst drawdown ([[dd_balanced:.1%]] and [[dd_sixty_forty:.1%]]), but 60/40 earned [[cagr_sixty_forty:.2%]] a year against [[cagr_balanced:.2%]] over a period in which US stocks were the winning trade (section 10 measures how much). Second, the profiles are ordered by risk as designed, but the return does not keep rising: Growth earned [[cagr_profile_4:.2%]] and Aggressive [[cagr_profile_5:.2%]], with a worst drawdown of [[dd_profile_5:.1%]]. The 35% cap and the overlay limit how much equity risk a profile can take, and in this sample extra volatility was not paid for.

# %% [markdown]
# ## 6. Risk targeting: did each profile deliver the volatility it promised?
#
# A risk profile is a promise about volatility. The test compares the volatility each Harbour profile actually realised, net of costs, with its budget. The budget is a ceiling, not a target: the overlay never levers up, so a portfolio is allowed to undershoot.

# %%
def v1_targets(level: int) -> pd.DataFrame:
    """The v1 design at a profile's budget: the ML covariance in prior and constraint, raw views, no overlay (the core only)."""
    budget = PROFILES[level - 1]["target_vol"]
    return pd.DataFrame({date: harbour_construction(s.ml_cov, s.ml_cov, s.views, VIEW_CONFIDENCE, budget).core
                         for date, s in snapshots.items()}).T[list(TICKERS)]


v1_by_level = {level: v1_targets(level) for level in range(1, 6)}
assert float((v1_by_level[3] - bt.targets["abl_v1"]).abs().max().max()) < 1e-8       # the Balanced rebuild is the recorded abl_v1
v1_realised = {level: performance_metrics(simulate(asset_returns, targets, bt.end, TRANSACTION_COST_BPS, 0.0).returns, bt.rf_daily, pd.Series(dtype=float))["volatility"]
               for level, targets in v1_by_level.items()}
v1_ratio = {level: v1_realised[level] / PROFILES[level - 1]["target_vol"] for level in v1_realised}
kf["v1_ratio_conservative"], kf["v1_ratio_mod_conservative"], kf["v1_ratio_aggressive"] = v1_ratio[1], v1_ratio[2], v1_ratio[5]
kf["v1_ratio_max"] = max(v1_ratio.values())
display(style.table_style(pd.DataFrame({"Budget": risk_rows["target_vol"], "v1 realised": pd.Series(v1_realised), "v1 ratio": pd.Series(v1_ratio),
                                        "v3 realised": risk_rows["realized_vol"], "v3 ratio": risk_rows["ratio"]}),
                          {"Budget": "{:.1%}", "v1 realised": "{:.2%}", "v1 ratio": "{:.2f}", "v3 realised": "{:.2%}", "v3 ratio": "{:.2f}"}))

fig, (ax_vol, ax_loss) = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.3, 1]})
levels = np.arange(1, 6)
ax_vol.bar(levels - 0.27, risk_rows["target_vol"], width=0.25, color=style.GRID, edgecolor=style.GREY, linewidth=0.6, label="Budget (target volatility)")
ax_vol.bar(levels, [v1_realised[level] for level in levels], width=0.25, color=style.BENCH[2], label="Realised, v1 design")
ax_vol.bar(levels + 0.27, risk_rows["realized_vol"], width=0.25, color=style.INK, label="Realised, Harbour v3")
for level, row in risk_rows.iterrows():
    ax_vol.text(level + 0.27, row["realized_vol"], f"{row['ratio']:.2f}x", ha="center", va="bottom", fontsize=8)
    ax_vol.text(level, v1_realised[level], f"{v1_ratio[level]:.2f}x", ha="center", va="bottom", fontsize=8, color=style.GREY)
ax_vol.set_xticks(levels, [f"{lvl}\n{name}" for lvl, name in zip(levels, risk_rows["name"])], fontsize=8)
style.percent_axis(ax_vol)
ax_vol.set_title("Realised volatility against the budget, net of costs (ratio above each bar)")
ax_vol.legend(loc="upper left", fontsize=8)
loss_keys = [f"robo_{level}" for level in range(1, 6)] + ["sixty_forty", "equal_weight"]
loss_names = [f"Harbour {level}" for level in range(1, 6)] + ["60/40", "Equal weight"]
ax_loss.bar(range(len(loss_keys)), [net_metrics[k]["max_drawdown"] for k in loss_keys], color=[style.LOSS] * 5 + [style.LOSS_SOFT] * 2, width=0.62)
for position, key in enumerate(loss_keys):
    ax_loss.text(position, net_metrics[key]["max_drawdown"], f"{net_metrics[key]['max_drawdown']:.0%}", ha="center", va="top", fontsize=8.5)
ax_loss.set_xticks(range(len(loss_keys)), loss_names, rotation=30, ha="right", fontsize=8.5)
style.percent_axis(ax_loss)
ax_loss.set_title("Worst peak-to-trough loss")
style.headline(fig, f"Harbour v3 stayed inside every volatility budget ({kf['ratio_min']:.2f}x to {kf['ratio_max']:.2f}x); v1 overshot, up to {kf['v1_ratio_max']:.2f}x")
style.save(fig, "bt_risk_targeting")
plt.show()

# %% [markdown]
# Every profile realised less volatility than its budget (ratios [[ratio_min:.2f]] to [[ratio_max:.2f]]), and realised volatility rises monotonically with the profile. The Conservative profile is almost exactly on budget ([[ratio_conservative:.2f]]); the higher profiles undershoot, Aggressive most ([[ratio_aggressive:.2f]]). Three design choices explain it: the 35% cap on any one ETF limits how much risk the core can reach, the overlay moves to short-term Treasuries whenever the forecast exceeds the budget and never borrows to reach it, and the months with de-risking pull the average down (the overlay is active in [[overlay_share_balanced:.0%]] of months for Balanced). v1 did not have this property: its Conservative profile realised [[v1_ratio_conservative:.2f]] times its budget and its Moderately Conservative profile [[v1_ratio_mod_conservative:.2f]] times, because the ML covariance in the constraint is a noisy forecast and the portfolio has no cash buffer to fall back on. A ceiling that is respected is the right behaviour for a suitability promise; the cost is that a client who expects to sit at the budget on average is in fact at about [[ratio_mean:.0%]] of it.
#
# ### What this means for Harbour
#
# The profile is a promise about risk, and the backtest shows it is kept: no profile exceeded its budget, and the realised volatility ordering (from [[vol_profile_1:.1%]] for Conservative to [[vol_profile_5:.1%]] for Aggressive) matches the order a client chooses from. The app and the report should therefore describe the volatility target as a ceiling and show the worst drawdown ([[dd_profile_1:.0%]] to [[dd_profile_5:.0%]] across the profiles) next to it, because the drawdown, not the volatility, is what a client lives through.

# %%
kf["ratio_conservative"], kf["ratio_aggressive"] = float(risk_rows.loc[1, "ratio"]), float(risk_rows.loc[5, "ratio"])
kf["ratio_mean"] = float(risk_rows["ratio"].mean())
for level in range(1, 6):
    kf[f"vol_profile_{level}"] = net_metrics[f"robo_{level}"]["volatility"]

# %% [markdown]
# ## 7. Ablations: what does each component contribute?
#
# Eight variants of the Balanced profile change one design choice at a time, so each difference can be attributed to a single component. `robo_3` is the product; `abl_v1` and `abl_v2` are the earlier designs; the others switch off or change one ingredient of v3.

# %%
ABLATIONS = ["abl_v1", "abl_v2", "robo_3", "abl_no_overlay", "abl_ewma_overlay", "abl_no_views", "abl_no_band", "abl_conf_100"]
ablation_table = pd.DataFrame({SHORT[key]: design_row(key) | {"Sharpe minus Balanced": net_metrics[key]["sharpe"] - net_metrics["robo_3"]["sharpe"]}
                               for key in ABLATIONS}).T
display(style.table_style(ablation_table, {"CAGR": "{:.2%}", "CAGR before costs": "{:.2%}", "Cost drag (points)": "{:.2f}", "Volatility": "{:.2%}", "Sharpe": "{:.2f}",
                                           "Sortino": "{:.2f}", "Max drawdown": "{:.1%}", "Turnover per month": "{:.1%}", "Months traded": "{:.0%}",
                                           "Target change per month": "{:.1%}", "Sharpe minus Balanced": "{:+.2f}"}))
for tag, key in (("no_overlay", "abl_no_overlay"), ("ewma", "abl_ewma_overlay"), ("no_band", "abl_no_band"), ("conf100", "abl_conf_100")):
    kf[f"sharpe_{tag}"], kf[f"cagr_{tag}"], kf[f"dd_{tag}"] = net_metrics[key]["sharpe"], net_metrics[key]["cagr"], net_metrics[key]["max_drawdown"]
    kf[f"vol_{tag}"], kf[f"turnover_{tag}"], kf[f"gross_{tag}"] = net_metrics[key]["volatility"], net_metrics[key]["avg_turnover"], gross_cagr[key]
    kf[f"traded_{tag}"], kf[f"drag_{tag}"] = months_traded[key], cost_drag[key]
kf["sortino_no_overlay"], kf["sortino_ewma"] = net_metrics["abl_no_overlay"]["sortino"], net_metrics["abl_ewma_overlay"]["sortino"]


def window_return(key: str, start: str, end: str) -> float:
    """Net return of a strategy from the close before ``start`` to the close of ``end``."""
    return float((1.0 + bt.simulations[key].returns.loc[start:end]).prod() - 1.0)


CRASH = ("2020-02-20", "2020-03-23")        # from the close of 19 Feb 2020, the stock-market peak, to the close of 23 Mar 2020, the low
for tag, key in (("balanced", "robo_3"), ("no_overlay", "abl_no_overlay"), ("ewma", "abl_ewma_overlay"), ("sixty_forty", "sixty_forty"), ("none", "abl_no_views")):
    kf[f"crash_{tag}"] = window_return(key, *CRASH)
    kf[f"y2022_{tag}"] = window_return(key, "2022-01-01", "2022-12-31")
kf["crash_spy"] = float((1.0 + asset_returns["SPY"].loc[CRASH[0]:CRASH[1]]).prod() - 1.0)
kf["scale_corr"] = float(bt.scales["robo_3"].corr(bt.scales["abl_ewma_overlay"]))
kf["overlay_share_balanced"] = float(stored_by_key["robo_3"]["overlay_share"])
kf["overlay_share_ewma"] = float(stored_by_key["abl_ewma_overlay"]["overlay_share"])
kf["avg_scale_balanced"] = float(stored_by_key["robo_3"]["avg_scale"])

# The band without return views: rebalance the same no-views targets in full every month.
no_views_no_band = simulate(asset_returns, bt.targets["abl_no_views"], bt.end, TRANSACTION_COST_BPS, 0.0)
no_views_no_band_metrics = performance_metrics(no_views_no_band.returns, bt.rf_daily, no_views_no_band.turnover)
kf["sharpe_none_no_band"], kf["turnover_none_no_band"] = no_views_no_band_metrics["sharpe"], no_views_no_band_metrics["avg_turnover"]
kf["traded_none_no_band"] = float(no_views_no_band.traded.mean())

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
ablation_names = [SHORT[k] for k in ABLATIONS]
ablation_colours = [style.INK if k == "robo_3" else style.BENCH[2] if k in ("abl_v1", "abl_v2") else style.INK_SOFT for k in ABLATIONS]
panels = [("Sharpe", "Sharpe ratio (higher is better)", "{:.2f}"), ("Max drawdown", "Worst drawdown", "{:.1%}"), ("Turnover per month", "One-way turnover per month", "{:.0%}")]
for ax, (column, title, fmt) in zip(axes, panels):
    values = ablation_table.loc[ablation_names, column]
    ax.barh(range(len(ablation_names)), values, color=ablation_colours if column != "Max drawdown" else [style.LOSS if k == "robo_3" else style.LOSS_SOFT for k in ABLATIONS], height=0.62)
    for row, value in enumerate(values):
        ax.text(value, row, " " + fmt.format(value), va="center", ha="left" if value >= 0 else "right", fontsize=8.5)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.axvline(0, color=style.CHARCOAL, lw=0.8)
axes[0].set_yticks(range(len(ablation_names)), ablation_names, fontsize=8.5)
axes[0].invert_yaxis()
axes[0].set_xlim(0, 0.64)
axes[1].set_xlim(-0.42, 0)
axes[2].set_xlim(0, 0.5)
axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
axes[2].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
style.headline(fig, "The overlay and the skill scaling help, the ML-versus-EWMA choice does not matter, and switching the return views off helps most")
style.save(fig, "bt_ablation")
plt.show()

# %% [markdown]
# **Risk overlay** (Balanced against "No overlay", both with the v3 views). It does its job on risk and costs a little return. Realised volatility falls from [[vol_no_overlay:.2%]] to [[vol_balanced:.2%]] (budget 10%), the worst drawdown from [[dd_no_overlay:.1%]] to [[dd_balanced:.1%]], and the loss in the 2020 crash window (19 February to 23 March, when SPY lost [[crash_spy:.1%]]) from [[crash_no_overlay:.1%]] to [[crash_balanced:.1%]]. CAGR falls from [[cagr_no_overlay:.2%]] to [[cagr_balanced:.2%]], while the Sharpe ratio rises slightly, [[sharpe_no_overlay:.2f]] to [[sharpe_balanced:.2f]] (Sortino [[sortino_no_overlay:.2f]] to [[sortino_balanced:.2f]]). It de-risks in [[overlay_share_balanced:.0%]] of months and keeps [[avg_scale_balanced:.1%]] of the core on average. It did nothing in 2022, when stocks and bonds fell together (notebook 01): [[y2022_balanced:+.1%]] with the overlay and [[y2022_no_overlay:+.1%]] without. The overlay is a protection against *volatility spikes*, which is what it was designed for, not against a slow, correlated repricing.
#
# **Machine-learning overlay against a simple EWMA overlay.** A tie. Sharpe ratio [[sharpe_balanced:.2f]] against [[sharpe_ewma:.2f]], CAGR [[cagr_balanced:.2%]] against [[cagr_ewma:.2%]], worst drawdown [[dd_balanced:.1%]] against [[dd_ewma:.1%]], 2020 window [[crash_balanced:.1%]] against [[crash_ewma:.1%]]. The two scale series correlate at [[scale_corr:.2f]]; EWMA de-risks a little more often ([[overlay_share_ewma:.0%]] of months against [[overlay_share_balanced:.0%]]). The ML model's lower QLIKE in notebook 02, which is not statistically significant against EWMA, did not become a portfolio edge. This is a *no-gain* finding, within noise, and it is reported as such: machine learning is as good as a one-parameter RiskMetrics filter at controlling portfolio risk in this sample, and better than a naive forecast. The project keeps the ML model because it is at least as accurate out of sample and costs nothing extra to run; a sceptical reader should weigh it as "no worse, not proven better".
#
# **Return views** (no views, skill-scaled at 25%, 100% confidence). Before costs, the CAGR is [[gross_none:.2%]] without views, [[gross_balanced:.2%]] at 25% and [[gross_conf100:.2%]] at 100%: falling as trust in the views rises, so the views cost return even before trading costs. After costs the Sharpe ratio is [[sharpe_none:.2f]], [[sharpe_balanced:.2f]] and [[sharpe_conf100:.2f]], and turnover [[turnover_none:.1%]], [[turnover_balanced:.1%]] and [[turnover_conf100:.1%]]. The best Harbour variant in this sample is the one with the views switched off.
#
# **Rebalancing band** ("No band" has the same targets as Balanced). Small: it saves a trade in [[band_months_saved:.0%]] of months (traded in [[traded_balanced:.0%]] of months against 100%), turnover [[turnover_balanced:.1%]] against [[turnover_no_band:.1%]], cost drag [[drag_balanced:.2f]] against [[drag_no_band:.2f]] points, Sharpe [[sharpe_balanced:.3f]] against [[sharpe_no_band:.3f]]. It is nearly inert with views on because the targets move by more than five points in most months. With the views off, the same band matters much more: trading in [[traded_none:.0%]] of months instead of [[traded_none_no_band:.0%]] and turnover [[turnover_none:.1%]] instead of [[turnover_none_no_band:.1%]]. The band works when the targets are stable, which is the argument for stable inputs.
#
# **Earlier designs.** v1 (Sharpe [[sharpe_v1:.2f]]) and v2 ([[sharpe_v2:.2f]]) are in the chart for the record; section 4 explains the steps.
#
# ### What this means for Harbour
#
# The ablations separate what the project can claim from what it cannot. It can claim: a risk overlay that measurably cuts drawdowns, estimation-error control, a risk budget that is respected, and a design process that diagnoses and fixes its own errors. It cannot claim: that ML return views add value (no measurable benefit), or that the ML volatility model beats a simple EWMA at the portfolio level (no measurable difference). Both findings are in the report as they are.

# %%
kf["band_months_saved"] = 1.0 - months_traded["robo_3"]
kf["turnover_no_band"], kf["drag_no_band"] = net_metrics["abl_no_band"]["avg_turnover"], cost_drag["abl_no_band"]

# %% [markdown]
# ## 8. The overlay in action: scale over time against the VIX
#
# The overlay keeps a share k of the core and moves the rest into short-term Treasuries when the ML forecast of the core's volatility exceeds the budget. The chart shows the share moved at each monthly rebalance, for the ML overlay and for the EWMA challenger, against the VIX.

# %%
vix_at = macro["VIX"].reindex(rebalance_dates)
moved_ml, moved_ewma = 1.0 - bt.scales["robo_3"], 1.0 - bt.scales["abl_ewma_overlay"]
kf["vix_overlay_corr"] = float(vix_at.corr(moved_ml))
kf["moved_max"], kf["moved_max_date"] = float(moved_ml.max()), moved_ml.idxmax().strftime("%B %Y")
kf["vix_median_active"] = float(vix_at[moved_ml > 0].median())
kf["vix_median_inactive"] = float(vix_at[moved_ml == 0].median())
kf["active_with_high_vix"] = float((moved_ml[vix_at > 25] > 0).mean())
kf["n_vix_high"] = int((vix_at > 25).sum())
kf["moved_today"] = 1.0 - kf["scale_balanced_today"]
kf["overlay_premium"] = (kf["cagr_no_overlay"] - kf["cagr_balanced"]) * 100.0
kf["dd_improvement"] = (kf["dd_balanced"] - kf["dd_no_overlay"]) * 100.0

fig, (ax_vix, ax_moved) = plt.subplots(2, 1, figsize=(10.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
ax_vix.plot(macro["VIX"].loc[bt.start:].index, macro["VIX"].loc[bt.start:], color=style.GREY, lw=0.9)
ax_vix.axhline(25, color=style.GRID, lw=0.9)
ax_vix.set_title("VIX (daily)")
ax_moved.fill_between(moved_ml.index, moved_ml, 0, step="post", color=style.INK_SOFT, alpha=0.7, lw=0, label="ML overlay: share of the core moved to short-term Treasuries")
ax_moved.step(moved_ewma.index, moved_ewma, where="post", color=style.CHARCOAL, lw=1.0, label="EWMA overlay (challenger)")
ax_moved.scatter([prices.index[-1]], [kf["moved_today"]], color=style.INK, s=22, zorder=3)
ax_moved.annotate(f"Today: {kf['moved_today']:.0%}", (prices.index[-1], kf["moved_today"]), xytext=(-24, 9), textcoords="offset points", fontsize=8.5, color=style.INK)
style.percent_axis(ax_moved)
ax_moved.legend(loc="upper left", fontsize=8)
ax_moved.set_title("Overlay at each monthly rebalance")
for ax in (ax_vix, ax_moved):
    style.shade_windows(ax, {"COVID": ("2020-02-19", "2020-04-30"), "Rate shock 2022": ("2022-01-01", "2022-12-31")}, label=ax is ax_vix)
style.headline(fig, f"The overlay de-risks around volatility spikes, by up to {kf['moved_max']:.0%} of the core in {kf['moved_max_date']}; the EWMA challenger does almost the same")
style.save(fig, "bt_overlay_vs_vix")
plt.show()

# %% [markdown]
# The overlay is active in [[overlay_share_balanced:.0%]] of months. When it is active the VIX at the rebalance has a median of [[vix_median_active:.0f]], against [[vix_median_inactive:.0f]] when it is not, and in [[active_with_high_vix:.0%]] of the [[n_vix_high:.0f]] months that began with a VIX above 25 it de-risked. The largest de-risking was [[moved_max:.0%]] of the core in [[moved_max_date]]. The two overlays move together (correlation [[scale_corr:.2f]]), which is why the ablation shows a tie. Today, with the VIX at [[vix_today:.1f]], the live Balanced portfolio moves [[moved_today:.0%]] of its core.
#
# ### What this means for Harbour
#
# The overlay is insurance, and its premium is measurable: Balanced gives up [[overlay_premium:.2f]] points of CAGR ([[cagr_no_overlay:.2%]] to [[cagr_balanced:.2%]]) for a [[dd_improvement:.1f]]-point smaller worst drawdown. It pays out in volatility spikes and not in slow repricings, and a simple EWMA filter would have bought the same insurance. The overlay's state is shown in the app (share of the core moved, the forecast behind it), so a client can see why part of the portfolio sits in short-term Treasuries.

# %% [markdown]
# ## 9. Turnover and transaction costs
#
# Costs are the bridge between a forecast and a result. The first chart shows the rolling average one-way turnover of the three designs and the no-views variant; the second shows what turnover costs in return, as the gap between the gross and the net CAGR.

# %%
fig, (ax_turn, ax_drag) = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
turnover_curves = {"abl_v1": ("v1", style.BENCH[2]), "abl_v2": ("v2", style.BENCH[1]), "robo_3": ("v3 (Harbour Balanced)", style.INK), "abl_no_views": ("v3 without return views", style.INK_SOFT)}
for key, (name, colour) in turnover_curves.items():
    rolling = bt.simulations[key].turnover.rolling(12).mean().dropna()
    ax_turn.plot(rolling.index, rolling, color=colour, lw=2.0 if key == "robo_3" else 1.4, label=name)
style.percent_axis(ax_turn)
ax_turn.set_ylim(0, None)
ax_turn.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8.5)
ax_turn.set_title("One-way turnover per month, 12-month average")
drag_keys = ["abl_v1", "abl_v2", "robo_3", "abl_no_views", "max_sharpe_sample", "sixty_forty", "equal_weight"]
ax_drag.barh(range(len(drag_keys)), [cost_drag[k] for k in drag_keys], color=[style.INK if k == "robo_3" else style.BENCH[1] for k in drag_keys], height=0.62)
for row, key in enumerate(drag_keys):
    ax_drag.text(cost_drag[key], row, f" {cost_drag[key]:.2f}", va="center", fontsize=8.5)
ax_drag.set_yticks(range(len(drag_keys)), [SHORT[k] for k in drag_keys], fontsize=8.5)
ax_drag.invert_yaxis()
ax_drag.grid(axis="y", visible=False)
ax_drag.grid(axis="x")
ax_drag.set_xlabel("Return lost to trading costs, percentage points a year")
ax_drag.set_title("Cost drag at 10 bps per unit traded")
style.headline(fig, f"Each design step cut the cost of trading ({kf['drag_v1']:.2f}, {kf['drag_v2']:.2f}, {kf['drag_balanced']:.2f} points a year); without views it is {kf['drag_none']:.2f}")
style.save(fig, "bt_turnover_costs")
plt.show()

# %%
COSTS_BPS = [0, 5, 10, 25, 50]
SENSITIVITY_KEYS = ["abl_v1", "abl_v2", "robo_3", "abl_no_views", "sixty_forty"]
sensitivity = pd.DataFrame({SHORT[key]: {f"{cost} bps": performance_metrics(simulate(asset_returns, bt.targets[key], bt.end, cost, strategy_by_key[key].band).returns,
                                                                            bt.rf_daily, bt.simulations[key].turnover)["sharpe"] for cost in COSTS_BPS}
                            for key in SENSITIVITY_KEYS})
sensitivity.index.name = "Cost per unit traded"
display(style.table_style(sensitivity, "{:.2f}"))
kf["sharpe_balanced_free"], kf["sharpe_none_free"] = float(sensitivity.loc["0 bps", SHORT["robo_3"]]), float(sensitivity.loc["0 bps", SHORT["abl_no_views"]])
kf["sharpe_balanced_50"], kf["sharpe_none_50"] = float(sensitivity.loc["50 bps", SHORT["robo_3"]]), float(sensitivity.loc["50 bps", SHORT["abl_no_views"]])
kf["sharpe_v2_free"], kf["sharpe_v1_free"] = float(sensitivity.loc["0 bps", SHORT["abl_v2"]]), float(sensitivity.loc["0 bps", SHORT["abl_v1"]])
kf["sharpe_gap_free"] = kf["sharpe_none_free"] - kf["sharpe_balanced_free"]
kf["sharpe_gap_10"] = float(sensitivity.loc["10 bps", SHORT["abl_no_views"]] - sensitivity.loc["10 bps", SHORT["robo_3"]])

# %% [markdown]
# Turnover fell with every design step, and so did the cost drag. The sensitivity table shows that costs are not what separates the variants: with *free* trading the Sharpe ratio is [[sharpe_balanced_free:.2f]] for v3 and [[sharpe_none_free:.2f]] without views (v2: [[sharpe_v2_free:.2f]], v1: [[sharpe_v1_free:.2f]]). Most of the shortfall of v3 against the no-views variant is therefore trading cost (the gap is [[sharpe_gap_free:.2f]] with free trading and [[sharpe_gap_10:.2f]] at 10 bps), but the views do not add return even before costs. At 50 bps, a stress case for an investor with small tickets, the figures are [[sharpe_balanced_50:.2f]] and [[sharpe_none_50:.2f]]: the gap widens, which is the practical case for low-turnover designs.
#
# ### What this means for Harbour
#
# The 10 bps assumption is standard for liquid US ETFs and is applied to every strategy alike. A Hong Kong retail client faces further layers (platform and custody charges, USD conversion), none of which are in the backtest; they would push every strategy down and favour the low-turnover variants even more. That is one more reason why the product trades only when the 5-point band is breached.

# %% [markdown]
# ## 10. Limitations and how much to trust the numbers
#
# A backtest is one draw from history. Five caveats, with numbers where there are numbers.
#
# **1. A bull market that favours 60/40.** The test window is [[start_date]] to [[end_date]]. US stocks (SPY) returned [[spy_window_cagr:.1%]] a year over it, against [[spy_before_cagr:.1%]] a year over the six years before it in the same data, and the aggregate bond fund returned [[agg_window_cagr:.1%]]. A 60/40 portfolio, which is mostly the winning asset, earned [[cagr_sixty_forty:.1%]] with a Sharpe ratio of [[sharpe_sixty_forty:.2f]]. Harbour is diversified across 14 ETFs and caps any one at 35% of the core, so it can never be as concentrated in the winner. A different decade could rank the strategies differently.
#
# **2. Hindsight in the universe.** The 14 ETFs were chosen in 2026 because they are liquid, long-lived and well known; funds that closed or merged, and asset classes that were never offered, are not in the sample. This is survivorship bias, small for broad-index ETFs but not zero, and it is the same for every strategy.
#
# **3. A short history and noisy statistics.** [[years:.1f]] years and [[n_rebalances:.0f]] rebalances is not much. The standard error of an annual Sharpe ratio over this span is about [[sharpe_se:.2f]]. The cell below bootstraps the *differences* between strategies in blocks of six months, which keeps the dependence between neighbouring months.

# %%
def monthly_excess(key: str) -> pd.Series:
    """Net monthly return of a strategy minus the risk-free return of the same month."""
    returns = bt.simulations[key].returns
    month = returns.index.to_period("M")
    return (1.0 + returns).groupby(month).prod() - (1.0 + bt.rf_daily.reindex(returns.index)).groupby(month).prod()


N_BOOT, BLOCK_MONTHS = 5000, 6
boot_excess = {key: monthly_excess(key) for key in strategy_by_key}
n_months = len(boot_excess["robo_3"])
boot_rng = np.random.default_rng(SEED)
starts = boot_rng.integers(0, n_months, size=(N_BOOT, int(np.ceil(n_months / BLOCK_MONTHS))))
resample = ((starts[:, :, None] + np.arange(BLOCK_MONTHS)) % n_months).reshape(N_BOOT, -1)[:, :n_months]      # circular moving blocks


def sharpe_paths(series: pd.Series) -> tuple[float, np.ndarray]:
    """Annualised Sharpe ratio of monthly excess returns: the observed value and its bootstrap distribution."""
    x = series.to_numpy()
    drawn = x[resample]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(MONTHS)), drawn.mean(axis=1) / drawn.std(axis=1, ddof=1) * np.sqrt(MONTHS)


COMPARISONS = [("sixty_forty", "60/40"), ("equal_weight", "Equal weight"), ("abl_no_views", "No return views"), ("abl_v2", "v2 design"),
               ("abl_ewma_overlay", "EWMA overlay"), ("abl_no_overlay", "No overlay")]
balanced_sharpe, balanced_paths = sharpe_paths(boot_excess["robo_3"])
rows = {}
for key, name in COMPARISONS:
    other_sharpe, other_paths = sharpe_paths(boot_excess[key])
    gap = balanced_paths - other_paths
    rows[f"Harbour Balanced minus {name}"] = {"Sharpe difference": balanced_sharpe - other_sharpe, "5th percentile": float(np.quantile(gap, 0.05)),
                                              "95th percentile": float(np.quantile(gap, 0.95)), "Share of resamples above zero": float((gap > 0).mean())}
bootstrap_gaps = pd.DataFrame(rows).T
display(style.table_style(bootstrap_gaps, {"Sharpe difference": "{:+.2f}", "5th percentile": "{:+.2f}", "95th percentile": "{:+.2f}", "Share of resamples above zero": "{:.0%}"}))
for (key, _), (_, row) in zip(COMPARISONS, bootstrap_gaps.iterrows()):
    kf[f"gap_{key}"], kf[f"gap_{key}_low"], kf[f"gap_{key}_high"] = float(row["Sharpe difference"]), float(row["5th percentile"]), float(row["95th percentile"])
    kf[f"gap_{key}_pos"] = float(row["Share of resamples above zero"])
kf["sharpe_se"] = float(np.sqrt((1.0 + 0.5 * kf["sharpe_balanced"] ** 2) / kf["years"]))
spy_window = performance_metrics(asset_returns["SPY"].loc[bt.start + pd.Timedelta(days=1):bt.end], bt.rf_daily, pd.Series(dtype=float))
agg_window = performance_metrics(asset_returns["AGG"].loc[bt.start + pd.Timedelta(days=1):bt.end], bt.rf_daily, pd.Series(dtype=float))
spy_before = performance_metrics(asset_returns["SPY"].loc[:bt.start], bt.rf_daily, pd.Series(dtype=float))
kf["spy_window_cagr"], kf["agg_window_cagr"], kf["spy_before_cagr"] = spy_window["cagr"], agg_window["cagr"], spy_before["cagr"]
kf["n_strategies"] = len(strategy_by_key)

# %% [markdown]
# The bootstrap puts numbers on what the point estimates can and cannot say. Harbour Balanced against 60/40: a Sharpe difference of [[gap_sixty_forty:+.2f]] with a 90% interval of [[gap_sixty_forty_low:+.2f]] to [[gap_sixty_forty_high:+.2f]], so the shortfall against 60/40 is a feature of this sample, not noise. Against equal weight the difference is [[gap_equal_weight:+.2f]] ([[gap_equal_weight_low:+.2f]] to [[gap_equal_weight_high:+.2f]]), a tie. Against the same portfolio without return views it is [[gap_abl_no_views:+.2f]] ([[gap_abl_no_views_low:+.2f]] to [[gap_abl_no_views_high:+.2f]]) and against v2 [[gap_abl_v2:+.2f]] ([[gap_abl_v2_low:+.2f]] to [[gap_abl_v2_high:+.2f]]): small differences that this much history cannot separate from zero. The same holds for the ML overlay against the EWMA overlay ([[gap_abl_ewma_overlay:+.2f]], [[gap_abl_ewma_overlay_low:+.2f]] to [[gap_abl_ewma_overlay_high:+.2f]]). The only differences the data can resolve are the large ones: the gap to 60/40 and the drawdown protection of the overlay.
#
# **4. The risk of backtest overfitting.** Harbour was designed while looking at this backtest: v2 and v3 were responses to what the previous version showed, and [[n_strategies:.0f]] strategies were evaluated on one history. That is exactly the situation in which a backtest overstates what to expect (Bailey, Borwein, Lopez de Prado and Zhu, 2014). Three things limit the damage here. The v3 rule is a textbook formula (Grinold and Kahn), written into the specification before its result existed, and nothing else was tuned afterwards. The ML models were evaluated out of sample with a stated rule, and their selection is nested. And the result is reported with its disappointing parts: the best-looking variant (no views) was found by looking at the results and is *not* presented as the product's out-of-sample expectation. The numbers describe how the design behaved on this history; they are not a forecast of live returns.
#
# **5. Simplifications.** Trades execute at the closing price used for the signal; there are no taxes, no platform fees, no bid-ask spread beyond the 10 bps, no currency conversion (USD universe, HKD peg), and dividends are reinvested through adjusted prices. The last holding period ends at the last full month of the snapshot, so the final weeks of data are not in the test.

# %% [markdown]
# ## 11. Summary: what the evidence supports
#
# | Claim | Evidence in this notebook | Verdict |
# |---|---|---|
# | Harbour keeps realised volatility inside the client's budget | Ratios of realised to target volatility of [[ratio_min:.2f]] to [[ratio_max:.2f]] for all five profiles (v1 Balanced: [[vol_v1:.1%]] against 10%) | Supported |
# | The ML volatility overlay protects against volatility spikes | Balanced worst drawdown [[dd_no_overlay:.1%]] to [[dd_balanced:.1%]]; 2020 window [[crash_no_overlay:.1%]] to [[crash_balanced:.1%]]; no help in 2022 | Supported, for spikes |
# | ML volatility beats a simple EWMA at the portfolio level | Sharpe [[sharpe_balanced:.2f]] against [[sharpe_ewma:.2f]]; correlation of the two scales [[scale_corr:.2f]] | Not shown (a tie) |
# | ML return views add value | Sharpe [[sharpe_balanced:.2f]] with views, [[sharpe_none:.2f]] without; gross CAGR also lower | Not shown (negative here) |
# | Shrinkage and an equilibrium prior control estimation error | Portfolios from two resamples differ by [[harbour_distance:.0%]] against [[classic_distance:.0%]] for classic max Sharpe; delivered Sharpe [[harbour_oob:.2f]] against [[classic_oob:.2f]] | Supported |
# | The design process is sound | Each step diagnosed a real problem (corner solutions, oversized views) and the fix did what it was meant to do | Supported; v3's headline gain is from the view-free months |
# | Harbour beats the simple benchmarks | Sharpe [[sharpe_balanced:.2f]] against 60/40 [[sharpe_sixty_forty:.2f]] and equal weight [[sharpe_equal_weight:.2f]] | Not in this sample |
#
# **Bottom line.** Harbour is a disciplined, transparent and risk-controlled way to hold a diversified ETF portfolio. Its measurable value in this backtest is in what it *controls*: the volatility budget, the drawdown in a volatility spike, and the estimation error that makes classic optimisation unstable. Its return forecasts did not add return, and the report says so. What the project demonstrates is not a winning strategy but a design process that tests each idea against evidence, keeps what survives, and tells the client what it found.

# %%
style.publish_findings(kf)
