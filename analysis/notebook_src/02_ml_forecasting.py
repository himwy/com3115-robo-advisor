# %% [markdown]
# # 02. Machine-learning forecasts of volatility and returns
#
# Harbour's optimiser needs two forecasts for every ETF: how risky it will be next month, and how much it will earn. This notebook builds the supervised-learning problem, evaluates six volatility models and three return models strictly out of sample, and shows where machine learning helps and where it does not. The models are the ones in `robo.forecast`; nothing is re-implemented here, so the numbers match what the app shows (the last cell of section 3 checks this against `data/cache/model_eval.json`).
#
# ## Key findings
#
# 1. **Volatility is predictable: ML beats the naive forecast clearly and EWMA modestly.** Over [[n_obs:,.0f]] out-of-sample asset-months ([[eval_start]] to [[eval_end]]), the selected model ([[vol_selected_label]]) has a QLIKE loss of [[qlike_selected:.4f]], against [[qlike_naive:.4f]] for "next month looks like last month" ([[qlike_gain_vs_naive:.0%]] lower) and [[qlike_ewma:.4f]] for the RiskMetrics EWMA ([[qlike_gain_vs_ewma:.0%]] lower). The Diebold-Mariano test gives t = [[dm_vs_naive:.1f]] against the naive forecast (clearly significant) and t = [[dm_vs_ewma:.1f]] against EWMA (the gap is [[dm_vs_ewma_verdict]]).
# 2. **The accuracy gain over a simple EWMA is modest.** Pooled R-squared is [[r2_selected:.2f]] against [[r2_naive:.2f]] for the naive forecast and [[r2_ewma:.2f]] for EWMA. Within a single asset (a harder test, since bonds and equities no longer differ in level) the selected model's R-squared has a median of [[median_r2_within:.2f]] against [[median_r2_within_naive:.2f]] for the naive forecast.
# 3. **Three months of realised volatility carries the signal.** In the permutation test, shuffling 3-month realised volatility raises the QLIKE by [[top_importance:.3f]], [[top_importance_ratio:.0f]] times the next feature ([[second_feature]], [[second_importance:.3f]]); the third is [[third_feature]] ([[third_importance:.3f]]).
# 4. **Errors are several times larger in a crisis, but the model's edge over naive holds.** In months that start with a VIX above 25 ([[share_stressed:.0%]] of the sample) the mean absolute error is [[mae_stressed:.1%]] of annualised volatility against [[mae_calm:.1%]] when the VIX is below 15 ([[mae_ratio:.1f]] times larger); the model still cuts the naive error by [[mae_gain_stressed:.0%]] in stressed months.
# 5. **Returns are barely predictable, so the views are sized by demonstrated skill.** The selected return model ([[ret_selected_label]]) has a rank information coefficient of [[ic_selected:.3f]] (t = [[ic_t_selected:.1f]]) and a hit rate of [[hit_selected:.1%]], but its out-of-sample R-squared against the historical mean is [[r2_oos_selected:.1%]]: it ranks assets slightly better than chance without forecasting their size. Taken at face value its forecasts moved expected returns by [[bt_mean_abs_raw_tilt:.1%]] a year in the backtest, [[raw_tilt_to_prior:.1f]] times the market-implied returns they were meant to adjust; sized by the model's own IC (alpha = IC x volatility x score) the tilt is [[bt_mean_abs_alpha:.2%]]. For the median ETF, [[median_years_needed:.0f]] years of monthly data would be needed before its average excess return is statistically distinguishable from zero ([[best_years_ticker]], the best case: [[best_years_needed:.0f]]).
# 6. **Model choice and skill are both measured out of sample.** The backtest picks the models again at each annual refit, using only results available then (nested selection). That path starts with the theory-based defaults ([[first_vol_model]] and [[first_ret_model]]) and ends on [[last_vol_model]] and [[last_ret_model]]; honest selection costs a QLIKE of [[nested_qlike_cost:.4f]] relative to choosing the winner with hindsight ([[nested_qlike:.4f]] against [[qlike_selected:.4f]]). The IC that sizes the views is the model's track record at each date: zero for the first 24 months (no views), then [[ic_path_mean:.3f]] on average (range [[ic_path_min:.3f]] to [[ic_path_max:.3f]], never negative); the first views appear in [[first_view_month]].

# %%
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import stats

sys.path.insert(0, str(Path.cwd()))
import style
from robo.advisor import build_portfolio
from robo.backtest import backtest_window, snapshot_at
from robo.config import (CACHE_DIR, COV_LOOKBACK_DAYS, MIN_TRAIN_MONTHS, MONTHS, RETRAIN_EVERY_MONTHS, SEED,
                         TICKERS, TRADING_DAYS, VIEW_CONFIDENCE)
from robo.construction import equilibrium_prior, harbour_construction, skill_scaled_views
from robo.data import daily_log_returns, daily_returns, load_macro, load_prices, monthly_returns, risk_free_daily
from robo.forecast import (FEATURE_COLUMNS, FEATURE_LABELS, NESTED_MIN_HISTORY_MONTHS, build_panel, features_asof, forecast,
                           qlike_loss, return_metrics, return_model_ic, walk_forward_evaluate,
                           walk_forward_predictions_nested)
# Private on purpose: the evaluation needs every candidate's out-of-sample predictions, which the public
# functions only return for the selected models.
from robo.forecast import _walk_forward
from robo.optimizer import black_litterman, cov_from_vol_and_corr, ledoit_wolf_cov

warnings.filterwarnings("ignore", category=FutureWarning)
style.apply()

prices, macro = load_prices(), load_macro()
log_returns = daily_log_returns(prices)
kf: dict[str, float | str] = {}     # every number quoted in the text cells; published by the last cell
stored_eval = json.loads((CACHE_DIR / "model_eval.json").read_text(encoding="utf-8"))
stored_backtest = json.loads((CACHE_DIR / "backtest.json").read_text(encoding="utf-8"))

# %% [markdown]
# ## 1. From prices to a supervised-learning problem
#
# **The panel.** One row per month-end and ETF (14 assets x about 235 months). The columns are *features*, known at the end of month t, and two *targets*, realised during month t+1.
#
# ```
#   month t-1        month t                          month t+1
#   -----------------|--------------------------------|---------------------------------
#                    features use data up to and        targets are measured here:
#                    including the close of day t       rv_next  = volatility of daily log returns in t+1
#                                                       ret_next = return in t+1 minus the T-bill return
#
#   A forecast made at the close of month-end T is fitted only on rows labelled t < T.
#   The newest of those rows has its target month ending on T itself, so every training target
#   was fully known when the forecast was made. Rows whose target month is unfinished are dropped.
# ```
#
# **Features** (all trailing statistics, so they cannot see the future): realised volatility over 1 week, 1 month, 3 months and 1 year (log); downside semi-volatility; the 1-month return and its absolute value; the VIX level and its 1-month change; momentum over 1, 3, 6 and 12-1 months; the 10-year minus 3-month yield spread; the 12-month drawdown; the asset class as a set of dummy variables. The same function builds the training panel and the live forecast, so there is no train/serve skew.
#
# **Targets.**
#
# * `rv_next` = standard deviation of the daily log returns in the next calendar month x sqrt(252): the volatility an investor will live through.
# * `ret_next` = next month's simple return minus the T-bill return earned over the same days: the *excess* return, which is what Black-Litterman views are about.

# %%
panel = build_panel(prices, macro)
months = panel.index.get_level_values("date").unique().sort_values()
print(f"Panel: {len(panel):,} rows = {len(months)} month-ends x {len(TICKERS)} ETFs, "
      f"{months[0].date()} to {months[-1].date()}, {len(FEATURE_COLUMNS)} features, missing values: {int(panel.isna().sum().sum())}")
sample_columns = ["lrv_21", "lrv_63", "lrv_252", "log_vix", "ret_1m", "ret_12_1", "rv_next", "ret_next"]
display(style.table_style(panel.xs(pd.Timestamp("2019-03-31"), level="date").loc[["SPY", "AGG", "GLD"], sample_columns], "{:.3f}"))
kf["n_months_panel"] = len(months)
kf["n_rows_panel"] = len(panel)

# %% [markdown]
# **Proof 1: the features at date T do not depend on anything after T.** For March 2019 the check compares the panel row with (a) the same features computed from data that stops at T, and (b) the same features computed after every price and macro value after T has been replaced by random numbers. Both must be identical.

# %%
T = pd.Timestamp("2019-03-29")          # last trading day of March 2019; the panel labels it 2019-03-31
label = pd.Timestamp("2019-03-31")
from_panel = panel.xs(label, level="date")[FEATURE_COLUMNS].loc[list(TICKERS)]
from_cut_data = features_asof(prices.loc[:T], macro.loc[:T], T)[FEATURE_COLUMNS]

rng = np.random.default_rng(SEED)
scrambled_prices, scrambled_macro = prices.copy(), macro.copy()
after_prices, after_macro = prices.index > T, macro.index > T
scrambled_prices.loc[after_prices] *= rng.uniform(0.5, 1.5, size=(after_prices.sum(), prices.shape[1]))
scrambled_macro.loc[after_macro] *= rng.uniform(0.5, 1.5, size=(after_macro.sum(), macro.shape[1]))
from_scrambled_future = features_asof(scrambled_prices, scrambled_macro, T)[FEATURE_COLUMNS]

gap_cut = float((from_panel - from_cut_data).abs().max().max())
gap_scrambled = float((from_panel - from_scrambled_future).abs().max().max())
print(f"Largest difference, data cut at T:            {gap_cut:.2e}")
print(f"Largest difference, future replaced by noise: {gap_scrambled:.2e}")
assert gap_cut < 1e-9 and gap_scrambled < 1e-9
kf["leak_gap_cut"], kf["leak_gap_scrambled"] = gap_cut, gap_scrambled

# %% [markdown]
# **Proof 2: the target is what the definition says.** For SPY and the label 2019-03-31 the target is recomputed by hand from the April 2019 daily returns.

# %%
april = log_returns.loc["2019-04", "SPY"]
rf_april = np.expm1(np.log1p(risk_free_daily(macro).loc["2019-04"]).sum())
by_hand = {"rv_next": float(april.std() * np.sqrt(TRADING_DAYS)),
           "ret_next": float(np.expm1(april.sum()) - rf_april)}
in_panel = panel.loc[(label, "SPY"), ["rv_next", "ret_next"]].to_dict()
print(pd.DataFrame({"by hand": by_hand, "in panel": in_panel}).round(6))
assert all(abs(by_hand[k] - in_panel[k]) < 1e-9 for k in by_hand)

# %% [markdown]
# **Why predict the log of volatility.** Volatility is strictly positive and right-skewed: a few crisis months are several times larger than a typical month. Modelling its logarithm keeps forecasts positive, treats errors as proportional (a 2-point miss matters more for a bond fund than for emerging-market equities) and gives a far more symmetric target: the skewness falls from [[skew_raw:.1f]] to [[skew_log:.1f]], so the remaining tail is on the side of calm months, not of crises.

# %%
fig, (ax_raw, ax_log) = plt.subplots(1, 2, figsize=(10, 3.8))
ax_raw.hist(panel["rv_next"], bins=60, color=style.INK_SOFT, edgecolor="white", linewidth=0.3)
ax_log.hist(np.log(panel["rv_next"]), bins=60, color=style.INK, edgecolor="white", linewidth=0.3)
kf["skew_raw"], kf["skew_log"] = float(stats.skew(panel["rv_next"])), float(stats.skew(np.log(panel["rv_next"])))
ax_raw.set_title(f"Next-month volatility: skewness {kf['skew_raw']:.1f}")
ax_log.set_title(f"Log of next-month volatility: skewness {kf['skew_log']:.1f}")
ax_raw.set_xlabel("Annualised volatility")
ax_log.set_xlabel("log(annualised volatility)")
ax_raw.set_ylabel("Asset-months")
style.headline(fig, f"Taking logs cuts the skewness of the target from {kf['skew_raw']:.1f} to {kf['skew_log']:.1f}")
style.save(fig, "ml_target_distribution")
plt.show()

# %% [markdown]
# **Walk-forward scheme.** The models are refitted once a year on an *expanding* window. The first forecast comes after 60 months of history ([[first_test_month]]); each refit then serves the next 12 months. Nothing is ever trained on a row whose target had not ended, and no test row is ever used to fit the model that scores it.

# %%
first_blocks = list(range(MIN_TRAIN_MONTHS, len(months), RETRAIN_EVERY_MONTHS))
fig, ax = plt.subplots(figsize=(10, 4.8))
for row, start in enumerate(first_blocks):
    train_from, train_to = mdates.date2num(months[0]), mdates.date2num(months[start - 1])
    test_to = mdates.date2num(months[min(start + RETRAIN_EVERY_MONTHS, len(months)) - 1])
    ax.broken_barh([(train_from, train_to - train_from)], (row - 0.36, 0.72), color=style.INK_SOFT, lw=0)
    ax.broken_barh([(train_to, test_to - train_to)], (row - 0.36, 0.72), color=style.INK, lw=0)
ax.set_yticks(range(len(first_blocks)), [f"Refit {months[s].year}" for s in first_blocks], fontsize=8)
ax.invert_yaxis()
ax.xaxis_date()
ax.grid(axis="y", visible=False)
ax.grid(axis="x")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=style.INK_SOFT), plt.Rectangle((0, 0), 1, 1, color=style.INK)],
          labels=["Training rows (labels before the refit date)", "Out-of-sample months scored with that fit"],
          loc="upper right", bbox_to_anchor=(1.0, 0.55))
ax.set_title("Expanding window, refit every 12 months")
style.headline(fig, f"Walk-forward: {len(first_blocks)} refits, each tested only on months it has never seen")
style.save(fig, "ml_walk_forward_scheme")
plt.show()
kf["first_test_month"] = months[MIN_TRAIN_MONTHS].strftime("%B %Y")
kf["n_refits"] = len(first_blocks)

# %% [markdown]
# ### What this means for Harbour
#
# The panel has [[n_rows_panel:,.0f]] rows with no missing values, and the two checks above show that the feature pipeline is leak-free: changing or deleting everything after the forecast date leaves every feature unchanged (largest absolute difference [[leak_gap_scrambled:.1f]]). Everything that follows is therefore a genuine out-of-sample test, with [[n_refits:.0f]] refits and a first forecast in [[first_test_month]]. The same code path produces the live forecast in the app, so what is evaluated here is what the client receives.

# %% [markdown]
# ## 2. The selection rule, stated before the results
#
# With several candidate models, the easiest way to fool oneself is to look at many metrics and report the flattering one. The rule below was fixed before any result was seen.
#
# | Target | Candidates | Selection metric | Why this metric |
# |---|---|---|---|
# | Volatility | `naive` (last month), `ewma` (RiskMetrics, decay 0.94), `har` (OLS on 1-week, 1-month, 3-month volatility), `ridge` (alpha 10), `random_forest` (300 trees, depth 8), `hgb` (gradient boosting, depth 3) | **Lowest QLIKE** | QLIKE punishes under-forecasting risk more than over-forecasting it, and it ranks forecasts correctly even though realised volatility is a noisy measurement (Patton, 2011). RMSE, MAE and R-squared are reported but do not decide. |
# | Return | `hist_mean` (expanding average, the baseline), `ridge` (alpha 300), `hgb` (depth 2) | **Highest mean rank IC** | A portfolio only needs the *ordering* of assets to be right. IC is the monthly Spearman correlation between forecast and outcome across the 14 ETFs. |
#
# Hyper-parameters were fixed up front and are deliberately conservative (shallow trees, strong shrinkage); none was tuned on the evaluation period. The return models predict the excess return in units of the asset's own volatility, so a pooled model is not dominated by the wildest assets.
#
# **Two uses of the rule.**
#
# 1. *Live recommendation.* The rule is applied to all past data and the winner is used for today's forecast. Using everything known up to today is legitimate here.
# 2. *Backtest.* Applying the same rule to the whole 2012-2026 period would use the future to choose the forecaster, a mild form of look-ahead. The backtest therefore repeats the choice at every annual refit using only out-of-sample results dated before that refit (nested selection, section 5).

# %% [markdown]
# ## 3. Volatility forecasting results

# %%
result = _walk_forward(panel, MIN_TRAIN_MONTHS, RETRAIN_EVERY_MONTHS)
oos = result.oos
live_eval = walk_forward_evaluate(panel)
vol_table = pd.DataFrame(live_eval["volatility"]["models"]).set_index("key")
selected_vol = live_eval["volatility"]["selected"]
oos_dates = oos.index.get_level_values("date")
kf["n_obs"] = len(oos)
kf["n_months_oos"] = oos_dates.nunique()
kf["eval_start"], kf["eval_end"] = oos_dates.min().strftime("%b %Y"), oos_dates.max().strftime("%b %Y")
kf["vol_selected_label"] = vol_table.loc[selected_vol, "label"]
display(style.table_style(vol_table[["label", "rmse", "mae", "r2", "qlike", "dm_t_vs_naive"]].rename(columns={
    "label": "Model", "rmse": "RMSE", "mae": "MAE", "r2": "R-squared", "qlike": "QLIKE", "dm_t_vs_naive": "DM t vs naive"}),
    {"RMSE": "{:.4f}", "MAE": "{:.4f}", "R-squared": "{:.3f}", "QLIKE": "{:.4f}", "DM t vs naive": "{:.2f}"}))
print(f"Selected by the rule (lowest QLIKE): {selected_vol}")

# Cross-check against the numbers the app serves.
def assert_rows_match(live: list[dict], stored: list[dict]) -> None:
    """Every numeric field of every model row equals the stored value to within the file's rounding."""
    assert [r["key"] for r in live] == [r["key"] for r in stored]
    for a, b in zip(live, stored):
        for field, value in b.items():
            if isinstance(value, float):
                assert abs(a[field] - value) < 2e-6, (a["key"], field, a[field], value)


assert_rows_match(live_eval["volatility"]["models"], stored_eval["volatility"]["models"])
assert_rows_match(live_eval["returns"]["models"], stored_eval["returns"]["models"])
assert live_eval["volatility"]["selected"] == stored_eval["volatility"]["selected"]
assert live_eval["returns"]["selected"] == stored_eval["returns"]["selected"]
print("Check passed: the live evaluation reproduces data/cache/model_eval.json (the numbers the app shows).")

# %%
def diebold_mariano_t(actual: np.ndarray, better: np.ndarray, worse: np.ndarray, dates: pd.Index, lags: int = 3) -> float:
    """Diebold-Mariano t-statistic that ``better`` has a lower QLIKE than ``worse``.

    The loss gain is averaged over the 14 assets within each month (assets move together, so pooling them
    would overstate the evidence) and the standard error allows for autocorrelation (Newey-West, 3 lags).
    """
    gain = pd.Series(qlike_loss(actual, worse) - qlike_loss(actual, better), index=dates).groupby(level="date").mean()
    x = gain.to_numpy()
    centred, n = x - x.mean(), len(x)
    variance = centred @ centred / n + 2 * sum((1 - k / (lags + 1)) * centred[k:] @ centred[:-k] / n for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(variance / n))


actual = oos["rv_next"].to_numpy()
kf["dm_vs_naive"] = diebold_mariano_t(actual, oos[f"vol_{selected_vol}"].to_numpy(), oos["vol_naive"].to_numpy(), oos.index)
kf["dm_vs_ewma"] = diebold_mariano_t(actual, oos[f"vol_{selected_vol}"].to_numpy(), oos["vol_ewma"].to_numpy(), oos.index)
kf["dm_vs_ewma_verdict"] = "significant at the 5% level" if kf["dm_vs_ewma"] > 1.96 else "not significant at the 5% level"
kf["dm_vs_har"] = diebold_mariano_t(actual, oos[f"vol_{selected_vol}"].to_numpy(), oos["vol_har"].to_numpy(), oos.index)
kf["qlike_selected"], kf["qlike_naive"], kf["qlike_ewma"] = (vol_table.loc[k, "qlike"] for k in (selected_vol, "naive", "ewma"))
kf["qlike_har"] = vol_table.loc["har", "qlike"]
kf["qlike_gain_vs_naive"] = 1 - kf["qlike_selected"] / kf["qlike_naive"]
kf["qlike_gain_vs_ewma"] = 1 - kf["qlike_selected"] / kf["qlike_ewma"]
kf["r2_selected"], kf["r2_naive"], kf["r2_ewma"] = (vol_table.loc[k, "r2"] for k in (selected_vol, "naive", "ewma"))
rf_best_rmse = vol_table["rmse"].idxmin()
kf["best_rmse_label"] = vol_table.loc[rf_best_rmse, "label"]
print(f"Diebold-Mariano t, {selected_vol} vs naive: {kf['dm_vs_naive']:.2f}; vs EWMA: {kf['dm_vs_ewma']:.2f}; vs HAR: {kf['dm_vs_har']:.2f}")

# %%
baselines = {"naive", "ewma", "har"}
panels = [("rmse", "RMSE (lower is better)", "{:.4f}"), ("qlike", "QLIKE (lower is better)", "{:.4f}"),
          ("r2", "R-squared (higher is better)", "{:.2f}")]
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
order = list(vol_table.index)[::-1]
colours = [style.INK if key == selected_vol else style.BENCH[1] if key in baselines else style.INK_SOFT for key in order]
for ax, (column, title, fmt) in zip(axes, panels):
    values = vol_table.loc[order, column]
    ax.barh(range(len(order)), values, color=colours, height=0.62)
    ax.set_yticks(range(len(order)), [vol_table.loc[k, "label"] for k in order], fontsize=8.5)
    for position, value in enumerate(values):
        ax.text(value, position, " " + fmt.format(value), va="center", fontsize=8, color=style.CHARCOAL)
    ax.set_xlim(0, float(values.max()) * 1.22)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (style.BENCH[1], style.INK_SOFT, style.INK)],
           labels=["Baselines (naive, EWMA, HAR)", "Machine-learning candidates", "Selected (lowest QLIKE)"],
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
style.headline(fig, f"{kf['vol_selected_label']} forecasts risk best on the metric that matters (QLIKE), {kf['qlike_gain_vs_naive']:.0%} better than naive")
style.save(fig, "ml_vol_model_comparison")
plt.show()

# %% [markdown]
# **Reading the table.**
#
# * Every model beats the naive forecast, so past volatility, the VIX and the asset class carry real information, and the Diebold-Mariano test says the gains are not luck.
# * The ranking depends on the metric. [[best_rmse_label]] has the lowest RMSE, but the selected model has the lowest QLIKE, the metric fixed in advance. QLIKE is the right one for a risk forecast: under-predicting volatility is costlier than over-predicting it, and QLIKE reflects that.
# * The margin over the simple baselines is modest: against EWMA the selected model's QLIKE gain is [[qlike_gain_vs_ewma:.0%]] (Diebold-Mariano t = [[dm_vs_ewma:.1f]]) and against the HAR regression [[dm_vs_har:.1f]]. EWMA, a one-parameter rule that reacts quickly to shocks, captures most of what there is to capture. The backtest in notebook 03 asks whether the extra accuracy matters for a portfolio.

# %%
spy = oos.xs("SPY", level="ticker")
target_month = spy.index + pd.offsets.MonthEnd(1)     # the forecast made at label t describes month t+1
fig, ax = plt.subplots(figsize=(10.5, 4.4))
ax.plot(target_month, spy["rv_next"], color=style.BENCH[1], lw=1.6, label="Realised (the target)")
ax.plot(target_month, spy["vol_naive"], color=style.BENCH[2], lw=1.0, ls="--", label="Naive: last month")
ax.plot(target_month, spy[f"vol_{selected_vol}"], color=style.INK, lw=1.6, label=f"{kf['vol_selected_label']} forecast")
style.percent_axis(ax)
ax.set_ylim(0, None)
ax.set_title("SPY annualised volatility of each month, forecast at the previous month-end")
ax.legend(loc="upper right")
style.headline(fig, "The forecast follows the level of SPY's volatility but cannot see a shock coming")
style.save(fig, "ml_spy_actual_vs_predicted")
plt.show()
spy_corr = float(np.corrcoef(np.log(spy["rv_next"]), np.log(spy[f"vol_{selected_vol}"]))[0, 1])
kf["spy_corr_log"] = spy_corr
worst_month = (spy["rv_next"] - spy[f"vol_{selected_vol}"]).idxmax() + pd.offsets.MonthEnd(1)
kf["spy_worst_miss_month"] = worst_month.strftime("%B %Y")
kf["spy_worst_miss_actual"] = float(spy["rv_next"].max())
worst_label = (spy["rv_next"] - spy[f"vol_{selected_vol}"]).idxmax()
kf["spy_worst_miss_pred"] = float(spy.loc[worst_label, f"vol_{selected_vol}"])
after_label = worst_label + pd.offsets.MonthEnd(1)
kf["spy_after_miss_actual"], kf["spy_after_miss_pred"] = float(spy.loc[after_label, "rv_next"]), float(spy.loc[after_label, f"vol_{selected_vol}"])
kf["spy_after_miss_month"] = (after_label + pd.offsets.MonthEnd(1)).strftime("%B %Y")

# %% [markdown]
# The chart shows the model's honest limits. It follows the slow moves in risk (correlation of logs [[spy_corr_log:.2f]]), but a shock that comes from nowhere cannot be forecast: the largest miss is [[spy_worst_miss_month]], when SPY's realised volatility was [[spy_worst_miss_actual:.0%]] and the forecast made a month earlier was [[spy_worst_miss_pred:.0%]]. After the shock the forecast catches up within a month: for [[spy_after_miss_month]] it was [[spy_after_miss_pred:.0%]] against a realised [[spy_after_miss_actual:.0%]], which is what a risk overlay needs.

# %%
by_asset = pd.DataFrame(live_eval["volatility"]["by_asset"]).set_index("ticker")
kf["median_r2_within"] = float(by_asset["r2_selected"].median())
kf["median_r2_within_naive"] = float(by_asset["r2_naive"].median())
kf["n_assets_beating_naive"] = int((by_asset["r2_selected"] > by_asset["r2_naive"]).sum())
kf["worst_asset"] = str(by_asset["r2_selected"].idxmin())
kf["worst_asset_r2"] = float(by_asset["r2_selected"].min())
kf["best_asset"] = str(by_asset["r2_selected"].idxmax())
kf["best_asset_r2"] = float(by_asset["r2_selected"].max())

fig, ax = plt.subplots(figsize=(10, 4))
position = np.arange(len(TICKERS))
ax.bar(position - 0.2, by_asset.loc[list(TICKERS), "r2_naive"], width=0.4, color=style.BENCH[2], label="Naive: last month")
ax.bar(position + 0.2, by_asset.loc[list(TICKERS), "r2_selected"], width=0.4, color=style.INK, label=kf["vol_selected_label"])
ax.axhline(0, color=style.CHARCOAL, lw=0.8)
ax.set_xticks(position, TICKERS)
ax.set_ylabel("Within-asset out-of-sample R-squared")
ax.set_title("Each asset is scored against its own average volatility, so level differences between asset classes do not flatter the model")
ax.legend(loc="upper right")
style.headline(fig, f"The model beats naive for {kf['n_assets_beating_naive']:.0f} of 14 ETFs; it is weakest for {kf['worst_asset']} and strongest for {kf['best_asset']}")
style.save(fig, "ml_vol_r2_by_asset")
plt.show()

# %% [markdown]
# The pooled R-squared of [[r2_selected:.2f]] in the table is flattered by the fact that bonds are always calmer than equities: a model that knew only the asset class would already score well. The stricter within-asset R-squared has a median of [[median_r2_within:.2f]] (range [[worst_asset_r2:.2f]] for [[worst_asset]] to [[best_asset_r2:.2f]] for [[best_asset]]), against [[median_r2_within_naive:.2f]] for the naive forecast. Both figures are reported in `model_eval.json` and in the app.

# %%
importance = pd.DataFrame(live_eval["volatility"]["feature_importance"]).set_index("feature")["importance"]
kf["top_feature"] = str(importance.index[0])
kf["top_importance"] = float(importance.iloc[0])
kf["top_importance_ratio"] = float(importance.iloc[0] / importance.iloc[1])
kf["second_feature"], kf["third_feature"] = str(importance.index[1]), str(importance.index[2])
kf["second_importance"], kf["third_importance"] = float(importance.iloc[1]), float(importance.iloc[2])
assert kf["third_feature"] == FEATURE_LABELS["asset_class"], "The text below assumes the asset class is the third most important feature."
kf["vix_level_importance"] = float(importance["VIX level"])
vix_ahead = pd.DataFrame({"VIX": macro["VIX"] / 100.0,
                          "Next 21 days": log_returns["SPY"].rolling(21).std().shift(-21) * np.sqrt(TRADING_DAYS)}).dropna()
kf["vix_corr_fwd"] = float(vix_ahead["VIX"].corr(vix_ahead["Next 21 days"]))
kf["vix_change_importance"] = float(importance["VIX change, 1 month"])

fig, ax = plt.subplots(figsize=(9, 4.4))
shown = importance.sort_values()
ax.barh(shown.index, shown, color=[style.INK if value >= 0.01 else style.INK_SOFT for value in shown], height=0.62)
for position, value in enumerate(shown):
    ax.text(max(value, 0), position, f" {value:.3f}", va="center", fontsize=8)
ax.axvline(0, color=style.CHARCOAL, lw=0.8)
ax.grid(axis="y", visible=False)
ax.grid(axis="x")
ax.set_xlabel("Increase in QLIKE when the feature is shuffled (last 3 walk-forward blocks)")
ax.set_title(f"Permutation importance of the {kf['vol_selected_label'].lower()} volatility model")
style.headline(fig, "Three-month realised volatility does most of the work; the other features add a little")
style.save(fig, "ml_feature_importance")
plt.show()

# %% [markdown]
# **Permutation importance** shuffles one feature across the test rows and measures how much the forecast error rises: a large rise means the model leaned on that feature. [[top_feature]] dominates, [[top_importance_ratio:.0f]] times the next feature ([[second_feature]]). The asset class is third: it tells the model that bonds sit at a different level from equities. The VIX *level* scores [[vix_level_importance:.4f]], which does not mean the VIX is uninformative (its correlation with SPY's volatility over the next 21 days is [[vix_corr_fwd:.2f]]) but that three months of realised volatility already contain the same information; the monthly change in the VIX still scores [[vix_change_importance:.3f]]. Features that overlap share credit, so each single score understates how much its information matters; the point is the ordering. Returns, momentum and drawdown carry almost nothing for volatility. This matches the clustering and mean reversion in notebook 01: the best predictor of the near future is the recent past.

# %% [markdown]
# **Error by market regime.** Volatility forecasts are easy in a calm market and hard in a crisis. Months are classified by the VIX at the forecast date (known when the forecast is made): *calm* below 15, *normal* from 15 to 25, *stressed* above 25. The thresholds were fixed before looking at the result.

# %%
vix_at_forecast = macro["VIX"].reindex(oos_dates.unique(), method="ffill")
regime = pd.cut(vix_at_forecast.reindex(oos_dates).to_numpy(), [0, 15, 25, np.inf], labels=["Calm (VIX < 15)", "Normal (15-25)", "Stressed (VIX > 25)"])
models_by_regime = {"Naive: last month": "vol_naive", "EWMA": "vol_ewma", kf["vol_selected_label"]: f"vol_{selected_vol}"}
rows = []
for name, column in models_by_regime.items():
    error = pd.DataFrame({"mae": (oos["rv_next"] - oos[column]).abs().to_numpy(),
                          "qlike": qlike_loss(oos["rv_next"].to_numpy(), oos[column].to_numpy()),
                          "bias": np.log(oos["rv_next"] / oos[column]).to_numpy(), "regime": regime})
    summary = error.groupby("regime", observed=True).mean()
    summary.insert(0, "model", name)
    rows.append(summary.reset_index())
by_regime = pd.concat(rows).set_index(["model", "regime"])
share = pd.Series(regime).value_counts(normalize=True)
display(style.table_style(by_regime.rename(columns={"mae": "Mean absolute error", "qlike": "QLIKE", "bias": "Bias: mean log(actual / forecast)"}),
                          {"Mean absolute error": "{:.3f}", "QLIKE": "{:.3f}", "Bias: mean log(actual / forecast)": "{:+.3f}"}))
calm, normal, stressed = list(share.index.categories)
mae_selected = by_regime.loc[kf["vol_selected_label"], "mae"]
mae_naive = by_regime.loc["Naive: last month", "mae"]
kf["share_stressed"], kf["share_calm"] = float(share[stressed]), float(share[calm])
kf["mae_stressed"], kf["mae_calm"] = float(mae_selected[stressed]), float(mae_selected[calm])
kf["mae_gain_stressed"] = 1 - float(mae_selected[stressed] / mae_naive[stressed])
kf["mae_gain_calm"] = 1 - float(mae_selected[calm] / mae_naive[calm])
kf["bias_stressed"] = float(by_regime.loc[(kf["vol_selected_label"], stressed), "bias"])
kf["mae_ratio"] = kf["mae_stressed"] / kf["mae_calm"]

# %%
fig, (ax_mae, ax_bias) = plt.subplots(1, 2, figsize=(11, 4.2))
regimes = [calm, normal, stressed]
width = 0.26
for offset, (name, colour) in enumerate(zip(models_by_regime, (style.BENCH[2], style.BENCH[1], style.INK))):
    ax_mae.bar(np.arange(3) + (offset - 1) * width, [by_regime.loc[(name, r), "mae"] for r in regimes], width=width, color=colour, label=name)
    ax_bias.bar(np.arange(3) + (offset - 1) * width, [by_regime.loc[(name, r), "bias"] for r in regimes], width=width, color=colour, label=name)
for ax in (ax_mae, ax_bias):
    ax.set_xticks(range(3), [f"{r}\n{share[r]:.0%} of months" for r in regimes], fontsize=8.5)
ax_mae.set_title("Mean absolute error of the next-month volatility forecast")
style.percent_axis(ax_mae)
ax_mae.legend(loc="upper left")
ax_bias.axhline(0, color=style.CHARCOAL, lw=0.8)
ax_bias.set_title("Bias: mean of log(actual / forecast); below 0 = forecast too high")
style.headline(fig, f"Errors are {kf['mae_ratio']:.1f}x larger in stressed markets, yet the model still cuts the naive error by {kf['mae_gain_stressed']:.0%} there")
style.save(fig, "ml_error_by_regime")
plt.show()

# %% [markdown]
# In stressed months the mean absolute error is [[mae_stressed:.1%]] (volatility points), against [[mae_calm:.1%]] in calm months. The model's advantage over the naive forecast is similar in size in both ([[mae_gain_stressed:.0%]] lower error when stressed, [[mae_gain_calm:.0%]] when calm). The bias column shows no systematic under-prediction of risk when the VIX is high; the model forecasts that part of a spike fades, which it usually does. The weak spot is the *onset* of a crisis, the months classified as calm or normal that precede a spike, which no volatility model can anticipate. That is the reason the portfolio relies on a risk overlay that reacts as soon as the forecast rises, and also on a core that already holds Treasuries.

# %%
def calibration(column: str) -> tuple[float, float]:
    """Intercept and slope of log(actual) on log(forecast): a perfectly calibrated forecast gives 0 and 1."""
    slope, intercept = np.polyfit(np.log(oos[column]), np.log(oos["rv_next"]), 1)
    return float(intercept), float(slope)


calibration_table = pd.DataFrame({name: calibration(column) for name, column in models_by_regime.items()},
                                 index=["Intercept", "Slope"]).T
display(style.table_style(calibration_table, "{:.3f}"))
kf["calibration_slope"] = float(calibration_table.loc[kf["vol_selected_label"], "Slope"])
kf["calibration_slope_naive"] = float(calibration_table.loc["Naive: last month", "Slope"])

# %% [markdown]
# The calibration regression (Mincer-Zarnowitz) asks whether a forecast of "20%" is followed on average by 20%. The selected model's slope is [[calibration_slope:.2f]] against [[calibration_slope_naive:.2f]] for the naive forecast: closer to the ideal of 1, which means the forecasts can be used at face value in the overlay without a rescaling factor.
#
# ### What this means for Harbour
#
# Volatility is the part of the forecasting problem where machine learning earns its place: the selected model lowers the QLIKE by [[qlike_gain_vs_naive:.0%]] against naive and by [[qlike_gain_vs_ewma:.0%]] against EWMA, with a Diebold-Mariano t of [[dm_vs_naive:.1f]] against the naive forecast, and it holds up when markets are stressed. These forecasts drive the **risk overlay**: when the forecast volatility of the core portfolio exceeds the client's budget, part of the portfolio moves into short-term Treasuries. Because EWMA is almost as accurate, the backtest keeps EWMA as a challenger (ablation `abl_ewma_overlay` in notebook 03) rather than assuming that better forecast accuracy automatically means a better portfolio.

# %% [markdown]
# ## 4. Return forecasting results
#
# The question changes. A volatility model is judged by its error; a return model is judged by whether it beats the historical average (the baseline `hist_mean`), because "this asset earns about what it earned before" is a hard standard that most published predictors fail. Three statistics: the **out-of-sample R-squared** against `hist_mean` (positive only if the model is more accurate than the baseline), the **rank information coefficient** (IC) with its t-statistic across months, and the **hit rate** of the sign of the forecast.

# %%
ret_table = pd.DataFrame(live_eval["returns"]["models"]).set_index("key")
selected_ret = live_eval["returns"]["selected"]
kf["ret_selected_label"] = ret_table.loc[selected_ret, "label"]
display(style.table_style(ret_table[["label", "r2_oos", "ic_mean", "ic_tstat", "hit_rate"]].rename(columns={
    "label": "Model", "r2_oos": "OOS R-squared vs hist. mean", "ic_mean": "Mean IC", "ic_tstat": "IC t-stat", "hit_rate": "Hit rate"}),
    {"OOS R-squared vs hist. mean": "{:.2%}", "Mean IC": "{:.3f}", "IC t-stat": "{:.2f}", "Hit rate": "{:.1%}"}))
print(f"Selected by the rule (highest mean IC): {selected_ret}")
for name, column in (("ic", "ic_mean"), ("ic_t", "ic_tstat"), ("hit", "hit_rate"), ("r2_oos", "r2_oos")):
    kf[f"{name}_selected"] = float(ret_table.loc[selected_ret, column])
kf["ic_hist_mean"] = float(ret_table.loc["hist_mean", "ic_mean"])
kf["ic_ridge"], kf["ic_t_ridge"] = float(ret_table.loc["ridge", "ic_mean"]), float(ret_table.loc["ridge", "ic_tstat"])
kf["hit_hist_mean"] = float(ret_table.loc["hist_mean", "hit_rate"])

# %%
def monthly_ic(key: str) -> pd.Series:
    """Spearman rank correlation, in each month, between the forecast and the outcome across the 14 assets."""
    def one_month(group: pd.DataFrame) -> float:
        return float(stats.spearmanr(group[f"ret_{key}"], group["ret_next"])[0]) if group[f"ret_{key}"].nunique() > 1 else 0.0
    return oos.groupby(level="date")[[f"ret_{key}", "ret_next"]].apply(one_month)


ic_series = {key: monthly_ic(key) for key in ret_table.index}
for key, series in ic_series.items():       # the hand-rolled series must reproduce the library's metric
    assert abs(series.mean() - return_metrics(oos, key)["ic_mean"]) < 1e-12

fig, (ax_bar, ax_roll) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
keys = list(ret_table.index)
means = np.array([ic_series[k].mean() for k in keys])
errors = np.array([1.96 * ic_series[k].std(ddof=1) / np.sqrt(len(ic_series[k])) for k in keys])
ax_bar.bar(range(len(keys)), means, yerr=errors, capsize=4, color=[style.INK if k == selected_ret else style.BENCH[1] for k in keys],
           error_kw={"ecolor": style.CHARCOAL, "lw": 1})
ax_bar.axhline(0, color=style.CHARCOAL, lw=0.8)
ax_bar.set_xticks(range(len(keys)), [ret_table.loc[k, "label"].replace(" (HGB)", "") for k in keys], fontsize=8.5)
ax_bar.set_title("Mean monthly rank IC, with 95% interval")
for key, colour, label in (("hgb", style.INK, "Gradient boosting"), ("hist_mean", style.BENCH[1], "Historical mean")):
    rolling = ic_series[key].rolling(36).mean().dropna()
    ax_roll.plot(rolling.index, rolling, color=colour, label=label)
ax_roll.axhline(0, color=style.CHARCOAL, lw=0.8)
ax_roll.set_title("Rolling 36-month mean IC: the signal comes and goes")
ax_roll.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
style.headline(fig, f"Return skill is thin: IC {kf['ic_selected']:.2f} (t = {kf['ic_t_selected']:.1f}), and the signal comes and goes")
style.save(fig, "ml_return_ic")
plt.show()
kf["roll_ic_min"] = float(ic_series["hgb"].rolling(36).mean().min())
kf["roll_ic_max"] = float(ic_series["hgb"].rolling(36).mean().max())

# %% [markdown]
# **Why monthly returns are so hard to predict.**
#
# 1. **Noise swamps signal.** SPY's monthly excess return has a mean of about [[spy_monthly_mean:.2%]] and a standard deviation of [[spy_monthly_sd:.1%]]. Even for [[best_years_ticker]], the best case, [[best_years_needed:.0f]] years of data are needed before the *average* return is statistically distinguishable from zero (SPY: [[spy_years_needed:.0f]]); for the median ETF it takes [[median_years_needed:.0f]] years, and the whole history holds [[n_months_total:.0f]] months. For the median ETF, a month's outcome is [[noise_ratio_median:.0f]] times larger than the average effect a model is looking for.
# 2. **Markets compete the signal away.** A pattern that predicts returns is exploited by traders until it shrinks. What remains tends to be small, slow and unstable, which is what the rolling IC shows: its 36-month average ranged from [[roll_ic_min:.2f]] to [[roll_ic_max:.2f]].
# 3. **Few effective observations.** Fourteen ETFs look like 14 x [[n_months_oos:.0f]] observations, but they move together (notebook 01), so the information content is much smaller.
# 4. **Ranking is not magnitude.** The selected model's IC of [[ic_selected:.3f]] (t = [[ic_t_selected:.1f]]) says it orders assets slightly better than chance. Its out-of-sample R-squared against the historical mean is [[r2_oos_selected:.1%]], so its *size* estimates are worse than a simple average. Taking the forecast at face value as an expected return would therefore add noise.
#
# **What follows.** Taking a forecast at face value as an expected return would add noise, so Harbour never does. Section 5 measures how much skill the return model has actually demonstrated, date by date and without look-ahead, and section 6 shows how that skill sets the size of the views.

# %%
total_monthly = monthly_returns(prices)
rf_monthly = (1 + risk_free_daily(macro)).resample("ME").prod() - 1
excess_monthly = total_monthly.sub(rf_monthly.reindex(total_monthly.index), axis=0)
months_needed = (1.96 * excess_monthly.std() / excess_monthly.mean().abs()) ** 2     # months until the mean is 1.96 standard errors from zero
kf["spy_monthly_mean"], kf["spy_monthly_sd"] = float(excess_monthly["SPY"].mean()), float(excess_monthly["SPY"].std())
kf["best_years_ticker"], kf["best_years_needed"] = str(months_needed.idxmin()), float(months_needed.min() / 12)
kf["spy_years_needed"] = float(months_needed["SPY"] / 12)
kf["median_years_needed"] = float(months_needed.median() / 12)
kf["n_months_total"] = len(excess_monthly)
kf["noise_ratio_median"] = float((excess_monthly.std() / excess_monthly.mean().abs()).median())
kf["view_confidence"] = VIEW_CONFIDENCE

# %% [markdown]
# ## 5. Nested model selection and the IC track record: removing look-ahead from the backtest
#
# Applying the selection rule once, to the whole 2012-2026 period, and then backtesting the winner would let the future choose the model. The backtest instead uses **nested selection**: at each annual refit date T the rule is applied again, using only out-of-sample forecasts dated before T. Until 24 months of such history exist, theory-based defaults apply (HAR for volatility, the standard econometric benchmark, and the historical mean for returns, the conservative baseline).

# %%
nested = walk_forward_predictions_nested(panel)
selection = pd.DataFrame(nested.selection)
selection["from"] = pd.to_datetime(selection["from"])
assert nested.selection == stored_backtest["model_selection"], "The selection path differs from backtest.json"
print("Check passed: the nested selection path equals the one stored in backtest.json.")
display(style.table_style(selection.assign(**{"from": selection["from"].dt.strftime("%Y-%m")}).set_index("from").rename(
    columns={"vol": "Volatility model", "ret": "Return model"}).T))

kf["first_vol_model"], kf["first_ret_model"] = selection["vol"].iloc[0], selection["ret"].iloc[0]
kf["last_vol_model"], kf["last_ret_model"] = selection["vol"].iloc[-1], selection["ret"].iloc[-1]
kf["n_vol_switches"] = int((selection["vol"] != selection["vol"].shift()).sum() - 1)
kf["n_ret_switches"] = int((selection["ret"] != selection["ret"].shift()).sum() - 1)
nested_vol = nested.predictions["vol_pred"].reindex(oos.index)
kf["nested_qlike"] = float(np.mean(qlike_loss(oos["rv_next"].to_numpy(), nested_vol.to_numpy())))
kf["nested_qlike_cost"] = kf["nested_qlike"] - kf["qlike_selected"]
ridge_from = selection.loc[selection["vol"] == selected_vol, "from"].iloc[0]
loss_gap = pd.Series(qlike_loss(oos["rv_next"].to_numpy(), nested_vol.to_numpy())
                     - qlike_loss(oos["rv_next"].to_numpy(), oos[f"vol_{selected_vol}"].to_numpy()), index=oos.index)
before_ridge = oos_dates < ridge_from
kf["selected_vol_key"], kf["selected_from_month"] = selected_vol, ridge_from.strftime("%B %Y")
kf["nested_gap_early"], kf["nested_gap_late"] = float(loss_gap[before_ridge].mean()), float(loss_gap[~before_ridge].mean())
kf["nested_gap_early_share"] = float(loss_gap[before_ridge].sum() / loss_gap.sum())
nested_ret = pd.DataFrame({"ret_nested": nested.predictions["ret_pred"].reindex(oos.index)}).join(oos[["ret_next"]])
kf["nested_ic"] = float(nested_ret.groupby(level="date").apply(
    lambda g: stats.spearmanr(g["ret_nested"], g["ret_next"])[0] if g["ret_nested"].nunique() > 1 else 0.0).mean())

# %%
fig, ax = plt.subplots(figsize=(10.5, 2.9))
end_of_path = oos_dates.max() + pd.offsets.MonthEnd(1)
bounds = list(selection["from"]) + [end_of_path]
model_colour = {"har": style.BENCH[1], "ewma": style.BENCH[2], "hist_mean": style.BENCH[1], "ridge": style.INK, "hgb": style.INK_SOFT}
for row, column in enumerate(("vol", "ret")):
    for start, stop, key in zip(bounds[:-1], bounds[1:], selection[column]):
        ax.barh(row, mdates.date2num(stop) - mdates.date2num(start), left=mdates.date2num(start), color=model_colour[key],
                edgecolor="white", linewidth=1.5, height=0.62)
        ax.text(mdates.date2num(start) + (mdates.date2num(stop) - mdates.date2num(start)) / 2, row, key, ha="center", va="center",
                fontsize=7.5, color="white" if key in ("ridge", "har", "hist_mean") else style.CHARCOAL)
ax.set_yticks([0, 1], ["Volatility model", "Return model"])
ax.invert_yaxis()
ax.xaxis_date()
ax.grid(axis="y", visible=False)
ax.set_title("Model in force from each annual refit (chosen only from results dated before the refit)")
style.headline(fig, "Nested selection starts on theory-based defaults and settles on ridge for volatility")
style.save(fig, "ml_nested_selection")
plt.show()

# %% [markdown]
# The path is informative in itself. The first two years use the defaults, because there is not yet enough out-of-sample history to rank the models. The volatility choice then moves to [[last_vol_model]] after [[n_vol_switches:.0f]] switches, the same winner as the full-period rule ([[vol_selected_label]]). The return choice switches [[n_ret_switches:.0f]] time(s): gradient boosting overtakes the historical mean once its IC history is long enough.
#
# **What honest selection costs.** On the volatility side, the nested forecasts have a QLIKE of [[nested_qlike:.4f]] over the whole evaluation period, against [[qlike_selected:.4f]] for the model chosen with hindsight: a difference of [[nested_qlike_cost:.4f]]. Before the choice reaches [[selected_vol_key]] in [[selected_from_month]] the nested forecasts lose [[nested_gap_early:.4f]] per observation to the hindsight model, and afterwards [[nested_gap_late:.4f]]: [[nested_gap_early_share:.0%]] of the cost is the early years on the defaults and the first selections. That small gap is the size of the look-ahead that the nested design removes from the backtest. The IC of the nested return forecasts is [[nested_ic:.3f]], against [[ic_selected:.3f]] for the hindsight choice.

# %% [markdown]
# **The track record behind the views.** Black-Litterman has to be told how far to trust the return model. Harbour measures that the same honest way: at each rebalance date, the model's *demonstrated skill* is the mean rank IC of the return model in force, computed only from out-of-sample forecasts dated before that day (their outcomes were known by then). Until [[min_history:.0f]] months of such forecasts exist the record is too short to mean anything, so the skill is set to zero and the portfolio holds no return views at all. The cell recomputes the series with `robo.forecast` and checks it against the `view_skill` path stored in `backtest.json`.

# %%
skill = nested.skill
stored_skill = pd.Series({pd.Timestamp(item["from"]): item["ic"] for item in stored_backtest["view_skill"]})
assert skill.index.equals(stored_skill.index) and (skill - stored_skill).abs().max() < 2e-6, "The IC path differs from backtest.json"
print("Check passed: the IC track record equals the view_skill path stored in backtest.json.")
active = skill[skill > 0]
first_view_date = active.index[0]
kf["min_history"] = NESTED_MIN_HISTORY_MONTHS
kf["first_view_month"] = first_view_date.strftime("%B %Y")
kf["n_view_free_months"] = int((skill == 0).sum())
kf["ic_path_mean"], kf["ic_path_min"], kf["ic_path_max"] = float(active.mean()), float(active.min()), float(active.max())
kf["ic_path_first"], kf["ic_path_last"] = float(active.iloc[0]), float(skill.iloc[-1])
kf["ic_path_negative"] = int((skill < 0).sum())
display(style.table_style(pd.DataFrame({"Track-record IC": skill.groupby(skill.index.year).last()}).T, "{:.3f}"))

fig, ax = plt.subplots(figsize=(10.5, 3.9))
ax.axvspan(skill.index[0], first_view_date, color=style.GRID, lw=0)
ax.text(skill.index[0] + (first_view_date - skill.index[0]) / 2, 0.16, f"No views: fewer than\n{NESTED_MIN_HISTORY_MONTHS} months of record",
        ha="center", va="top", fontsize=8, color=style.GREY)
ax.step(skill.index, skill, where="post", color=style.INK, lw=1.8, label="Track record known at the date (sizes the views)")
ax.axhline(0, color=style.CHARCOAL, lw=0.8)
ax.axhline(kf["ic_selected"], color=style.GREY, lw=0.9, ls="--", label=f"Full-period IC of the selected model, {kf['ic_selected']:.3f} (hindsight)")
ax.legend(loc="upper right", fontsize=8)
ax.set_ylim(-0.01, 0.17)
ax.set_title("Mean rank IC of the return model in force, known at each rebalance date")
style.headline(fig, f"The skill that sizes the views: zero for {kf['n_view_free_months']:.0f} months, then {kf['ic_path_mean']:.2f} on average, never negative")
style.save(fig, "ml_view_skill_path")
plt.show()

# %% [markdown]
# The record is zero for the first [[min_history:.0f]] months, before any model has a track record, so the portfolio holds no return views in 2012 and 2013. The first views appear in [[first_view_month]] at [[ic_path_first:.3f]], when the threshold is reached and gradient boosting is the model in force. From then on the record stays between [[ic_path_min:.3f]] and [[ic_path_max:.3f]] (mean [[ic_path_mean:.3f]], last value [[ic_path_last:.3f]]). It was never negative in this sample ([[ic_path_negative:.0f]] months), so the safeguard that switches the views off when skill turns negative never had to act in the backtest (unit tests cover it). A small positive number is what the evidence supports: a skill of about 0.08 is a real but thin ranking ability.
#
# ### What this means for Harbour
#
# The backtest of notebook 03 uses this machinery end to end: models chosen at each refit from earlier results only, and views sized by the track record above. That removes hindsight from the choice of forecaster, at a measurable price ([[nested_qlike_cost:.4f]] of QLIKE for volatility; an IC of [[nested_ic:.3f]] instead of [[ic_selected:.3f]] for returns, because the first two years run on the historical mean). The price is the right one to pay: a number that is a little worse but honest is worth more to a client and to a regulator than a better one that peeked.

# %% [markdown]
# ## 6. From forecast to view: sizing the tilt by skill
#
# A forecast becomes an expected return only if its *size* means something, and the return model's size estimates do not: their out-of-sample R-squared against the historical mean is negative, so in squared error they sit further from what happened than a plain average does. Harbour's first two designs nevertheless fed the raw forecasts (12 x the monthly prediction) into Black-Litterman. Measured over the whole backtest (cell below), the raw views averaged [[bt_mean_abs_raw_tilt:.1%]] a year away from the market-implied returns, [[raw_tilt_to_prior:.1f]] times the size of the prior they were meant to adjust (mean absolute prior [[bt_mean_abs_prior:.1%]]). After Black-Litterman at 25% confidence they still moved the expected returns by [[bt_shift_raw:.1%]] a year, [[bt_shift_raw_to_prior:.1f]] times the prior: a noisy signal rather than a gentle tilt.
#
# Version 3 keeps what the model has shown it can do, a modest *ranking*, and sets the size by demonstrated skill, using Grinold and Kahn's rule (*Active Portfolio Management*, 2nd ed., 2000):
#
# `alpha_i = IC x volatility_i x z_i`
#
# * `z_i` is the model's forecast for asset i expressed as a standardised score across the 14 ETFs (12 x forecast / volatility, standardised, clipped to plus or minus 3);
# * `volatility_i` is the ML volatility forecast, which puts the tilt back into units of return and makes a 1% monthly forecast count for more on a bond fund than on an emerging-market fund;
# * `IC` is the track record of section 5. An IC of 0.08 means a one-standard-deviation signal moves an asset's expected return by 8% of its volatility; with zero or negative skill there is no tilt at all.
#
# The views are the equilibrium prior plus alpha, and they enter Black-Litterman at 25% confidence as before. The cells below compare the two rules over the whole backtest, and then on today's data.

# %%
rebalance_dates, _ = backtest_window(prices.index, nested.predictions)
tilt_rows = {}
for date in rebalance_dates:
    snap = snapshot_at(date, prices, macro, nested.predictions, nested.skill)
    prior_then = equilibrium_prior(snap.lw_cov)
    tilt_rows[date] = {"Prior": prior_then.abs().mean(), "Raw views, v2": (snap.views - prior_then).abs().mean(),
                       "Skill-scaled views, v3": (snap.skilled_views - prior_then).abs().mean(),
                       "Posterior shift, raw views": (black_litterman(prior_then, snap.lw_cov, snap.views, VIEW_CONFIDENCE) - prior_then).abs().mean(),
                       "Posterior shift, skill-scaled": (black_litterman(prior_then, snap.lw_cov, snap.skilled_views, VIEW_CONFIDENCE) - prior_then).abs().mean()}
tilts = pd.DataFrame(tilt_rows).T
tilts.index = pd.DatetimeIndex(tilts.index)
live_months = tilts.index >= first_view_date
kf["bt_mean_abs_prior"] = float(tilts["Prior"].mean())
kf["bt_mean_abs_raw_tilt"] = float(tilts["Raw views, v2"].mean())
kf["raw_tilt_to_prior"] = kf["bt_mean_abs_raw_tilt"] / kf["bt_mean_abs_prior"]
kf["bt_mean_abs_alpha"] = float(tilts.loc[live_months, "Skill-scaled views, v3"].mean())
kf["bt_shift_raw"] = float(tilts["Posterior shift, raw views"].mean())
kf["bt_shift_skilled"] = float(tilts.loc[live_months, "Posterior shift, skill-scaled"].mean())
kf["bt_shift_raw_to_prior"] = kf["bt_shift_raw"] / kf["bt_mean_abs_prior"]
display(style.table_style(pd.DataFrame({"All rebalance dates": tilts.mean(), f"Dates with views (from {first_view_date:%b %Y})": tilts[live_months].mean()}).T, "{:.2%}"))

fig, ax = plt.subplots(figsize=(10.5, 4.0))
ax.plot(tilts.index, tilts["Raw views, v2"], color=style.BENCH[1], lw=1.2, label="Raw views at face value (v2): |view - prior|")
ax.plot(tilts.index, tilts["Skill-scaled views, v3"], color=style.INK, lw=1.6, label="Skill-scaled views (v3): |alpha|")
ax.plot(tilts.index, tilts["Prior"], color=style.CHARCOAL, lw=1.0, ls="--", label="Market-implied prior: |prior|")
style.percent_axis(ax)
ax.legend(loc="upper right")
ax.set_title("Average absolute size across the 14 ETFs, annual return units, at each rebalance date")
style.headline(fig, f"Skill scaling shrinks the average tilt from {kf['bt_mean_abs_raw_tilt']:.1%} to {kf['bt_mean_abs_alpha']:.2%} a year, below the prior itself ({kf['bt_mean_abs_prior']:.1%})")
style.save(fig, "ml_view_tilt_size")
plt.show()

# %% [markdown]
# Now today's portfolio. The next cell builds the Balanced core from the live forecasts under both rules and at several confidence levels, and then checks the result against what the app itself serves (`robo.advisor.build_portfolio`).

# %%
def live_inputs() -> dict:
    """Today's inputs to the portfolio: Ledoit-Wolf covariance, ML-volatility covariance and the ML forecasts."""
    live = forecast(prices, macro)
    daily = daily_returns(prices).tail(COV_LOOKBACK_DAYS)
    lw_cov = ledoit_wolf_cov(daily, TRADING_DAYS)
    sd = np.sqrt(np.diag(lw_cov))
    correlation = lw_cov / np.outer(sd, sd)
    return {"live": live, "lw_cov": lw_cov, "ml_cov": cov_from_vol_and_corr(live["vol"], correlation)}


inputs = live_inputs()
live = inputs["live"]
live_ic = return_model_ic(panel, live["asof"], live["selected"]["ret"])
live_prior = equilibrium_prior(inputs["lw_cov"])
raw_views = live["views"]
skilled_views = skill_scaled_views(live_prior, raw_views / MONTHS, live["vol"], live_ic)
alpha = skilled_views - live_prior
BALANCED_TARGET = 0.10


def balanced_core(views: pd.Series, confidence: float) -> pd.Series:
    """The Balanced strategic core (before the risk overlay) for a set of views and a confidence."""
    return harbour_construction(inputs["lw_cov"], inputs["ml_cov"], views, confidence, BALANCED_TARGET).core


variants = {"No return views": balanced_core(raw_views, 0.0),
            f"Skill-scaled views, {VIEW_CONFIDENCE:.0%} confidence (Harbour v3)": balanced_core(skilled_views, VIEW_CONFIDENCE),
            "Skill-scaled views, 100% confidence": balanced_core(skilled_views, 1.0),
            f"Raw views, {VIEW_CONFIDENCE:.0%} confidence (v2)": balanced_core(raw_views, VIEW_CONFIDENCE),
            "Raw views, 100% confidence": balanced_core(raw_views, 1.0)}
core_weights = pd.DataFrame(variants)
names = list(variants)
display(style.table_style(core_weights.loc[core_weights.max(axis=1) > 0.001], "{:.1%}"))
v3_build = harbour_construction(inputs["lw_cov"], inputs["ml_cov"], skilled_views, VIEW_CONFIDENCE, BALANCED_TARGET)
mechanism = pd.DataFrame({"Prior (excess return)": v3_build.prior, "Alpha": alpha, "Posterior": v3_build.posterior,
                          "Core, no views": variants[names[0]], "Core, v3": variants[names[1]]})
display(style.table_style(mechanism, {"Prior (excess return)": "{:+.2%}", "Alpha": "{:+.2%}", "Posterior": "{:+.2%}",
                                      "Core, no views": "{:.1%}", "Core, v3": "{:.1%}"}))
moved = {name: float((core - variants[names[0]]).abs().sum() / 2) for name, core in variants.items()}
kf["live_asof"] = live["asof"].strftime("%d %b %Y")
kf["live_ic"] = live_ic
kf["live_mean_abs_raw_tilt"] = float((raw_views - live_prior).abs().mean())
kf["live_mean_abs_alpha"] = float(alpha.abs().mean())
kf["live_top_alpha_ticker"], kf["live_top_alpha"] = str(alpha.idxmax()), float(alpha.max())
kf["live_bottom_alpha_ticker"], kf["live_bottom_alpha"] = str(alpha.idxmin()), float(alpha.min())
kf["moved_skilled_25"], kf["moved_skilled_100"] = moved[names[1]], moved[names[2]]
kf["prior_equity_spread"] = float(v3_build.prior["SPY"] - v3_build.prior["AGG"])
kf["alpha_equity_spread"] = float(alpha["SPY"] - alpha["AGG"])
kf["spread_change"] = kf["alpha_equity_spread"] / kf["prior_equity_spread"]
kf["shy_core_v3"], kf["agg_core_none"] = float(variants[names[1]]["SHY"]), float(variants[names[0]]["AGG"])
kf["equity_core_none"] = float(variants[names[0]][["SPY", "IWM", "EFA", "EEM", "EWH", "VNQ"]].sum())
kf["equity_core_v3"] = float(variants[names[1]][["SPY", "IWM", "EFA", "EEM", "EWH", "VNQ"]].sum())
kf["moved_raw_25"], kf["moved_raw_100"] = moved[names[3]], moved[names[4]]

# The app and the notebook must agree: same IC, same tilts, same core.
portfolio = build_portfolio(level=3)
app_alpha = pd.Series({h["ticker"]: h["ml_alpha"] for h in portfolio["holdings"]}).reindex(list(TICKERS))
app_core = pd.Series({h["ticker"]: h["core_weight"] for h in portfolio["holdings"]}).reindex(list(TICKERS))
assert abs(portfolio["method"]["view_skill_ic"] - live_ic) < 2e-6
assert float((app_alpha - alpha).abs().max()) < 2e-6 and float((app_core - variants[names[1]]).abs().max()) < 2e-6
print("Check passed: the IC, the tilts and the Balanced core above equal what /api/portfolio serves.")

# %%
fig, (ax_alpha, ax_core) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.35]})
order = list(alpha.sort_values().index)
raw_tilt = (raw_views - live_prior).reindex(order)
ax_alpha.barh(np.arange(len(order)) + 0.2, raw_tilt, height=0.38, color=style.BENCH[2], label="Raw view - prior (v2)")
ax_alpha.barh(np.arange(len(order)) - 0.2, alpha.reindex(order), height=0.38, color=style.INK, label=f"Skill-scaled alpha (v3), IC {live_ic:.3f}")
ax_alpha.set_yticks(range(len(order)), order, fontsize=8)
ax_alpha.axvline(0, color=style.CHARCOAL, lw=0.8)
style.percent_axis(ax_alpha, axis="x")
ax_alpha.grid(axis="y", visible=False)
ax_alpha.grid(axis="x")
ax_alpha.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=1, fontsize=8)
ax_alpha.set_title(f"Return tilt per ETF, annual, {kf['live_asof']}")

core_table = core_weights.T.rename(index={n: f"{n}\nmoves {moved[n]:.0%} of the core" for n in names})
shown = style.stack_weights(ax_core, core_table)
ax_core.set_title(f"Balanced strategic core (10% volatility budget), {kf['live_asof']}")
ax_core.legend(ncol=len(shown), loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, handlelength=1.2, columnspacing=0.9)
style.headline(fig, f"A tilt averaging {kf['live_mean_abs_alpha']:.2%} a year still moves {kf['moved_skilled_25']:.0%} of the Balanced core: the optimiser magnifies small differences")
style.save(fig, "ml_confidence_tilt")
plt.show()

# %% [markdown]
# Today the model's raw views average [[live_mean_abs_raw_tilt:.1%]] away from the market-implied returns. Scaled by the live IC of [[live_ic:.3f]] the average tilt is [[live_mean_abs_alpha:.1%]] a year: the strongest positive is [[live_top_alpha_ticker]] ([[live_top_alpha:+.1%]]) and the strongest negative is [[live_bottom_alpha_ticker]] ([[live_bottom_alpha:+.1%]]). At the default 25% confidence the skill-scaled views move [[moved_skilled_25:.0%]] of the core portfolio away from the no-views solution; the raw views moved [[moved_raw_25:.0%]], and at 100% confidence they would move [[moved_raw_100:.0%]]. Confidence remains a visible, user-adjustable dial in the app, but it now acts on a tilt that has already been sized by evidence.
#
# **Why does a tilt averaging under one point a year still move so much of the core?** Because the optimiser's key input is a *difference*. In equilibrium SPY's excess return exceeds AGG's by only [[prior_equity_spread:.2%]]; the tilt adds [[alpha_equity_spread:.2%]] to that spread, a change of [[spread_change:.0%]] in the one number that decides how the risk budget is split between stocks and bonds. The maximum-return optimiser answers by spending more of the budget on equities (stocks and real estate rise from [[equity_core_none:.0%]] to [[equity_core_v3:.0%]] of the core) and, because the budget is then used up, by replacing the bond funds that carry duration risk (AGG alone was [[agg_core_none:.0%]]) with the nearly riskless short-term Treasury fund SHY ([[shy_core_v3:.0%]]). This is the corner-solution instability of Markowitz optimisation (Michaud, 1989) in a milder form. The overlay and the 5-point band exist for the same reason, and notebook 03 measures what is left of the churn.
#
# **An honest assessment.** Scaling by skill removes the failure it was designed for: the views no longer dwarf the prior. It did not make the views pay in this sample. In the backtest (net of costs, notebook 03) the Balanced portfolio has a Sharpe ratio of [[bt_sharpe_default:.2f]] with skill-scaled views, [[bt_sharpe_v2:.2f]] with raw views (v2) and [[bt_sharpe_full:.2f]] with skill-scaled views at full confidence, against [[bt_sharpe_none:.2f]] with the return views switched off; average one-way turnover is [[bt_turnover_default:.0%]], [[bt_turnover_v2:.0%]] and [[bt_turnover_none:.0%]] for skill-scaled views, raw views and no views. A real but thin ranking ability (IC [[live_ic:.2f]]) is not enough to pay for the trading it induces. The views stay in the product as a transparent, small, adjustable tilt, and the finding is reported as it is; notebook 03 shows where the difference between the designs comes from.

# %%
by_key = {s["key"]: s for s in stored_backtest["strategies"]}
kf["bt_sharpe_default"], kf["bt_turnover_default"] = by_key["robo_3"]["metrics"]["sharpe"], by_key["robo_3"]["metrics"]["avg_turnover"]
kf["bt_sharpe_v2"], kf["bt_turnover_v2"] = by_key["abl_v2"]["metrics"]["sharpe"], by_key["abl_v2"]["metrics"]["avg_turnover"]
kf["bt_sharpe_full"] = by_key["abl_conf_100"]["metrics"]["sharpe"]
kf["bt_sharpe_none"], kf["bt_turnover_none"] = by_key["abl_no_views"]["metrics"]["sharpe"], by_key["abl_no_views"]["metrics"]["avg_turnover"]

# %% [markdown]
# ### What this means for Harbour
#
# The return model is statistically distinguishable from noise ([[ic_selected:.3f]] IC, t = [[ic_t_selected:.1f]]) but economically weak (R-squared [[r2_oos_selected:.1%]] against the historical mean, hit rate [[hit_selected:.1%]] against [[hit_hist_mean:.1%]] for the baseline). The architecture reflects that in four ways. Return forecasts are never used as expected returns: they only rank the assets. The size of the tilt comes from the IC the model has demonstrated out of sample at each date (alpha = IC x volatility x score), so a model with no track record has no say, and in the first [[n_view_free_months:.0f]] months of the backtest it has none. The tilt is blended with a market-implied prior at a low, visible confidence. And the risk side, where ML is strong, is given the more important job.

# %% [markdown]
# ## 7. What machine learning does in Harbour
#
# | Question | Answer from this notebook | Role in the product |
# |---|---|---|
# | Is volatility predictable? | Yes: QLIKE [[qlike_gain_vs_naive:.0%]] below naive, [[qlike_gain_vs_ewma:.0%]] below EWMA, held in stressed markets | Drives the risk overlay that keeps the portfolio inside the client's volatility budget |
# | Does ML beat a simple EWMA? | Slightly, not significantly: QLIKE [[qlike_gain_vs_ewma:.0%]] lower, Diebold-Mariano t = [[dm_vs_ewma:.1f]] | EWMA is kept as a challenger in the backtest ablation |
# | Are returns predictable? | Only weakly: IC [[ic_selected:.3f]], out-of-sample R-squared [[r2_oos_selected:.1%]] | Tilts sized by the model's own IC (alpha = IC x volatility x score, none for the first [[n_view_free_months:.0f]] months), then Black-Litterman at [[view_confidence:.0%]] confidence, user-adjustable |
# | Is the evaluation honest? | Leak-free features, walk-forward training, model choice and skill measured out of sample | The backtest in notebook 03 uses the nested path and the IC track record |
# | What can go wrong? | Shocks that arrive without warning; return skill that comes and goes | Overlay reacts within a month; confidence stays low; limitations are disclosed |

# %%
style.publish_findings(kf)
