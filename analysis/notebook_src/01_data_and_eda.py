# %% [markdown]
# # 01. Data and exploratory analysis
#
# Harbour is a robo-advisor for Hong Kong retail investors: a suitability questionnaire gives a risk profile, and an optimiser turns the profile into a diversified ETF portfolio, with machine learning used to forecast risk. Before any model is built, this notebook asks what the data allows. Every design choice later in the project (what to forecast with machine learning, what to leave to simple estimators, how to protect clients in a crisis) is traced back to a result below.
#
# **Data.** Fourteen liquid ETFs and three market series (3-month T-bill yield, 10-year yield, VIX), daily, [[first_date]] to [[last_date]] ([[n_days:,.0f]] trading days). Loaded with `robo.data`; nothing is downloaded when the notebook runs.
#
# ## Key findings
#
# 1. **The data is clean.** No missing prices in [[n_days:,.0f]] days for 14 ETFs; the only calendar gaps longer than a long weekend are [[n_long_gaps:.0f]] genuine market closures; each asset's largest one-day move falls on a stress day (VIX between [[min_vix_at_max_move:.0f]] and [[max_vix_at_max_move:.0f]], median [[median_vix_at_max_move:.0f]]), so no unadjusted split or bad tick is hiding in the series.
# 2. **Returns have fat tails.** SPY has [[spy_4sigma:.0f]] daily moves beyond 4 standard deviations; a normal distribution allows [[spy_4sigma_expected:.1f]] in the same period. The Jarque-Bera test rejects normality for all 14 ETFs (smallest statistic [[min_jb:,.0f]]), and the median excess kurtosis is [[median_excess_kurtosis:.1f]].
# 3. **Returns are close to unpredictable; volatility is not.** SPY's lag-1 autocorrelation is [[spy_acf_ret:.2f]] for returns but [[spy_acf_sq:.2f]] for squared returns. For monthly data pooled over 14 ETFs, next month's log volatility is explained by this month's with R-squared [[vol_ar1_r2:.2f]]; next month's return is explained by this month's with R-squared [[ret_ar1_r2:.3f]].
# 4. **VIX is a strong volatility signal.** Across [[n_vix_obs:,.0f]] days the VIX correlates [[vix_corr_fwd:.2f]] with SPY's realised volatility over the following month, and sits on average [[vix_premium:.1f]] volatility points above it.
# 5. **Diversification weakens exactly when it is needed.** The average correlation between the five equity ETFs rises from [[eq_corr_full:.2f]] in the full sample to [[eq_corr_gfc:.2f]] in the 2008-09 crisis and [[eq_corr_covid:.2f]] in Feb-Apr 2020. Treasuries protected in both ([[spy_ief_gfc:.2f]] and [[spy_ief_covid:.2f]] correlation with SPY) but not in 2022 ([[spy_ief_2022:+.2f]]), when a 60/40 portfolio lost [[sixty_forty_2022:.1%]] in the year.
# 6. **Losses are large and long.** SPY fell [[spy_mdd:.1%]] peak to trough and needed [[spy_recovery_years:.1f]] years to recover; Hong Kong equities (EWH) earned [[ewh_cagr:.1%]] a year against SPY's [[spy_cagr:.1%]] with a larger maximum drawdown ([[ewh_mdd:.1%]]).

# %%
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import stats

sys.path.insert(0, str(Path.cwd()))
import style
from robo.config import ASSET_BY_TICKER, REFERENCE_WEIGHTS, TICKERS, TRADING_DAYS
from robo.data import daily_log_returns, daily_returns, load_macro, load_prices, monthly_returns, risk_free_daily

warnings.filterwarnings("ignore", category=FutureWarning)
style.apply()

prices, macro = load_prices(), load_macro()
returns = daily_returns(prices)
log_returns = daily_log_returns(prices)
years = (prices.index[-1] - prices.index[0]).days / 365.25
EQUITY = ["SPY", "IWM", "EFA", "EEM", "EWH"]

# Crisis windows, fixed in advance: they are the three episodes the project is stress-tested on.
CRISES = {"GFC": ("2008-09-01", "2009-03-31"),
          "COVID": ("2020-02-19", "2020-04-30"),
          "Rate shock 2022": ("2022-01-01", "2022-12-31")}

kf: dict[str, float | str] = {}     # every number quoted in the text cells; published by the last cell
kf["first_date"] = prices.index[0].strftime("%d %b %Y")
kf["last_date"] = prices.index[-1].strftime("%d %b %Y")
kf["n_days"] = len(prices)
print(f"{len(prices):,} trading days, {prices.shape[1]} ETFs, {kf['first_date']} to {kf['last_date']}")

# %% [markdown]
# ## 1. Data source and quality
#
# **Source.** Yahoo Finance through `yfinance`, daily, saved once as a CSV snapshot in `data/` so that the notebooks, the tests and the live demo all give identical numbers.
#
# **Adjusted, not raw, prices.** The series are *adjusted closes*: each past price is scaled so that dividends are treated as reinvested and splits are removed. Raw closes would be wrong for this project for two reasons. First, an ETF's price falls by the dividend on the ex-date, so a raw series understates what a holder earned. Bond funds distribute most of their return as income, so the error is large exactly where it matters for a conservative client. Second, a split would show up as a one-day crash of 50% or more. The adjusted series is a total-return index, which is what a long-term investor actually experiences. The cell after the quality table puts a number on the first point.
#
# **Universe.** Fourteen USD ETFs spanning equities (US large and small cap, developed ex-US, emerging, Hong Kong), listed real estate, bonds (aggregate, 7-10 year, 20+ year, investment-grade credit, inflation-linked), short-term Treasuries as a cash proxy, gold and broad commodities. The Hong Kong dollar is pegged to the US dollar inside a 7.75-7.85 band, so USD returns are close to HKD returns for a Hong Kong investor, which is why a USD universe is a fair simplification.

# %%
def longest_flat_run(series: pd.Series) -> int:
    """Longest run of consecutive days with an unchanged price: a symptom of a stale or filled-forward quote."""
    flat = (series.diff() == 0).astype(int)
    groups = (flat != flat.shift()).cumsum()
    return int(flat.groupby(groups).sum().max())


max_move_day = returns.abs().idxmax()
quality = pd.DataFrame({
    "Name": [ASSET_BY_TICKER[t].name for t in TICKERS],
    "Class": [ASSET_BY_TICKER[t].asset_class for t in TICKERS],
    "First price": [prices[t].first_valid_index().date() for t in TICKERS],
    "Obs": prices.count().values,
    "Missing": prices.isna().sum().values,
    "Zero-return days": (returns == 0).mean().values,
    "Longest flat run": [longest_flat_run(prices[t]) for t in TICKERS],
    "Largest daily move": [returns[t].loc[max_move_day[t]] for t in TICKERS],
    "Date of it": [max_move_day[t].date() for t in TICKERS],
    "VIX that day": [macro["VIX"].loc[max_move_day[t]] for t in TICKERS],
}, index=pd.Index(TICKERS, name="Ticker"))
display(style.table_style(quality, {"Zero-return days": "{:.1%}", "Largest daily move": "{:+.1%}",
                                    "VIX that day": "{:.1f}", "Obs": "{:,.0f}"}))

gaps = prices.index.to_series().diff().dt.days.dropna()
long_gaps = gaps[gaps > 4]
print("Calendar gaps longer than a long weekend (days):")
for day, size in long_gaps.items():
    print(f"  before {day.date()}: {int(size)} days")
assert prices.index.equals(macro.index) and not prices.isna().any().any() and not macro.isna().any().any()
print("Prices and macro series share one calendar and have no missing values.")
kf["n_long_gaps"] = len(long_gaps)
kf["median_vix_at_max_move"] = float(quality["VIX that day"].median())
kf["min_vix_at_max_move"] = float(quality["VIX that day"].min())
kf["max_vix_at_max_move"] = float(quality["VIX that day"].max())
kf["max_flat_run"] = int(quality["Longest flat run"].max())
kf["shy_zero_share"] = float(quality.loc["SHY", "Zero-return days"])
kf["other_zero_max"] = float(quality["Zero-return days"].drop("SHY").max())

# %% [markdown]
# Reading the quality table:
#
# * **Coverage is complete.** Every ETF has a price on every one of the [[n_days:,.0f]] dates; the youngest fund (DBC) launched in February 2006, which sets the start of the sample.
# * **Gaps are real closures.** The calendar gaps longer than a long weekend are the two days when US markets were shut (the national day of mourning on 2 January 2007 and Hurricane Sandy in late October 2012), not missing data.
# * **Stale prices are not a problem.** The longest run of an unchanged price is [[max_flat_run:.0f]] days, and it belongs to SHY, a short-term Treasury fund whose price legitimately barely moves. Zero-return days are common only for SHY ([[shy_zero_share:.1%]] of days, as its price barely moves); no other fund exceeds [[other_zero_max:.1%]].
# * **No unadjusted splits.** An unadjusted split would appear as a one-day move of -50% or worse. Every ETF's largest move is a stress day (mostly autumn 2008 and March 2020; for example 18 March 2009 for IEF, when the Federal Reserve announced Treasury purchases, and 13 March 2023 for SHY, after the US regional-bank failures), and the VIX on those days is elevated ([[min_vix_at_max_move:.0f]] to [[max_vix_at_max_move:.0f]], median [[median_vix_at_max_move:.0f]]).

# %%
# How much would raw (price-only) data understate?  The distribution yield is an assumption, not a measurement,
# because the snapshot holds adjusted prices only.
for label, assumed_yield in (("US equities (SPY)", 0.018), ("US aggregate bonds (AGG)", 0.030)):
    shortfall = (1 + assumed_yield) ** years
    print(f"{label}: an assumed {assumed_yield:.1%} yearly distribution is {shortfall:.2f}x of final wealth over {years:.1f} years")
kf["years"] = years
kf["raw_shortfall_agg"] = 1.03 ** years

# %% [markdown]
# At an assumed 3% yearly distribution, a bond fund held for [[years:.1f]] years grows [[raw_shortfall_agg:.2f]] times more with distributions reinvested than its raw price suggests. Using adjusted prices removes that error from every statistic that follows.
#
# ### What this means for Harbour
#
# The data is complete and consistent enough to build on without cleaning, so the project spends its effort on modelling rather than repair. Adjusted prices are a total-return series, the right input for risk and return estimates. The sample has two limits that carry through to the backtest: it starts in March 2006 because DBC's history is the shortest, and its last ten years contain mostly the post-crisis bull market, which is why notebook 03 treats backtest results with caution.

# %% [markdown]
# ## 2. Summary statistics and growth of $1
#
# Annualised figures use the conventions of the whole project: returns x 252, volatility x sqrt(252), Sharpe ratio from daily returns in excess of the 13-week T-bill yield.

# %%
def max_drawdown(price: pd.Series) -> float:
    """Worst peak-to-trough fall of a price series, as a negative fraction."""
    return float((price / price.cummax() - 1.0).min())


def summary_statistics(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per asset: growth rate, risk, reward per unit of risk, shape of the distribution and worst losses."""
    daily = daily_returns(prices)
    excess = daily.sub(risk_free_daily(macro).reindex(daily.index), axis=0)
    monthly = monthly_returns(prices)
    growth_years = (prices.index[-1] - prices.index[0]).days / 365.25
    return pd.DataFrame({
        "Return (CAGR)": (prices.iloc[-1] / prices.iloc[0]) ** (1 / growth_years) - 1,
        "Volatility": daily.std() * np.sqrt(TRADING_DAYS),
        "Sharpe": excess.mean() / daily.std() * np.sqrt(TRADING_DAYS),
        "Skew": daily.skew(),
        "Excess kurtosis": daily.kurt(),
        "Max drawdown": prices.apply(max_drawdown),
        "Worst month": monthly.min(),
    })


stats_table = summary_statistics(prices)
display(style.table_style(stats_table, {"Return (CAGR)": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}",
                                        "Skew": "{:.2f}", "Excess kurtosis": "{:.1f}", "Max drawdown": "{:.1%}",
                                        "Worst month": "{:.1%}"}))
kf["spy_cagr"], kf["spy_vol"] = stats_table.loc["SPY", "Return (CAGR)"], stats_table.loc["SPY", "Volatility"]
kf["spy_sharpe"], kf["spy_mdd"] = stats_table.loc["SPY", "Sharpe"], -stats_table.loc["SPY", "Max drawdown"]
kf["ewh_cagr"], kf["ewh_mdd"] = stats_table.loc["EWH", "Return (CAGR)"], -stats_table.loc["EWH", "Max drawdown"]
kf["ewh_vol"] = stats_table.loc["EWH", "Volatility"]
kf["agg_vol"], kf["agg_cagr"] = stats_table.loc["AGG", "Volatility"], stats_table.loc["AGG", "Return (CAGR)"]
kf["gld_cagr"] = stats_table.loc["GLD", "Return (CAGR)"]
kf["tlt_mdd"] = -stats_table.loc["TLT", "Max drawdown"]
kf["median_excess_kurtosis"] = stats_table["Excess kurtosis"].median()

# %%
growth = prices / prices.iloc[0]
fig, ax = plt.subplots(figsize=(10, 5.2))
ends = {}
for ticker in TICKERS:
    emphasised = ticker in ("SPY", "EWH", "AGG", "GLD", "TLT")
    colour = style.ASSET_COLOURS[ticker]
    ax.plot(growth.index, growth[ticker], color=colour, lw=1.6 if emphasised else 0.8,
            alpha=1.0 if emphasised else 0.55)
    ends[ticker] = (float(growth[ticker].iloc[-1]), colour)
ax.set_yscale("log")
ax.set_yticks([0.5, 1, 2, 4, 8])
ax.set_yticklabels(["$0.5", "$1", "$2", "$4", "$8"])
ax.grid(axis="y")
style.shade_windows(ax, CRISES)
ax.set_xlim(growth.index[0], growth.index[-1] + pd.Timedelta(days=330))
style.label_line_ends(ax, growth.index[-1], {f"{t}  {v[0]:.1f}x": v for t, v in ends.items()},
                      min_gap=1.115, pad_days=45, log=True)
ax.set_title("Growth of $1 invested in March 2006, dividends reinvested, log scale")
style.headline(fig, "Equities and gold compounded fastest, but every path crosses the same crises")
style.save(fig, "eda_growth_of_1")
plt.show()

# %% [markdown]
# ### What this means for Harbour
#
# The universe spans very different risk levels: volatility runs from [[agg_vol:.1%]] for the US aggregate bond fund to [[ewh_vol:.1%]] for Hong Kong equities, and SPY earned [[spy_cagr:.1%]] a year with a Sharpe ratio of [[spy_sharpe:.2f]]. That range is what lets one set of ETFs serve five risk profiles from a 4% to a 16% volatility budget. The long Treasury fund (TLT) lost [[tlt_mdd:.1%]] at its worst, a reminder that "bonds" is not a synonym for "safe" and that duration is a risk in its own right; Harbour's optimiser sees this through the covariance matrix rather than through labels.

# %% [markdown]
# ## 3. Return distributions: fat tails
#
# Mean-variance theory, value-at-risk based on the normal distribution and most textbook risk numbers assume returns are bell-shaped. The test is direct: compare the observed distribution with a normal distribution that has the same mean and standard deviation. The Jarque-Bera statistic combines skewness and kurtosis; under normality it follows a chi-squared distribution with two degrees of freedom.

# %%
def jarque_bera_table(returns: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    """Jarque-Bera tests of normality on daily and on monthly returns, one row per asset."""
    rows = {}
    for ticker in returns.columns:
        daily_stat, daily_p = stats.jarque_bera(returns[ticker])
        monthly_stat, monthly_p = stats.jarque_bera(monthly[ticker])
        rows[ticker] = {"Daily JB": daily_stat, "Daily p": daily_p, "Monthly JB": monthly_stat, "Monthly p": monthly_p}
    return pd.DataFrame(rows).T


jb = jarque_bera_table(returns, monthly_returns(prices))
display(style.table_style(jb, {"Daily JB": "{:,.0f}", "Daily p": "{:.1e}", "Monthly JB": "{:,.1f}", "Monthly p": "{:.3f}"}))
standardised = (returns - returns.mean()) / returns.std()
tail_table = pd.DataFrame({
    "Days beyond 4 sd": (standardised.abs() > 4).sum(),
    "Expected if normal": 2 * stats.norm.sf(4) * len(standardised),
    "Days beyond 5 sd": (standardised.abs() > 5).sum(),
})
display(style.table_style(tail_table, {"Expected if normal": "{:.2f}"}))
kf["min_jb"] = jb["Daily JB"].min()
kf["n_reject_daily"] = int((jb["Daily p"] < 0.01).sum())
kf["n_reject_monthly"] = int((jb["Monthly p"] < 0.01).sum())
kf["spy_4sigma"] = int(tail_table.loc["SPY", "Days beyond 4 sd"])
kf["spy_4sigma_expected"] = float(tail_table.loc["SPY", "Expected if normal"])
kf["spy_5sigma"] = int(tail_table.loc["SPY", "Days beyond 5 sd"])

# %%
fig, (ax_hist, ax_qq) = plt.subplots(1, 2, figsize=(11, 4.4))
spy = standardised["SPY"]
bins = np.linspace(-8, 8, 81)
ax_hist.hist(spy, bins=bins, density=True, color=style.INK_SOFT, edgecolor="white", linewidth=0.3, label="SPY daily returns")
grid = np.linspace(-8, 8, 400)
ax_hist.plot(grid, stats.norm.pdf(grid), color=style.CHARCOAL, lw=1.4, label="Normal, same mean and sd")
ax_hist.set_yscale("log")
ax_hist.set_ylim(1e-5, 1)
ax_hist.set_xlabel("Standard deviations from the mean")
ax_hist.set_title("Log density: the tails carry far more mass than a bell curve allows")
ax_hist.legend(loc="upper right")

for ticker, colour in (("SPY", style.INK), ("EWH", style.CHARCOAL), ("AGG", style.GREY)):
    theoretical, ordered_values = stats.probplot(standardised[ticker], dist="norm", fit=False)
    ax_qq.plot(theoretical, ordered_values, ".", ms=2.5, color=colour, alpha=0.7, label=ticker)
ax_qq.plot([-4, 4], [-4, 4], color=style.LOSS, lw=1.0, ls="--", label="Normal distribution")
ax_qq.set_xlim(-4.5, 4.5)
ax_qq.set_xlabel("Normal quantile")
ax_qq.set_ylabel("Observed quantile (standardised)")
ax_qq.set_title("QQ plot: the S-shape means more extreme days than normal")
ax_qq.legend(loc="upper left")
style.headline(fig, f"Fat tails: SPY has {kf['spy_4sigma']:.0f} daily moves beyond 4 sd, a normal curve allows {kf['spy_4sigma_expected']:.1f}")
style.save(fig, "eda_return_distribution")
plt.show()

# %% [markdown]
# ### What this means for Harbour
#
# Normality is rejected for [[n_reject_daily:.0f]] of 14 ETFs on daily data (and for [[n_reject_monthly:.0f]] of 14 on monthly data: aggregation over a month softens the tails but does not remove them). SPY has [[spy_4sigma:.0f]] days beyond 4 standard deviations and [[spy_5sigma:.0f]] beyond 5; under a normal distribution a 5-sigma day should occur about once in 7,000 years. Three design decisions follow:
#
# 1. **Report tail measures, not only volatility.** The backtest shows maximum drawdown, historical value-at-risk and CVaR next to volatility and Sharpe ratio, because a volatility number understates how bad the worst days are.
# 2. **Cap concentration.** No ETF may exceed 35% of a portfolio, so a single fat-tailed asset cannot dominate the outcome.
# 3. **Make the risk budget a ceiling.** When forecast risk rises, the risk overlay moves money into short-term Treasuries instead of trusting a Gaussian average.

# %% [markdown]
# ## 4. Volatility clustering: returns are hard to predict, volatility is not
#
# The autocorrelation function (ACF) at lag k is the correlation between a series today and k days earlier. If returns were predictable from their own past, the ACF of returns would be large. Volatility clustering means that large moves, up or down, tend to follow large moves, which shows up as a large ACF of *squared* or *absolute* returns. The grey band in the charts is the approximate 95% range expected from pure noise, plus or minus 1.96 / sqrt(n).

# %%
def autocorrelation(values: pd.Series, max_lag: int) -> np.ndarray:
    """Sample autocorrelations at lags 1 to ``max_lag``."""
    x = np.asarray(values, dtype=float) - float(np.mean(values))
    denominator = float(x @ x)
    return np.array([x[:-lag] @ x[lag:] / denominator for lag in range(1, max_lag + 1)])


def ljung_box_p_value(values: pd.Series, lags: int = 10) -> float:
    """p-value of the Ljung-Box test that the first ``lags`` autocorrelations are all zero."""
    n = len(values)
    rho = autocorrelation(values, lags)
    q = n * (n + 2) * float(np.sum(rho ** 2 / (n - np.arange(1, lags + 1))))
    return float(stats.chi2.sf(q, lags))


max_lag = 40
spy_returns = returns["SPY"]
spy_acf = {"Returns": autocorrelation(spy_returns, max_lag),
           "Squared returns": autocorrelation(spy_returns ** 2, max_lag),
           "Absolute returns": autocorrelation(spy_returns.abs(), max_lag)}
band = 1.96 / np.sqrt(len(spy_returns))

clustering = pd.DataFrame({
    "ACF(1) returns": [autocorrelation(returns[t], 1)[0] for t in TICKERS],
    "ACF(1) squared": [autocorrelation(returns[t] ** 2, 1)[0] for t in TICKERS],
    "Ljung-Box p, returns": [ljung_box_p_value(returns[t]) for t in TICKERS],
    "Ljung-Box p, squared": [ljung_box_p_value(returns[t] ** 2) for t in TICKERS],
}, index=pd.Index(TICKERS, name="Ticker"))
display(style.table_style(clustering, {"ACF(1) returns": "{:+.2f}", "ACF(1) squared": "{:+.2f}",
                                       "Ljung-Box p, returns": "{:.3f}", "Ljung-Box p, squared": "{:.1e}"}))
kf["spy_acf_ret"], kf["spy_acf_sq"] = spy_acf["Returns"][0], spy_acf["Squared returns"][0]
kf["spy_acf_sq_lag40"] = spy_acf["Squared returns"][-1]
kf["n_sq_significant"] = int((clustering["Ljung-Box p, squared"] < 0.01).sum())
kf["median_acf_sq"] = float(clustering["ACF(1) squared"].median())

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
lags = np.arange(1, max_lag + 1)
for ax, (name, values), colour in zip(axes.ravel()[:3], spy_acf.items(), (style.GREY, style.INK, style.INK)):
    ax.vlines(lags, 0, values, color=colour, lw=2.2)
    ax.axhline(band, color=style.GREY, lw=0.8, ls="--")
    ax.axhline(-band, color=style.GREY, lw=0.8, ls="--")
    ax.axhline(0, color=style.CHARCOAL, lw=0.8)
    ax.set_ylim(-0.2, 0.5)
    ax.set_xlabel("Lag (trading days)")
    ax.set_title(f"SPY {name.lower()}: lag-1 autocorrelation {values[0]:+.2f}")
ax = axes[1, 1]
position = np.arange(len(TICKERS))
ax.bar(position - 0.2, clustering["ACF(1) returns"], width=0.4, color=style.GREY, label="Returns")
ax.bar(position + 0.2, clustering["ACF(1) squared"], width=0.4, color=style.INK, label="Squared returns")
ax.set_xticks(position, TICKERS, rotation=90, fontsize=8)
ax.axhline(0, color=style.CHARCOAL, lw=0.8)
ax.set_title("Lag-1 autocorrelation, all 14 ETFs")
ax.legend(loc="upper left")
style.headline(fig, "Direction is unpredictable, size is not: volatility clusters in every asset")
style.save(fig, "eda_volatility_clustering")
plt.show()

# %% [markdown]
# The same fact at the horizon Harbour works on, one month. For every ETF and calendar month, the realised volatility is the standard deviation of that month's daily log returns. The regression below asks how much of next month's value can be explained by this month's. Each asset's own average is removed first, so the answer is not inflated by the fact that bonds are always calmer than equities.

# %%
def monthly_panel(log_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calendar-month realised log volatility and total return of every asset (rows: months)."""
    month = log_returns.index.to_period("M")
    log_vol = np.log(log_returns.groupby(month).std() * np.sqrt(TRADING_DAYS))
    total = np.expm1(log_returns.groupby(month).sum())
    return log_vol, total


def one_month_ahead_fit(panel: pd.DataFrame) -> tuple[float, float]:
    """Slope and R-squared of next month's value on this month's, pooled over assets after removing asset means."""
    centred = panel - panel.mean()
    x, y = centred.iloc[:-1].to_numpy().ravel(), centred.iloc[1:].to_numpy().ravel()
    slope = float(x @ y / (x @ x))
    r2 = float(1.0 - np.sum((y - slope * x) ** 2) / np.sum(y ** 2))
    return slope, r2


month_log_vol, month_return = monthly_panel(log_returns)
phi, kf["vol_ar1_r2"] = one_month_ahead_fit(month_log_vol)
beta_ret, kf["ret_ar1_r2"] = one_month_ahead_fit(month_return)
kf["vol_phi"], kf["vol_half_life"] = phi, np.log(0.5) / np.log(phi)
persistence = pd.DataFrame({"Persistence (slope)": [phi, beta_ret], "R-squared": [kf["vol_ar1_r2"], kf["ret_ar1_r2"]]},
                           index=["Log volatility, next month on this month", "Return, next month on this month"])
display(style.table_style(persistence, "{:.3f}"))

# %% [markdown]
# ### What this means for Harbour
#
# This is the empirical basis of the machine-learning design. Returns are close to a coin toss from one period to the next: SPY's lag-1 return autocorrelation is [[spy_acf_ret:.2f]] and this month's return explains only [[ret_ar1_r2:.1%]] of next month's across the 14 ETFs. Volatility is the opposite: the squared-return autocorrelation of SPY is [[spy_acf_sq:.2f]] at lag 1 and still [[spy_acf_sq_lag40:.2f]] at lag 40, the Ljung-Box test finds clustering in [[n_sq_significant:.0f]] of 14 assets, and this month's log volatility explains [[vol_ar1_r2:.0%]] of next month's (persistence [[vol_phi:.2f]], a half-life of about [[vol_half_life:.1f]] months).
#
# So the project forecasts volatility with machine learning, where there is a signal to find, and treats return forecasts with great caution: they enter only as Black-Litterman views at low confidence (notebooks 02 and 03 test whether even that is justified).

# %% [markdown]
# ## 5. Rolling volatility and the VIX
#
# Volatility is not only persistent, it changes level across regimes. The VIX is the market's own forecast of S&P 500 volatility over the next 30 days, derived from option prices, so it is a natural feature for a volatility model. Two questions: how much does each asset's risk move over time, and how well does the VIX anticipate SPY's realised volatility?

# %%
rolling_vol = log_returns.rolling(TRADING_DAYS).std() * np.sqrt(TRADING_DAYS)
fig, ax = plt.subplots(figsize=(10, 4.6))
series = {"SPY": style.INK, "EWH": style.INK_SOFT, "GLD": style.CLASS_COLOURS["Commodities"], "AGG": style.GREY}
for ticker, colour in series.items():
    ax.plot(rolling_vol.index, rolling_vol[ticker], color=colour, label=ticker)
style.shade_windows(ax, CRISES)
style.percent_axis(ax)
ax.set_title("Trailing 1-year volatility, annualised")
ax.legend(ncol=4, loc="upper right", bbox_to_anchor=(1.0, 0.92))
kf["spy_roll_min"], kf["spy_roll_max"] = rolling_vol["SPY"].min(), rolling_vol["SPY"].max()
style.headline(fig, f"Risk is not constant: SPY volatility has ranged from {kf['spy_roll_min']:.0%} to {kf['spy_roll_max']:.0%}")
style.save(fig, "eda_rolling_vol")
plt.show()
kf["agg_roll_max"] = rolling_vol["AGG"].max()

# %%
realised_21 = log_returns["SPY"].rolling(21).std() * np.sqrt(TRADING_DAYS)
vix_level = macro["VIX"] / 100.0
forward_21 = realised_21.shift(-21)
joined = pd.DataFrame({"VIX": vix_level, "Forward realised": forward_21, "Trailing realised": realised_21}).dropna()
kf["n_vix_obs"] = len(joined)
kf["vix_corr_fwd"] = joined["VIX"].corr(joined["Forward realised"])
kf["vix_corr_trailing"] = joined["VIX"].corr(joined["Trailing realised"])
kf["vix_premium"] = (joined["VIX"] - joined["Forward realised"]).mean() * 100
kf["vix_now"] = float(macro["VIX"].iloc[-1])
slope, intercept = np.polyfit(joined["VIX"], joined["Forward realised"], 1)

fig, (ax_time, ax_scatter) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
ax_time.plot(vix_level.index, vix_level, color=style.GREY, lw=1.1, label="VIX / 100 (implied)")
ax_time.plot(realised_21.index, realised_21, color=style.INK, lw=1.1, label="SPY realised, 21 days")
style.shade_windows(ax_time, CRISES, label=False)
style.percent_axis(ax_time)
ax_time.set_title("The VIX (grey) runs above realised volatility (blue) and spikes with it")
ax_time.legend(loc="upper right")
ax_scatter.scatter(joined["VIX"], joined["Forward realised"], s=3, color=style.INK, alpha=0.25, linewidths=0)
line_x = np.array([joined["VIX"].min(), joined["VIX"].max()])
ax_scatter.plot(line_x, intercept + slope * line_x, color=style.CHARCOAL, lw=1.2)
ax_scatter.plot([0, 0.8], [0, 0.8], color=style.GREY, lw=0.8, ls="--")
style.percent_axis(ax_scatter)
style.percent_axis(ax_scatter, axis="x")
ax_scatter.set_xlabel("VIX today")
ax_scatter.set_ylabel("SPY realised volatility, next 21 days")
ax_scatter.set_title(f"Correlation {kf['vix_corr_fwd']:.2f}; dashed line = unbiased")
style.headline(fig, "The VIX anticipates next month's SPY volatility, with a persistent premium")
style.save(fig, "eda_vix_vs_realised")
plt.show()

# %% [markdown]
# ### What this means for Harbour
#
# A single volatility number per asset would be a poor description of risk: SPY's trailing one-year volatility has ranged from [[spy_roll_min:.0%]] to [[spy_roll_max:.0%]], and even the aggregate bond fund reached [[agg_roll_max:.0%]] at its peak. A fixed covariance matrix therefore over-states risk in calm periods and under-states it in a storm. The VIX is a strong state variable: it correlates [[vix_corr_fwd:.2f]] with the volatility SPY then realises over the next 21 trading days, but it is biased upwards by [[vix_premium:.1f]] points on average (the volatility risk premium that option sellers earn), so it cannot be used as a raw forecast. This is a textbook case for a supervised model: use the VIX and several windows of past volatility as inputs, and let the data correct the bias. The VIX stands at [[vix_now:.1f]] on the last day of the snapshot, a stressed reading that the overlay in notebook 03 responds to.

# %% [markdown]
# ## 6. Correlations: full sample against crisis windows
#
# Diversification works because assets do not move together. A portfolio of 14 ETFs only helps in a crisis if the correlations that matter stay low then. Three episodes are examined: the **2008-09 global financial crisis** (September 2008 to March 2009), the **2020 COVID crash** (19 February to 30 April 2020) and the **2022 rate shock** (the calendar year, when inflation drove stocks and bonds down together).

# %%
windows = {"Full sample": (None, None), "2008-09 GFC": CRISES["GFC"], "Feb-Apr 2020 COVID": CRISES["COVID"],
           "2022 rate shock": CRISES["Rate shock 2022"]}
def mean_pair_correlation(corr: pd.DataFrame, group: list[str]) -> float:
    """Average correlation over all distinct pairs inside ``group``."""
    values = corr.loc[group, group].to_numpy()
    return float(values[np.triu_indices(len(group), 1)].mean())


correlations = {name: (returns if start is None else returns.loc[start:end]).corr() for name, (start, end) in windows.items()}

fig, axes = plt.subplots(2, 2, figsize=(12.5, 11.2))
cmap = style.diverging_cmap()
for ax, (name, corr) in zip(axes.ravel(), correlations.items()):
    image = ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(TICKERS)), TICKERS, rotation=90, fontsize=8)
    ax.set_yticks(range(len(TICKERS)), TICKERS, fontsize=8)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(TICKERS)):
        for j in range(len(TICKERS)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.3, color=style.CHARCOAL)
    ax.set_title(f"{name}: average over the 10 equity pairs {mean_pair_correlation(corr, EQUITY):.2f}, "
                 f"over all 91 pairs {mean_pair_correlation(corr, list(TICKERS)):.2f}")
fig.colorbar(image, ax=axes, shrink=0.55, pad=0.02, label="Correlation of daily returns")
equity_average = {name: mean_pair_correlation(corr, EQUITY) for name, corr in correlations.items()}
style.headline(fig, f"In a crisis the equity ETFs move as one (average pair {equity_average['Full sample']:.2f} to "
                    f"{max(equity_average.values()):.2f}); in 2022 Treasuries stopped hedging them")
style.save(fig, "eda_correlation_crisis")
plt.show()

# %%
summary_rows = {}
for name, corr in correlations.items():
    summary_rows[name] = {
        "Equity ETFs, average pair": mean_pair_correlation(corr, EQUITY),
        "SPY vs IEF (7-10y Treasury)": corr.loc["SPY", "IEF"],
        "SPY vs TLT (20y+ Treasury)": corr.loc["SPY", "TLT"],
        "SPY vs LQD (credit)": corr.loc["SPY", "LQD"],
        "SPY vs GLD (gold)": corr.loc["SPY", "GLD"],
        "SPY vs VNQ (real estate)": corr.loc["SPY", "VNQ"],
        "All 91 pairs, average": mean_pair_correlation(corr, list(TICKERS)),
    }
crisis_summary = pd.DataFrame(summary_rows).T
display(style.table_style(crisis_summary, "{:+.2f}"))
kf["eq_corr_full"] = crisis_summary.loc["Full sample", "Equity ETFs, average pair"]
kf["eq_corr_gfc"] = crisis_summary.loc["2008-09 GFC", "Equity ETFs, average pair"]
kf["eq_corr_covid"] = crisis_summary.loc["Feb-Apr 2020 COVID", "Equity ETFs, average pair"]
kf["eq_corr_2022"] = crisis_summary.loc["2022 rate shock", "Equity ETFs, average pair"]
kf["spy_ief_full"] = crisis_summary.loc["Full sample", "SPY vs IEF (7-10y Treasury)"]
kf["spy_ief_gfc"] = crisis_summary.loc["2008-09 GFC", "SPY vs IEF (7-10y Treasury)"]
kf["spy_ief_covid"] = crisis_summary.loc["Feb-Apr 2020 COVID", "SPY vs IEF (7-10y Treasury)"]
kf["spy_ief_2022"] = crisis_summary.loc["2022 rate shock", "SPY vs IEF (7-10y Treasury)"]
kf["spy_lqd_covid"] = crisis_summary.loc["Feb-Apr 2020 COVID", "SPY vs LQD (credit)"]
kf["spy_lqd_full"] = crisis_summary.loc["Full sample", "SPY vs LQD (credit)"]
kf["spy_vnq_covid"] = crisis_summary.loc["Feb-Apr 2020 COVID", "SPY vs VNQ (real estate)"]
kf["avg_pair_full"] = crisis_summary.loc["Full sample", "All 91 pairs, average"]
kf["avg_pair_2022"] = crisis_summary.loc["2022 rate shock", "All 91 pairs, average"]

# %% [markdown]
# ### What this means for Harbour
#
# Diversification fails in a specific, not a uniform, way. Inside the equity block it collapses: the five equity ETFs have an average pairwise correlation of [[eq_corr_full:.2f]] over the full sample and [[eq_corr_gfc:.2f]] and [[eq_corr_covid:.2f]] in the GFC and COVID windows, so spreading money over US, developed, emerging and Hong Kong stocks buys little protection when it is needed most. Property joins them (SPY-VNQ [[spy_vnq_covid:.2f]] in the COVID window) and investment-grade credit moves closer (SPY-LQD [[spy_lqd_full:+.2f]] over the full sample, [[spy_lqd_covid:+.2f]] in the COVID window). What did protect was government bonds: SPY's correlation with IEF was [[spy_ief_full:+.2f]] over the full sample and [[spy_ief_gfc:+.2f]] and [[spy_ief_covid:+.2f]] in the two earlier crises. In 2022 that protection disappeared ([[spy_ief_2022:+.2f]]) and the average correlation across all 91 pairs rose to [[avg_pair_2022:.2f]], from [[avg_pair_full:.2f]] over the full sample.
#
# Consequences for the design: (1) the covariance matrix cannot be assumed stable, so the core uses a shrunk, three-year estimate and the overlay watches volatility every month; (2) the profile portfolios hold real Treasury and short-term Treasury exposure, and the overlay's refuge asset is SHY; (3) the report does not promise that diversification caps losses, only that it lowers risk on average.

# %% [markdown]
# ## 7. The stock-bond correlation and the 2022 regime change
#
# A 60/40 portfolio rests on a negative or low correlation between stocks and bonds. The chart tracks the rolling 6-month correlation of daily returns between SPY and two Treasury funds.

# %%
rolling_corr = pd.DataFrame({"SPY vs IEF": returns["SPY"].rolling(126).corr(returns["IEF"]),
                             "SPY vs AGG": returns["SPY"].rolling(126).corr(returns["AGG"])}).dropna()
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.plot(rolling_corr.index, rolling_corr["SPY vs IEF"], color=style.INK, label="SPY vs IEF (7-10 year Treasuries)")
ax.plot(rolling_corr.index, rolling_corr["SPY vs AGG"], color=style.GREY, label="SPY vs AGG (aggregate bonds)")
ax.axhline(0, color=style.CHARCOAL, lw=0.8)
style.shade_windows(ax, {"2022": ("2022-01-01", "2022-12-31")})
ax.set_ylim(-0.9, 0.9)
ax.set_title("Rolling 126-day correlation of daily returns")
ax.legend(loc="lower left")
style.headline(fig, "The stock-bond hedge disappeared in 2022 and has mostly stayed away")
style.save(fig, "eda_stock_bond_correlation")
plt.show()

pre = rolling_corr.loc[:"2021-12-31", "SPY vs IEF"]
post = rolling_corr.loc["2022-01-01":, "SPY vs IEF"]
first_positive = post[post > 0].index[0]
kf["sb_corr_pre"], kf["sb_corr_post"] = pre.mean(), post.mean()
kf["sb_first_positive"] = first_positive.strftime("%B %Y")
daily_sixty_forty = 0.6 * returns["SPY"] + 0.4 * returns["AGG"]
kf["sixty_forty_2022"] = -float((1 + daily_sixty_forty.loc["2022"]).prod() - 1)
kf["spy_2022"] = -float((1 + returns["SPY"].loc["2022"]).prod() - 1)
kf["agg_2022"] = -float((1 + returns["AGG"].loc["2022"]).prod() - 1)
kf["sb_pct_positive_post"] = float((post > 0).mean())
kf["sf_cushion_2022"] = (kf["spy_2022"] - kf["sixty_forty_2022"]) * 100

# %% [markdown]
# ### What this means for Harbour
#
# From 2006 to 2021 the average rolling SPY-IEF correlation was [[sb_corr_pre:+.2f]]: bonds cushioned equity losses. From January 2022 it averaged [[sb_corr_post:+.2f]] and first turned positive in [[sb_first_positive]]; it was positive in [[sb_pct_positive_post:.0%]] of days since. In calendar 2022, SPY lost [[spy_2022:.1%]] and AGG lost [[agg_2022:.1%]], so a daily-rebalanced 60/40 portfolio lost [[sixty_forty_2022:.1%]], only [[sf_cushion_2022:.1f]] points less than equities alone. A robo-advisor calibrated on the 2008-2021 correlation regime would have assumed a hedge that was missing exactly when inflation shocked bonds. Harbour re-estimates correlations from the last three years of data at every rebalance, and the overlay is driven by volatility (which rose for bonds as well in 2022), not by an assumed hedge. The backtest in notebook 03 shows how the overlay behaved in 2022 and is candid that it helped little there.

# %% [markdown]
# ## 8. Drawdowns in the major crises
#
# Volatility describes the typical day; a drawdown describes the experience that makes clients abandon a plan. For each crisis the table shows the worst peak-to-trough fall inside the window, measured from the highest value reached since the start of the window.

# %%
windows_dd = {"Global financial crisis (Oct 2007 - Mar 2009)": ("2007-10-01", "2009-03-31"),
              "Euro-area stress and US downgrade (Jul-Oct 2011)": ("2011-07-01", "2011-10-31"),
              "Q4 2018 sell-off": ("2018-09-01", "2018-12-31"),
              "COVID crash (Feb-Apr 2020)": ("2020-02-01", "2020-04-30"),
              "Rate shock (calendar 2022)": ("2022-01-01", "2022-12-31")}
constant_mix = pd.DataFrame({"60/40 (daily rebalanced)": daily_sixty_forty,
                             "Equal weight, 14 ETFs": returns.mean(axis=1)})
asset_paths = pd.concat([prices[["SPY", "EFA", "EEM", "EWH", "VNQ", "AGG", "TLT", "GLD"]],
                         (1 + constant_mix).cumprod()], axis=1)


def window_drawdowns(paths: pd.DataFrame, windows: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Worst peak-to-trough loss of every series inside each window."""
    rows = {name: paths.loc[start:end].apply(max_drawdown) for name, (start, end) in windows.items()}
    return pd.DataFrame(rows).T


crisis_drawdowns = window_drawdowns(asset_paths, windows_dd)
display(style.table_style(crisis_drawdowns, "{:.1%}"))

spy = prices["SPY"]
under = spy / spy.cummax() - 1
trough = under.idxmin()
peak = spy.loc[:trough].idxmax()
recovered = spy.loc[trough:][spy.loc[trough:] >= spy.loc[peak]].index[0]
kf["spy_peak"], kf["spy_trough"] = peak.strftime("%b %Y"), trough.strftime("%b %Y")
kf["spy_recovery_years"] = (recovered - trough).days / 365.25
kf["spy_months_underwater"] = (recovered - peak).days / 30.4375
kf["sf_gfc_dd"] = -crisis_drawdowns.iloc[0]["60/40 (daily rebalanced)"]
kf["sf_2022_dd"] = -crisis_drawdowns.iloc[4]["60/40 (daily rebalanced)"]
kf["eq_gfc_dd"] = -crisis_drawdowns.iloc[0]["Equal weight, 14 ETFs"]
kf["agg_gfc_dd"] = -crisis_drawdowns.iloc[0]["AGG"]
kf["covid_spy_dd"] = -crisis_drawdowns.iloc[3]["SPY"]
kf["covid_gld_dd"] = -crisis_drawdowns.iloc[3]["GLD"]

# %%
fig, ax = plt.subplots(figsize=(10, 4.6))
curves = {"SPY": (under, style.LOSS), "Equal weight, 14 ETFs": (asset_paths["Equal weight, 14 ETFs"] / asset_paths["Equal weight, 14 ETFs"].cummax() - 1, style.BENCH[1]),
          "60/40": (asset_paths["60/40 (daily rebalanced)"] / asset_paths["60/40 (daily rebalanced)"].cummax() - 1, style.CHARCOAL)}
ax.fill_between(under.index, under, 0, color=style.LOSS_SOFT, alpha=0.7, lw=0)
for name, (curve, colour) in curves.items():
    ax.plot(curve.index, curve, color=colour, lw=1.2, label=name)
style.percent_axis(ax)
ax.set_title("Fall from the previous peak (underwater chart)")
ax.legend(loc="lower right")
style.headline(fig, f"SPY lost {kf['spy_mdd']:.0%} from peak to trough; diversified mixes lost less but still fell sharply")
style.save(fig, "eda_drawdowns")
plt.show()

# %% [markdown]
# ### What this means for Harbour
#
# SPY fell [[spy_mdd:.1%]] between [[spy_peak]] and [[spy_trough]] and took [[spy_recovery_years:.1f]] years from the trough (about [[spy_months_underwater:.0f]] months from the peak) to regain its old high. Diversification helped in 2008-09 (the 14-ETF equal-weight mix fell [[eq_gfc_dd:.1%]] and 60/40 fell [[sf_gfc_dd:.1%]]), but not in 2022, when 60/40 fell [[sf_2022_dd:.1%]] inside the year. In the COVID crash even gold fell [[covid_gld_dd:.1%]] while SPY fell [[covid_spy_dd:.1%]], as investors sold whatever was liquid.
#
# These are the numbers a client must be shown. The risk profiles in Harbour are defined by volatility budgets (4% to 16%), but the app and the report also give maximum drawdown and 95% CVaR, and the suitability questionnaire asks directly how the client would react to a 20% fall, because the loss clients experience is a drawdown, not a standard deviation.

# %% [markdown]
# ## 9. Hong Kong equities (EWH)
#
# Harbour is built for Hong Kong investors, so the Hong Kong equity ETF gets its own look: does it diversify a global portfolio, and how has it behaved in a crisis?

# %%
ewh_corr = pd.DataFrame({name: (returns if start is None else returns.loc[start:end]).corr().loc["EWH", ["SPY", "EEM", "EFA", "AGG", "GLD"]]
                         for name, (start, end) in windows.items()}).T
display(style.table_style(ewh_corr, "{:+.2f}"))
beta_ewh = float(np.cov(returns["EWH"], returns["SPY"])[0, 1] / returns["SPY"].var())
kf["ewh_beta"] = beta_ewh
kf["ewh_spy_corr"], kf["ewh_eem_corr"] = ewh_corr.loc["Full sample", "SPY"], ewh_corr.loc["Full sample", "EEM"]
kf["ewh_spy_corr_covid"] = ewh_corr.loc["Feb-Apr 2020 COVID", "SPY"]
kf["ewh_agg_corr"] = ewh_corr.loc["Full sample", "AGG"]
kf["ewh_reference_weight"] = REFERENCE_WEIGHTS["EWH"]
kf["ewh_final_multiple"], kf["spy_final_multiple"] = float(growth["EWH"].iloc[-1]), float(growth["SPY"].iloc[-1])

fig, (ax_corr, ax_growth) = plt.subplots(1, 2, figsize=(11, 4.4))
for other, colour in (("SPY", style.INK), ("EEM", style.INK_SOFT), ("AGG", style.GREY)):
    rolling = returns["EWH"].rolling(252).corr(returns[other]).dropna()
    ax_corr.plot(rolling.index, rolling, color=colour, label=f"EWH vs {other}")
ax_corr.axhline(0, color=style.CHARCOAL, lw=0.8)
ax_corr.set_ylim(-0.4, 1.0)
ax_corr.set_title("Rolling 1-year correlation of EWH")
ax_corr.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
for ticker, colour in (("SPY", style.INK), ("EWH", style.CHARCOAL), ("EEM", style.GREY)):
    ax_growth.plot(growth.index, growth[ticker], color=colour, label=ticker)
ax_growth.set_yscale("log")
ax_growth.set_yticks([0.5, 1, 2, 4, 8], ["$0.5", "$1", "$2", "$4", "$8"])
ax_growth.set_title("Growth of $1, log scale")
ax_growth.legend(loc="upper left")
style.headline(fig, "Hong Kong equities behave like emerging-market equities, not like a hedge")
style.save(fig, "eda_hong_kong")
plt.show()

# %% [markdown]
# ### What this means for Harbour
#
# EWH correlates [[ewh_spy_corr:.2f]] with SPY and [[ewh_eem_corr:.2f]] with emerging-market equities (and [[ewh_agg_corr:+.2f]] with the aggregate bond fund) over the full sample, and its beta to SPY is [[ewh_beta:.2f]]. In the COVID window its correlation with SPY was [[ewh_spy_corr_covid:.2f]]. It is a risk asset that moves with global equities and adds little crisis protection. A dollar invested in EWH in 2006 became [[ewh_final_multiple:.1f]] dollars against [[spy_final_multiple:.1f]] for SPY, with a higher volatility ([[ewh_vol:.1%]]) and a maximum drawdown of [[ewh_mdd:.1%]]. The optimiser sees this in the data and does not favour EWH on diversification grounds; the [[ewh_reference_weight:.0%]] weight it receives in the reference ("market") portfolio is a modest home-market tilt. Because the HK dollar is pegged to the US dollar, the currency adds almost no extra risk for a Hong Kong investor, which keeps a USD-only universe a fair simplification.

# %% [markdown]
# ## 10. From evidence to design
#
# | What the data shows | Where it appears in Harbour |
# |---|---|
# | Returns are close to unpredictable, volatility is highly persistent (R-squared [[ret_ar1_r2:.1%]] against [[vol_ar1_r2:.0%]] one month ahead) | Machine learning forecasts volatility; return forecasts enter only as low-confidence Black-Litterman views |
# | Volatility ranges widely over time and the VIX is a strong but biased signal | VIX and several volatility windows are features; the model corrects the VIX premium of [[vix_premium:.1f]] points |
# | Fat tails: SPY has [[spy_4sigma:.0f]] days beyond 4 sd | Drawdown and CVaR reported next to volatility; 35% cap per ETF; the risk budget is a ceiling |
# | Correlations are unstable and rise in a crisis (equity pairs [[eq_corr_full:.2f]] to [[eq_corr_covid:.2f]]) | Ledoit-Wolf shrinkage on a three-year window for the core; the overlay moves into short-term Treasuries |
# | The stock-bond hedge changed sign in 2022 ([[sb_corr_pre:+.2f]] before, [[sb_corr_post:+.2f]] after) | Correlations are re-estimated at every rebalance; the report does not promise protection |
# | Drawdowns are deep and slow to recover (SPY: [[spy_mdd:.0%]], [[spy_recovery_years:.1f]] years) | The questionnaire tests capacity and willingness to bear a loss; the app shows drawdown figures |

# %%
style.publish_findings(kf)
