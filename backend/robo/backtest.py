"""Walk-forward backtest: how the Harbour method would have behaved, against simple alternatives.

A backtest replays history one step at a time.  At each month-end the strategy sees
only what was known on that day, chooses a portfolio, holds it while prices move
(so the weights drift away from the target), pays trading costs when it rebalances
back to target, and the process repeats.  Nothing computed at date T may use a
price, a forecast or a model fitted after T; this is the "no look-ahead" rule, and
``snapshot_at`` is the single place where the data for a date is assembled so that
it is easy to audit (and to test).

What is compared
    * Benchmarks: equal weight, 60/40, classic Markowitz (sample mean and
      covariance, maximum Sharpe) and minimum variance.
    * Harbour, one portfolio per risk profile: a strategic core from
      Black-Litterman returns (a market-implied prior tilted by machine-learning
      views whose size is set by the forecaster's demonstrated skill) on a
      shrunk covariance, a machine-learning volatility overlay that de-risks when
      the forecast exceeds the budget, and a rebalancing band.
    * Ablations of the middle profile: the earlier designs (v1 and v2), then one
      ingredient switched off or changed at a time (overlay, ML versus EWMA
      volatility, views, band, view confidence), to show what each is worth.

Machine-learning inputs come from ``forecast.walk_forward_predictions_nested``:
models refitted every year on rows that had finished by then, and, unlike a plain
walk-forward, with the *choice* of model made only from results available at each
refit.  The chosen models are reported as ``model_selection``.  The same module
supplies the skill of the return model in force at each date (its mean rank IC on
forecasts dated before that date, zero until 24 months of them exist), which sizes
the return views and is reported as ``view_skill``.

Conventions
    * Rebalancing happens at the close of the last trading day of each month.  The
      signals use data up to and including that close, so this assumes the trade
      is executed at the close it was computed on, the usual simplification for a
      monthly backtest.
    * Cost = ``TRANSACTION_COST_BPS`` per unit of value traded, summed over buys
      and sells: bps / 1e4 x sum |target - drifted weight|.  Turnover is reported
      one-way (half of that sum), so the cost of a rebalance is twice its turnover
      times the rate.  Every strategy starts fully invested at the first
      rebalance; that one-off purchase is identical for all strategies, so it is
      neither charged nor counted in the average turnover.
    * The risk-free rate is the 13-week T-bill yield (IRX) divided by 252 per day.
    * All optimised strategies share the same constraints (long-only, at most
      ``MAX_WEIGHT`` per ETF), so differences come from the inputs, not the limits.
"""
from __future__ import annotations

import json
import logging
import time
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import pandas as pd

from .config import (
    BACKTEST_START,
    CACHE_DIR,
    COV_LOOKBACK_DAYS,
    MONTHS,
    REBALANCE_BAND,
    SAMPLE_MEAN_LOOKBACK_MONTHS,
    TICKERS,
    TRADING_DAYS,
    TRANSACTION_COST_BPS,
    VIEW_CONFIDENCE,
)
from .construction import apply_band, equilibrium_prior, harbour_construction, skill_scaled_views
from .data import (
    daily_log_returns,
    daily_returns,
    load_macro,
    load_prices,
    monthly_returns,
    risk_free_annual_latest,
    risk_free_daily,
)
from .forecast import EWMA_LAMBDA, NestedPredictions, build_panel, walk_forward_predictions_nested
from .optimizer import cov_from_vol_and_corr, ledoit_wolf_cov, max_sharpe, min_variance, sample_cov
from .risk_profile import PROFILES, profile_for_level

log = logging.getLogger(__name__)

_EPS = 1e-12                  # below this a standard deviation counts as zero
_WEIGHT_TOLERANCE = 1e-6      # allowed gap between the weights' sum and 1
_VAR_LEVEL = 0.05             # 95% value-at-risk looks at the worst 5% of days
_DECIMALS = 6
_ANN = np.sqrt(TRADING_DAYS)
_BALANCED_LEVEL = 3           # the ablations are run on the middle profile
_WEEK_ENDING_FRIDAY = "W-FRI"
_SIXTY_FORTY = {"SPY": 0.6, "AGG": 0.4}


# ----------------------------------------------------------------------------
# What a strategy knows at a rebalance date
# ----------------------------------------------------------------------------

def month_label(date: pd.Timestamp) -> pd.Timestamp:
    """Calendar month-end of the month containing ``date`` (the label used by the forecasts)."""
    return pd.Timestamp(date) + pd.offsets.MonthEnd(0)


@dataclass(frozen=True)
class Snapshot:
    """Every input a strategy may use at one rebalance date; nothing after the date is in here.

    * ``lw_cov``: Ledoit-Wolf covariance of the last ``COV_LOOKBACK_DAYS`` daily returns.
    * ``ml_cov``: machine-learning volatility forecasts on that matrix's correlations.
    * ``ewma_cov``: RiskMetrics EWMA volatilities on that matrix's correlations, the
      simple benchmark the machine-learning forecast has to beat.
    * ``views``: raw annualised excess-return views (12 x the monthly ML forecast), as
      the v1 and v2 designs used them.
    * ``ic``: skill of the return model in force, its mean rank IC on out-of-sample
      forecasts dated before ``date`` (0 until 24 months of them exist).
    * ``skilled_views``: the views of the current design, the equilibrium prior tilted
      by ``construction.skill_scaled_views`` in proportion to ``ic``.
    * ``sample_mu`` and ``sample_cov``: annualised sample mean and covariance of the last
      ``SAMPLE_MEAN_LOOKBACK_MONTHS`` monthly returns (the classic Markowitz inputs).
    * ``rf``: annualised risk-free rate (T-bill yield) on the date.
    """

    date: pd.Timestamp
    rf: float
    lw_cov: pd.DataFrame
    ml_cov: pd.DataFrame
    ewma_cov: pd.DataFrame
    views: pd.Series
    ic: float
    skilled_views: pd.Series
    sample_mu: pd.Series
    sample_cov: pd.DataFrame


def _correlation(cov: pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix implied by a covariance matrix."""
    sd = np.sqrt(np.diag(cov.to_numpy()))
    return pd.DataFrame(cov.to_numpy() / np.outer(sd, sd), index=cov.index, columns=cov.columns)


def ewma_volatility(prices: pd.DataFrame) -> pd.Series:
    """RiskMetrics volatility on the last date: an exponentially weighted average of squared daily returns.

    Each day's squared log return enters with weight 6% and yesterday's estimate
    keeps 94% (``EWMA_LAMBDA``), so a shock is felt at once and fades over a few
    weeks.  It is annualised with sqrt(252).  This is the same simple forecast the
    machine-learning models are benchmarked against in ``forecast.py``.
    """
    squared = daily_log_returns(prices) ** 2
    variance = squared.ewm(alpha=1.0 - EWMA_LAMBDA, adjust=False).mean().iloc[-1]
    return np.sqrt(variance * TRADING_DAYS)


def _forecasts_for(predictions: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """ML forecasts made at the close of ``date`` (looked up by its calendar month-end label)."""
    label = month_label(date)
    try:
        rows = predictions.xs(label, level="date")
    except KeyError as error:
        raise KeyError(f"No ML forecasts for the month ending {label.date()}") from error
    return rows.reindex(list(TICKERS))


def _skill_for(skill: pd.Series, date: pd.Timestamp) -> float:
    """The return model's IC track record at the close of ``date`` (looked up by its calendar month-end label)."""
    label = month_label(date)
    try:
        return float(skill.loc[label])
    except KeyError as error:
        raise KeyError(f"No view skill for the month ending {label.date()}") from error


def snapshot_at(date: pd.Timestamp, prices: pd.DataFrame, macro: pd.DataFrame,
                predictions: pd.DataFrame, skill: pd.Series) -> Snapshot:
    """Assemble the data available at the close of the month-end trading day ``date``.

    Prices and macro series are cut at ``date`` before anything is computed, and the
    forecasts are the ones labelled with ``date``'s month, which were made from data
    up to that close.  ``skill`` maps month-end labels to the IC of the return model
    in force, each computed from forecasts dated before its label.  Anything dated
    later is never read.  Because a forecast covers the whole month, ``date`` must be
    that month's last trading day; any other date would pair it with a forecast made
    from later prices, so it is refused.
    """
    date = pd.Timestamp(date)
    if list(last_trading_days(prices.index, [month_label(date)])) != [date]:
        raise ValueError(f"{date.date()} is not a month-end trading day; its forecast would use later data.")
    prices, macro = prices.loc[:date], macro.loc[:date]
    daily = daily_returns(prices).tail(COV_LOOKBACK_DAYS)
    monthly = monthly_returns(prices).tail(SAMPLE_MEAN_LOOKBACK_MONTHS)
    forecasts = _forecasts_for(predictions, date)
    ic = _skill_for(skill, date)
    lw_cov = ledoit_wolf_cov(daily, TRADING_DAYS)
    correlation = _correlation(lw_cov)
    return Snapshot(
        date=date,
        rf=risk_free_annual_latest(macro),
        lw_cov=lw_cov,
        ml_cov=cov_from_vol_and_corr(forecasts["vol_pred"], correlation),
        ewma_cov=cov_from_vol_and_corr(ewma_volatility(prices), correlation),
        views=forecasts["ret_pred"] * MONTHS,
        ic=ic,
        skilled_views=skill_scaled_views(equilibrium_prior(lw_cov), forecasts["ret_pred"], forecasts["vol_pred"], ic),
        sample_mu=monthly.mean() * MONTHS,
        sample_cov=sample_cov(monthly, MONTHS),
    )


# ----------------------------------------------------------------------------
# Strategies
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Decision:
    """What a strategy chose at one date: target weights and the overlay scale (1.0 = no de-risking)."""

    weights: pd.Series
    scale: float = 1.0


Rule = Callable[[Snapshot], Decision]
Strategic = Literal["lw", "ml"]
Overlay = Literal["ml", "ewma", "none"]
Views = Literal["skilled", "raw"]


@dataclass(frozen=True)
class Strategy:
    """A named rule that turns a ``Snapshot`` into target weights, and how the portfolio is traded.

    ``band`` is the rebalancing band in weight points (0 = rebalance fully every month);
    ``overlay`` says whether the strategy has a risk overlay whose scale is reported.
    """

    key: str
    label: str
    group: str                    # "benchmark", "robo" or "ablation"
    target_vol: float | None
    description: str
    decide: Rule
    band: float = 0.0
    overlay: bool = False


def _harbour(target_vol: float, confidence: float = VIEW_CONFIDENCE, *, strategic: Strategic = "lw",
             overlay: Overlay = "ml", views: Views = "skilled") -> Rule:
    """Harbour at one volatility budget, always built by ``construction.harbour_construction``.

    The defaults are the product: Ledoit-Wolf strategic core, skill-scaled views and
    an ML volatility overlay.  The ablations change one thing: ``strategic="ml"``
    puts the ML covariance into the core as well (the v1 design), ``overlay="ewma"``
    drives the overlay with RiskMetrics volatility, ``overlay="none"`` keeps only the
    core, and ``views="raw"`` feeds the forecasts into Black-Litterman at face value
    (the v1 and v2 designs).
    """
    def decide(s: Snapshot) -> Decision:
        built = harbour_construction(s.lw_cov if strategic == "lw" else s.ml_cov, s.ml_cov,
                                     s.skilled_views if views == "skilled" else s.views,
                                     confidence, target_vol,
                                     overlay_vol_cov=s.ewma_cov if overlay == "ewma" else None)
        return Decision(built.core, 1.0) if overlay == "none" else Decision(built.weights, built.scale)
    return decide


def _equal_weight(_: Snapshot) -> Decision:
    """1/N: the naive diversification benchmark that is famously hard to beat (DeMiguel et al., 2009)."""
    return Decision(pd.Series(1.0 / len(TICKERS), index=list(TICKERS)))


def _sixty_forty(_: Snapshot) -> Decision:
    """The traditional 60% US equities / 40% US bonds portfolio."""
    return Decision(pd.Series({t: _SIXTY_FORTY.get(t, 0.0) for t in TICKERS}))


def _markowitz(s: Snapshot) -> Decision:
    """Classic Markowitz: maximum Sharpe ratio on five years of sample means and covariance.

    Sample means are very noisy and the optimiser exploits the noise, which is the
    textbook weakness Black-Litterman and shrinkage are designed to fix.
    """
    return Decision(max_sharpe(s.sample_mu, s.sample_cov, s.rf))


def _minimum_variance(s: Snapshot) -> Decision:
    """The lowest-risk portfolio on a shrunk covariance matrix; it needs no return forecast."""
    return Decision(min_variance(s.lw_cov))


def _benchmarks() -> list[Strategy]:
    """The four reference strategies, each rebalanced in full every month."""
    return [
        Strategy("equal_weight", "Equal weight (1/N)", "benchmark", None,
                 "Holds all 14 ETFs at the same weight and restores equal weights every month.", _equal_weight),
        Strategy("sixty_forty", "60/40 (SPY/AGG)", "benchmark", None,
                 "Holds 60% US equities (SPY) and 40% US bonds (AGG), restored every month.", _sixty_forty),
        Strategy("max_sharpe_sample", "Classic Markowitz (sample mean and covariance, max Sharpe)", "benchmark", None,
                 "Maximises the Sharpe ratio on five years of sample means and covariance, the textbook method "
                 "whose sensitivity to estimation noise Harbour is designed to avoid.", _markowitz),
        Strategy("min_variance", "Minimum variance (Ledoit-Wolf)", "benchmark", None,
                 "Holds the lowest-risk long-only mix on the Ledoit-Wolf covariance, with no return forecast.",
                 _minimum_variance),
    ]


def _harbour_profiles() -> list[Strategy]:
    """Harbour v3 for each of the five risk profiles: core with skill-scaled views, ML overlay and rebalancing band."""
    return [Strategy(f"robo_{p['level']}", f"Harbour {p['name']}", "robo", p["target_vol"],
                     f"Harbour v3 with a {p['target_vol']:.0%} volatility budget: Ledoit-Wolf strategic core with "
                     "skill-scaled ML views, ML volatility overlay into short-term Treasuries and a "
                     f"{REBALANCE_BAND * 100:.0f}-point rebalancing band.",
                     _harbour(p["target_vol"]), REBALANCE_BAND, overlay=True) for p in PROFILES]


def _ablations() -> list[Strategy]:
    """Balanced-profile variants that change one design choice at a time, to measure what each is worth."""
    budget = profile_for_level(_BALANCED_LEVEL)["target_vol"]

    def variant(key: str, label: str, description: str, rule: Rule, band: float = REBALANCE_BAND,
                overlay: bool = True) -> Strategy:
        return Strategy(key, label, "ablation", budget, description, rule, band, overlay)

    return [
        variant("abl_v1", "v1 design: ML covariance, no overlay, no band",
                "The original design: ML covariance in both the equilibrium prior and the volatility "
                "constraint, raw ML views, no overlay, full rebalancing every month.",
                _harbour(budget, strategic="ml", overlay="none", views="raw"), band=0.0, overlay=False),
        variant("abl_v2", "v2 design: raw ML views at face value",
                "Harbour v2: the ML return forecasts enter Black-Litterman at face value instead of scaled "
                "by their demonstrated skill; core, overlay and band as in v3.",
                _harbour(budget, views="raw")),
        variant("abl_no_overlay", "No overlay (core only, with band)",
                "Only the Ledoit-Wolf strategic core with skill-scaled views and the rebalancing band: "
                "no risk overlay.",
                _harbour(budget, overlay="none"), overlay=False),
        variant("abl_ewma_overlay", "EWMA overlay instead of ML",
                "The overlay is driven by RiskMetrics EWMA volatility instead of the ML forecast.",
                _harbour(budget, overlay="ewma")),
        variant("abl_no_views", "No return views (confidence 0)",
                "Return views switched off (confidence 0): equilibrium returns only, overlay and band kept.",
                _harbour(budget, 0.0)),
        variant("abl_no_band", "No band (rebalance fully every month)",
                "The full Harbour portfolio, but rebalanced to target every month instead of using the band.",
                _harbour(budget), band=0.0),
        variant("abl_conf_100", "Views at 100% confidence",
                "Full confidence in the skill-scaled ML return views instead of 25%; overlay and band kept.",
                _harbour(budget, 1.0)),
    ]


def build_strategies() -> list[Strategy]:
    """All strategies of the backtest, in display order: benchmarks, the five profiles, the ablations."""
    return _benchmarks() + _harbour_profiles() + _ablations()


def checked_weights(weights: pd.Series) -> pd.Series:
    """Validate target weights (finite, long-only, fully invested) and remove rounding dust."""
    values = weights.reindex(list(TICKERS)).to_numpy(dtype=float)
    finite = np.isfinite(values).all()
    if not finite or values.min() < -_WEIGHT_TOLERANCE or abs(values.sum() - 1.0) > _WEIGHT_TOLERANCE:
        raise ValueError(f"Invalid target weights: {weights.round(4).to_dict()}")
    values = np.clip(values, 0.0, None)
    return pd.Series(values / values.sum(), index=list(TICKERS))


# ----------------------------------------------------------------------------
# Calendar: rebalance dates and the end of the test
# ----------------------------------------------------------------------------

def last_trading_days(index: pd.DatetimeIndex, labels: Iterable[pd.Timestamp]) -> pd.DatetimeIndex:
    """Last trading day on or before each calendar month-end label (a label may fall on a weekend)."""
    last = index.to_series().groupby(index.to_period("M")).max()
    by_label = pd.Series(last.to_numpy(), index=last.index.end_time.normalize())
    return pd.DatetimeIndex(by_label.reindex(list(labels)).dropna())


def backtest_window(index: pd.DatetimeIndex, predictions: pd.DataFrame) -> tuple[pd.DatetimeIndex, pd.Timestamp]:
    """Rebalance dates (month-end trading days with a forecast) and the last day of the test.

    The first rebalance is the first forecast on or after ``BACKTEST_START``.  The
    last forecast belongs to the last full month, so the final holding period is the
    month after it: the test ends at the last trading day of that month.
    """
    labels = predictions.index.get_level_values("date").unique().sort_values()
    labels = labels[labels >= pd.Timestamp(BACKTEST_START)]
    if len(labels) < 2:
        raise ValueError(f"At least two monthly forecasts from {BACKTEST_START} are needed to run a backtest.")
    dates = last_trading_days(index, labels)
    end = index[index <= labels[-1] + pd.offsets.MonthEnd(1)][-1]
    if end <= dates[-1]:
        raise ValueError("The data does not cover a full holding period after the last forecast.")
    return dates, end


# ----------------------------------------------------------------------------
# Simulation: holding, drifting, paying costs
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Simulation:
    """Net daily returns of one strategy, and at each later rebalance date its one-way turnover and whether it traded."""

    returns: pd.Series
    turnover: pd.Series
    traded: pd.Series


def _hold(period_returns: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Buy and hold between two rebalances.

    ``period_returns`` are the daily simple returns of each asset over the holding
    period.  Without trading, the amount in asset i grows with its own price, so the
    portfolio's value is the weighted sum of the assets' growth factors, and the
    weights drift towards whatever rose most.  Returns the daily portfolio returns
    and the drifted weights at the end of the period.
    """
    growth = np.cumprod(1.0 + period_returns, axis=0)
    value = growth @ weights
    daily = value / np.concatenate(([1.0], value[:-1])) - 1.0
    return daily, weights * growth[-1] / value[-1]


def simulate(asset_returns: pd.DataFrame, targets: pd.DataFrame, end: pd.Timestamp,
             cost_bps: float = TRANSACTION_COST_BPS, band: float = 0.0) -> Simulation:
    """Run a strategy through history.

    ``targets`` holds the target weights chosen at each rebalance date (rows).  From
    the day after a rebalance until the next one the portfolio is held and drifts.
    At the next rebalance date the new target is compared with the drifted holdings
    (``construction.apply_band``): if some asset is more than ``band`` away, the
    portfolio trades fully to the target, which costs ``cost_bps`` per unit of value
    traded and is taken from that day's return (the trade happens at the close);
    otherwise nothing is traded, nothing is paid and the drifted holdings carry on.
    ``band=0`` rebalances fully every month.  The last period runs to ``end``.  The
    first rebalance buys the portfolio from cash and is not charged (see the module
    notes).
    """
    starts = list(targets.index)
    stops = starts[1:] + [pd.Timestamp(end)]
    if stops[-1] <= starts[-1]:
        raise ValueError("The test must end after the last rebalance date.")
    held = targets.iloc[0]
    pieces: list[pd.Series] = []
    turnover: dict[pd.Timestamp, float] = {}
    traded: dict[pd.Timestamp, bool] = {}
    for k, (start, stop) in enumerate(zip(starts, stops)):
        period = asset_returns.loc[start:stop].iloc[1:]
        daily, drifted = _hold(period.to_numpy(), held.to_numpy())
        net = pd.Series(daily, index=period.index)
        if k + 1 < len(starts):
            drifted = pd.Series(drifted, index=held.index)
            held, traded[stop] = apply_band(targets.iloc[k + 1], drifted, band)
            value_traded = float((held - drifted).abs().sum())
            net.iloc[-1] = (1.0 + net.iloc[-1]) * (1.0 - cost_bps / 1e4 * value_traded) - 1.0
            turnover[stop] = value_traded / 2.0
        pieces.append(net)
    return Simulation(pd.concat(pieces), pd.Series(turnover, dtype=float), pd.Series(traded, dtype=bool))


# ----------------------------------------------------------------------------
# Performance metrics
# ----------------------------------------------------------------------------

def _ratio(numerator: float, denominator: float) -> float:
    """Numerator over denominator, or 0 when the denominator is (numerically) zero."""
    return float(numerator / denominator) if denominator > _EPS else 0.0


def equity_curve(returns: pd.Series, start: pd.Timestamp) -> pd.Series:
    """Growth of 1.0 invested at ``start``: the value before the first daily return is 1."""
    return pd.concat([pd.Series([1.0], index=[pd.Timestamp(start)]), (1.0 + returns).cumprod()])


def drawdown_curve(equity: pd.Series) -> pd.Series:
    """Fall from the highest value reached so far, as a fraction (0 at a new high, negative below it)."""
    return equity / equity.cummax() - 1.0


def _monthly_returns(returns: pd.Series) -> pd.Series:
    """Compound daily returns within each calendar month."""
    return (1.0 + returns).groupby(returns.index.to_period("M")).prod() - 1.0


def performance_metrics(returns: pd.Series, rf_daily: pd.Series, turnover: pd.Series) -> dict[str, float]:
    """Risk and return statistics of a daily net-return series (definitions as in SPEC.md).

    * CAGR: the constant yearly growth rate that gives the same final value
      (geometric; a year is 252 trading days).
    * Volatility: daily standard deviation x sqrt(252).
    * Sharpe: average daily excess return over its standard deviation, x sqrt(252),
      i.e. reward per unit of risk above the T-bill rate.
    * Sortino: like Sharpe, but risk is only the downside deviation, the root mean
      square of the days that fall short of the risk-free rate.
    * Max drawdown: the worst peak-to-trough loss of the equity curve.
    * Calmar: CAGR divided by the size of the maximum drawdown.
    * VaR / CVaR 95%: the loss that the worst 5% of days reach, and the average loss
      on those days (historical, reported as positive numbers).
    * Average turnover: mean one-way turnover per rebalance.
    A ratio whose denominator is zero (a series with no risk, no drawdown) is 0.
    """
    r = returns.to_numpy(dtype=float)
    excess = r - rf_daily.reindex(returns.index).to_numpy(dtype=float)
    if not np.isfinite(excess).all():
        raise ValueError("The risk-free series must cover every date of the return series.")
    path = np.cumprod(1.0 + r)
    growth = float(path[-1])
    cagr = growth ** (TRADING_DAYS / len(r)) - 1.0
    max_drawdown = float(drawdown_curve(pd.Series(np.concatenate(([1.0], path)))).min())
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    cutoff = float(np.quantile(r, _VAR_LEVEL))
    monthly = _monthly_returns(returns)
    return {
        "cagr": cagr,
        "volatility": float(r.std(ddof=1) * _ANN),
        "sharpe": _ratio(excess.mean(), excess.std(ddof=1)) * _ANN,
        "sortino": _ratio(excess.mean(), downside) * _ANN,
        "max_drawdown": max_drawdown,
        "calmar": _ratio(cagr, abs(max_drawdown)),
        "var_95": max(-cutoff, 0.0),
        "cvar_95": max(-float(r[r <= cutoff].mean()), 0.0),
        "avg_turnover": float(turnover.mean()) if len(turnover) else 0.0,
        "total_return": growth - 1.0,
        "best_month": float(monthly.max()),
        "worst_month": float(monthly.min()),
    }


def weekly_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of every week (the Friday close, or earlier if Friday is a holiday), plus the first and last day."""
    last_of_week = index.to_series().groupby(index.to_period(_WEEK_ENDING_FRIDAY)).max()
    return pd.DatetimeIndex(sorted({index[0], index[-1], *last_of_week}))


# ----------------------------------------------------------------------------
# Running everything
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Targets:
    """Target weights (rows: rebalance dates, columns: tickers) and overlay scales of every strategy.

    ``fallbacks`` counts the optimiser warnings raised while building them (each means a
    solver gave up and a safe portfolio was used instead).
    """

    weights: dict[str, pd.DataFrame]
    scales: dict[str, pd.Series]
    fallbacks: int


@dataclass(frozen=True)
class Backtest:
    """The outcome of a backtest run: targets, simulated returns and the data they rest on."""

    strategies: list[Strategy]
    targets: dict[str, pd.DataFrame]
    scales: dict[str, pd.Series]
    simulations: dict[str, Simulation]
    rf_daily: pd.Series
    start: pd.Timestamp
    end: pd.Timestamp
    cost_bps: float
    model_selection: list[dict]
    view_skill: list[dict]
    solver_fallbacks: int


def _decide(strategy: Strategy, snapshot: Snapshot) -> tuple[Decision, int]:
    """One strategy's validated decision, and how many times the optimiser had to fall back to a safe portfolio."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        decision = strategy.decide(snapshot)
        decision = Decision(checked_weights(decision.weights), decision.scale)
    for item in caught:
        log.warning("%s on %s: %s", strategy.key, snapshot.date.date(), item.message)
    return decision, len(caught)


def build_targets(strategies: list[Strategy], dates: pd.DatetimeIndex, prices: pd.DataFrame,
                  macro: pd.DataFrame, predictions: pd.DataFrame, skill: pd.Series) -> Targets:
    """Every strategy's decision at every rebalance date, each made from that date's snapshot alone."""
    decisions: dict[str, dict[pd.Timestamp, Decision]] = {s.key: {} for s in strategies}
    fallbacks = 0
    for date in dates:
        snapshot = snapshot_at(date, prices, macro, predictions, skill)
        for strategy in strategies:
            decisions[strategy.key][date], count = _decide(strategy, snapshot)
            fallbacks += count
    weights = {key: pd.DataFrame({d: x.weights for d, x in by_date.items()}).T.loc[dates]
               for key, by_date in decisions.items()}
    scales = {key: pd.Series({d: x.scale for d, x in by_date.items()}, dtype=float).loc[dates]
              for key, by_date in decisions.items()}
    return Targets(weights, scales, fallbacks)


def run_backtest(prices: pd.DataFrame, macro: pd.DataFrame, nested: NestedPredictions,
                 cost_bps: float = TRANSACTION_COST_BPS) -> Backtest:
    """Choose weights at every month-end from information available then, and simulate holding them."""
    strategies = build_strategies()
    dates, end = backtest_window(prices.index, nested.predictions)
    targets = build_targets(strategies, dates, prices, macro, nested.predictions, nested.skill)
    asset_returns = daily_returns(prices)
    simulations = {s.key: simulate(asset_returns, targets.weights[s.key], end, cost_bps, s.band)
                   for s in strategies}
    view_skill = [{"from": month_label(d).strftime("%Y-%m-%d"), "ic": _skill_for(nested.skill, d)} for d in dates]
    return Backtest(strategies, targets.weights, targets.scales, simulations, risk_free_daily(macro),
                    dates[0], end, cost_bps, nested.selection, view_skill, targets.fallbacks)


# ----------------------------------------------------------------------------
# Output: backtest.json and a printed summary
# ----------------------------------------------------------------------------

def _strategy_entry(strategy: Strategy, bt: Backtest, dates: pd.DatetimeIndex) -> dict:
    """The JSON record of one strategy: metrics, weekly equity and drawdown, final weights.

    A strategy with a risk overlay also reports ``overlay_share`` (the fraction of
    rebalance dates on which it de-risked) and ``avg_scale`` (the average share of
    the core it kept; 1 means never de-risked).
    """
    simulation = bt.simulations[strategy.key]
    equity = equity_curve(simulation.returns, bt.start)
    entry = {
        "key": strategy.key,
        "label": strategy.label,
        "group": strategy.group,
        "target_vol": strategy.target_vol,
        "description": strategy.description,
        "metrics": performance_metrics(simulation.returns, bt.rf_daily, simulation.turnover),
        "equity": equity.loc[dates].tolist(),
        "drawdown": drawdown_curve(equity).loc[dates].tolist(),
        "weights_last": {t: float(w) for t, w in bt.targets[strategy.key].iloc[-1].items()},
    }
    if strategy.overlay:
        scales = bt.scales[strategy.key]
        entry["overlay_share"] = float((scales < 1.0).mean())
        entry["avg_scale"] = float(scales.mean())
    return entry


def _risk_targeting(entries: list[dict]) -> list[dict]:
    """Did each profile deliver the volatility it promised?  Realised vol against the target."""
    by_key = {e["key"]: e for e in entries}
    rows = []
    for profile in PROFILES:
        realised = by_key[f"robo_{profile['level']}"]["metrics"]["volatility"]
        rows.append({"level": profile["level"], "name": profile["name"], "target_vol": profile["target_vol"],
                     "realized_vol": realised, "ratio": realised / profile["target_vol"]})
    return rows


def _clean(value):
    """Round floats to 6 decimals and refuse NaN or infinity, so the file is strict JSON."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError("Backtest output contains a non-finite number.")
        return round(float(value), _DECIMALS)
    return value


def build_payload(bt: Backtest) -> dict:
    """The ``backtest.json`` payload (see SPEC.md)."""
    first = bt.simulations[bt.strategies[0].key]
    dates = weekly_dates(equity_curve(first.returns, bt.start).index)
    entries = [_strategy_entry(s, bt, dates) for s in bt.strategies]
    return _clean({
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "start": bt.start.strftime("%Y-%m-%d"),
        "end": bt.end.strftime("%Y-%m-%d"),
        "cost_bps": bt.cost_bps,
        "view_confidence": VIEW_CONFIDENCE,
        "rebalance_band": REBALANCE_BAND,
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "strategies": entries,
        "risk_targeting": _risk_targeting(entries),
        "model_selection": bt.model_selection,
        "view_skill": bt.view_skill,
    })


def _print_summary(payload: dict, bt: Backtest) -> None:
    n_rebalances = len(next(iter(bt.targets.values())))
    print(f"\nHarbour backtest {payload['start']} to {payload['end']}: {n_rebalances} monthly rebalance dates, "
          f"cost {payload['cost_bps']} bps per unit traded, view confidence {payload['view_confidence']:.0%}, "
          f"band {payload['rebalance_band'] * 100:.0f} points\n")
    print(f"{'Strategy':<22}{'CAGR':>8}{'Vol':>8}{'Sharpe':>8}{'Sortino':>9}{'Max DD':>9}{'Turnover':>10}{'Traded':>8}{'Overlay':>9}")
    for entry in payload["strategies"]:
        m = entry["metrics"]
        traded = bt.simulations[entry["key"]].traded.mean()
        overlay = f"{entry['overlay_share']:>9.0%}" if "overlay_share" in entry else f"{'-':>9}"
        print(f"{entry['key']:<22}{m['cagr']:>8.2%}{m['volatility']:>8.2%}{m['sharpe']:>8.2f}{m['sortino']:>9.2f}"
              f"{m['max_drawdown']:>9.1%}{m['avg_turnover']:>10.1%}{traded:>8.0%}{overlay}")
    print(f"\n{'Profile':<30}{'Target vol':>11}{'Realised':>10}{'Ratio':>8}")
    for row in payload["risk_targeting"]:
        print(f"{row['level']} {row['name']:<28}{row['target_vol']:>11.1%}{row['realized_vol']:>10.1%}{row['ratio']:>8.2f}")
    print("\nModel selection (from, volatility model, return model)")
    for item in payload["model_selection"]:
        print(f"  {item['from']}  {item['vol']:<14}{item['ret']}")
    print("\nView skill (mean rank IC of the return model in force, known at each date), every 12th month")
    for item in payload["view_skill"][::12]:
        print(f"  {item['from']}  {item['ic']:>7.4f}")
    print(f"\nOptimiser fallbacks: {bt.solver_fallbacks}")


def main() -> None:
    """Run the backtest on the data snapshot and write ``data/cache/backtest.json``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    started = time.perf_counter()
    prices, macro = load_prices(), load_macro()
    nested = walk_forward_predictions_nested(build_panel(prices, macro))
    bt = run_backtest(prices, macro, nested)
    payload = build_payload(bt)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CACHE_DIR / "backtest.json"
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
    _print_summary(payload, bt)
    print(f"\nWrote {target} in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
