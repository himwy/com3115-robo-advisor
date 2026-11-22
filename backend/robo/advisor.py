"""The advisor service: from a risk level to a portfolio recommendation.

This module joins the other parts of the system into the three things the API
needs:

* ``build_portfolio`` turns a risk level (or a volatility target) into a set of
  ETF weights. The weights come from ``construction.harbour_construction``, the
  same function the backtest calls, so the backtest tests exactly what the app
  recommends. The steps, in plain English:

  1. Forecast each ETF's volatility and return with the machine-learning models.
  2. Estimate how the ETFs move together with a Ledoit-Wolf covariance of the
     last three years of daily returns. It is shrunk toward a calm target, so
     the optimiser has less noise to exploit.
  3. Strategic core: work out the market-implied "equilibrium" returns from a
     global reference portfolio, tilt them with the machine-learning return
     forecasts, sized by the forecaster's demonstrated skill (Grinold and Kahn's
     alpha = IC x volatility x score), blend the result in by a small, stated
     confidence (Black-Litterman), and pick the weights with the highest
     expected return inside the client's volatility budget (Modern Portfolio
     Theory).
  4. Risk overlay: if the machine-learning volatility forecast says the core
     will be riskier than the budget, move part of the portfolio into
     short-term Treasuries. The budget is a ceiling; the portfolio never borrows
     to reach it.
  5. Explain the result: where the risk comes from, how the portfolio compares
     with the efficient frontier and the other profiles, and a Monte Carlo
     fan chart of possible outcomes.

* ``market_overview`` summarises the latest market data for the dashboard.

* ``record_profile``, ``record_advice`` and ``read_audit`` keep an append-only
  record of every suitability assessment and recommendation (record keeping, see
  docs/REGULATORY.md).

Fitting the models takes several seconds, so the fitted state is cached in
memory against the date of the latest data and reused until the data changes.
Everything returned is plain JSON data: numpy types are converted, NaN and
infinity become ``None`` and floats are rounded to six decimals.
"""
from __future__ import annotations

import json
import math
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import forecast
from .config import (
    ASSET_BY_TICKER,
    BL_TAU,
    CACHE_DIR,
    COV_LOOKBACK_DAYS,
    MAX_WEIGHT,
    MODEL_VERSION,
    MONTHS,
    OVERLAY_ASSET,
    PROJECTION_PATHS,
    PROJECTION_YEARS,
    REBALANCE_BAND,
    RISK_AVERSION,
    SEED,
    TICKERS,
    TRADING_DAYS,
    VIEW_CONFIDENCE,
)
from .construction import Construction, equilibrium_prior, harbour_construction, skill_scaled_views
from .data import daily_returns, load_macro, load_meta, load_prices, risk_free_annual_latest
from .optimizer import (
    cov_from_vol_and_corr,
    efficient_frontier,
    ledoit_wolf_cov,
    max_return_for_vol,
    portfolio_stats,
    risk_contributions,
)
from .risk_profile import PROFILES, profile_for_level

# Limits on what a client may ask for.
MIN_TARGET_VOL = 0.02
MAX_TARGET_VOL = 0.25
MIN_AMOUNT = 1_000
MAX_AMOUNT = 100_000_000

CUSTOM_PROFILE_NAME = "Custom target"
FRONTIER_POINTS = 40
PROJECTION_PERCENTILES = (5, 25, 50, 75, 95)
HISTORY_YEARS = 5
DIGITS = 6                          # decimal places kept in JSON output
# Where audit records go. HARBOUR_AUDIT_LOG overrides it for read-only hosts
# (for example a serverless deployment, which can only write under /tmp).
AUDIT_LOG_PATH = Path(os.environ.get("HARBOUR_AUDIT_LOG") or CACHE_DIR / "advice_log.jsonl")
PROFILE_RESULT_FIELDS = ("level", "capacity", "willingness", "binding", "caps_applied", "warnings")

_WEIGHT_UNITS = 10**DIGITS


class DataUnavailable(RuntimeError):
    """The market-data snapshot is missing or unreadable (the API answers 503)."""


class InvalidRequest(ValueError):
    """The caller asked for something outside the allowed ranges (the API answers 422)."""


# --------------------------------------------------------------------------
# JSON safety
# --------------------------------------------------------------------------

def json_safe(value: Any, digits: int = DIGITS) -> Any:
    """Convert a nested structure to plain JSON types.

    Numpy numbers and arrays become Python numbers and lists, floats are rounded
    to ``digits`` decimals, and NaN or infinity become ``None`` (strict JSON has
    no way to write them, and a missing number is more honest than a made-up one).
    """
    if isinstance(value, dict):
        return {str(key): json_safe(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item, digits) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist(), digits)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return round(number, digits) if math.isfinite(number) else None
    return value


# --------------------------------------------------------------------------
# Cached data snapshot and fitted model state
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class _Snapshot:
    """The market data on disk, loaded once for a given last date."""

    key: str                  # last date in the data, "YYYY-MM-DD"
    prices: pd.DataFrame
    macro: pd.DataFrame
    meta: dict


@dataclass(frozen=True)
class _ModelState:
    """Everything about the market that does not depend on the client's request.

    Fitting the machine-learning models is the slow part, so it is done once
    per snapshot. Both covariance matrices are annualised.
    """

    snapshot: _Snapshot
    forecast: dict            # output of forecast.forecast: vol, vol_hist, views, selected, asof
    lw_cov: pd.DataFrame      # Ledoit-Wolf covariance of the last COV_LOOKBACK_DAYS daily returns
    ml_cov: pd.DataFrame      # machine-learning volatilities x the Ledoit-Wolf correlations
    risk_free: float          # latest annual 13-week T-bill yield
    view_ic: float            # mean rank IC of the selected return model over its walk-forward: its demonstrated skill


@dataclass
class _Cache:
    snapshot: _Snapshot | None = None
    state: _ModelState | None = None


_CACHE = _Cache()
_SNAPSHOT_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()   # held for the whole (slow) model fit so that it happens only once


def _current_data_key() -> str:
    """Last date of the data on disk, read from the small metadata file."""
    try:
        return str(load_meta()["last_date"])
    except (OSError, ValueError, KeyError) as exc:
        raise DataUnavailable(
            "The market data snapshot is missing. Run `python -m robo.data` to download it."
        ) from exc


def _read_snapshot(key: str) -> _Snapshot:
    """Load prices, macro series and metadata from the CSV snapshot."""
    try:
        return _Snapshot(key, load_prices(), load_macro(), load_meta())
    except (OSError, ValueError, KeyError) as exc:
        raise DataUnavailable(
            "The market data snapshot could not be read. Run `python -m robo.data` to download it again."
        ) from exc


def _snapshot() -> _Snapshot:
    """The cached snapshot, reloaded whenever the last date in the data changes."""
    key = _current_data_key()
    with _SNAPSHOT_LOCK:
        if _CACHE.snapshot is None or _CACHE.snapshot.key != key:
            _CACHE.snapshot = _read_snapshot(key)
        return _CACHE.snapshot


def _correlation(cov: pd.DataFrame) -> pd.DataFrame:
    """The correlation matrix implied by a covariance matrix."""
    spread = np.sqrt(np.diag(cov.to_numpy(dtype=float)))
    return pd.DataFrame(cov.to_numpy(dtype=float) / np.outer(spread, spread), index=cov.index, columns=cov.columns)


def _lw_covariance(prices: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf covariance of the last three years of daily returns, annualised.

    A long window gives stable estimates of how the ETFs move together, and the
    shrinkage stops the optimiser from trusting pairs that look unrelated by
    chance. This is the covariance behind the strategic core of the portfolio.
    """
    return ledoit_wolf_cov(daily_returns(prices).tail(COV_LOOKBACK_DAYS), TRADING_DAYS)


def _build_state(snapshot: _Snapshot) -> _ModelState:
    """Fit the forecasting models and derive the two covariance matrices.

    The machine-learning forecast is good at volatility, so it supplies the
    volatilities; the slow Ledoit-Wolf matrix supplies the correlations.

    The skill that sizes the return views is the selected return model's mean
    rank IC over the walk-forward the selection itself rests on: every
    out-of-sample month whose outcome was known on the snapshot date.  It comes
    from the same cached run that chose the model, so it always belongs to the
    model in use and agrees with the ``ic_mean`` the model evaluation reports,
    whereas a stored evaluation file could be older than a refreshed snapshot.
    """
    asof = snapshot.prices.index[-1]
    panel = forecast.build_panel(snapshot.prices, snapshot.macro)
    models = forecast.fit_models(panel, asof)
    predicted = forecast.forecast(snapshot.prices, snapshot.macro, asof, models)
    view_ic = forecast.return_model_ic(panel, asof, models.ret_key)
    lw_cov = _lw_covariance(snapshot.prices)
    ml_cov = cov_from_vol_and_corr(predicted["vol"], _correlation(lw_cov))
    return _ModelState(snapshot, predicted, lw_cov, ml_cov, risk_free_annual_latest(snapshot.macro), view_ic)


def _state() -> _ModelState:
    """The cached model state; the first call after a data change fits the models (several seconds)."""
    with _STATE_LOCK:
        snapshot = _snapshot()
        if _CACHE.state is None or _CACHE.state.snapshot is not snapshot:
            _CACHE.state = _build_state(snapshot)
        return _CACHE.state


def invalidate_cache() -> None:
    """Forget the loaded data and fitted models; call after the data snapshot is refreshed.

    The state remembers which snapshot it was built from, so dropping the
    snapshot is enough to make the next request refit on the new data.
    """
    with _SNAPSHOT_LOCK:
        _CACHE.snapshot = None


def warm_up() -> None:
    """Fit the models now, so that the first client request does not wait for them."""
    _state()


def data_last_date() -> str:
    """Date of the latest market data, "YYYY-MM-DD"."""
    return _snapshot().key


def public_meta(meta: dict) -> dict:
    """The four metadata fields that are safe and useful to show to clients."""
    return {key: meta.get(key) for key in ("source", "fetched_at_utc", "first_date", "last_date")}


# --------------------------------------------------------------------------
# Portfolio recommendation
# --------------------------------------------------------------------------

def _in_range(value: Any, low: float, high: float) -> bool:
    """True for a real number (not a bool, not NaN) between ``low`` and ``high`` inclusive."""
    return not isinstance(value, bool) and isinstance(value, Real) and low <= value <= high


def _validate_request(
    level: int | None, target_vol: float | None, amount: float, view_confidence: float
) -> None:
    """Raise ``InvalidRequest`` unless the inputs are inside the allowed ranges."""
    if level is None and target_vol is None:
        raise InvalidRequest("Provide a risk level (1 to 5) or a target volatility.")
    if level is not None:
        try:
            profile_for_level(level)
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from exc
    if target_vol is not None and not _in_range(target_vol, MIN_TARGET_VOL, MAX_TARGET_VOL):
        raise InvalidRequest(
            f"Target volatility must be between {MIN_TARGET_VOL:.0%} and {MAX_TARGET_VOL:.0%} a year."
        )
    if not _in_range(amount, MIN_AMOUNT, MAX_AMOUNT):
        raise InvalidRequest(f"Amount must be between {MIN_AMOUNT:,} and {MAX_AMOUNT:,}.")
    if not _in_range(view_confidence, 0.0, 1.0):
        raise InvalidRequest("View confidence must be between 0 and 1.")


def _resolve_profile(level: int | None, target_vol: float | None) -> tuple[int, str, float]:
    """Decide the profile level, its display name and the volatility target to optimise for.

    A level selects that profile's volatility target unless an explicit target
    overrides it. With only a target, the closest standard profile supplies the
    level and the portfolio is labelled as a custom target.
    """
    if level is None:
        nearest = min(PROFILES, key=lambda p: abs(p["target_vol"] - target_vol))
        return nearest["level"], CUSTOM_PROFILE_NAME, float(target_vol)
    profile = profile_for_level(level)
    return profile["level"], profile["name"], float(profile["target_vol"] if target_vol is None else target_vol)


def _round_weights(weights: pd.Series) -> pd.Series:
    """Round weights to the output precision so that they still add up to exactly 1.

    Plain rounding of 14 weights can leave the total a few millionths off. The
    largest-remainder method rounds everything down to a whole number of
    millionths, then hands the missing millionths to the weights that lost the
    most. Solver dust (a weight of -1e-12) is cleaned first.
    """
    clean = weights.clip(lower=0.0)
    scaled = clean.to_numpy(dtype=float) / float(clean.sum()) * _WEIGHT_UNITS
    units = np.floor(scaled).astype(int)
    shortfall = _WEIGHT_UNITS - int(units.sum())
    for position in np.argsort(-(scaled - units), kind="stable")[:shortfall]:
        units[position] += 1
    return pd.Series(units / _WEIGHT_UNITS, index=weights.index)


def _holdings(
    weights: pd.Series, core: pd.Series, built: Construction, views: pd.Series, state: _ModelState, amount: float
) -> list[dict]:
    """One row per ETF, largest weight first, with the evidence behind its weight.

    ``weight`` is the final weight and ``core_weight`` the weight before the
    risk overlay. ``prior_return`` is what the market portfolio implies,
    ``ml_view`` is the view handed to Black-Litterman (the prior plus the
    skill-scaled machine-learning tilt) and ``posterior_return`` is the blend the
    core was built from. All three are total returns (risk-free rate added
    back). ``ml_alpha`` is the tilt itself, an annual return relative to the
    prior: IC x volatility x score, so it is zero when the model has shown no skill.
    ``risk_contribution`` is the share of the final portfolio's forecast
    variance that the holding causes.
    """
    risk = risk_contributions(weights, state.ml_cov)
    rows = []
    for ticker in TICKERS:
        asset = ASSET_BY_TICKER[ticker]
        rows.append({
            "ticker": ticker,
            "name": asset.name,
            "asset_class": asset.asset_class,
            "weight": weights[ticker],
            "core_weight": core[ticker],
            "amount": round(weights[ticker] * amount, 2),
            "prior_return": state.risk_free + built.prior[ticker],
            "ml_alpha": views[ticker] - built.prior[ticker],
            "ml_view": state.risk_free + views[ticker],
            "posterior_return": state.risk_free + built.posterior[ticker],
            "ml_vol": state.forecast["vol"][ticker],
            "hist_vol": state.forecast["vol_hist"][ticker],
            "risk_contribution": risk[ticker],
        })
    return sorted(rows, key=lambda row: -row["weight"])


def _by_class(weights: pd.Series) -> list[dict]:
    """Total weight of each asset class, largest first."""
    totals: dict[str, float] = {}
    for ticker in TICKERS:
        asset_class = ASSET_BY_TICKER[ticker].asset_class
        totals[asset_class] = totals.get(asset_class, 0.0) + weights[ticker]
    ranked = sorted(totals.items(), key=lambda item: -item[1])
    return [{"asset_class": name, "weight": weight} for name, weight in ranked]


def _overlay_block(built: Construction, target_vol: float) -> dict:
    """What the risk overlay did, in numbers and in one plain sentence.

    The overlay de-risks (``scale`` below 1) only when the machine-learning
    forecast puts the core's volatility above the client's budget. ``scale`` is
    the share of the core that is kept; the rest moves into ``into``.
    """
    scale = round(built.scale, DIGITS)
    applied = scale < 1.0
    forecast_text = f"The model forecasts {built.core_forecast_vol:.1%} volatility for the core mix"
    if applied:
        sentence = (
            f"{forecast_text}, above your {target_vol:.1%} budget, so {1.0 - scale:.1%} of the portfolio "
            f"is moved into short-term Treasuries ({OVERLAY_ASSET})."
        )
    else:
        sentence = f"{forecast_text}, within your {target_vol:.1%} budget, so no risk overlay is needed."
    return {
        "core_forecast_vol": built.core_forecast_vol,
        "scale": scale,
        "applied": applied,
        "into": OVERLAY_ASSET,
        "explanation": sentence,
    }


def _frontier(posterior: pd.Series, lw_cov: pd.DataFrame, risk_free: float) -> list[dict]:
    """The efficient frontier of the strategic view: best return at each level of risk, safest to riskiest."""
    return [
        {"volatility": point["volatility"], "return": risk_free + point["return"]}
        for point in efficient_frontier(posterior, lw_cov, FRONTIER_POINTS)
    ]


def _profile_points(posterior: pd.Series, lw_cov: pd.DataFrame, risk_free: float) -> list[dict]:
    """Risk and return of the strategic core of each of the five standard profiles."""
    points = []
    for profile in PROFILES:
        core = max_return_for_vol(posterior, lw_cov, profile["target_vol"])
        stats = portfolio_stats(core, posterior, lw_cov)
        points.append({
            "level": profile["level"],
            "name": profile["name"],
            "volatility": stats["volatility"],
            "return": risk_free + stats["return"],
        })
    return points


def _asset_points(posterior: pd.Series, lw_cov: pd.DataFrame, risk_free: float) -> list[dict]:
    """Each ETF on its own: Ledoit-Wolf volatility and posterior return."""
    spread = np.sqrt(np.diag(lw_cov.to_numpy(dtype=float)))
    volatility = pd.Series(spread, index=lw_cov.index)
    return [
        {"ticker": ticker, "volatility": volatility[ticker], "return": risk_free + posterior[ticker]}
        for ticker in TICKERS
    ]


def _projection(amount: float, expected_return: float, volatility: float) -> dict:
    """Monte Carlo fan chart of the investment's value over the next ten years.

    The portfolio is assumed to follow a random walk: each month's growth is
    lognormal, with the average chosen so that the expected annual growth equals
    ``expected_return`` and the spread so that annual volatility equals
    ``volatility``. Thousands of random futures are simulated and, for each
    year, the 5th, 25th, 50th, 75th and 95th percentile of the value are
    reported. Half of all futures end below the 50th percentile, and one in
    twenty ends below the 5th: a range of outcomes, not a forecast. The median
    sits below the expected value because losses hurt more than equal gains help
    ("volatility drag").
    """
    months = PROJECTION_YEARS * MONTHS
    monthly_vol = volatility / math.sqrt(MONTHS)
    monthly_drift = math.log1p(expected_return) / MONTHS - monthly_vol**2 / 2.0
    shocks = np.random.default_rng(SEED).standard_normal((PROJECTION_PATHS, months))
    growth = np.exp(np.cumsum(monthly_drift + monthly_vol * shocks, axis=1))
    year_ends = growth[:, MONTHS - 1::MONTHS]
    values = amount * np.hstack([np.ones((PROJECTION_PATHS, 1)), year_ends])
    bands = np.percentile(values, PROJECTION_PERCENTILES, axis=0)
    result: dict[str, Any] = {"years": list(range(PROJECTION_YEARS + 1))}
    result.update({f"p{p}": band for p, band in zip(PROJECTION_PERCENTILES, bands)})
    return result


def _method_notes(view_confidence: float, view_ic: float) -> dict:
    """Plain-English description of how the numbers were produced, with the settings used.

    ``view_skill_ic`` is the demonstrated skill (mean rank IC) that sized the return views.
    """
    years = COV_LOOKBACK_DAYS // TRADING_DAYS
    return {
        "covariance": f"Strategic core: Ledoit-Wolf ({years}y). Risk overlay: ML volatility x Ledoit-Wolf correlation",
        "expected_returns": "Black-Litterman: equilibrium prior + skill-scaled ML views (alpha = IC x volatility x score)",
        "view_confidence": view_confidence,
        "view_skill_ic": view_ic,
        "tau": BL_TAU,
        "risk_aversion": RISK_AVERSION,
        "max_weight": MAX_WEIGHT,
        "rebalance_band": REBALANCE_BAND,
        "model_version": MODEL_VERSION,
    }


def _timestamp() -> str:
    """The current time in UTC, to the second, as ISO 8601 text."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_portfolio(
    level: int | None = None,
    target_vol: float | None = None,
    amount: float = 100_000,
    view_confidence: float = VIEW_CONFIDENCE,
) -> dict:
    """Recommend a portfolio for a risk level or a volatility target.

    ``level`` (1 to 5) picks a standard profile and its volatility target;
    ``target_vol`` (2% to 25% a year) overrides the target or, without a level,
    defines a custom one. ``view_confidence`` (0 to 1) sets how far the expected
    returns move from the market-implied prior toward the machine-learning
    views: 0 ignores the views and 1 follows them almost completely. The views
    are the prior tilted by ``construction.skill_scaled_views``, so a return
    model with no demonstrated skill leaves the prior untouched.

    The weights are built by ``construction.harbour_construction``: the highest
    expected-return mix that keeps the Ledoit-Wolf volatility within the target,
    with no more than ``MAX_WEIGHT`` in any ETF and no short positions, followed
    by the machine-learning risk overlay that moves money into short-term
    Treasuries when the forecast volatility of that mix exceeds the target. A
    fresh recommendation is not subject to the rebalancing band, which only
    governs later rebalancing. If the target is lower than the safest achievable
    mix, the safest mix is the core. If even the short-term Treasury ETF is
    forecast to be riskier than the budget, no mix can meet it and the overlay
    only scales the core down in proportion.

    ``volatility`` is the machine-learning forecast volatility of the final
    weights. The frontier, profile points and asset points show the strategic
    view (Ledoit-Wolf covariance and Black-Litterman returns), so they are on a
    slightly different footing from ``volatility``.

    Returns the ``/api/portfolio`` payload described in SPEC.md. Raises
    ``InvalidRequest`` for inputs outside the allowed ranges and
    ``DataUnavailable`` if there is no market data.
    """
    _validate_request(level, target_vol, amount, view_confidence)
    profile_level, profile_name, target = _resolve_profile(level, target_vol)
    state = _state()

    views = skill_scaled_views(
        equilibrium_prior(state.lw_cov), state.forecast["views"] / MONTHS, state.forecast["vol"], state.view_ic
    )
    built = harbour_construction(state.lw_cov, state.ml_cov, views, view_confidence, target)
    weights, core = _round_weights(built.weights), _round_weights(built.core)
    total_returns = state.risk_free + built.posterior
    stats = portfolio_stats(weights, total_returns, state.ml_cov, state.risk_free)

    return json_safe({
        "advice_id": str(uuid.uuid4()),
        "timestamp_utc": _timestamp(),
        "asof": state.forecast["asof"].strftime("%Y-%m-%d"),
        "level": profile_level,
        "profile_name": profile_name,
        "target_vol": target,
        "amount": float(amount),
        "expected_return": stats["return"],
        "volatility": stats["volatility"],
        "sharpe": stats["sharpe"],
        "risk_free": state.risk_free,
        "holdings": _holdings(weights, core, built, views, state, float(amount)),
        "by_class": _by_class(weights),
        "frontier": _frontier(built.posterior, state.lw_cov, state.risk_free),
        "profile_points": _profile_points(built.posterior, state.lw_cov, state.risk_free),
        "asset_points": _asset_points(built.posterior, state.lw_cov, state.risk_free),
        "projection": _projection(float(amount), stats["return"], stats["volatility"]),
        "overlay": _overlay_block(built, target),
        "method": _method_notes(view_confidence, state.view_ic),
    })


# --------------------------------------------------------------------------
# Market overview
# --------------------------------------------------------------------------

def _asset_summary(prices: pd.DataFrame) -> list[dict]:
    """Latest price, 1-month and 1-year return, 1-year volatility and 1-year worst fall per ETF.

    Windows count trading days: 21 for a month and 252 for a year. The price is
    the dividend-adjusted close, so it can differ from the quoted market price.
    The worst fall is the largest drop from a peak inside the last year.
    """
    year = prices.tail(TRADING_DAYS + 1)
    last = prices.iloc[-1]
    ret_1m = last / prices.iloc[-22] - 1.0
    ret_1y = last / year.iloc[0] - 1.0
    vol_1y = year.pct_change().dropna().std() * math.sqrt(TRADING_DAYS)
    drawdown = (year / year.cummax() - 1.0).min()
    return [
        {
            "ticker": ticker,
            "name": ASSET_BY_TICKER[ticker].name,
            "asset_class": ASSET_BY_TICKER[ticker].asset_class,
            "last_price": last[ticker],
            "ret_1m": ret_1m[ticker],
            "ret_1y": ret_1y[ticker],
            "vol_1y": vol_1y[ticker],
            "max_drawdown_1y": drawdown[ticker],
        }
        for ticker in TICKERS
    ]


def _weekly_history(prices: pd.DataFrame) -> dict:
    """Last five years of prices, one point per week, rebased to 100 at the first point.

    Each point is the last trading day of its week (Friday-ending), so the
    dates are real trading days. Rebasing lets assets with very different
    prices be compared on one chart.
    """
    window = prices.loc[prices.index[-1] - pd.DateOffset(years=HISTORY_YEARS):]
    week = pd.Series(window.index.to_period("W-FRI"), index=window.index)
    weekly = window[~week.duplicated(keep="last").to_numpy()]
    rebased = weekly / weekly.iloc[0] * 100.0
    return {
        "dates": [date.strftime("%Y-%m-%d") for date in rebased.index],
        "series": {ticker: rebased[ticker].to_numpy() for ticker in TICKERS},
    }


def market_overview() -> dict:
    """Latest market summary for the dashboard: the ``/api/market`` payload.

    Includes the macro backdrop (risk-free rate, 10-year yield, VIX fear gauge),
    a one-line summary per ETF, five years of weekly history and the correlation
    matrix of the last 252 daily returns. Correlation says how closely two ETFs
    move together; low or negative values are what make diversification work.
    """
    snapshot = _snapshot()
    prices, macro = snapshot.prices, snapshot.macro
    correlation = daily_returns(prices).tail(TRADING_DAYS).corr().loc[list(TICKERS), list(TICKERS)]
    return json_safe({
        "asof": prices.index[-1].strftime("%Y-%m-%d"),
        "meta": public_meta(snapshot.meta),
        "macro": {
            "risk_free": risk_free_annual_latest(macro),
            "ten_year": float(macro["TNX"].iloc[-1]) / 100.0,
            "vix": float(macro["VIX"].iloc[-1]),
        },
        "assets": _asset_summary(prices),
        "history": _weekly_history(prices),
        "correlation": {"tickers": list(TICKERS), "matrix": correlation.to_numpy()},
    })


# --------------------------------------------------------------------------
# Audit log
# --------------------------------------------------------------------------

_AUDIT_LOCK = threading.Lock()


def _is_default_method(portfolio: dict) -> bool:
    """True if the recommendation used the firm's own settings.

    A reviewer wants to find advice where the caller changed the method: a
    different confidence in the machine-learning views, or a volatility target
    other than the one the assessed profile sets. A custom target without a
    profile is never the default method.
    """
    if portfolio["profile_name"] == CUSTOM_PROFILE_NAME:
        return False
    profile_target = profile_for_level(portfolio["level"])["target_vol"]
    return (
        math.isclose(portfolio["target_vol"], profile_target, abs_tol=1e-9)
        and math.isclose(portfolio["method"]["view_confidence"], VIEW_CONFIDENCE, abs_tol=1e-9)
    )


def _advice_record(portfolio: dict, profile_id: str | None) -> dict:
    """The fields kept for each recommendation, enough to reproduce and review it later.

    The advice reference and the profile assessment it followed (``None`` when
    the profile was picked by hand), the time, the inputs (level, volatility
    target, amount, confidence in the views, whether the method was the
    default), the resulting weights and overlay scale, the model version and the
    date of the data used.
    """
    return {
        "event": "advice",
        "advice_id": portfolio["advice_id"],
        "profile_id": profile_id,
        "timestamp_utc": portfolio["timestamp_utc"],
        "level": portfolio["level"],
        "target_vol": portfolio["target_vol"],
        "amount": portfolio["amount"],
        "view_confidence": portfolio["method"]["view_confidence"],
        "method_default": _is_default_method(portfolio),
        "weights": {holding["ticker"]: holding["weight"] for holding in portfolio["holdings"]},
        "overlay_scale": portfolio["overlay"]["scale"],
        "model_version": portfolio["method"]["model_version"],
        "data_asof": portfolio["asof"],
    }


def _profile_record(answers: dict[str, int], result: dict, profile_id: str) -> dict:
    """The fields kept for each suitability assessment: the answers and what they led to."""
    return {
        "event": "profile",
        "profile_id": profile_id,
        "timestamp_utc": _timestamp(),
        "answers": dict(answers),
        "result": {key: result[key] for key in PROFILE_RESULT_FIELDS},
    }


def _needs_line_break(path: Path) -> bool:
    """True if the file does not end in a newline, e.g. after a write that was cut short."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as handle:
        handle.seek(-1, 2)
        return handle.read(1) != b"\n"


def _append_record(record: dict) -> dict:
    """Append one JSON line to the audit log and return the record as written.

    Records are never edited or deleted by the application, so the file is a
    record of what was assessed and recommended, when, and from which data and
    model. The folder is created if needed. If a previous write left a
    half-written last line, the new record starts on a fresh line so that it is
    not damaged too. Raises ``OSError`` if the log cannot be written.
    """
    clean = json_safe(record)
    line = json.dumps(clean, separators=(",", ":"), allow_nan=False) + "\n"
    with _AUDIT_LOCK:
        AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        prefix = "\n" if _needs_line_break(AUDIT_LOG_PATH) else ""
        with AUDIT_LOG_PATH.open("ab") as handle:
            handle.write((prefix + line).encode("utf-8"))
    return clean


def record_profile(answers: dict[str, int], result: dict) -> dict:
    """Log a suitability assessment and return the record, whose ``profile_id`` identifies it.

    ``result`` is the output of ``risk_profile.score_answers`` for ``answers``.
    The questionnaire answers are the client's own financial details, so the
    log file is excluded from version control.
    """
    return _append_record(_profile_record(answers, result, str(uuid.uuid4())))


def record_advice(portfolio: dict, profile_id: str | None = None) -> dict:
    """Log a recommendation and return the record.

    ``profile_id`` links the advice to the assessment it followed, or is
    ``None`` when the client picked a profile by hand.
    """
    return _append_record(_advice_record(portfolio, profile_id))


def read_audit(limit: int = 20) -> list[dict]:
    """The most recent ``limit`` audit records (profile and advice events), newest first.

    A missing log gives an empty list. Lines that are not valid JSON objects
    (for example a truncated write) are skipped rather than failing the whole read.
    """
    with _AUDIT_LOCK:
        try:
            text = AUDIT_LOG_PATH.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            return []
    records: list[dict] = []
    for line in reversed(text.splitlines()):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
            if len(records) == limit:
                break
    return records
