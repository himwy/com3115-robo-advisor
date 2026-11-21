"""Portfolio construction: covariance estimation, mean-variance optimisation, Black-Litterman.

The ideas in this module, in plain English:

* Modern Portfolio Theory (Markowitz, 1952). Risk is the volatility of the whole
  portfolio, not of each holding. Holdings that do not move together cancel part
  of each other's swings, so a mix can be safer than any ingredient. For each
  level of risk there is a best achievable expected return; the curve of those
  best portfolios is the efficient frontier.
* Estimation error. Optimisers amplify noise in their inputs, so the covariance
  matrix is shrunk toward a simple target (Ledoit-Wolf) and expected returns are
  not taken at face value but blended with a market-implied prior
  (Black-Litterman).
* Black-Litterman (Black and Litterman, 1992; Idzorek, 2005). Start from the
  returns that would make the market portfolio optimal (the equilibrium prior),
  then move each return part of the way toward a view, in proportion to the
  confidence in that view.

Conventions: expected returns and covariances are annualised and indexed by
ticker. Weights are long-only, add up to one and respect a per-asset cap. The
solver is SLSQP started from the equal-weight portfolio, so results are
deterministic. If it ever fails, the functions warn and fall back to a safe
portfolio instead of returning NaN.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .config import BL_TAU, MAX_WEIGHT

_MAX_ITERATIONS = 500
# SLSQP stops when the objective improves by less than the tolerance. Very tight
# tolerances sometimes make its line search stall on a solution that is already
# correct, so it is retried with progressively looser ones.
_SOLVER_TOLERANCES = (1e-10, 1e-8, 1e-6)
_VOL_TOLERANCE = 1e-5          # accepted gap between achieved and requested volatility
_MAX_VIEW_CONFIDENCE = 0.999   # confidence 1 would mean zero view uncertainty (a singular matrix)
_TINY = 1e-12

Bounds = tuple[float, float]


# --------------------------------------------------------------------------
# Covariance estimation
# --------------------------------------------------------------------------

def _require_complete(returns: pd.DataFrame) -> np.ndarray:
    """Return the values of a returns table, refusing gaps that would bias the estimate."""
    if len(returns) < 2:
        raise ValueError("At least two return observations are needed to estimate a covariance matrix.")
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Returns contain missing or infinite values.")
    return values


def sample_cov(returns: pd.DataFrame, periods_per_year: int) -> pd.DataFrame:
    """Annualised sample covariance of periodic returns.

    The covariance matrix records how much each pair of assets moves together.
    The plain sample estimate is unbiased but noisy when there are many assets
    and few observations, which is why ``ledoit_wolf_cov`` is preferred for
    optimisation. ``periods_per_year`` is 252 for daily and 12 for monthly data.
    """
    _require_complete(returns)
    return returns.cov() * periods_per_year


def ledoit_wolf_cov(returns: pd.DataFrame, periods_per_year: int) -> pd.DataFrame:
    """Annualised Ledoit-Wolf shrinkage covariance.

    Sample covariances contain estimation noise, and an optimiser will happily
    exploit it by loading up on pairs that look unusually uncorrelated by
    chance. Ledoit and Wolf (2004) pull the sample matrix toward a calm target
    (equal variances, no correlation) by an amount chosen from the data to
    minimise expected error. The result is always positive definite and gives
    steadier portfolios.
    """
    values = _require_complete(returns)
    shrunk = LedoitWolf().fit(values).covariance_ * periods_per_year
    return pd.DataFrame(shrunk, index=returns.columns, columns=returns.columns)


def _nearest_correlation(corr: np.ndarray) -> np.ndarray:
    """Repair a correlation matrix so that it is symmetric, positive semi-definite and has a unit diagonal."""
    corr = (corr + corr.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    if eigenvalues.min() < 0.0:
        corr = (eigenvectors * np.clip(eigenvalues, 0.0, None)) @ eigenvectors.T
        scale = np.sqrt(np.clip(np.diag(corr), _TINY, None))
        corr = corr / np.outer(scale, scale)
    return (corr + corr.T) / 2.0


def cov_from_vol_and_corr(vol: pd.Series, corr: pd.DataFrame) -> pd.DataFrame:
    """Build a covariance matrix from per-asset volatilities and a correlation matrix.

    Covariance is volatility times volatility times correlation, so the matrix
    is D R D with D the diagonal of volatilities. This lets volatilities come
    from one source (a forecast, say) and correlations from another (recent
    history). Correlation matrices estimated separately can fail to be
    positive semi-definite by a hair, which would let an optimiser find
    "risk-free" portfolios; negative eigenvalues are therefore clipped to zero
    and the diagonal restored, so each asset keeps exactly the volatility given.
    """
    if (vol < 0).any() or not np.isfinite(vol.to_numpy(dtype=float)).all():
        raise ValueError("Volatilities must be finite and non-negative.")
    if set(corr.index) != set(vol.index) or set(corr.columns) != set(vol.index):
        raise ValueError("The correlation matrix must be indexed by the same assets as the volatilities.")
    corr_values = corr.loc[vol.index, vol.index].to_numpy(dtype=float)
    repaired = _nearest_correlation(corr_values)
    d = vol.to_numpy(dtype=float)
    cov = repaired * np.outer(d, d)
    return pd.DataFrame((cov + cov.T) / 2.0, index=vol.index, columns=vol.index)


# --------------------------------------------------------------------------
# Inputs and shared helpers
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class _Problem:
    """A covariance matrix plus long-only, fully-invested bounds, as plain arrays."""

    names: pd.Index
    cov: np.ndarray
    lo: float
    hi: float

    @property
    def n(self) -> int:
        """Number of assets."""
        return len(self.names)

    def start(self) -> np.ndarray:
        """Deterministic starting point: the equal-weight portfolio (always inside the bounds)."""
        return np.full(self.n, 1.0 / self.n)

    def volatility(self, w: np.ndarray) -> float:
        """Annualised portfolio volatility sqrt(w'Cw)."""
        return float(np.sqrt(max(w @ self.cov @ w, 0.0)))

    def to_series(self, w: np.ndarray) -> pd.Series:
        """Label a weight vector with the asset names."""
        return pd.Series(w, index=self.names, name="weight")


def _make_problem(cov: pd.DataFrame, bounds: Bounds) -> _Problem:
    """Validate the covariance matrix and the weight bounds and package them."""
    if cov.shape[0] != cov.shape[1] or cov.shape[0] == 0:
        raise ValueError("The covariance matrix must be square and non-empty.")
    values = cov.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("The covariance matrix contains missing or infinite values.")
    lo, hi = float(bounds[0]), float(bounds[1])
    n = len(cov)
    if lo < 0.0:
        raise ValueError("Weights are long-only: the lower bound cannot be negative.")
    if hi < lo or n * lo > 1.0 + _TINY or n * hi < 1.0 - _TINY:
        raise ValueError(
            f"Bounds {bounds} cannot produce a fully invested portfolio of {n} assets "
            f"(the weights must be able to add up to 1)."
        )
    return _Problem(pd.Index(cov.index), (values + values.T) / 2.0, lo, hi)


def _aligned(series: pd.Series, names: pd.Index, label: str) -> np.ndarray:
    """Values of ``series`` in the order of ``names``; the assets must match exactly."""
    if set(series.index) != set(names):
        raise ValueError(f"{label} must be indexed by the same assets as the covariance matrix.")
    values = series.reindex(names).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contain missing or infinite values.")
    return values


def _project(w: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Remove solver noise: clip to the bounds, then spread any leftover so the weights add up to 1."""
    w = np.clip(w, lo, hi)
    gap = 1.0 - w.sum()
    room = (hi - w) if gap > 0 else (w - lo)
    total = room.sum()
    if total > 0:
        w = w + np.sign(gap) * room * min(1.0, abs(gap) / total)
    return w


def _warn_fallback(function: str, fallback: str) -> None:
    """Tell the caller that a safe default was used because the solver could not finish."""
    warnings.warn(
        f"{function}: the optimiser did not converge; returning the {fallback} portfolio instead.",
        RuntimeWarning,
        stacklevel=3,
    )


def _solve(
    objective: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], np.ndarray],
    p: _Problem,
    constraints: list[dict],
    accept: Callable[[np.ndarray], bool] | None = None,
) -> np.ndarray | None:
    """Run SLSQP from the equal-weight start; return clean weights, or None if every attempt failed.

    ``accept`` lets the caller reject a converged answer that misses a target.
    """
    for tolerance in _SOLVER_TOLERANCES:
        result = minimize(
            objective,
            p.start(),
            jac=gradient,
            bounds=[(p.lo, p.hi)] * p.n,
            constraints=constraints,
            method="SLSQP",
            options={"maxiter": _MAX_ITERATIONS, "ftol": tolerance},
        )
        if result.success and np.isfinite(result.x).all():
            weights = _project(result.x, p.lo, p.hi)
            if accept is None or accept(weights):
                return weights
    return None


_FULLY_INVESTED = {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}


# --------------------------------------------------------------------------
# Portfolio statistics
# --------------------------------------------------------------------------

def portfolio_stats(w: pd.Series, mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0) -> dict:
    """Expected return, volatility and Sharpe ratio of a portfolio.

    Return is the weighted average of asset returns. Volatility is the square
    root of w'Cw, which is lower than the weighted average of asset volatilities
    whenever the assets are not perfectly correlated (diversification). The
    Sharpe ratio is return above the risk-free rate per unit of volatility.
    """
    names = w.index
    weights = w.to_numpy(dtype=float)
    ret = float(mu.reindex(names).to_numpy(dtype=float) @ weights)
    vol = float(np.sqrt(max(weights @ cov.loc[names, names].to_numpy(dtype=float) @ weights, 0.0)))
    return {"return": ret, "volatility": vol, "sharpe": (ret - rf) / vol if vol > 0 else 0.0}


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Share of portfolio variance that each holding is responsible for.

    Asset i contributes w_i (Cw)_i / (w'Cw): its weight times how much it moves
    with the rest of the portfolio. The shares sum to 1. A 5% holding in a very
    volatile asset can contribute more risk than a 30% holding in a calm one,
    which is why risk shares, not weights, show where the risk really sits.
    """
    names = w.index
    weights = w.to_numpy(dtype=float)
    matrix = cov.loc[names, names].to_numpy(dtype=float)
    variance = float(weights @ matrix @ weights)
    if variance <= 0.0:
        raise ValueError("Risk contributions are undefined for a portfolio with zero variance.")
    return pd.Series(weights * (matrix @ weights) / variance, index=names, name="risk_contribution")


# --------------------------------------------------------------------------
# Optimisation
# --------------------------------------------------------------------------

def _minimum_variance_weights(p: _Problem) -> np.ndarray:
    """Weights of the lowest-risk portfolio; equal weight with a warning if the solver fails."""
    q = p.cov / max(float(np.mean(np.diag(p.cov))), _TINY)  # rescaled so the solver sees numbers near 1
    weights = _solve(lambda w: 0.5 * w @ q @ w, lambda w: q @ w, p, [_FULLY_INVESTED])
    if weights is None:
        _warn_fallback("min_variance", "equal-weight")
        return p.start()
    return weights


def _max_return_weights(mu: np.ndarray, p: _Problem) -> np.ndarray:
    """Weights of the highest-return portfolio: fill the best assets up to the cap, in order.

    With only a long-only, fully-invested rule and a per-asset cap, the best
    portfolio for return is found by simple filling, no solver needed.
    """
    w = np.full(p.n, p.lo)
    remaining = 1.0 - w.sum()
    for i in np.argsort(-mu, kind="stable"):
        add = min(p.hi - p.lo, remaining)
        w[i] += add
        remaining -= add
    return w


def _max_return_at_vol(mu: np.ndarray, p: _Problem, target_vol: float) -> np.ndarray | None:
    """Maximise expected return subject to variance <= target^2; None if the solver misses the target."""
    scale = max(float(np.abs(mu).max()), _TINY)
    q = p.cov / target_vol**2
    variance_budget = {
        "type": "ineq",
        "fun": lambda w: 1.0 - w @ q @ w,
        "jac": lambda w: -2.0 * (q @ w),
    }

    def on_target(w: np.ndarray) -> bool:
        return abs(p.volatility(w) - target_vol) <= _VOL_TOLERANCE

    return _solve(
        lambda w: -(mu @ w) / scale, lambda w: -mu / scale, p, [_FULLY_INVESTED, variance_budget], on_target
    )


def _best_for_vol(
    mu: np.ndarray, p: _Problem, target_vol: float, w_min: np.ndarray, w_max: np.ndarray
) -> np.ndarray:
    """Best portfolio at a risk budget, given the two ends of the frontier."""
    if target_vol <= p.volatility(w_min):
        return w_min
    if target_vol >= p.volatility(w_max):
        return w_max
    weights = _max_return_at_vol(mu, p, target_vol)
    if weights is None:
        _warn_fallback("max_return_for_vol", "minimum-variance")
        return w_min
    return weights


def min_variance(cov: pd.DataFrame, bounds: Bounds = (0.0, MAX_WEIGHT)) -> pd.Series:
    """The lowest-risk fully invested, long-only portfolio (the left tip of the frontier).

    Minimises w'Cw subject to the weights adding up to 1 and staying within
    ``bounds``. It needs no return forecasts, which makes it the most robust
    optimiser output: it depends only on the covariance matrix.
    """
    p = _make_problem(cov, bounds)
    return p.to_series(_minimum_variance_weights(p))


def max_sharpe(
    mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0, bounds: Bounds = (0.0, MAX_WEIGHT)
) -> pd.Series:
    """The portfolio with the highest Sharpe ratio (the tangency portfolio).

    Maximises (mu'w - rf) / sqrt(w'Cw), the extra return earned per unit of
    risk. If no feasible portfolio can beat the risk-free rate there is nothing
    to reward, so the minimum-variance portfolio is returned.
    """
    p = _make_problem(cov, bounds)
    m = _aligned(mu, p.names, "Expected returns")
    if m @ _max_return_weights(m, p) <= rf:
        return p.to_series(_minimum_variance_weights(p))

    def negative_sharpe(w: np.ndarray) -> float:
        return -(m @ w - rf) / np.sqrt(w @ p.cov @ w + _TINY**2)

    def gradient(w: np.ndarray) -> np.ndarray:
        cw = p.cov @ w
        variance = w @ cw + _TINY**2
        sigma = np.sqrt(variance)
        return -(m / sigma - (m @ w - rf) * cw / (sigma * variance))

    weights = _solve(negative_sharpe, gradient, p, [_FULLY_INVESTED])
    if weights is None:
        _warn_fallback("max_sharpe", "minimum-variance")
        weights = _minimum_variance_weights(p)
    return p.to_series(weights)


def max_return_for_vol(
    mu: pd.Series, cov: pd.DataFrame, target_vol: float, bounds: Bounds = (0.0, MAX_WEIGHT)
) -> pd.Series:
    """The highest expected return that fits within a volatility budget.

    This is how a risk profile becomes a portfolio: each profile has a target
    volatility, and the optimiser finds the best-returning mix that does not
    exceed it, by maximising mu'w subject to w'Cw <= target^2.

    If the target is below what the safest portfolio can achieve, the
    minimum-variance portfolio is returned. If it is above the risk of the
    highest-return portfolio, that portfolio is returned (more risk budget
    cannot buy more return).
    """
    if not np.isfinite(target_vol):
        raise ValueError("The target volatility must be a finite number.")
    p = _make_problem(cov, bounds)
    m = _aligned(mu, p.names, "Expected returns")
    w_min = _minimum_variance_weights(p)
    w_max = _max_return_weights(m, p)
    return p.to_series(_best_for_vol(m, p, float(target_vol), w_min, w_max))


def efficient_frontier(
    mu: pd.Series, cov: pd.DataFrame, n_points: int = 40, bounds: Bounds = (0.0, MAX_WEIGHT)
) -> list[dict]:
    """Points along the efficient frontier, from the safest to the highest-return portfolio.

    Volatility targets are spread evenly between the minimum-variance
    portfolio and the maximum-return portfolio, and the best portfolio is found
    at each. Points are returned in ascending volatility, and a point that a
    numerical wobble would make earn less than a safer one is replaced by that
    safer point, so returns never decrease along the curve.
    """
    if n_points < 2:
        raise ValueError("A frontier needs at least two points.")
    p = _make_problem(cov, bounds)
    m = _aligned(mu, p.names, "Expected returns")
    w_min = _minimum_variance_weights(p)
    w_max = _max_return_weights(m, p)
    path: list[np.ndarray] = []
    for target in np.linspace(p.volatility(w_min), p.volatility(w_max), n_points):
        w = _best_for_vol(m, p, float(target), w_min, w_max)
        if path and (m @ w < m @ path[-1] or p.volatility(w) < p.volatility(path[-1])):
            w = path[-1]
        path.append(w)
    return [
        {"volatility": p.volatility(w), "return": float(m @ w), "weights": p.to_series(w)}
        for w in path
    ]


# --------------------------------------------------------------------------
# Black-Litterman
# --------------------------------------------------------------------------

def implied_equilibrium_returns(cov: pd.DataFrame, w_ref: pd.Series, risk_aversion: float) -> pd.Series:
    """Excess returns that would make the reference portfolio optimal ("reverse optimisation").

    If investors collectively hold ``w_ref`` and are optimising, the returns they
    must expect satisfy pi = delta * C * w_ref, where delta is the risk aversion
    (how much extra return one extra unit of variance must earn). These
    market-implied returns are a sensible, stable starting point because they
    are consistent with the covariance matrix and need no forecasting.
    """
    names = pd.Index(cov.index)
    weights = _aligned(w_ref, names, "Reference weights")
    pi = risk_aversion * (cov.loc[names, names].to_numpy(dtype=float) @ weights)
    return pd.Series(pi, index=names, name="implied_excess_return")


def black_litterman(
    prior: pd.Series,
    cov: pd.DataFrame,
    views: pd.Series,
    confidence: float,
    tau: float = BL_TAU,
) -> pd.Series:
    """Blend equilibrium returns with views, in proportion to the confidence in the views.

    There is one absolute view per asset (the pick matrix P is the identity)
    and all returns are excess returns over the risk-free rate. The view
    uncertainty follows Idzorek (2005): Omega_ii = ((1 - c) / c) * tau * Sigma_ii,
    so confidence c = 0 ignores the views and returns the prior unchanged, while
    c = 1 (capped at 0.999 to keep the maths finite) follows the views almost
    exactly. For uncorrelated assets the posterior is prior + c * (view - prior).

    The posterior is [(tau C)^-1 + Omega^-1]^-1 [(tau C)^-1 prior + Omega^-1 views].
    It is computed in the equivalent form prior + tau C (tau C + Omega)^-1 (views - prior),
    using a linear solve instead of matrix inverses, which is more accurate when
    the covariance matrix is nearly singular.
    """
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")
    if tau <= 0.0:
        raise ValueError("Tau must be positive.")
    names = pd.Index(cov.index)
    pi = _aligned(prior, names, "Prior returns")
    q = _aligned(views, names, "Views")
    if confidence == 0.0:
        return pd.Series(pi, index=names, name="posterior_excess_return")
    c = min(confidence, _MAX_VIEW_CONFIDENCE)
    sigma = cov.loc[names, names].to_numpy(dtype=float)
    prior_cov = tau * sigma
    omega = np.diag((1.0 - c) / c * tau * np.diag(sigma))
    posterior = pi + prior_cov @ np.linalg.solve(prior_cov + omega, q - pi)
    return pd.Series(posterior, index=names, name="posterior_excess_return")
