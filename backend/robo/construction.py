"""Portfolio construction v2: the single source of truth for Harbour's weights.

The advisor (a fresh recommendation) and the backtest (history replayed month by
month) both call ``harbour_construction``, so the backtest tests exactly the
portfolio the app recommends.

Why not simply maximise return for the client's risk budget every month?

Mean-variance optimisation is an "error maximiser" (Michaud, 1989).  The solution
is a corner of the constraint set: whichever assets look a little better, or a
little less risky, in this month's estimates receive the maximum weight and the
rest receive none.  A small change in the estimates flips the corner, so the
portfolio churns, and the costs of churning eat the return.  Our first design (v1)
put the machine-learning covariance inside the optimiser and traded 25-45% of
the portfolio every month.

v2 gives each estimate the job it is good at.

1. **Strategic core.**  The slow, shrunk Ledoit-Wolf covariance (Ledoit and Wolf,
   2004) sets the mix.  Shrinkage pulls the noisy sample matrix towards a calm
   target, so the optimiser has less noise to exploit and the mix moves slowly.
   Returns are the Black-Litterman blend of market-implied returns and the ML
   views, so a weak return forecast can only tilt the mix, never dominate it.
2. **Risk overlay.**  Volatility is the quantity the ML models forecast well.  When
   the forecast says the core will be riskier than the client's budget, part of the
   portfolio moves into short-term Treasuries; the budget is a ceiling and the
   portfolio never borrows to reach it.  Scaling exposure by forecast volatility
   is the idea behind volatility-managed portfolios (Moreira and Muir, 2017).
3. **Rebalancing band.**  Trading costs money, so the portfolio only trades when
   some holding has drifted far from its target.  Transaction-cost theory
   (Constantinides, 1986) says the best policy has a no-trade region around the
   target; a five-point threshold is the common practitioner rule (Masters, 2003).

v3 changes what the machine-learning return forecasts are allowed to say.  v2 fed
them into Black-Litterman at face value, although the return model has no
out-of-sample edge over the historical mean in squared error; the views dwarfed
the equilibrium prior, the optimiser jumped between corners again and the
no-views variant beat the product.  ``skill_scaled_views`` keeps what the model
has shown it can do, a modest ranking of the assets, and sizes the tilt by that
demonstrated skill (Grinold and Kahn, 2000).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import MONTHS, OVERLAY_ASSET, REBALANCE_BAND, REFERENCE_WEIGHTS, RISK_AVERSION
from .optimizer import black_litterman, implied_equilibrium_returns, max_return_for_vol

_EPS = 1e-12            # below this a standard deviation counts as zero
VIEW_SCORE_CLIP = 3.0   # a signal more than three standard deviations out is treated as three


@dataclass(frozen=True)
class Construction:
    """One portfolio decision with the intermediate results behind it.

    * ``weights``: the final target weights, after the risk overlay.
    * ``core``: the strategic mix before the overlay (capped at ``MAX_WEIGHT`` per ETF).
    * ``prior``: equilibrium excess returns implied by the reference portfolio.
    * ``posterior``: Black-Litterman excess returns (prior tilted by the ML views).
    * ``core_forecast_vol``: the forecast volatility of the core, sqrt(core' C core),
      under the covariance that drives the overlay (the ML covariance by default).
    * ``scale``: overlay scale k in (0, 1]; 1 means no de-risking, and
      ``weights = k * core`` plus ``1 - k`` in the overlay asset.
    """

    weights: pd.Series
    core: pd.Series
    prior: pd.Series
    posterior: pd.Series
    core_forecast_vol: float
    scale: float


def equilibrium_prior(cov: pd.DataFrame) -> pd.Series:
    """Equilibrium excess returns implied by the global reference portfolio: pi = delta x C x w_ref.

    If the reference portfolio is what the whole market holds, these are the
    returns that make holding it optimal for an investor with risk aversion delta
    (He and Litterman, 1999).  They are the neutral starting point of
    Black-Litterman: with no views the portfolio is simply the market.
    """
    reference = pd.Series(REFERENCE_WEIGHTS).reindex(cov.index)
    return implied_equilibrium_returns(cov, reference, RISK_AVERSION)


def skill_scaled_views(prior: pd.Series, ret_pred: pd.Series, vol: pd.Series, ic: float) -> pd.Series:
    """Turn raw return forecasts into expected returns tilted in proportion to demonstrated skill.

    The rule is Grinold and Kahn's "alpha = IC x volatility x score" (Active
    Portfolio Management, 2nd ed., 2000).  The information coefficient IC is the
    correlation between forecasts and the outcomes that followed, a track record
    of how much the forecaster knows; the score is the forecast expressed as a
    standardised signal (mean 0, standard deviation 1 across assets); volatility
    puts the result back into units of return.  A forecaster with an IC of 0.05
    therefore moves an asset's expected return by only five percent of its
    volatility for each standard deviation of signal, however large its raw
    forecast looks.

    Why not use the raw forecasts?  Twelve times a monthly prediction is an
    expected return only if the forecast is unbiased and its size is meaningful.
    A model whose out-of-sample R^2 against the historical mean is negative has
    shown the opposite: in squared error its forecasts are further from what
    happened than the plain historical average.  Its magnitudes carry no usable
    information, and at face value they dwarf the equilibrium prior (5.9% a year
    on average against 2.0% in the v2 backtest), so Black-Litterman is told to
    believe noise and the optimiser jumps between corner solutions.  A weak rank
    correlation can still be real, so the ranking is kept and the magnitude is
    set by the IC instead.

    * ``prior``: equilibrium excess returns (annual), the neutral starting point.
    * ``ret_pred``: the model's monthly excess-return forecasts.
    * ``vol``: annual volatility forecasts, used both to standardise the signal
      (a 1% monthly forecast means more for a bond fund than for an
      emerging-market fund) and to size the tilt.
    * ``ic``: demonstrated mean rank IC of the forecaster.  Zero or negative skill
      earns no tilt: the views then equal the prior.

    The score is 12 x ret_pred / vol, standardised across assets (population
    standard deviation) and clipped to +/- ``VIEW_SCORE_CLIP`` so that one extreme
    forecast cannot dominate.  If every asset has the same score there is no
    ranking and again no tilt.  Returns ``prior + alpha``: annual excess returns
    ready for ``black_litterman``.
    """
    if not np.isfinite(ic):
        raise ValueError("The information coefficient must be a finite number.")
    tickers = prior.index
    prediction, risk = ret_pred.reindex(tickers), vol.reindex(tickers)
    if not (np.isfinite(prediction).all() and np.isfinite(risk).all() and (risk > 0.0).all()):
        raise ValueError("Every asset needs a finite return forecast and a positive, finite volatility forecast.")
    score = MONTHS * prediction / risk
    spread = float(score.std(ddof=0))
    if spread > _EPS:
        z = ((score - score.mean()) / spread).clip(-VIEW_SCORE_CLIP, VIEW_SCORE_CLIP)
    else:
        z = pd.Series(0.0, index=tickers)
    return prior + max(float(ic), 0.0) * risk * z


def _volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    """Annualised volatility sqrt(w'Cw) of a weight vector."""
    return float(np.sqrt(max(weights @ cov @ weights, 0.0)))


def overlay_scale(core: pd.Series, cov: pd.DataFrame, target_vol: float,
                  cash_asset: str = OVERLAY_ASSET) -> float:
    """How much of the core to keep when its forecast risk exceeds the budget.

    The portfolio is ``k * core + (1 - k) * cash_asset``.  If the core's forecast
    volatility is already within ``target_vol`` nothing changes and k = 1.
    Otherwise k is the largest value for which the blend's forecast volatility is
    exactly ``target_vol``: a quadratic in k, because variance is quadratic in the
    weights.

    The textbook shortcut k = target / core volatility treats the cash-like asset
    as riskless.  Short-term Treasuries are very calm but not riskless, and they
    move with the bonds inside the core, so the shortcut would land slightly above
    the budget.  Solving the quadratic keeps the ceiling literal.  If the cash-like
    asset is itself forecast to be riskier than the budget, no blend can reach it
    and the shortcut is used, which still de-risks in proportion.
    """
    names = core.index
    sigma = cov.loc[names, names].to_numpy(dtype=float)
    w = core.to_numpy(dtype=float)
    budget = target_vol ** 2
    core_variance = float(w @ sigma @ w)
    if core_variance <= budget:
        return 1.0
    cash = (names == cash_asset).astype(float)
    towards_core = w - cash
    # Blend variance as a function of k: a + 2 b k + c k^2 (k = 0 is all cash, k = 1 the core).
    a = float(cash @ sigma @ cash)
    b = float(cash @ sigma @ towards_core)
    c = float(towards_core @ sigma @ towards_core)
    discriminant = b * b - c * (a - budget)
    if c > 0.0 and discriminant >= 0.0:
        k = (-b + np.sqrt(discriminant)) / c
        if 0.0 < k < 1.0:
            return float(k)
    return float(target_vol / np.sqrt(core_variance))


def _shift_to_cash(core: pd.Series, scale: float, cash_asset: str) -> pd.Series:
    """``scale`` of the core plus the remainder in the cash-like asset."""
    weights = core * scale
    weights[cash_asset] += 1.0 - scale
    return weights


def harbour_construction(lw_cov: pd.DataFrame, ml_cov: pd.DataFrame, views: pd.Series, confidence: float,
                         target_vol: float, overlay_vol_cov: pd.DataFrame | None = None) -> Construction:
    """Build the Harbour portfolio for one risk budget: strategic core, then ML risk overlay.

    * ``lw_cov``: Ledoit-Wolf covariance (annualised); the core uses only this.
    * ``ml_cov``: covariance with machine-learning volatility forecasts; it drives
      the overlay unless ``overlay_vol_cov`` replaces it (the backtest swaps in an
      EWMA covariance to test whether the ML forecast beats the simple baseline).
    * ``views``: annualised excess-return views, one per asset (``skill_scaled_views``
      builds them from the raw forecasts; the v1 and v2 ablations pass raw ones).
    * ``confidence``: Black-Litterman confidence in the views, from 0 (ignore them)
      to 1 (follow them almost fully).
    * ``target_vol``: the client's annual volatility budget, which acts as a ceiling.

    Steps: reverse-optimise the reference portfolio into equilibrium returns;
    tilt them towards the views; take the highest-return core within the budget
    on the Ledoit-Wolf covariance; then, if the forecast says the core will exceed
    the budget, move the surplus into the overlay asset (see ``overlay_scale``).
    The ``MAX_WEIGHT`` cap binds the core; the overlay asset may exceed it
    because the extra weight is the de-risking, not a concentrated bet.
    """
    if not np.isfinite(target_vol) or target_vol <= 0.0:
        raise ValueError("The target volatility must be a positive, finite number.")
    if OVERLAY_ASSET not in lw_cov.index:
        raise ValueError(f"The overlay asset {OVERLAY_ASSET} is not in the covariance matrix.")
    prior = equilibrium_prior(lw_cov)
    posterior = black_litterman(prior, lw_cov, views, confidence)
    core = max_return_for_vol(posterior, lw_cov, target_vol)
    risk_cov = (ml_cov if overlay_vol_cov is None else overlay_vol_cov).loc[core.index, core.index]
    scale = overlay_scale(core, risk_cov, target_vol)
    core_vol = _volatility(core.to_numpy(dtype=float), risk_cov.to_numpy(dtype=float))
    return Construction(_shift_to_cash(core, scale, OVERLAY_ASSET), core, prior, posterior, core_vol, scale)


def apply_band(target: pd.Series, current: pd.Series, band: float = REBALANCE_BAND) -> tuple[pd.Series, bool]:
    """Threshold rebalancing: trade to the new target only if the portfolio has strayed far enough.

    Prices move the holdings away from their targets between rebalances, and the
    model proposes a slightly different target every month.  Trading for a small
    gap costs more than it gains, so the portfolio is checked monthly and traded
    only when some asset is more than ``band`` (as a fraction of the portfolio,
    0.05 = five percentage points) away from its new target.  Then it trades fully
    to the target; otherwise the current holdings are kept, with no trade and no
    cost.  A band of 0 trades whenever there is any difference at all.

    Returns the weights to hold afterwards and whether a trade took place.
    """
    if band < 0.0:
        raise ValueError("The band cannot be negative.")
    if set(current.index) != set(target.index):
        raise ValueError("The current and target weights must cover the same assets.")
    gap = (target - current.reindex(target.index)).abs()
    if float(gap.max()) > band:
        return target, True
    return current, False
