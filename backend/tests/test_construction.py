"""Tests for robo.construction: the strategic core, the risk overlay and the rebalancing band.

The invariants are checked on a grid of risk budgets and volatility forecasts built
from the real price snapshot (a Ledoit-Wolf covariance, and forecast covariances
that are calmer or wilder than history), so both the "forecast within budget" and
the "forecast above budget" branches are exercised.  The overlay arithmetic and the
band are also checked on tiny matrices whose answers can be worked out by hand.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from robo import construction as cn
from robo.config import MAX_WEIGHT, OVERLAY_ASSET, REBALANCE_BAND, REFERENCE_WEIGHTS, RISK_AVERSION, TICKERS
from robo.data import daily_returns
from robo.optimizer import cov_from_vol_and_corr, ledoit_wolf_cov, max_return_for_vol

TARGETS = [0.04, 0.07, 0.10, 0.13, 0.16]
VOL_MULTIPLIERS = [0.5, 1.0, 1.6, 2.5]            # forecast volatility relative to the trailing estimate
GRID = [(target, multiplier) for target in TARGETS for multiplier in VOL_MULTIPLIERS]
SHY = OVERLAY_ASSET


# ------------------------------------------------------------------ fixtures and helpers

@pytest.fixture(scope="module")
def lw(prices) -> pd.DataFrame:
    """Ledoit-Wolf covariance of three years of daily returns to mid-2018."""
    window = daily_returns(prices.loc[:"2018-06-29"]).tail(756)
    return ledoit_wolf_cov(window, 252)


@pytest.fixture(scope="module")
def views(lw) -> pd.Series:
    """Noisy annualised return views, fixed by a seed, of the size a monthly forecast gives."""
    rng = np.random.default_rng(11)
    return pd.Series(rng.normal(0.0, 0.06, len(lw)), index=lw.index)


def forecast_cov(lw: pd.DataFrame, multiplier: float, seed: int = 5) -> pd.DataFrame:
    """Forecast covariance: each asset's volatility is the trailing one times a random factor around ``multiplier``."""
    rng = np.random.default_rng(seed)
    sd = np.sqrt(np.diag(lw))
    correlation = pd.DataFrame(lw.to_numpy() / np.outer(sd, sd), index=lw.index, columns=lw.columns)
    vols = pd.Series(sd * multiplier * rng.uniform(0.85, 1.15, len(sd)), index=lw.index)
    return cov_from_vol_and_corr(vols, correlation)


def volatility(w: pd.Series, cov: pd.DataFrame) -> float:
    return float(np.sqrt(w @ cov @ w))


def tiny_cov(variances: list[float]) -> pd.DataFrame:
    """Uncorrelated three-asset covariance on A, B and the overlay asset (named SHY)."""
    return pd.DataFrame(np.diag(variances), index=["A", "B", SHY], columns=["A", "B", SHY])


# ------------------------------------------------------------------ the construction

@pytest.mark.parametrize("target,multiplier", GRID)
def test_weights_are_valid_and_the_cap_binds_the_core_but_not_the_overlay(lw, views, target, multiplier):
    built = cn.harbour_construction(lw, forecast_cov(lw, multiplier), views, 0.25, target)
    for w in (built.weights, built.core):
        assert list(w.index) == list(TICKERS)
        assert np.isfinite(w.to_numpy()).all() and (w >= -1e-12).all()
        assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert (built.core <= MAX_WEIGHT + 1e-9).all()
    assert (built.weights.drop(SHY) <= MAX_WEIGHT + 1e-9).all()      # only the overlay asset may pass the cap


@pytest.mark.parametrize("target,multiplier", GRID)
def test_scale_is_in_the_unit_interval_and_is_one_exactly_when_the_forecast_fits_the_budget(lw, views, target, multiplier):
    built = cn.harbour_construction(lw, forecast_cov(lw, multiplier), views, 0.25, target)
    assert 0.0 < built.scale <= 1.0
    if built.core_forecast_vol <= target:
        assert built.scale == 1.0
        pd.testing.assert_series_equal(built.weights, built.core, rtol=0, atol=0)    # no overlay: weights == core
    else:
        assert built.scale < 1.0


def test_the_grid_covers_both_the_untouched_and_the_de_risked_branch(lw, views):
    scales = [cn.harbour_construction(lw, forecast_cov(lw, m), views, 0.25, t).scale for t, m in GRID]
    assert min(scales) < 0.5 and scales.count(1.0) >= 3


@pytest.mark.parametrize("target,multiplier", GRID)
def test_when_the_overlay_acts_the_forecast_volatility_of_the_result_is_the_budget(lw, views, target, multiplier):
    ml = forecast_cov(lw, multiplier)
    built = cn.harbour_construction(lw, ml, views, 0.25, target)
    if built.scale < 1.0:
        assert volatility(built.weights, ml) <= target + 1e-6
        assert volatility(built.weights, ml) == pytest.approx(target, abs=1e-9)    # the ceiling is met, not undershot
    else:
        assert volatility(built.weights, ml) <= target + 1e-12


@pytest.mark.parametrize("target,multiplier", GRID)
def test_the_overlay_moves_exactly_the_removed_share_into_the_overlay_asset(lw, views, target, multiplier):
    built = cn.harbour_construction(lw, forecast_cov(lw, multiplier), views, 0.25, target)
    k = built.scale
    rise = built.weights[SHY] - built.core[SHY]
    assert rise == pytest.approx((1.0 - k) * (1.0 - built.core[SHY]), abs=1e-12)
    others = [t for t in TICKERS if t != SHY]
    np.testing.assert_allclose(built.weights[others].to_numpy(), k * built.core[others].to_numpy(), atol=1e-12)


def test_the_core_prior_and_posterior_ignore_the_volatility_forecast(lw, views):
    calm = cn.harbour_construction(lw, forecast_cov(lw, 0.6, seed=1), views, 0.25, 0.10)
    wild = cn.harbour_construction(lw, forecast_cov(lw, 2.4, seed=2), views, 0.25, 0.10)
    for field in ("core", "prior", "posterior"):
        pd.testing.assert_series_equal(getattr(calm, field), getattr(wild, field), rtol=0, atol=0)
    assert calm.scale > wild.scale and calm.core_forecast_vol < wild.core_forecast_vol


def test_the_core_is_the_best_portfolio_inside_the_budget_on_the_ledoit_wolf_covariance(lw, views):
    built = cn.harbour_construction(lw, forecast_cov(lw, 1.0), views, 0.25, 0.10)
    assert volatility(built.core, lw) <= 0.10 + 1e-4
    direct = max_return_for_vol(built.posterior, lw, 0.10)
    pd.testing.assert_series_equal(built.core, direct, rtol=0, atol=1e-12)


def test_the_prior_is_the_reverse_optimised_reference_portfolio(lw, views):
    built = cn.harbour_construction(lw, forecast_cov(lw, 1.0), views, 0.25, 0.10)
    reference = pd.Series(REFERENCE_WEIGHTS).reindex(lw.index)
    expected = RISK_AVERSION * (lw @ reference)
    np.testing.assert_allclose(built.prior.to_numpy(), expected.to_numpy(), rtol=1e-12)


def test_zero_confidence_ignores_the_views_and_confidence_tilts_the_posterior_towards_them(lw, views):
    ml = forecast_cov(lw, 1.0)
    none = cn.harbour_construction(lw, ml, views, 0.0, 0.10)
    some = cn.harbour_construction(lw, ml, views, 0.25, 0.10)
    most = cn.harbour_construction(lw, ml, views, 1.0, 0.10)
    pd.testing.assert_series_equal(none.posterior, none.prior, rtol=0, atol=0, check_names=False)
    pull = {name: float((x.posterior - x.prior).abs().sum()) for name, x in (("some", some), ("most", most))}
    assert 0.0 < pull["some"] < pull["most"]
    other_views = cn.harbour_construction(lw, ml, -views, 0.0, 0.10)
    pd.testing.assert_series_equal(none.core, other_views.core, rtol=0, atol=1e-12)      # views are inert at confidence 0
    assert (some.core - none.core).abs().max() > 1e-3                                    # and matter otherwise


def test_a_wilder_forecast_never_keeps_more_of_the_core(lw, views):
    scales = [cn.harbour_construction(lw, forecast_cov(lw, m, seed=3), views, 0.25, 0.10).scale
              for m in (0.5, 0.9, 1.3, 1.8, 2.5, 4.0)]
    assert all(a >= b for a, b in zip(scales, scales[1:])) and scales[0] > scales[-1]


def test_an_overlay_covariance_replaces_the_ml_covariance_for_the_overlay_only(lw, views):
    ml, other = forecast_cov(lw, 1.7, seed=1), forecast_cov(lw, 0.8, seed=2)
    default = cn.harbour_construction(lw, ml, views, 0.25, 0.10)
    same = cn.harbour_construction(lw, other, views, 0.25, 0.10, overlay_vol_cov=ml)
    swapped = cn.harbour_construction(lw, ml, views, 0.25, 0.10, overlay_vol_cov=other)
    pd.testing.assert_series_equal(default.weights, same.weights, rtol=0, atol=0)
    assert default.scale == same.scale and default.core_forecast_vol == same.core_forecast_vol
    assert swapped.scale > default.scale and swapped.core_forecast_vol == pytest.approx(volatility(swapped.core, other))
    pd.testing.assert_series_equal(swapped.core, default.core, rtol=0, atol=0)


def test_core_forecast_vol_is_the_forecast_volatility_of_the_core(lw, views):
    ml = forecast_cov(lw, 1.4)
    built = cn.harbour_construction(lw, ml, views, 0.25, 0.10)
    assert built.core_forecast_vol == pytest.approx(volatility(built.core, ml), rel=1e-12)


def test_the_construction_is_deterministic_and_immutable(lw, views):
    ml = forecast_cov(lw, 1.5)
    first = cn.harbour_construction(lw, ml, views, 0.25, 0.10)
    second = cn.harbour_construction(lw, ml, views, 0.25, 0.10)
    pd.testing.assert_series_equal(first.weights, second.weights, rtol=0, atol=0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.scale = 0.5


def test_inputs_are_not_modified(lw, views):
    ml = forecast_cov(lw, 1.5)
    before = (lw.copy(), ml.copy(), views.copy())
    cn.harbour_construction(lw, ml, views, 0.25, 0.10)
    for original, after in zip(before, (lw, ml, views)):
        pd.testing.assert_index_equal(original.index, after.index)
        np.testing.assert_array_equal(np.asarray(original), np.asarray(after))


@pytest.mark.parametrize("target", [0.0, -0.05, np.nan, np.inf])
def test_the_volatility_budget_must_be_positive_and_finite(lw, views, target):
    with pytest.raises(ValueError, match="target volatility"):
        cn.harbour_construction(lw, lw, views, 0.25, target)


def test_the_overlay_asset_must_be_in_the_universe(lw, views):
    smaller = lw.drop(index=SHY, columns=SHY)
    with pytest.raises(ValueError, match="overlay asset"):
        cn.harbour_construction(smaller, smaller, views.drop(SHY), 0.25, 0.10)


# ------------------------------------------------------------------ the overlay scale on small matrices

def test_with_a_riskless_overlay_asset_the_scale_is_the_simple_ratio_of_budget_to_core_volatility():
    cov = tiny_cov([0.04, 0.09, 0.0])
    core = pd.Series([0.5, 0.5, 0.0], index=cov.index)
    core_vol = np.sqrt(0.25 * 0.04 + 0.25 * 0.09)
    assert cn.overlay_scale(core, cov, 0.09) == pytest.approx(0.09 / core_vol, rel=1e-12)


def test_a_risky_overlay_asset_needs_a_slightly_smaller_scale_than_the_simple_ratio():
    cov = tiny_cov([0.04, 0.04, 0.0001])                  # the overlay asset has 1% volatility
    core = pd.Series([0.5, 0.5, 0.0], index=cov.index)
    k = cn.overlay_scale(core, cov, 0.10)
    # Blend variance is 0.0001 - 0.0002 k + 0.0201 k^2; the budget is 0.01.
    roots = np.roots([0.0201, -0.0002, 0.0001 - 0.01])
    assert k == pytest.approx(roots.max(), rel=1e-12)
    blend = k * core + (1 - k) * pd.Series([0.0, 0.0, 1.0], index=cov.index)
    assert volatility(blend, cov) == pytest.approx(0.10, abs=1e-12)
    assert k < 0.10 / np.sqrt(0.02)                       # below the shortcut, which ignores the overlay asset's risk


def test_the_scale_is_one_when_the_core_already_fits_the_budget_and_never_levers_up():
    cov = tiny_cov([0.04, 0.04, 0.0001])
    core = pd.Series([0.5, 0.5, 0.0], index=cov.index)
    assert cn.overlay_scale(core, cov, 0.15) == 1.0       # core volatility is 14.1%
    assert cn.overlay_scale(core, cov, 0.50) == 1.0


def test_if_the_overlay_asset_alone_exceeds_the_budget_the_scale_falls_back_to_the_simple_ratio():
    cov = tiny_cov([0.04, 0.04, 0.0004])                  # overlay asset volatility 2%
    core = pd.Series([0.5, 0.5, 0.0], index=cov.index)
    k = cn.overlay_scale(core, cov, 0.01)                 # no blend can reach 1%
    assert k == pytest.approx(0.01 / np.sqrt(0.02), rel=1e-12) and 0.0 < k < 1.0


# ------------------------------------------------------------------ the rebalancing band

def weights(*values: float, names: tuple[str, ...] = ("A", "B", "C", "D")) -> pd.Series:
    return pd.Series(values, index=list(names))


def test_the_default_band_is_five_percentage_points():
    assert REBALANCE_BAND == 0.05
    target = weights(0.25, 0.25, 0.25, 0.25)
    assert cn.apply_band(target, weights(0.299, 0.201, 0.25, 0.25))[1] is False      # 4.9 points
    assert cn.apply_band(target, weights(0.301, 0.199, 0.25, 0.25))[1] is True       # 5.1 points


def test_no_trade_inside_the_band_and_the_drifted_weights_come_back_unchanged():
    target = weights(0.25, 0.25, 0.25, 0.25)
    drifted = weights(0.28, 0.22, 0.26, 0.24)
    held, traded = cn.apply_band(target, drifted)
    assert traded is False
    assert held is drifted
    pd.testing.assert_series_equal(held, weights(0.28, 0.22, 0.26, 0.24), rtol=0, atol=0)


def test_trade_to_the_new_target_when_any_asset_is_outside_the_band():
    target = weights(0.40, 0.30, 0.20, 0.10)
    drifted = weights(0.33, 0.30, 0.22, 0.15)             # the first asset is 7 points under target
    held, traded = cn.apply_band(target, drifted)
    assert traded is True
    assert held is target                                  # a full trade to the target, not just to the band edge


def test_a_single_asset_outside_the_band_triggers_the_whole_trade():
    target = weights(0.25, 0.25, 0.25, 0.25)
    held, traded = cn.apply_band(target, weights(0.24, 0.24, 0.24, 0.28))            # the largest gap is 3 points
    assert traded is False
    held, traded = cn.apply_band(target, weights(0.19, 0.27, 0.27, 0.27))            # one asset is 6 points off
    assert traded is True and held is target


def test_the_gap_is_measured_in_either_direction():
    target = weights(0.25, 0.25, 0.25, 0.25)
    assert cn.apply_band(target, weights(0.32, 0.23, 0.23, 0.22))[1] is True      # 7 points over target
    assert cn.apply_band(target, weights(0.18, 0.27, 0.27, 0.28))[1] is True      # 7 points under target


def test_a_wider_band_trades_less_and_a_zero_band_trades_on_any_difference():
    target = weights(0.25, 0.25, 0.25, 0.25)
    drifted = weights(0.31, 0.22, 0.24, 0.23)             # largest gap: 6 points
    assert cn.apply_band(target, drifted, band=0.05)[1] is True
    assert cn.apply_band(target, drifted, band=0.10)[1] is False
    assert cn.apply_band(target, weights(0.2501, 0.2499, 0.25, 0.25), band=0.0)[1] is True
    assert cn.apply_band(target, target.copy(), band=0.0)[1] is False             # nothing to trade


def test_asset_order_does_not_matter_but_the_asset_sets_must_match():
    target = weights(0.40, 0.30, 0.20, 0.10)
    reordered = weights(0.10, 0.20, 0.30, 0.40, names=("D", "C", "B", "A"))        # identical holdings
    held, traded = cn.apply_band(target, reordered)
    assert traded is False
    with pytest.raises(ValueError, match="same assets"):
        cn.apply_band(target, weights(0.5, 0.5, names=("A", "B")))


def test_a_negative_band_is_rejected():
    with pytest.raises(ValueError, match="band"):
        cn.apply_band(weights(0.5, 0.5, names=("A", "B")), weights(0.5, 0.5, names=("A", "B")), band=-0.01)


def test_apply_band_does_not_modify_its_inputs():
    target, drifted = weights(0.40, 0.30, 0.20, 0.10), weights(0.30, 0.30, 0.25, 0.15)
    before = target.copy(), drifted.copy()
    cn.apply_band(target, drifted)
    pd.testing.assert_series_equal(target, before[0])
    pd.testing.assert_series_equal(drifted, before[1])
