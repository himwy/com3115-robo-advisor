"""Tests for covariance estimation, mean-variance optimisation and Black-Litterman."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult

from robo import optimizer
from robo.config import MAX_WEIGHT, REFERENCE_WEIGHTS, RISK_AVERSION, SEED, TICKERS
from robo.optimizer import (
    black_litterman,
    cov_from_vol_and_corr,
    efficient_frontier,
    implied_equilibrium_returns,
    ledoit_wolf_cov,
    max_return_for_vol,
    max_sharpe,
    min_variance,
    portfolio_stats,
    risk_contributions,
    sample_cov,
)

RF = 0.02
TOLERANCE = 1e-9


@pytest.fixture(scope="module")
def market(monthly_rets):
    """Ten years of monthly history turned into annualised inputs, as the advisor would use them."""
    window = monthly_rets.loc["2016":"2025"]
    return {
        "returns": window,
        "mu": window.mean() * 12,
        "cov": ledoit_wolf_cov(window, 12),
    }


def assert_valid_weights(w: pd.Series, hi: float = MAX_WEIGHT, lo: float = 0.0) -> None:
    assert list(w.index) == list(TICKERS)
    assert np.isfinite(w.to_numpy()).all()
    assert abs(w.sum() - 1.0) < 1e-6
    assert (w >= lo - TOLERANCE).all()
    assert (w <= hi + TOLERANCE).all()


def small_universe() -> tuple[pd.Series, pd.DataFrame]:
    """Three assets with positive tangency weights, for closed-form checks."""
    names = ["A", "B", "C"]
    mu = pd.Series([0.07, 0.05, 0.04], index=names)
    cov = pd.DataFrame(
        [[0.04, 0.01, 0.0], [0.01, 0.0225, 0.005], [0.0, 0.005, 0.01]], index=names, columns=names
    )
    return mu, cov


# ------------------------------------------------------------- covariance

def test_sample_cov_is_the_annualised_numpy_covariance(market):
    expected = np.cov(market["returns"].to_numpy().T) * 12
    assert np.allclose(sample_cov(market["returns"], 12).to_numpy(), expected)


def test_ledoit_wolf_is_symmetric_positive_definite_and_better_conditioned_than_sample(monthly_rets):
    short = monthly_rets.iloc[-24:]  # 14 assets, 24 months: a noisy sample matrix
    shrunk = ledoit_wolf_cov(short, 12)
    sample = sample_cov(short, 12)
    assert list(shrunk.index) == list(shrunk.columns) == list(TICKERS)
    assert np.allclose(shrunk, shrunk.T)
    assert np.linalg.eigvalsh(shrunk.to_numpy()).min() > 0
    assert np.linalg.cond(shrunk.to_numpy()) < np.linalg.cond(sample.to_numpy())


def test_ledoit_wolf_keeps_the_scale_of_the_sample_matrix(market):
    shrunk, sample = ledoit_wolf_cov(market["returns"], 12), sample_cov(market["returns"], 12)
    assert np.trace(shrunk) == pytest.approx(np.trace(sample), rel=0.05)


def test_covariance_estimators_refuse_gaps_and_tiny_samples(monthly_rets):
    gappy = monthly_rets.iloc[-12:].copy()
    gappy.iloc[3, 2] = np.nan
    for estimator in (sample_cov, ledoit_wolf_cov):
        with pytest.raises(ValueError, match="missing"):
            estimator(gappy, 12)
        with pytest.raises(ValueError, match="two"):
            estimator(monthly_rets.iloc[:1], 12)


def test_cov_from_vol_and_corr_rebuilds_a_sample_covariance(market):
    sample = sample_cov(market["returns"], 12)
    vol = pd.Series(np.sqrt(np.diag(sample)), index=sample.index)
    corr = market["returns"].corr()
    rebuilt = cov_from_vol_and_corr(vol, corr)
    assert np.allclose(rebuilt, sample)


def test_cov_from_vol_and_corr_repairs_an_impossible_correlation_matrix():
    names = ["A", "B", "C"]
    # These three correlations cannot all hold at once (the matrix has a negative eigenvalue).
    corr = pd.DataFrame([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]], index=names, columns=names)
    assert np.linalg.eigvalsh(corr.to_numpy()).min() < 0
    vol = pd.Series([0.10, 0.20, 0.15], index=names)
    cov = cov_from_vol_and_corr(vol, corr)
    assert np.allclose(cov, cov.T, atol=1e-15)
    assert np.linalg.eigvalsh(cov.to_numpy()).min() > -1e-12
    assert np.allclose(np.sqrt(np.diag(cov)), vol)  # each asset keeps exactly its own volatility


def test_cov_from_vol_and_corr_reorders_and_validates():
    names = ["A", "B"]
    corr = pd.DataFrame([[1, 0.5], [0.5, 1]], index=names, columns=names)
    cov = cov_from_vol_and_corr(pd.Series([0.2, 0.1], index=["B", "A"]), corr)
    assert list(cov.index) == ["B", "A"]
    assert cov.loc["A", "B"] == pytest.approx(0.5 * 0.2 * 0.1)
    with pytest.raises(ValueError, match="non-negative"):
        cov_from_vol_and_corr(pd.Series([0.2, -0.1], index=names), corr)
    with pytest.raises(ValueError, match="same assets"):
        cov_from_vol_and_corr(pd.Series([0.2, 0.1], index=["A", "Z"]), corr)


# ----------------------------------------------------------- statistics

def test_portfolio_stats_on_a_known_two_asset_portfolio():
    names = ["A", "B"]
    mu = pd.Series([0.10, 0.05], index=names)
    cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.01]], index=names, columns=names)
    stats = portfolio_stats(pd.Series([0.5, 0.5], index=names), mu, cov, rf=0.02)
    assert stats["return"] == pytest.approx(0.075)
    assert stats["volatility"] == pytest.approx(np.sqrt(0.0125))
    assert stats["sharpe"] == pytest.approx((0.075 - 0.02) / np.sqrt(0.0125))


def test_portfolio_stats_aligns_inputs_by_ticker(market):
    w = pd.Series(1 / 14, index=TICKERS)
    shuffled = portfolio_stats(w, market["mu"].iloc[::-1], market["cov"].iloc[::-1, ::-1])
    assert shuffled == pytest.approx(portfolio_stats(w, market["mu"], market["cov"]))


def test_diversification_lowers_volatility_below_the_weighted_average(market):
    w = pd.Series(1 / 14, index=TICKERS)
    stats = portfolio_stats(w, market["mu"], market["cov"])
    average_vol = float(np.sqrt(np.diag(market["cov"])) @ w.to_numpy())
    assert stats["volatility"] < average_vol


def test_risk_contributions_sum_to_one(market):
    w = max_sharpe(market["mu"], market["cov"], RF)
    contributions = risk_contributions(w, market["cov"])
    assert contributions.sum() == pytest.approx(1.0)
    assert (contributions[w == 0] == 0).all()


def test_risk_contributions_for_uncorrelated_assets_follow_weight_squared_times_variance():
    names = ["A", "B"]
    cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.01]], index=names, columns=names)
    contributions = risk_contributions(pd.Series([0.5, 0.5], index=names), cov)
    assert contributions["A"] == pytest.approx(0.8)
    assert contributions["B"] == pytest.approx(0.2)


def test_risk_contributions_reject_a_zero_variance_portfolio():
    names = ["A", "B"]
    with pytest.raises(ValueError, match="zero variance"):
        risk_contributions(pd.Series([0.5, 0.5], index=names), pd.DataFrame(np.zeros((2, 2)), names, names))


# ---------------------------------------------------- weights are valid

@pytest.mark.parametrize("hi", [MAX_WEIGHT, 0.2, 1.0])
def test_every_optimiser_returns_valid_weights_on_real_data(market, hi):
    mu, cov, bounds = market["mu"], market["cov"], (0.0, hi)
    assert_valid_weights(min_variance(cov, bounds), hi)
    assert_valid_weights(max_sharpe(mu, cov, RF, bounds), hi)
    for target in (0.02, 0.05, 0.08, 0.12, 0.30):
        assert_valid_weights(max_return_for_vol(mu, cov, target, bounds), hi)
    for point in efficient_frontier(mu, cov, 25, bounds):
        assert_valid_weights(point["weights"], hi)


def test_results_are_deterministic(market):
    mu, cov = market["mu"], market["cov"]
    assert min_variance(cov).equals(min_variance(cov))
    assert max_sharpe(mu, cov, RF).equals(max_sharpe(mu, cov, RF))
    assert max_return_for_vol(mu, cov, 0.07).equals(max_return_for_vol(mu, cov, 0.07))


def test_infeasible_or_invalid_bounds_are_rejected(market):
    cov = market["cov"]
    with pytest.raises(ValueError, match="fully invested"):
        min_variance(cov, (0.0, 0.05))  # 14 x 5% cannot reach 100%
    with pytest.raises(ValueError, match="fully invested"):
        min_variance(cov, (0.1, 1.0))  # 14 x 10% is more than 100%
    with pytest.raises(ValueError, match="long-only"):
        min_variance(cov, (-0.1, 0.5))


def test_inputs_must_match_the_covariance_assets(market):
    mu, cov = market["mu"], market["cov"]
    with pytest.raises(ValueError, match="same assets"):
        max_sharpe(mu.drop("SPY"), cov)
    with pytest.raises(ValueError, match="missing or infinite"):
        max_sharpe(mu.where(mu.index != "SPY", np.nan), cov)
    with pytest.raises(ValueError, match="finite"):
        max_return_for_vol(mu, cov, float("nan"))
    broken = cov.copy()
    broken.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        min_variance(broken)


def test_optimisers_align_expected_returns_to_the_covariance_order(market):
    mu, cov = market["mu"], market["cov"]
    assert np.allclose(max_sharpe(mu.iloc[::-1], cov, RF), max_sharpe(mu, cov, RF), atol=1e-7)


# ------------------------------------------------------- minimum variance

def test_two_asset_minimum_variance_matches_the_closed_form():
    names = ["A", "B"]
    cov = pd.DataFrame([[0.04, 0.006], [0.006, 0.01]], index=names, columns=names)
    expected_a = (0.01 - 0.006) / (0.04 + 0.01 - 2 * 0.006)
    w = min_variance(cov, bounds=(0.0, 1.0))
    assert w["A"] == pytest.approx(expected_a, abs=1e-6)
    assert w["B"] == pytest.approx(1 - expected_a, abs=1e-6)


def test_two_asset_minimum_variance_sits_on_the_boundary_when_the_unconstrained_answer_is_short():
    names = ["A", "B"]
    cov = pd.DataFrame([[0.04, 0.02], [0.02, 0.01]], index=names, columns=names)  # correlation 1
    w = min_variance(cov, bounds=(0.0, 1.0))  # the unconstrained answer would short A
    assert w["A"] == pytest.approx(0.0, abs=1e-6)
    assert w["B"] == pytest.approx(1.0, abs=1e-6)


def test_minimum_variance_has_the_lowest_volatility_of_any_feasible_portfolio(market):
    cov = market["cov"]
    best = portfolio_stats(min_variance(cov), market["mu"], cov)["volatility"]
    rng = np.random.default_rng(SEED)
    draws = rng.dirichlet(np.full(14, 0.5), size=20_000)
    feasible = draws[(draws <= MAX_WEIGHT).all(axis=1)]
    assert len(feasible) > 100
    vols = np.sqrt(np.einsum("ij,jk,ik->i", feasible, cov.to_numpy(), feasible))
    assert vols.min() >= best - 1e-9


def test_minimum_variance_of_independent_assets_weights_by_inverse_variance():
    names = ["A", "B", "C"]
    cov = pd.DataFrame(np.diag([0.04, 0.02, 0.01]), index=names, columns=names)
    w = min_variance(cov, bounds=(0.0, 1.0))
    inverse = 1 / np.array([0.04, 0.02, 0.01])
    assert np.allclose(w, inverse / inverse.sum(), atol=1e-6)


# --------------------------------------------------- max return for vol

def frontier_ends(market) -> tuple[float, float]:
    points = efficient_frontier(market["mu"], market["cov"], 5)
    return points[0]["volatility"], points[-1]["volatility"]


@pytest.mark.parametrize("fraction", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_max_return_for_vol_hits_an_attainable_target(market, fraction):
    low, high = frontier_ends(market)
    target = low + fraction * (high - low)
    w = max_return_for_vol(market["mu"], market["cov"], target)
    assert portfolio_stats(w, market["mu"], market["cov"])["volatility"] == pytest.approx(target, abs=1e-4)


def test_profile_volatility_targets_are_met_on_real_data(market):
    low, high = frontier_ends(market)
    for target in (0.04, 0.07, 0.10):
        assert low < target < high
        w = max_return_for_vol(market["mu"], market["cov"], target)
        assert abs(portfolio_stats(w, market["mu"], market["cov"])["volatility"] - target) < 1e-4


def test_more_risk_budget_never_lowers_the_expected_return(market):
    returns = [
        portfolio_stats(max_return_for_vol(market["mu"], market["cov"], t), market["mu"], market["cov"])["return"]
        for t in np.linspace(0.03, 0.14, 12)
    ]
    assert np.all(np.diff(returns) >= -1e-9)


def test_target_below_the_minimum_variance_volatility_returns_minimum_variance(market):
    low, _ = frontier_ends(market)
    mu, cov = market["mu"], market["cov"]
    for target in (low * 0.5, low, 0.0, -0.05):
        assert np.allclose(max_return_for_vol(mu, cov, target), min_variance(cov), atol=1e-9)


def test_target_above_the_maximum_return_volatility_returns_the_maximum_return_portfolio(market):
    mu, cov = market["mu"], market["cov"]
    w = max_return_for_vol(mu, cov, 1.0)
    best = np.sort(mu.to_numpy())[::-1]
    # With a 35% cap: 35% in each of the two best assets and the last 30% in the third best.
    assert portfolio_stats(w, mu, cov)["return"] == pytest.approx(0.35 * best[0] + 0.35 * best[1] + 0.30 * best[2])
    assert np.allclose(w[mu.nlargest(2).index], 0.35)
    assert w.max() <= MAX_WEIGHT + TOLERANCE


def test_max_return_for_vol_beats_every_random_portfolio_within_the_same_risk_budget(market):
    mu, cov, target = market["mu"], market["cov"], 0.08
    best = portfolio_stats(max_return_for_vol(mu, cov, target), mu, cov)["return"]
    rng = np.random.default_rng(SEED)
    draws = rng.dirichlet(np.full(14, 0.5), size=20_000)
    feasible = draws[(draws <= MAX_WEIGHT).all(axis=1)]
    vols = np.sqrt(np.einsum("ij,jk,ik->i", feasible, cov.to_numpy(), feasible))
    affordable = feasible[vols <= target]
    assert len(affordable) > 50
    assert (affordable @ mu.to_numpy()).max() <= best + 1e-9


# --------------------------------------------------------------- frontier

def test_frontier_is_ordered_and_runs_from_minimum_variance_to_maximum_return(market):
    mu, cov = market["mu"], market["cov"]
    points = efficient_frontier(mu, cov, 40)
    vols = np.array([p["volatility"] for p in points])
    rets = np.array([p["return"] for p in points])
    assert len(points) == 40
    assert np.all(np.diff(vols) >= 0)
    assert np.all(np.diff(rets) >= 0)
    assert vols[0] == pytest.approx(portfolio_stats(min_variance(cov), mu, cov)["volatility"])
    assert rets[-1] == pytest.approx(rets.max())
    assert rets[-1] > rets[0]


def test_frontier_points_report_consistent_statistics(market):
    mu, cov = market["mu"], market["cov"]
    for point in efficient_frontier(mu, cov, 10):
        stats = portfolio_stats(point["weights"], mu, cov)
        assert point["volatility"] == pytest.approx(stats["volatility"])
        assert point["return"] == pytest.approx(stats["return"])


def test_frontier_needs_at_least_two_points(market):
    with pytest.raises(ValueError, match="two points"):
        efficient_frontier(market["mu"], market["cov"], 1)


# ------------------------------------------------------------- max sharpe

def test_max_sharpe_is_at_least_as_good_as_every_frontier_point(market):
    mu, cov = market["mu"], market["cov"]
    best = portfolio_stats(max_sharpe(mu, cov, RF), mu, cov, RF)["sharpe"]
    for point in efficient_frontier(mu, cov, 60):
        assert (point["return"] - RF) / point["volatility"] <= best + 1e-6


def test_max_sharpe_matches_the_closed_form_tangency_portfolio():
    mu, cov = small_universe()
    raw = np.linalg.solve(cov.to_numpy(), (mu - 0.01).to_numpy())  # C^-1 (mu - rf)
    expected = raw / raw.sum()
    assert (expected > 0).all()  # no bound is active, so the unconstrained answer is the answer
    w = max_sharpe(mu, cov, rf=0.01, bounds=(0.0, 1.0))
    assert np.allclose(w, expected, atol=1e-5)


def test_max_sharpe_respects_the_weight_cap_when_it_binds(market):
    w = max_sharpe(market["mu"], market["cov"], RF, bounds=(0.0, 0.15))
    assert w.max() <= 0.15 + TOLERANCE
    assert (w > 1e-6).sum() >= 7  # at least 7 holdings are needed to reach 100% under a 15% cap


def test_max_sharpe_falls_back_to_minimum_variance_when_nothing_beats_cash(market):
    cov = market["cov"]
    mu = pd.Series(0.01, index=cov.index)
    assert np.allclose(max_sharpe(mu, cov, rf=0.03), min_variance(cov), atol=1e-9)


def test_max_sharpe_falls_back_when_the_cap_forces_the_return_below_cash(market):
    cov = market["cov"]
    mu = pd.Series(0.0, index=cov.index)
    mu["SPY"] = 0.10  # beats cash, but a 35% cap leaves the rest at zero: 0.035 < 0.05
    assert np.allclose(max_sharpe(mu, cov, rf=0.05), min_variance(cov), atol=1e-9)


# --------------------------------------------------------- solver failure

def replace_solver_calls(monkeypatch: pytest.MonkeyPatch, numbered: range, fake) -> None:
    """Swap SLSQP for ``fake`` on the numbered calls (counting from zero) and run it normally otherwise."""
    real, counter = optimizer.minimize, itertools.count()

    def patched(*args, **kwargs):
        return fake(*args, **kwargs) if next(counter) in numbered else real(*args, **kwargs)

    monkeypatch.setattr(optimizer, "minimize", patched)


def solver_reports_failure(fun, x0, **kwargs) -> OptimizeResult:
    return OptimizeResult(x=np.full_like(x0, np.nan), success=False, message="forced failure")


def solver_stalls_at_the_start(fun, x0, **kwargs) -> OptimizeResult:
    return OptimizeResult(x=x0, success=True, message="claims success without moving")


RETRIES = len(optimizer._SOLVER_TOLERANCES)  # each optimisation is attempted once per tolerance


def test_min_variance_falls_back_to_equal_weight_and_warns(market, monkeypatch):
    replace_solver_calls(monkeypatch, range(RETRIES), solver_reports_failure)
    with pytest.warns(RuntimeWarning, match="min_variance"):
        w = min_variance(market["cov"])
    assert np.allclose(w, 1 / 14)


def test_max_sharpe_falls_back_to_minimum_variance_and_warns(market, monkeypatch):
    expected = min_variance(market["cov"])
    # The Sharpe solve fails on every attempt; the minimum-variance solve that follows runs normally.
    replace_solver_calls(monkeypatch, range(RETRIES), solver_reports_failure)
    with pytest.warns(RuntimeWarning, match="max_sharpe"):
        w = max_sharpe(market["mu"], market["cov"], RF)
    assert np.allclose(w, expected, atol=1e-9)
    assert_valid_weights(w)


def test_max_return_for_vol_falls_back_to_minimum_variance_and_warns(market, monkeypatch):
    expected = min_variance(market["cov"])
    # Call 0 is the minimum-variance solve; the calls after it are the attempts at the target.
    replace_solver_calls(monkeypatch, range(1, 1 + RETRIES), solver_reports_failure)
    with pytest.warns(RuntimeWarning, match="max_return_for_vol"):
        w = max_return_for_vol(market["mu"], market["cov"], 0.08)
    assert np.allclose(w, expected, atol=1e-9)


def test_a_solver_that_reports_success_but_misses_the_target_is_not_trusted(market, monkeypatch):
    mu, cov, target = market["mu"], market["cov"], 0.08
    equal_weight_vol = portfolio_stats(pd.Series(1 / 14, index=TICKERS), mu, cov)["volatility"]
    assert abs(equal_weight_vol - target) > 1e-3  # the stalled answer really is off target
    replace_solver_calls(monkeypatch, range(1, 1 + RETRIES), solver_stalls_at_the_start)
    with pytest.warns(RuntimeWarning, match="max_return_for_vol"):
        w = max_return_for_vol(mu, cov, target)
    assert np.allclose(w, min_variance(cov), atol=1e-9)


def test_no_warnings_in_normal_operation(market):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        efficient_frontier(market["mu"], market["cov"], 40)
        max_sharpe(market["mu"], market["cov"], RF)


# ----------------------------------------------------------- Black-Litterman

def reference_weights() -> pd.Series:
    return pd.Series(REFERENCE_WEIGHTS)[list(TICKERS)]


def test_reverse_optimisation_recovers_the_reference_weights(market):
    cov = market["cov"]
    w_ref = reference_weights()
    pi = implied_equilibrium_returns(cov, w_ref, RISK_AVERSION)
    assert np.allclose(pi, RISK_AVERSION * (cov @ w_ref))
    # The unconstrained mean-variance solution (delta C)^-1 pi is the reference portfolio again.
    recovered = np.linalg.solve(RISK_AVERSION * cov.to_numpy(), pi.to_numpy())
    assert np.allclose(recovered, w_ref.to_numpy(), atol=1e-10)


def test_implied_returns_are_higher_for_assets_that_carry_more_market_risk(market):
    pi = implied_equilibrium_returns(market["cov"], reference_weights(), RISK_AVERSION)
    assert pi["SPY"] > pi["SHY"]
    assert pi["EEM"] > pi["AGG"]


def test_implied_returns_need_matching_assets(market):
    with pytest.raises(ValueError, match="same assets"):
        implied_equilibrium_returns(market["cov"], reference_weights().drop("SPY"), RISK_AVERSION)


@pytest.fixture(scope="module")
def bl_inputs(market):
    cov = market["cov"]
    pi = implied_equilibrium_returns(cov, reference_weights(), RISK_AVERSION)
    views = market["mu"] - RF
    return pi, cov, views


def test_black_litterman_with_zero_confidence_returns_the_prior(bl_inputs):
    pi, cov, views = bl_inputs
    assert np.array_equal(black_litterman(pi, cov, views, 0.0).to_numpy(), pi.to_numpy())


def test_black_litterman_with_full_confidence_approaches_the_views(bl_inputs):
    pi, cov, views = bl_inputs
    posterior = black_litterman(pi, cov, views, 1.0)
    assert np.abs(posterior - views).max() < 0.01 * np.abs(views - pi).max()


def test_black_litterman_caps_confidence_at_0_999(bl_inputs):
    pi, cov, views = bl_inputs
    assert np.allclose(black_litterman(pi, cov, views, 1.0), black_litterman(pi, cov, views, 0.999))


def test_black_litterman_lies_between_prior_and_views_for_a_diagonal_covariance():
    names = list("ABCD")
    cov = pd.DataFrame(np.diag([0.04, 0.02, 0.09, 0.01]), index=names, columns=names)
    prior = pd.Series([0.03, 0.05, 0.02, 0.01], index=names)
    views = pd.Series([0.08, 0.01, 0.02, -0.02], index=names)  # above, below, equal to, below the prior
    for confidence in (0.1, 0.25, 0.5, 0.9):
        posterior = black_litterman(prior, cov, views, confidence)
        low, high = np.minimum(prior, views), np.maximum(prior, views)
        assert ((posterior >= low - 1e-12) & (posterior <= high + 1e-12)).all()
        # With no correlation, confidence is exactly the share of the way from prior to view.
        assert np.allclose(posterior, prior + confidence * (views - prior))


def test_black_litterman_moves_further_toward_the_views_as_confidence_rises(bl_inputs):
    pi, cov, views = bl_inputs
    gaps = [np.linalg.norm(black_litterman(pi, cov, views, c) - views) for c in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert np.all(np.diff(gaps) < 0)


def test_black_litterman_solve_form_equals_the_textbook_formula(bl_inputs):
    pi, cov, views = bl_inputs
    confidence, tau = 0.4, 0.05
    sigma = cov.to_numpy()
    omega = np.diag((1 - confidence) / confidence * tau * np.diag(sigma))
    prior_precision, view_precision = np.linalg.inv(tau * sigma), np.linalg.inv(omega)
    textbook = np.linalg.inv(prior_precision + view_precision) @ (
        prior_precision @ pi.to_numpy() + view_precision @ views.to_numpy()
    )
    assert np.allclose(black_litterman(pi, cov, views, confidence, tau), textbook, atol=1e-10)


def test_black_litterman_validates_its_inputs(bl_inputs):
    pi, cov, views = bl_inputs
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match="between 0 and 1"):
            black_litterman(pi, cov, views, bad)
    with pytest.raises(ValueError, match="Tau"):
        black_litterman(pi, cov, views, 0.5, tau=0.0)
    with pytest.raises(ValueError, match="same assets"):
        black_litterman(pi, cov, views.drop("SPY"), 0.5)


def test_black_litterman_posterior_feeds_the_optimiser(bl_inputs, market):
    pi, cov, views = bl_inputs
    posterior = black_litterman(pi, cov, views, 0.25) + RF
    w = max_return_for_vol(posterior, cov, 0.10)
    assert_valid_weights(w)
    assert portfolio_stats(w, posterior, cov)["volatility"] == pytest.approx(0.10, abs=1e-4)
