"""Tests for the advisor service: portfolio recommendations, market overview and the audit log.

The portfolio tests run on the committed market-data snapshot. The first one pays
for fitting the machine-learning models (about ten seconds); the fitted state is
then cached, which is itself one of the things tested. A few tests replace the
volatility forecast with a calm or a stormy one, so that both branches of the
risk overlay are checked whatever the market looks like on the snapshot date.
"""
from __future__ import annotations

import dataclasses
import json
import math
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from robo import advisor
from robo.config import (
    BL_TAU,
    CACHE_DIR,
    COV_LOOKBACK_DAYS,
    MAX_WEIGHT,
    MODEL_VERSION,
    MONTHS,
    OVERLAY_ASSET,
    PROJECTION_YEARS,
    REBALANCE_BAND,
    RISK_AVERSION,
    TICKERS,
    TRADING_DAYS,
    VIEW_CONFIDENCE,
)
from robo.construction import Construction, equilibrium_prior, harbour_construction, skill_scaled_views
from robo.optimizer import ledoit_wolf_cov, portfolio_stats
from robo.risk_profile import PROFILES, QUESTIONS, score_answers

LEVELS = [profile["level"] for profile in PROFILES]
TARGET_BY_LEVEL = {profile["level"]: profile["target_vol"] for profile in PROFILES}
ADVICE_KEYS = {
    "event", "advice_id", "profile_id", "timestamp_utc", "level", "target_vol", "amount", "view_confidence",
    "method_default", "weights", "overlay_scale", "model_version", "data_asof",
}
PROFILE_KEYS = {"event", "profile_id", "timestamp_utc", "answers", "result"}
OVERLAY_KEYS = {"core_forecast_vol", "scale", "applied", "into", "explanation"}


@pytest.fixture(autouse=True)
def audit_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send audit records to a temporary file so that tests never touch the real log."""
    path = tmp_path / "advice_log.jsonl"
    monkeypatch.setattr(advisor, "AUDIT_LOG_PATH", path)
    return path


@pytest.fixture
def restore_cache():
    """Put the advisor's cache back as it was, for tests that deliberately disturb it."""
    before = (advisor._CACHE.snapshot, advisor._CACHE.state)
    yield
    advisor._CACHE.snapshot, advisor._CACHE.state = before


@pytest.fixture(scope="module")
def balanced() -> dict:
    """A Balanced portfolio of 250,000, shared by the tests that only inspect it."""
    return advisor.build_portfolio(level=3, amount=250_000)


@pytest.fixture(scope="module")
def state() -> advisor._ModelState:
    """The fitted market state behind every portfolio."""
    return advisor._state()


def _series(portfolio: dict, field: str) -> pd.Series:
    """One holding field as a Series in universe order."""
    return pd.Series({h["ticker"]: h[field] for h in portfolio["holdings"]})[list(TICKERS)]


def _with_skill(monkeypatch: pytest.MonkeyPatch, state: advisor._ModelState, ic: float) -> None:
    """Make the advisor believe the selected return model has the given demonstrated skill (mean rank IC)."""
    monkeypatch.setattr(advisor, "_state", lambda: dataclasses.replace(state, view_ic=ic))


def _skilled_views(state: advisor._ModelState) -> pd.Series:
    """The views the advisor must feed to Black-Litterman: the prior tilted in proportion to skill."""
    return skill_scaled_views(
        equilibrium_prior(state.lw_cov), state.forecast["views"] / MONTHS, state.forecast["vol"], state.view_ic
    )


def _with_forecast_covariance(monkeypatch: pytest.MonkeyPatch, state: advisor._ModelState, factor: float) -> None:
    """Make the advisor believe the machine-learning covariance is ``factor`` times the Ledoit-Wolf one.

    Below 1 the forecast says markets will be calm; above 1 it says they will be stormy. The
    stormy factor is kept modest so that even the calm short-term Treasury ETF stays inside
    the smallest budget (4% a year), which is the case the overlay is designed for.
    """
    ml_cov = state.lw_cov * factor
    forecast = {**state.forecast, "vol": pd.Series(np.sqrt(np.diag(ml_cov)), index=ml_cov.index)}
    monkeypatch.setattr(advisor, "_state", lambda: dataclasses.replace(state, forecast=forecast, ml_cov=ml_cov))


# --------------------------------------------------------------------------
# Portfolio invariants
# --------------------------------------------------------------------------

def test_weights_are_valid_and_the_holdings_list_every_asset(balanced):
    weights = [h["weight"] for h in balanced["holdings"]]
    assert sum(weights) == pytest.approx(1.0, abs=1e-9)
    assert all(w >= 0.0 for w in weights)
    assert sorted(h["ticker"] for h in balanced["holdings"]) == sorted(TICKERS)
    assert weights == sorted(weights, reverse=True)


def test_the_core_respects_the_concentration_cap_and_only_the_overlay_asset_may_exceed_it(balanced):
    assert sum(h["core_weight"] for h in balanced["holdings"]) == pytest.approx(1.0, abs=1e-9)
    assert all(0.0 <= h["core_weight"] <= MAX_WEIGHT + 1e-9 for h in balanced["holdings"])
    for holding in balanced["holdings"]:
        if holding["ticker"] != OVERLAY_ASSET:
            assert holding["weight"] <= MAX_WEIGHT + 1e-9


def test_holding_amounts_follow_the_weights(balanced):
    amounts = [h["amount"] for h in balanced["holdings"]]
    assert sum(amounts) == pytest.approx(250_000, abs=1.0)
    for holding in balanced["holdings"]:
        assert holding["amount"] == pytest.approx(holding["weight"] * 250_000, abs=0.01)


def test_by_class_adds_up_and_matches_the_holdings(balanced):
    assert sum(c["weight"] for c in balanced["by_class"]) == pytest.approx(1.0, abs=1e-9)
    weights = [c["weight"] for c in balanced["by_class"]]
    assert weights == sorted(weights, reverse=True)
    equity = sum(h["weight"] for h in balanced["holdings"] if h["asset_class"] == "Equity")
    assert {c["asset_class"]: c["weight"] for c in balanced["by_class"]}["Equity"] == pytest.approx(equity, abs=1e-9)


def test_risk_contributions_add_up_to_one(balanced):
    assert sum(h["risk_contribution"] for h in balanced["holdings"]) == pytest.approx(1.0, abs=1e-4)


def test_risk_contributions_are_measured_on_the_final_weights_with_the_forecast_covariance(balanced, state):
    weights = _series(balanced, "weight")
    cov = state.ml_cov.to_numpy()
    expected = weights.to_numpy() * (cov @ weights.to_numpy()) / (weights.to_numpy() @ cov @ weights.to_numpy())
    assert np.allclose(_series(balanced, "risk_contribution").to_numpy(), expected, atol=1e-5)


@pytest.mark.parametrize("level", LEVELS)
def test_forecast_volatility_never_exceeds_the_budget(level):
    portfolio = advisor.build_portfolio(level=level)
    overlay = portfolio["overlay"]
    assert portfolio["level"] == level
    assert portfolio["target_vol"] == TARGET_BY_LEVEL[level]
    assert portfolio["volatility"] <= portfolio["target_vol"] + 1e-4
    if overlay["applied"]:
        assert portfolio["volatility"] == pytest.approx(portfolio["target_vol"], abs=1e-4)
    else:
        assert portfolio["volatility"] == pytest.approx(overlay["core_forecast_vol"], abs=1e-5)


def test_higher_levels_have_a_core_with_more_return_and_more_strategic_risk():
    portfolios = [advisor.build_portfolio(level=level) for level in LEVELS]
    core_returns = [
        sum(h["core_weight"] * h["posterior_return"] for h in portfolio["holdings"]) for portfolio in portfolios
    ]
    assert core_returns == sorted(core_returns)
    assert [p["target_vol"] for p in portfolios] == sorted(p["target_vol"] for p in portfolios)


def test_summary_statistics_are_consistent(balanced):
    weighted_return = sum(h["weight"] * h["posterior_return"] for h in balanced["holdings"])
    assert balanced["expected_return"] == pytest.approx(weighted_return, abs=1e-5)
    expected_sharpe = (balanced["expected_return"] - balanced["risk_free"]) / balanced["volatility"]
    assert balanced["sharpe"] == pytest.approx(expected_sharpe, abs=1e-4)
    assert 0.0 < balanced["risk_free"] < 0.15


def test_volatility_is_the_forecast_volatility_of_the_final_weights(balanced, state):
    stats = portfolio_stats(_series(balanced, "weight"), _series(balanced, "posterior_return"), state.ml_cov)
    assert balanced["volatility"] == pytest.approx(stats["volatility"], abs=1e-5)


def test_the_strategic_core_lies_on_the_efficient_frontier(balanced, state):
    stats = portfolio_stats(_series(balanced, "core_weight"), _series(balanced, "posterior_return"), state.lw_cov)
    volatilities = [p["volatility"] for p in balanced["frontier"]]
    returns = [p["return"] for p in balanced["frontier"]]
    assert stats["return"] == pytest.approx(np.interp(stats["volatility"], volatilities, returns), abs=2e-3)


def test_frontier_runs_from_safest_to_riskiest_with_rising_return(balanced):
    frontier = balanced["frontier"]
    assert 30 <= len(frontier) <= 40
    volatilities = [p["volatility"] for p in frontier]
    returns = [p["return"] for p in frontier]
    assert volatilities == sorted(volatilities)
    assert returns == sorted(returns)
    assert volatilities[0] < volatilities[-1]


def test_profile_points_show_the_strategic_core_of_each_profile(balanced):
    points = balanced["profile_points"]
    assert [p["level"] for p in points] == LEVELS
    assert [p["name"] for p in points] == [profile["name"] for profile in PROFILES]
    assert [p["volatility"] for p in points] == sorted(p["volatility"] for p in points)
    assert [p["return"] for p in points] == sorted(p["return"] for p in points)
    assert points[2]["volatility"] == pytest.approx(TARGET_BY_LEVEL[3], abs=1e-4)


def test_asset_points_use_the_ledoit_wolf_volatility_and_posterior_return(balanced, state):
    points = {p["ticker"]: p for p in balanced["asset_points"]}
    assert list(points) == list(TICKERS)
    lw_vol = pd.Series(np.sqrt(np.diag(state.lw_cov)), index=state.lw_cov.index)
    for holding in balanced["holdings"]:
        assert points[holding["ticker"]]["volatility"] == pytest.approx(lw_vol[holding["ticker"]], abs=1e-6)
        assert points[holding["ticker"]]["return"] == pytest.approx(holding["posterior_return"], abs=1e-6)


def test_the_forecast_volatility_is_reported_next_to_the_trailing_one(balanced, state):
    for holding in balanced["holdings"]:
        assert holding["ml_vol"] == pytest.approx(state.forecast["vol"][holding["ticker"]], abs=1e-6)
        assert holding["ml_vol"] > 0.0
        assert holding["hist_vol"] > 0.0


# --------------------------------------------------------------------------
# One construction for the app and the backtest
# --------------------------------------------------------------------------

def test_weights_equal_the_shared_construction_run_on_the_cached_state(balanced, state):
    built = harbour_construction(state.lw_cov, state.ml_cov, _skilled_views(state), VIEW_CONFIDENCE, 0.10)
    assert np.allclose(_series(balanced, "weight"), built.weights[list(TICKERS)], atol=2e-6)
    assert np.allclose(_series(balanced, "core_weight"), built.core[list(TICKERS)], atol=2e-6)
    assert balanced["overlay"]["scale"] == pytest.approx(built.scale, abs=1e-6)
    assert balanced["overlay"]["core_forecast_vol"] == pytest.approx(built.core_forecast_vol, abs=1e-6)
    expected_posterior = state.risk_free + built.posterior[list(TICKERS)]
    assert np.allclose(_series(balanced, "posterior_return"), expected_posterior, atol=1e-6)


def test_build_portfolio_calls_harbour_construction_once_with_the_two_covariances(monkeypatch):
    current = advisor._state()
    calls = []
    real = advisor.harbour_construction

    def spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(advisor, "harbour_construction", spy)
    advisor.build_portfolio(level=2, view_confidence=0.4)
    assert len(calls) == 1
    lw_cov, ml_cov, views, confidence, target = calls[0]
    assert lw_cov is current.lw_cov and ml_cov is current.ml_cov
    pd.testing.assert_series_equal(views, _skilled_views(current), rtol=0, atol=0)
    assert (confidence, target) == (0.4, 0.07)


def test_covariances_follow_the_recipe_the_backtest_uses(state, prices, macro):
    daily = prices.pct_change().dropna(how="all").tail(COV_LOOKBACK_DAYS)
    assert np.allclose(state.lw_cov, ledoit_wolf_cov(daily, TRADING_DAYS))
    assert list(state.lw_cov.index) == list(TICKERS) == list(state.ml_cov.index)

    lw_spread = np.sqrt(np.diag(state.lw_cov))
    ml_spread = np.sqrt(np.diag(state.ml_cov))
    assert np.allclose(ml_spread, state.forecast["vol"].to_numpy(), rtol=1e-9)
    ml_correlation = state.ml_cov / np.outer(ml_spread, ml_spread)
    assert np.allclose(ml_correlation, state.lw_cov / np.outer(lw_spread, lw_spread), atol=1e-8)

    assert state.forecast["asof"] == prices.index[-1]
    assert state.risk_free == pytest.approx(macro["IRX"].iloc[-1] / 100.0)


# --------------------------------------------------------------------------
# Risk overlay
# --------------------------------------------------------------------------

def test_the_overlay_block_describes_what_the_weights_show(balanced):
    overlay = balanced["overlay"]
    assert set(overlay) == OVERLAY_KEYS
    assert overlay["into"] == OVERLAY_ASSET
    assert 0.0 < overlay["scale"] <= 1.0
    assert overlay["applied"] is (overlay["scale"] < 1.0)
    for holding in balanced["holdings"]:
        shifted = (1.0 - overlay["scale"]) if holding["ticker"] == OVERLAY_ASSET else 0.0
        assert holding["weight"] == pytest.approx(overlay["scale"] * holding["core_weight"] + shifted, abs=5e-6)


def test_the_overlay_block_reports_the_forecast_volatility_of_the_core(balanced, state):
    core = _series(balanced, "core_weight").to_numpy()
    forecast_vol = math.sqrt(core @ state.ml_cov.to_numpy() @ core)
    assert balanced["overlay"]["core_forecast_vol"] == pytest.approx(forecast_vol, abs=1e-4)


def _construction(scale: float, core_forecast_vol: float) -> Construction:
    """A construction result with only the overlay fields filled in, enough for ``_overlay_block``."""
    empty = pd.Series(dtype=float)
    return Construction(empty, empty, empty, empty, core_forecast_vol, scale)


def test_the_overlay_explains_a_derisking_in_one_sentence():
    block = advisor._overlay_block(_construction(0.83, 0.12), 0.10)
    assert block["applied"] is True
    assert block["scale"] == 0.83
    assert block["explanation"] == (
        "The model forecasts 12.0% volatility for the core mix, above your 10.0% budget, "
        "so 17.0% of the portfolio is moved into short-term Treasuries (SHY)."
    )


def test_the_overlay_says_so_when_it_is_idle():
    block = advisor._overlay_block(_construction(1.0, 0.08), 0.10)
    assert block["applied"] is False
    assert block["explanation"] == (
        "The model forecasts 8.0% volatility for the core mix, within your 10.0% budget, so no risk overlay is needed."
    )


def test_a_scale_that_rounds_to_one_is_not_reported_as_applied():
    block = advisor._overlay_block(_construction(0.9999996, 0.1), 0.1)
    assert (block["scale"], block["applied"]) == (1.0, False)


@pytest.mark.parametrize("level", LEVELS)
def test_a_calm_forecast_leaves_the_core_untouched(monkeypatch, state, level):
    _with_forecast_covariance(monkeypatch, state, 0.25)
    portfolio = advisor.build_portfolio(level=level)
    assert portfolio["overlay"]["applied"] is False
    assert portfolio["overlay"]["scale"] == 1.0
    for holding in portfolio["holdings"]:
        assert holding["weight"] == holding["core_weight"]
    assert portfolio["volatility"] == pytest.approx(portfolio["overlay"]["core_forecast_vol"], abs=1e-5)
    assert portfolio["volatility"] < portfolio["target_vol"]   # the portfolio never levers up to reach the budget


@pytest.mark.parametrize("level", LEVELS)
def test_a_stormy_forecast_moves_money_into_short_term_treasuries_up_to_the_budget(monkeypatch, state, level):
    _with_forecast_covariance(monkeypatch, state, 1.5)
    portfolio = advisor.build_portfolio(level=level)
    overlay = portfolio["overlay"]
    assert overlay["applied"] is True
    assert overlay["core_forecast_vol"] > portfolio["target_vol"]
    assert portfolio["volatility"] == pytest.approx(portfolio["target_vol"], abs=1e-4)
    by_ticker = {h["ticker"]: h for h in portfolio["holdings"]}
    assert by_ticker[OVERLAY_ASSET]["weight"] > by_ticker[OVERLAY_ASSET]["core_weight"]
    for ticker, holding in by_ticker.items():
        if ticker != OVERLAY_ASSET:
            assert holding["weight"] <= holding["core_weight"] + 1e-9
    assert "above your" in overlay["explanation"]


# --------------------------------------------------------------------------
# Black-Litterman confidence
# --------------------------------------------------------------------------

def test_zero_confidence_keeps_the_equilibrium_returns():
    portfolio = advisor.build_portfolio(level=3, view_confidence=0.0)
    for holding in portfolio["holdings"]:
        assert holding["posterior_return"] == pytest.approx(holding["prior_return"], abs=1e-6)


def test_more_confidence_moves_returns_toward_the_ml_views():
    def distance_to_views(confidence: float) -> float:
        holdings = advisor.build_portfolio(level=3, view_confidence=confidence)["holdings"]
        return sum(abs(h["posterior_return"] - h["ml_view"]) for h in holdings)

    assert distance_to_views(0.9) < distance_to_views(0.25) < distance_to_views(0.0)


def test_the_prior_does_not_depend_on_the_machine_learning_views():
    low = advisor.build_portfolio(level=3, view_confidence=0.0)
    high = advisor.build_portfolio(level=3, view_confidence=0.9)
    assert np.allclose(_series(low, "prior_return"), _series(high, "prior_return"), atol=1e-9)


def test_method_notes_describe_the_settings_used():
    method = advisor.build_portfolio(level=3, view_confidence=0.4)["method"]
    assert method.pop("view_skill_ic") == pytest.approx(advisor._state().view_ic, abs=1e-6)
    assert method == {
        "covariance": "Strategic core: Ledoit-Wolf (3y). Risk overlay: ML volatility x Ledoit-Wolf correlation",
        "expected_returns": "Black-Litterman: equilibrium prior + skill-scaled ML views (alpha = IC x volatility x score)",
        "view_confidence": 0.4,
        "tau": BL_TAU,
        "risk_aversion": RISK_AVERSION,
        "max_weight": MAX_WEIGHT,
        "rebalance_band": REBALANCE_BAND,
        "model_version": MODEL_VERSION,
    }


# --------------------------------------------------------------------------
# Skill-scaled views
# --------------------------------------------------------------------------

def test_every_holding_carries_the_skill_scaled_tilt_and_the_view_is_the_prior_plus_it(balanced, state):
    prior = equilibrium_prior(state.lw_cov)
    expected_alpha = _skilled_views(state) - prior
    assert np.allclose(_series(balanced, "ml_alpha"), expected_alpha[list(TICKERS)], atol=1e-6)
    assert np.allclose(_series(balanced, "ml_view"), _series(balanced, "prior_return") + _series(balanced, "ml_alpha"),
                       atol=2e-6)
    assert np.allclose(_series(balanced, "ml_view"), state.risk_free + prior + expected_alpha, atol=1e-6)
    assert _series(balanced, "ml_alpha").abs().max() > 0.0        # the live model has skill, so the views do say something


def test_the_tilt_is_skill_times_forecast_volatility_times_a_clipped_standardised_score(balanced, state):
    ic = balanced["method"]["view_skill_ic"]
    assert ic > 0.0
    z = _series(balanced, "ml_alpha") / (ic * _series(balanced, "ml_vol"))
    assert z.abs().max() <= 3.0 + 1e-3
    score = state.forecast["views"] / state.forecast["vol"]
    assert list(z.sort_values().index) == list(score[list(TICKERS)].sort_values().index)


def test_the_tilt_is_small_next_to_the_raw_forecast_it_replaces(balanced, state):
    raw = state.forecast["views"][list(TICKERS)]
    prior = _series(balanced, "prior_return") - state.risk_free
    assert _series(balanced, "ml_alpha").abs().mean() < (raw - prior).abs().mean() / 2.0


def test_the_method_reports_the_skill_that_sized_the_views(balanced, state):
    method = balanced["method"]
    assert method["view_skill_ic"] == pytest.approx(state.view_ic, abs=1e-6)
    assert 0.0 < method["view_skill_ic"] < 0.5
    assert "skill-scaled" in method["expected_returns"] and "IC x volatility x score" in method["expected_returns"]


def test_the_skill_is_the_selected_return_models_ic_in_the_model_evaluation(balanced, state):
    path = CACHE_DIR / "model_eval.json"
    if not path.exists():
        pytest.skip("run python -m robo.forecast to create data/cache/model_eval.json")
    models = json.loads(path.read_text(encoding="utf-8"))["returns"]["models"]
    reported = {m["key"]: m["ic_mean"] for m in models}[state.forecast["selected"]["ret"]]
    assert balanced["method"]["view_skill_ic"] == pytest.approx(reported, abs=2e-6)


@pytest.mark.parametrize("ic", [0.0, -0.03])
def test_a_return_model_without_skill_leaves_the_equilibrium_returns_untouched(monkeypatch, state, ic):
    _with_skill(monkeypatch, state, ic)
    portfolio = advisor.build_portfolio(level=3)
    assert portfolio["method"]["view_skill_ic"] == ic
    for holding in portfolio["holdings"]:
        assert holding["ml_alpha"] == 0.0
        assert holding["ml_view"] == pytest.approx(holding["prior_return"], abs=1e-6)
        assert holding["posterior_return"] == pytest.approx(holding["prior_return"], abs=1e-6)


def test_twice_the_skill_means_twice_the_tilt(monkeypatch, state):
    tilts = []
    for ic in (0.04, 0.08):
        _with_skill(monkeypatch, state, ic)
        tilts.append(_series(advisor.build_portfolio(level=3), "ml_alpha"))
    assert np.allclose(tilts[1], 2.0 * tilts[0], atol=2e-6)


def test_no_confidence_means_no_effect_of_the_views_however_skilled_the_model(monkeypatch, state):
    _with_skill(monkeypatch, state, 0.30)
    portfolio = advisor.build_portfolio(level=3, view_confidence=0.0)
    for holding in portfolio["holdings"]:
        assert holding["posterior_return"] == pytest.approx(holding["prior_return"], abs=1e-6)
    assert _series(portfolio, "ml_alpha").abs().max() > 0.0     # the tilt is still reported, it is just not used


# --------------------------------------------------------------------------
# Targets, identity and determinism
# --------------------------------------------------------------------------

def test_an_explicit_target_overrides_the_level_target():
    portfolio = advisor.build_portfolio(level=5, target_vol=0.05)
    assert portfolio["level"] == 5
    assert portfolio["profile_name"] == "Aggressive"
    assert portfolio["target_vol"] == 0.05
    assert portfolio["volatility"] <= 0.05 + 1e-4


def test_a_target_without_a_level_is_a_custom_portfolio_labelled_with_the_nearest_profile():
    portfolio = advisor.build_portfolio(target_vol=0.08)
    assert portfolio["level"] == 2   # 0.07 is closer to 0.08 than 0.10 is
    assert portfolio["profile_name"] == advisor.CUSTOM_PROFILE_NAME
    assert portfolio["target_vol"] == 0.08
    assert portfolio["volatility"] <= 0.08 + 1e-4


def test_every_request_gets_its_own_advice_id_and_an_otherwise_identical_result():
    first = advisor.build_portfolio(level=2)
    second = advisor.build_portfolio(level=2)
    assert first["advice_id"] != second["advice_id"]
    for key in ("advice_id", "timestamp_utc"):
        first.pop(key), second.pop(key)
    assert first == second


def test_advice_id_is_a_uuid4(balanced):
    assert str(uuid.UUID(balanced["advice_id"], version=4)) == balanced["advice_id"]


def test_asof_is_the_latest_data_date(balanced, prices):
    assert balanced["asof"] == prices.index[-1].strftime("%Y-%m-%d")
    assert advisor.data_last_date() == balanced["asof"]


def test_timestamp_is_utc_iso(balanced):
    stamp = pd.Timestamp(balanced["timestamp_utc"])
    assert balanced["timestamp_utc"].endswith("Z")
    assert abs((pd.Timestamp.now(tz="UTC") - stamp).total_seconds()) < 3600


# --------------------------------------------------------------------------
# Rounding
# --------------------------------------------------------------------------

@pytest.mark.parametrize("raw", [
    [1 / 14] * 14,
    [0.35, 0.35, 0.2, 0.1] + [0.0] * 10,
    [0.35, 0.35, 0.3 - 1e-13] + [1e-13] + [0.0] * 10,
    [0.3333333333, 0.3333333333, 0.3333333334] + [0.0] * 11,
])
def test_rounded_weights_add_up_to_exactly_one_and_stay_close(raw):
    weights = pd.Series(raw, index=list(TICKERS))
    rounded = advisor._round_weights(weights)
    assert rounded.sum() == pytest.approx(1.0, abs=1e-12)
    assert (rounded - weights).abs().max() <= 1e-6 + 1e-12
    assert (rounded >= 0.0).all()


def test_solver_dust_is_removed_before_rounding():
    weights = pd.Series([0.6, 0.4 + 1e-12, -1e-12] + [0.0] * 11, index=list(TICKERS))
    rounded = advisor._round_weights(weights)
    assert (rounded >= 0.0).all()
    assert rounded.sum() == pytest.approx(1.0, abs=1e-12)


# --------------------------------------------------------------------------
# Projection
# --------------------------------------------------------------------------

def test_projection_percentiles_are_ordered_and_start_at_the_amount(balanced):
    projection = balanced["projection"]
    assert projection["years"] == list(range(PROJECTION_YEARS + 1))
    bands = ["p5", "p25", "p50", "p75", "p95"]
    assert all(len(projection[band]) == PROJECTION_YEARS + 1 for band in bands)
    assert all(projection[band][0] == 250_000 for band in bands)
    for year in range(PROJECTION_YEARS + 1):
        values = [projection[band][year] for band in bands]
        assert values == sorted(values)
    assert projection["p5"][-1] < projection["p50"][-1] < projection["p95"][-1]


def test_projection_median_matches_the_lognormal_model(balanced):
    mu, sigma = balanced["expected_return"], balanced["volatility"]
    median_growth = math.exp(PROJECTION_YEARS * (math.log1p(mu) - sigma**2 / 2.0))
    assert balanced["projection"]["p50"][-1] == pytest.approx(250_000 * median_growth, rel=0.03)


def test_projection_scales_with_the_amount_and_is_repeatable():
    small = advisor.build_portfolio(level=3, amount=10_000)["projection"]
    large = advisor.build_portfolio(level=3, amount=20_000)["projection"]
    for band in ("p5", "p50", "p95"):
        assert large[band] == pytest.approx([2 * v for v in small[band]], rel=1e-6)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {},
    {"level": 0}, {"level": 6}, {"level": 2.5}, {"level": True}, {"level": "3"},
    {"level": 3, "target_vol": 0.019}, {"level": 3, "target_vol": 0.26},
    {"level": 3, "target_vol": float("nan")}, {"level": 3, "target_vol": "0.1"},
    {"level": 3, "amount": 999}, {"level": 3, "amount": 100_000_001},
    {"level": 3, "amount": float("nan")}, {"level": 3, "amount": float("inf")},
    {"level": 3, "view_confidence": -0.01}, {"level": 3, "view_confidence": 1.01},
    {"level": 3, "view_confidence": float("nan")},
], ids=repr)
def test_requests_outside_the_allowed_ranges_are_rejected(kwargs):
    with pytest.raises(advisor.InvalidRequest):
        advisor.build_portfolio(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"target_vol": advisor.MIN_TARGET_VOL},
    {"target_vol": advisor.MAX_TARGET_VOL},
    {"level": 1, "amount": advisor.MIN_AMOUNT},
    {"level": 5, "amount": advisor.MAX_AMOUNT},
    {"level": 3, "view_confidence": 0.0},
    {"level": 3, "view_confidence": 1.0},
], ids=repr)
def test_the_limits_themselves_are_allowed(kwargs):
    portfolio = advisor.build_portfolio(**kwargs)
    assert sum(h["weight"] for h in portfolio["holdings"]) == pytest.approx(1.0, abs=1e-9)


def test_defaults_match_the_specification():
    portfolio = advisor.build_portfolio(level=3)
    assert portfolio["amount"] == 100_000
    assert portfolio["method"]["view_confidence"] == VIEW_CONFIDENCE


# --------------------------------------------------------------------------
# JSON safety
# --------------------------------------------------------------------------

def test_json_safe_converts_numpy_rounds_and_removes_nan():
    messy = {
        "array": np.array([1.23456789, np.nan, np.inf]),
        "np_float": np.float64(0.123456789),
        "np_int": np.int64(7),
        "np_bool": np.bool_(True),
        "bad": [float("nan"), -np.inf],
        "nested": ({"x": np.float32(1.5)},),
        3: "key",
    }
    clean = advisor.json_safe(messy)
    assert clean == {
        "array": [1.234568, None, None],
        "np_float": 0.123457,
        "np_int": 7,
        "np_bool": True,
        "bad": [None, None],
        "nested": [{"x": 1.5}],
        "3": "key",
    }
    assert type(clean["np_int"]) is int and type(clean["np_bool"]) is bool
    json.dumps(clean, allow_nan=False)


def _all_numbers(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _all_numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_numbers(item)
    elif isinstance(value, float):
        yield value


def test_portfolio_payload_is_strict_json_with_six_decimals(balanced):
    json.dumps(balanced, allow_nan=False)
    assert all(round(number, 6) == number for number in _all_numbers(balanced))


# --------------------------------------------------------------------------
# Caching and data errors
# --------------------------------------------------------------------------

def test_model_state_is_cached_until_invalidated():
    first = advisor._state()
    assert advisor._state() is first
    advisor.invalidate_cache()
    assert advisor._state() is not first


def test_repeat_requests_are_fast():
    advisor.build_portfolio(level=2)
    started = time.perf_counter()
    advisor.build_portfolio(level=4)
    assert time.perf_counter() - started < 1.0


def test_concurrent_first_requests_fit_the_models_only_once(monkeypatch, restore_cache):
    fits = []
    real_build = advisor._build_state
    monkeypatch.setattr(advisor, "_build_state", lambda snapshot: fits.append(1) or real_build(snapshot))
    advisor.invalidate_cache()
    results = []
    threads = [threading.Thread(target=lambda: results.append(advisor._state())) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(fits) == 1
    assert all(state is results[0] for state in results)


def test_data_is_reloaded_when_the_last_date_changes(monkeypatch, restore_cache):
    before = advisor._snapshot()
    real_meta = advisor.load_meta()
    monkeypatch.setattr(advisor, "load_meta", lambda: {**real_meta, "last_date": "2030-01-01"})
    after = advisor._snapshot()
    assert after is not before
    assert after.key == "2030-01-01"


def test_missing_metadata_is_reported_as_unavailable_data(monkeypatch):
    def missing() -> dict:
        raise FileNotFoundError("meta.json")

    monkeypatch.setattr(advisor, "load_meta", missing)
    with pytest.raises(advisor.DataUnavailable, match="python -m robo.data"):
        advisor.market_overview()
    with pytest.raises(advisor.DataUnavailable):
        advisor.build_portfolio(level=3)
    with pytest.raises(advisor.DataUnavailable):
        advisor.data_last_date()


def test_unreadable_prices_are_reported_as_unavailable_data(monkeypatch, restore_cache):
    def broken() -> pd.DataFrame:
        raise FileNotFoundError("prices.csv")

    advisor.invalidate_cache()
    monkeypatch.setattr(advisor, "load_prices", broken)
    with pytest.raises(advisor.DataUnavailable, match="could not be read"):
        advisor.market_overview()


def test_warm_up_fits_the_models_so_that_the_next_request_is_fast():
    advisor.warm_up()
    assert advisor._CACHE.state is not None


# --------------------------------------------------------------------------
# Market overview
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def market() -> dict:
    return advisor.market_overview()


def test_market_header_and_macro_block(market, prices, macro):
    assert market["asof"] == prices.index[-1].strftime("%Y-%m-%d")
    assert set(market["meta"]) == {"source", "fetched_at_utc", "first_date", "last_date"}
    assert market["meta"]["last_date"] == market["asof"]
    assert market["macro"]["risk_free"] == pytest.approx(macro["IRX"].iloc[-1] / 100, abs=1e-6)
    assert market["macro"]["ten_year"] == pytest.approx(macro["TNX"].iloc[-1] / 100, abs=1e-6)
    assert market["macro"]["vix"] == pytest.approx(macro["VIX"].iloc[-1], abs=1e-6)


def test_market_assets_match_a_direct_calculation(market, prices):
    assert [a["ticker"] for a in market["assets"]] == list(TICKERS)
    spy = next(a for a in market["assets"] if a["ticker"] == "SPY")
    series = prices["SPY"]
    year = series.iloc[-(TRADING_DAYS + 1):]
    assert spy["last_price"] == pytest.approx(series.iloc[-1], abs=1e-5)
    assert spy["ret_1m"] == pytest.approx(series.iloc[-1] / series.iloc[-22] - 1, abs=1e-6)
    assert spy["ret_1y"] == pytest.approx(year.iloc[-1] / year.iloc[0] - 1, abs=1e-6)
    assert spy["vol_1y"] == pytest.approx(year.pct_change().dropna().std() * math.sqrt(252), abs=1e-6)
    assert spy["max_drawdown_1y"] == pytest.approx((year / year.cummax() - 1).min(), abs=1e-6)
    assert all(-1.0 <= a["max_drawdown_1y"] <= 0.0 and a["vol_1y"] > 0 for a in market["assets"])


def test_market_history_is_weekly_five_years_and_rebased_to_100(market, prices):
    history = market["history"]
    dates = pd.to_datetime(history["dates"])
    assert dates.is_monotonic_increasing
    assert dates[-1] == prices.index[-1]
    assert 250 <= len(dates) <= 262
    gaps = dates.to_series().diff().dropna().dt.days
    assert gaps.between(1, 11).all()
    assert (prices.index[-1] - dates[0]).days <= 5 * 366
    assert list(history["series"]) == list(TICKERS)
    for series in history["series"].values():
        assert len(series) == len(dates)
        assert series[0] == pytest.approx(100.0)


def test_market_correlation_is_a_valid_matrix_of_the_last_year(market, prices):
    correlation = market["correlation"]
    matrix = np.array(correlation["matrix"])
    assert correlation["tickers"] == list(TICKERS)
    assert matrix.shape == (len(TICKERS), len(TICKERS))
    assert np.allclose(matrix, matrix.T, atol=1e-6)
    assert np.allclose(np.diag(matrix), 1.0)
    assert (np.abs(matrix) <= 1.0 + 1e-9).all()
    direct = prices.pct_change().dropna().tail(252).corr().to_numpy()
    assert np.allclose(matrix, direct, atol=1e-5)


def test_market_payload_is_strict_json(market):
    json.dumps(market, allow_nan=False)


# --------------------------------------------------------------------------
# Audit log
# --------------------------------------------------------------------------

def _tagged(portfolio: dict, name: str) -> dict:
    return {**portfolio, "advice_id": name}


def _answers(value: int = 2) -> dict[str, int]:
    return {question["id"]: value for question in QUESTIONS}


def test_record_advice_appends_one_json_line(balanced, audit_log):
    record = advisor.record_advice(balanced)
    lines = audit_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == record
    assert set(record) == ADVICE_KEYS
    assert record["event"] == "advice"
    assert record["advice_id"] == balanced["advice_id"]
    assert record["profile_id"] is None
    assert record["timestamp_utc"] == balanced["timestamp_utc"]
    assert record["model_version"] == MODEL_VERSION
    assert record["data_asof"] == balanced["asof"]
    assert record["overlay_scale"] == balanced["overlay"]["scale"]
    assert record["view_confidence"] == VIEW_CONFIDENCE
    assert (record["level"], record["target_vol"], record["amount"]) == (3, 0.1, 250_000)
    assert sum(record["weights"].values()) == pytest.approx(1.0, abs=1e-9)
    assert set(record["weights"]) == set(TICKERS)


def test_an_advice_record_keeps_the_final_weights_not_the_core(balanced):
    record = advisor.record_advice(balanced)
    assert record["weights"] == {h["ticker"]: h["weight"] for h in balanced["holdings"]}


def test_advice_can_be_linked_to_the_assessment_it_followed(balanced):
    profile_id = str(uuid.uuid4())
    assert advisor.record_advice(balanced, profile_id)["profile_id"] == profile_id
    assert advisor.read_audit(1)[0]["profile_id"] == profile_id


def test_the_default_method_is_flagged_and_every_change_to_it_is_not():
    def default_flag(**request) -> bool:
        return advisor.record_advice(advisor.build_portfolio(**request))["method_default"]

    assert default_flag(level=3) is True
    assert default_flag(level=3, target_vol=0.10) is True            # the profile's own target, stated explicitly
    assert default_flag(level=3, view_confidence=VIEW_CONFIDENCE) is True
    assert default_flag(level=3, view_confidence=0.5) is False
    assert default_flag(level=3, view_confidence=0.0) is False
    assert default_flag(level=3, target_vol=0.08) is False
    assert default_flag(target_vol=0.10) is False                    # no assessed profile, so a manual target


def test_record_profile_logs_the_answers_and_the_outcome(audit_log):
    answers = _answers(3)
    result = score_answers(answers)
    record = advisor.record_profile(answers, result)
    assert set(record) == PROFILE_KEYS
    assert record["event"] == "profile"
    assert str(uuid.UUID(record["profile_id"], version=4)) == record["profile_id"]
    assert pd.Timestamp(record["timestamp_utc"]).tzinfo is not None
    assert record["answers"] == answers
    assert record["result"] == {
        key: result[key] for key in ("level", "capacity", "willingness", "binding", "caps_applied", "warnings")
    }
    assert json.loads(audit_log.read_text(encoding="utf-8")) == record


def test_each_assessment_gets_its_own_profile_id():
    answers = _answers()
    ids = {advisor.record_profile(answers, score_answers(answers))["profile_id"] for _ in range(3)}
    assert len(ids) == 3


def test_records_are_written_with_plain_newlines(balanced, audit_log):
    advisor.record_advice(balanced)
    assert b"\r" not in audit_log.read_bytes()


def test_the_log_folder_is_created_when_missing(balanced, tmp_path, monkeypatch):
    nested = tmp_path / "missing" / "folder" / "advice_log.jsonl"
    monkeypatch.setattr(advisor, "AUDIT_LOG_PATH", nested)
    advisor.record_advice(balanced)
    assert len(nested.read_text(encoding="utf-8").splitlines()) == 1


def test_read_audit_returns_the_newest_records_first(balanced):
    for name in ("first", "second", "third"):
        advisor.record_advice(_tagged(balanced, name))
    assert [r["advice_id"] for r in advisor.read_audit(20)] == ["third", "second", "first"]
    assert [r["advice_id"] for r in advisor.read_audit(2)] == ["third", "second"]
    assert [r["advice_id"] for r in advisor.read_audit(1)] == ["third"]


def test_profile_and_advice_events_are_read_back_together_newest_first(balanced):
    answers = _answers()
    profile = advisor.record_profile(answers, score_answers(answers))
    advisor.record_advice(_tagged(balanced, "advice-1"), profile["profile_id"])
    records = advisor.read_audit(20)
    assert [r["event"] for r in records] == ["advice", "profile"]
    assert records[0]["profile_id"] == records[1]["profile_id"]


def test_a_missing_log_reads_as_empty(audit_log):
    assert not audit_log.exists()
    assert advisor.read_audit(20) == []


def test_corrupt_lines_are_skipped_when_reading(audit_log):
    audit_log.write_bytes(
        b'{"advice_id": "good-1"}\n'
        b"not json at all\n"
        b"[1, 2]\n"                                # valid JSON but not a record
        b"\n"
        b'{"advice_id": "caf\xe9"}\n'              # one invalid UTF-8 byte: read with a replacement character
        b'{"advice_id": "cut off\n'                # truncated record
        b'{"advice_id": "good-2"}\n'
    )
    assert [r["advice_id"] for r in advisor.read_audit(20)] == ["good-2", "caf�", "good-1"]


def test_a_half_written_last_line_does_not_damage_the_next_record(balanced, audit_log):
    advisor.record_advice(_tagged(balanced, "before"))
    with audit_log.open("ab") as handle:
        handle.write(b'{"advice_id": "interrupted", "level"')   # no closing brace, no newline
    advisor.record_advice(_tagged(balanced, "after"))
    assert [r["advice_id"] for r in advisor.read_audit(20)] == ["after", "before"]


def test_concurrent_writes_do_not_interleave(balanced, audit_log):
    def write_many(worker: int) -> None:
        for n in range(10):
            advisor.record_advice(_tagged(balanced, f"w{worker}-{n}"))

    threads = [threading.Thread(target=write_many, args=(worker,)) for worker in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    lines = audit_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 80
    assert len({json.loads(line)["advice_id"] for line in lines}) == 80


def test_an_unwritable_log_raises_and_reads_as_empty(balanced, tmp_path, monkeypatch):
    monkeypatch.setattr(advisor, "AUDIT_LOG_PATH", tmp_path)   # a folder, not a file
    with pytest.raises(OSError):
        advisor.record_advice(balanced)
    with pytest.raises(OSError):
        advisor.record_profile(_answers(), score_answers(_answers()))
    assert advisor.read_audit(20) == []
