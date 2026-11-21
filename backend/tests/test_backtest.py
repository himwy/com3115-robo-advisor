"""Tests for robo.backtest: calendar, weights, look-ahead, band, costs, drift, metrics and the JSON payload.

Metrics and the simulation are checked on small synthetic inputs whose answers can
be worked out by hand.  The weight, look-ahead and payload checks use one full run
on the committed data snapshot (about thirty seconds, shared by the whole module).
Every Harbour strategy must come out of ``construction.harbour_construction``, so
the strategy tests compare against that function directly.  The two earlier
designs are kept as ablations (``abl_v1``, ``abl_v2``) and must keep reproducing the
results recorded for them, which is the continuity check on every later change.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from robo import backtest as bt
from robo import construction as cn
from robo import forecast as fc
from robo.config import (
    BACKTEST_START,
    CACHE_DIR,
    COV_LOOKBACK_DAYS,
    MAX_WEIGHT,
    MONTHS,
    OVERLAY_ASSET,
    REBALANCE_BAND,
    REFERENCE_WEIGHTS,
    RISK_AVERSION,
    SAMPLE_MEAN_LOOKBACK_MONTHS,
    TICKERS,
    TRADING_DAYS,
    TRANSACTION_COST_BPS,
    VIEW_CONFIDENCE,
)
from robo.data import daily_returns, monthly_returns
from robo.optimizer import black_litterman, implied_equilibrium_returns, max_return_for_vol
from robo.risk_profile import PROFILES

ALL_KEYS = ["equal_weight", "sixty_forty", "max_sharpe_sample", "min_variance",
            "robo_1", "robo_2", "robo_3", "robo_4", "robo_5",
            "abl_v1", "abl_v2", "abl_no_overlay", "abl_ewma_overlay", "abl_no_views", "abl_no_band", "abl_conf_100"]
OVERLAY_KEYS = ["robo_1", "robo_2", "robo_3", "robo_4", "robo_5", "abl_v2",
                "abl_ewma_overlay", "abl_no_views", "abl_no_band", "abl_conf_100"]     # strategies with a risk overlay
BAND_FREE_KEYS = ["equal_weight", "sixty_forty", "max_sharpe_sample", "min_variance", "abl_v1", "abl_no_band"]
RAW_VIEW_KEYS = ["abl_v1", "abl_v2"]                       # feed the forecasts to Black-Litterman at face value
SKILL_VIEW_KEYS = ["robo_1", "robo_2", "robo_3", "robo_4", "robo_5", "abl_no_overlay", "abl_ewma_overlay",
                   "abl_no_band", "abl_conf_100"]          # use views sized by the forecaster's skill
# Results recorded for the earlier designs (CAGR, volatility, Sharpe, max drawdown, average one-way turnover).
V1_RESULT = {"cagr": 0.0346, "volatility": 0.1008, "sharpe": 0.22, "max_drawdown": -0.286, "avg_turnover": 0.389}
V2_RESULT = {"cagr": 0.0456, "volatility": 0.0926, "sharpe": 0.34, "max_drawdown": -0.231, "avg_turnover": 0.311}
RECORD_TOLERANCE = {"cagr": 5e-5, "volatility": 5e-5, "sharpe": 5e-3, "max_drawdown": 5e-4, "avg_turnover": 5e-4}
METRIC_KEYS = {"cagr", "volatility", "sharpe", "sortino", "max_drawdown", "calmar", "var_95", "cvar_95",
               "avg_turnover", "total_return", "best_month", "worst_month"}
SPOT_DATES = ["2012-03-30", "2015-06-30", "2020-03-31", "2026-09-30"]   # first, calm, crash, last rebalance


# ------------------------------------------------------------------ fixtures

@pytest.fixture(scope="module")
def nested(prices, macro) -> fc.NestedPredictions:
    return fc.walk_forward_predictions_nested(fc.build_panel(prices, macro))


@pytest.fixture(scope="module")
def run(prices, macro, nested) -> bt.Backtest:
    return bt.run_backtest(prices, macro, nested)


@pytest.fixture(scope="module")
def payload(run) -> dict:
    return bt.build_payload(run)


def _series(values, start: str = "2020-01-01") -> pd.Series:
    """A daily return series on business days."""
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def _metrics(returns: pd.Series, rf: float = 0.0, turnover=()) -> dict:
    return bt.performance_metrics(returns, pd.Series(rf, index=returns.index), pd.Series(list(turnover), dtype=float))


def _weights_at(date: str, prices, macro, predictions, skill) -> dict[str, pd.Series]:
    snapshot = bt.snapshot_at(pd.Timestamp(date), prices, macro, predictions, skill)
    return {s.key: s.decide(snapshot).weights for s in bt.build_strategies()}


def _volatility(w: pd.Series, cov: pd.DataFrame) -> float:
    return float(np.sqrt(w @ cov @ w))


# ------------------------------------------------------------------ strategies and calendar

def test_strategy_list_follows_the_spec():
    strategies = bt.build_strategies()
    assert [s.key for s in strategies] == ALL_KEYS
    assert {s.group for s in strategies if s.key.startswith("robo_")} == {"robo"}
    assert {s.group for s in strategies if s.key.startswith("abl_")} == {"ablation"}
    assert [s.group for s in strategies[:4]] == ["benchmark"] * 4
    assert [s.target_vol for s in strategies[4:9]] == [p["target_vol"] for p in PROFILES]
    assert all(s.target_vol == 0.10 for s in strategies if s.group == "ablation")
    assert all(s.target_vol is None for s in strategies if s.group == "benchmark")
    assert [s.label for s in strategies[4:9]] == [f"Harbour {p['name']}" for p in PROFILES]
    assert strategies[0].label == "Equal weight (1/N)" and strategies[1].label == "60/40 (SPY/AGG)"


def test_every_strategy_has_a_one_sentence_description():
    for strategy in bt.build_strategies():
        text = strategy.description
        assert text.endswith(".") and 30 < len(text) < 260, strategy.key
        assert text.count(". ") == 0, strategy.key                          # one sentence


def test_benchmarks_and_the_ablations_without_a_band_rebalance_fully_every_month():
    by_key = {s.key: s for s in bt.build_strategies()}
    for key in ALL_KEYS:
        expected = 0.0 if key in BAND_FREE_KEYS else REBALANCE_BAND
        assert by_key[key].band == expected, key
    assert REBALANCE_BAND == 0.05
    assert {k for k, s in by_key.items() if s.overlay} == set(OVERLAY_KEYS)


def test_month_label_is_the_calendar_month_end():
    assert bt.month_label(pd.Timestamp("2012-03-30")) == pd.Timestamp("2012-03-31")
    assert bt.month_label(pd.Timestamp("2016-02-29")) == pd.Timestamp("2016-02-29")
    assert bt.month_label(pd.Timestamp("2014-05-30")) == pd.Timestamp("2014-05-31")


def test_weekend_month_end_labels_map_to_the_previous_trading_day(prices):
    labels = [pd.Timestamp("2012-03-31"), pd.Timestamp("2014-05-31"), pd.Timestamp("2014-06-30")]
    found = bt.last_trading_days(prices.index, labels)
    assert list(found) == [pd.Timestamp("2012-03-30"), pd.Timestamp("2014-05-30"), pd.Timestamp("2014-06-30")]


def test_rebalances_are_month_end_trading_days_from_the_backtest_start(prices, nested):
    dates, end = bt.backtest_window(prices.index, nested.predictions)
    assert dates[0] == pd.Timestamp("2012-03-30") and dates[0] >= pd.Timestamp(BACKTEST_START) - pd.Timedelta(days=3)
    assert dates.is_monotonic_increasing and dates.is_unique and dates.isin(prices.index).all()
    assert (np.diff(dates.to_period("M").astype(int)) == 1).all()
    after = prices.index[prices.index.get_indexer(dates) + 1]
    assert (after.to_period("M") != dates.to_period("M")).all()         # each is the last trading day of its month
    labels = nested.predictions.index.get_level_values("date").unique()
    assert all(bt.month_label(d) in labels for d in dates)
    assert dates[-1] == pd.Timestamp("2026-09-30") and end == pd.Timestamp("2026-10-30")


def test_window_needs_a_full_holding_period_after_the_last_forecast(prices, nested):
    cut = nested.predictions.index.get_level_values("date").max()
    with pytest.raises(ValueError):
        bt.backtest_window(prices.loc[:cut].index, nested.predictions)


# ------------------------------------------------------------------ weights

def test_targets_exist_for_every_strategy_and_rebalance(run, prices, nested):
    dates, _ = bt.backtest_window(prices.index, nested.predictions)
    assert set(run.targets) == set(ALL_KEYS) == set(run.scales)
    for key, targets in run.targets.items():
        assert targets.index.equals(dates), key
        assert list(targets.columns) == list(TICKERS), key
        assert run.scales[key].index.equals(dates), key


def test_weights_are_valid_at_every_rebalance(run):
    for key, targets in run.targets.items():
        w = targets.to_numpy()
        assert np.isfinite(w).all(), key
        assert (w >= 0.0).all(), key
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-9, err_msg=key)
        if key == "sixty_forty":                                         # 60/40 is a fixed rule, not capped
            continue
        capped = targets.drop(columns=OVERLAY_ASSET) if key in OVERLAY_KEYS else targets   # only the overlay may pass the cap
        assert (capped.to_numpy() <= MAX_WEIGHT + 1e-9).all(), key


def test_the_optimiser_never_needed_its_fallback(run):
    assert run.solver_fallbacks == 0


def test_fixed_rule_benchmarks_hold_the_same_weights_every_month(run):
    assert np.allclose(run.targets["equal_weight"], 1.0 / len(TICKERS))
    sixty_forty = run.targets["sixty_forty"]
    assert (sixty_forty["SPY"] == 0.6).all() and (sixty_forty["AGG"] == 0.4).all()
    assert (sixty_forty.drop(columns=["SPY", "AGG"]) == 0.0).all().all()


@pytest.mark.parametrize("date", SPOT_DATES)
def test_each_profile_is_built_by_the_construction_module_and_stays_inside_its_forecast_budget(date, prices, macro, nested):
    snapshot = bt.snapshot_at(pd.Timestamp(date), prices, macro, nested.predictions, nested.skill)
    strategies = {s.key: s for s in bt.build_strategies()}
    for profile in PROFILES:
        key = f"robo_{profile['level']}"
        built = cn.harbour_construction(snapshot.lw_cov, snapshot.ml_cov, snapshot.skilled_views, VIEW_CONFIDENCE,
                                        profile["target_vol"])
        chosen = strategies[key].decide(snapshot)
        pd.testing.assert_series_equal(chosen.weights, built.weights, check_names=False, rtol=0, atol=1e-12)
        assert chosen.scale == built.scale
        assert _volatility(built.weights, snapshot.ml_cov) <= profile["target_vol"] + 1e-6, (date, key)


def test_the_overlay_lifts_short_term_treasuries_in_the_crash_and_never_exceeds_a_full_core(run):
    crash = run.scales["robo_3"].loc["2020-03-31"]
    assert crash < 0.7 and run.targets["robo_3"].loc["2020-03-31", OVERLAY_ASSET] > MAX_WEIGHT
    for key in OVERLAY_KEYS:
        shy = run.targets[key][OVERLAY_ASSET]
        assert (shy >= 1.0 - run.scales[key] - 1e-9).all(), key           # at least the removed share sits in SHY
        assert run.scales[key].between(0.0, 1.0, inclusive="right").all(), key
        assert (run.scales[key] < 1.0).any(), key                         # every overlay strategy de-risks sometimes
    for key in set(ALL_KEYS) - set(OVERLAY_KEYS):
        assert (run.scales[key] == 1.0).all(), key


@pytest.mark.parametrize("date", SPOT_DATES)
def test_each_ablation_is_the_construction_with_exactly_one_choice_changed(date, prices, macro, nested):
    s = bt.snapshot_at(pd.Timestamp(date), prices, macro, nested.predictions, nested.skill)
    weights = {strategy.key: strategy.decide(s).weights for strategy in bt.build_strategies()}
    budget = 0.10

    def build(confidence=VIEW_CONFIDENCE, overlay=None, views=s.skilled_views):
        return cn.harbour_construction(s.lw_cov, s.ml_cov, views, confidence, budget, overlay_vol_cov=overlay)

    def same(key, expected):
        pd.testing.assert_series_equal(weights[key], expected, check_names=False, rtol=0, atol=1e-12, obj=key)

    same("robo_3", build().weights)
    same("abl_no_band", build().weights)                                   # the band acts in the simulation, not the target
    same("abl_no_overlay", build().core)
    same("abl_ewma_overlay", build(overlay=s.ewma_cov).weights)
    same("abl_no_views", build(confidence=0.0).weights)
    same("abl_conf_100", build(confidence=1.0).weights)
    same("abl_v2", build(views=s.views).weights)                           # v2: the raw forecasts at face value
    # v1: the ML covariance used for the prior, the posterior and the constraint, raw views, no overlay.
    reference = pd.Series(REFERENCE_WEIGHTS).reindex(s.ml_cov.index)
    prior = implied_equilibrium_returns(s.ml_cov, reference, RISK_AVERSION)
    same("abl_v1", max_return_for_vol(black_litterman(prior, s.ml_cov, s.views, VIEW_CONFIDENCE), s.ml_cov, budget))


def test_ablations_react_only_to_the_inputs_they_are_built_from(prices, macro, nested):
    date = pd.Timestamp("2018-06-29")
    base = _weights_at(date, prices, macro, nested.predictions, nested.skill)
    benchmarks = ("equal_weight", "sixty_forty", "min_variance", "max_sharpe_sample")

    flipped = nested.predictions.assign(ret_pred=0.02 - nested.predictions["ret_pred"])
    other_views = _weights_at(date, prices, macro, flipped, nested.skill)
    for key in ("abl_no_views", *benchmarks):
        pd.testing.assert_series_equal(base[key], other_views[key], rtol=0, atol=1e-12)
    for key in ("robo_3", "abl_v1", "abl_v2", "abl_no_overlay", "abl_ewma_overlay", "abl_conf_100", "abl_no_band"):
        assert (base[key] - other_views[key]).abs().max() > 1e-3, key

    # The volatility forecast drives the overlay and, through the score, the size of the skill-scaled tilt.
    # The raw-view core (v2) ignores it, so only its overlay reacts.
    wilder = nested.predictions.assign(vol_pred=nested.predictions["vol_pred"] * 3.0)
    other_vol = _weights_at(date, prices, macro, wilder, nested.skill)
    for key in benchmarks:
        pd.testing.assert_series_equal(base[key], other_vol[key], rtol=0, atol=1e-12)
    for key in ("robo_3", "abl_v1", "abl_v2", "abl_no_views", "abl_conf_100", "abl_no_band", "abl_no_overlay",
                "abl_ewma_overlay"):
        assert (base[key] - other_vol[key]).abs().max() > 1e-3, key


def test_the_skill_input_moves_only_the_strategies_that_use_skill_scaled_views(prices, macro, nested):
    date = pd.Timestamp("2018-06-29")
    assert nested.skill.loc[bt.month_label(date)] > 0.0
    base = _weights_at(date, prices, macro, nested.predictions, nested.skill)
    unskilled = _weights_at(date, prices, macro, nested.predictions, nested.skill * 0.0)
    for key in set(ALL_KEYS) - set(SKILL_VIEW_KEYS):               # benchmarks, raw-view ablations and no-views
        pd.testing.assert_series_equal(base[key], unskilled[key], rtol=0, atol=1e-12, obj=key)
    for key in SKILL_VIEW_KEYS:
        assert (base[key] - unskilled[key]).abs().max() > 1e-3, key
    # No skill, no views: the Balanced strategy is then exactly its no-views self.
    s = bt.snapshot_at(date, prices, macro, nested.predictions, nested.skill)
    no_views = cn.harbour_construction(s.lw_cov, s.ml_cov, s.views, 0.0, 0.10).weights
    pd.testing.assert_series_equal(unskilled["robo_3"], no_views, check_names=False, rtol=0, atol=1e-12)


def test_more_confidence_in_the_views_moves_the_core_further_from_the_no_views_one(prices, macro, nested):
    s = bt.snapshot_at(pd.Timestamp("2018-06-29"), prices, macro, nested.predictions, nested.skill)
    cores = {c: cn.harbour_construction(s.lw_cov, s.ml_cov, s.skilled_views, c, 0.10).core for c in (0.0, 0.25, 1.0)}
    assert 0 < (cores[0.25] - cores[0.0]).abs().sum() < (cores[1.0] - cores[0.0]).abs().sum()


def test_before_the_model_has_a_track_record_there_are_no_views_at_all(run, nested):
    """With fewer than 24 months of out-of-sample history the IC is 0, so the views equal the prior."""
    quiet = [d for d in run.targets["robo_3"].index if nested.skill.loc[bt.month_label(d)] == 0.0]
    assert len(quiet) == fc.NESTED_MIN_HISTORY_MONTHS and quiet[0] == pd.Timestamp("2012-03-30")
    assert quiet == list(run.targets["robo_3"].index[:len(quiet)])        # the quiet months come first, with no gaps
    for key in ("robo_3", "abl_no_band", "abl_conf_100"):                  # same budget and overlay as abl_no_views
        pd.testing.assert_frame_equal(run.targets[key].loc[quiet], run.targets["abl_no_views"].loc[quiet],
                                      rtol=0, atol=1e-9, obj=key)
    later = run.targets["robo_3"].index[len(quiet):]
    assert (run.targets["robo_3"].loc[later] - run.targets["abl_no_views"].loc[later]).abs().max().max() > 1e-3


def test_the_skill_scaled_tilt_is_small_next_to_the_raw_forecasts_and_the_equilibrium_prior(prices, macro, nested):
    """In v2 the raw views were nearly three times the prior; sized by skill the tilt is a fraction of it."""
    dates, _ = bt.backtest_window(prices.index, nested.predictions)
    tilt, raw, anchor = [], [], []
    for date in dates[fc.NESTED_MIN_HISTORY_MONTHS::12]:                 # once a year, after the track record exists
        s = bt.snapshot_at(date, prices, macro, nested.predictions, nested.skill)
        prior = cn.equilibrium_prior(s.lw_cov)
        tilt.append((s.skilled_views - prior).abs().mean())
        raw.append((s.views - prior).abs().mean())
        anchor.append(prior.abs().mean())
    assert 0.0 < np.mean(tilt) < np.mean(raw) / 4.0
    assert np.mean(tilt) < np.mean(anchor) < np.mean(raw)


def test_ewma_volatility_follows_the_riskmetrics_recursion():
    returns = np.array([0.01, -0.02, 0.015, 0.0, -0.005, 0.02])
    prices = pd.DataFrame({"X": 100.0 * np.exp(np.cumsum(np.r_[0.0, returns]))},
                          index=pd.bdate_range("2020-01-01", periods=len(returns) + 1))
    variance = returns[0] ** 2
    for r in returns[1:]:
        variance = 0.94 * variance + 0.06 * r ** 2
    assert bt.ewma_volatility(prices)["X"] == pytest.approx(np.sqrt(variance * TRADING_DAYS), rel=1e-12)


def test_the_ewma_covariance_uses_the_forecast_modules_ewma_volatility_and_the_ledoit_wolf_correlation(prices, macro, nested):
    date = pd.Timestamp("2019-05-31")
    s = bt.snapshot_at(date, prices, macro, nested.predictions, nested.skill)
    expected = fc.features_asof(prices, macro, date)["ewma_vol"]
    np.testing.assert_allclose(np.sqrt(np.diag(s.ewma_cov)), expected.to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(bt._correlation(s.ewma_cov).to_numpy(), bt._correlation(s.lw_cov).to_numpy(), atol=1e-6)


# ------------------------------------------------------------------ snapshot inputs

def test_snapshot_inputs_follow_the_documented_windows(prices, macro, nested):
    date = pd.Timestamp("2019-05-31")
    s = bt.snapshot_at(date, prices, macro, nested.predictions, nested.skill)
    monthly = monthly_returns(prices.loc[:date]).tail(SAMPLE_MEAN_LOOKBACK_MONTHS)
    pd.testing.assert_series_equal(s.sample_mu, monthly.mean() * MONTHS)
    pd.testing.assert_frame_equal(s.sample_cov, monthly.cov() * MONTHS)
    window = daily_returns(prices.loc[:date]).tail(COV_LOOKBACK_DAYS)
    assert len(window) == COV_LOOKBACK_DAYS and window.index[-1] == date
    assert s.rf == pytest.approx(macro.loc[date, "IRX"] / 100.0)
    forecasts = nested.predictions.xs(bt.month_label(date), level="date").reindex(list(TICKERS))
    np.testing.assert_allclose(s.views.to_numpy(), 12.0 * forecasts["ret_pred"].to_numpy())
    np.testing.assert_allclose(np.diag(s.ml_cov), forecasts["vol_pred"].to_numpy() ** 2, rtol=1e-9)
    np.testing.assert_allclose(bt._correlation(s.ml_cov).to_numpy(), bt._correlation(s.lw_cov).to_numpy(), atol=1e-6)


def test_snapshot_views_are_the_raw_forecasts_and_the_skill_scaled_ones(prices, macro, nested):
    date = pd.Timestamp("2019-05-31")
    s = bt.snapshot_at(date, prices, macro, nested.predictions, nested.skill)
    forecasts = nested.predictions.xs(bt.month_label(date), level="date").reindex(list(TICKERS))
    assert s.ic == nested.skill.loc[bt.month_label(date)] > 0.0
    expected = cn.skill_scaled_views(cn.equilibrium_prior(s.lw_cov), forecasts["ret_pred"], forecasts["vol_pred"], s.ic)
    pd.testing.assert_series_equal(s.skilled_views, expected, rtol=0, atol=1e-15)
    assert (s.skilled_views - cn.equilibrium_prior(s.lw_cov)).abs().max() > 0.0
    early = bt.snapshot_at(pd.Timestamp("2013-06-28"), prices, macro, nested.predictions, nested.skill)
    assert early.ic == 0.0
    pd.testing.assert_series_equal(early.skilled_views, cn.equilibrium_prior(early.lw_cov), check_names=False,
                                   rtol=0, atol=0)


def test_only_month_end_trading_days_are_accepted(prices, macro, nested):
    for not_a_rebalance_day in ("2015-06-15", "2015-06-28", "2015-06-30 12:00"):   # mid-month, Sunday, off-calendar
        with pytest.raises(ValueError, match="not a month-end trading day"):
            bt.snapshot_at(pd.Timestamp(not_a_rebalance_day), prices, macro, nested.predictions, nested.skill)


def test_missing_forecasts_raise_a_clear_error(prices, macro, nested):
    with pytest.raises(KeyError, match="No ML forecasts"):
        bt.snapshot_at(pd.Timestamp("2026-10-30"), prices, macro, nested.predictions, nested.skill)


def test_a_missing_skill_value_raises_a_clear_error(prices, macro, nested):
    label = bt.month_label(pd.Timestamp("2018-06-29"))
    with pytest.raises(KeyError, match="No view skill"):
        bt.snapshot_at(pd.Timestamp("2018-06-29"), prices, macro, nested.predictions, nested.skill.drop(label))


def test_checked_weights_cleans_dust_and_rejects_bad_portfolios():
    dusty = pd.Series(np.r_[np.full(13, 1.0 / 13 - 1e-9), -5e-9], index=TICKERS)     # solver noise, inside tolerance
    clean = bt.checked_weights(dusty)
    assert clean.min() == 0.0 and clean.sum() == pytest.approx(1.0, abs=1e-15)
    bad = [pd.Series(1.0 / 14, index=TICKERS) * 1.1,                     # does not add up to 1
           pd.Series(np.r_[np.full(13, 0.1), -0.3], index=TICKERS),     # short position
           pd.Series(np.r_[np.full(13, 1.0 / 13), np.nan], index=TICKERS)]
    for weights in bad:
        with pytest.raises(ValueError, match="Invalid target weights"):
            bt.checked_weights(weights)


# ------------------------------------------------------------------ no look-ahead

@pytest.mark.parametrize("date", SPOT_DATES)
def test_weights_at_a_date_are_the_same_when_the_data_is_cut_at_that_date(date, prices, macro, nested):
    cut = pd.Timestamp(date)
    label = bt.month_label(cut)
    labels = nested.predictions.index.get_level_values("date")
    full = _weights_at(cut, prices, macro, nested.predictions, nested.skill)
    truncated = _weights_at(cut, prices.loc[:cut], macro.loc[:cut], nested.predictions[labels <= label],
                            nested.skill[nested.skill.index <= label])
    for key in ALL_KEYS:
        pd.testing.assert_series_equal(full[key], truncated[key], rtol=0, atol=1e-12, obj=key)


@pytest.mark.parametrize("date", SPOT_DATES[:3])
def test_weights_do_not_change_when_everything_after_the_date_is_replaced_by_noise(date, prices, macro, nested):
    cut = pd.Timestamp(date)
    label = bt.month_label(cut)
    rng = np.random.default_rng(7)
    later = prices.index > cut
    noisy_prices, noisy_macro = prices.copy(), macro.copy()
    noisy_prices.loc[later] = rng.uniform(10.0, 500.0, size=(int(later.sum()), prices.shape[1]))
    noisy_macro.loc[later] = rng.uniform(0.5, 40.0, size=(int(later.sum()), macro.shape[1]))
    noisy_preds = nested.predictions.copy()
    after = noisy_preds.index.get_level_values("date") > label
    noisy_preds.loc[after] = rng.uniform(0.01, 0.5, size=(int(after.sum()), 2))
    noisy_skill = nested.skill.copy()
    noisy_skill[noisy_skill.index > label] = rng.uniform(-0.5, 0.5, size=int((noisy_skill.index > label).sum()))
    real = _weights_at(cut, prices, macro, nested.predictions, nested.skill)
    scrambled = _weights_at(cut, noisy_prices, noisy_macro, noisy_preds, noisy_skill)
    for key in ALL_KEYS:
        pd.testing.assert_series_equal(real[key], scrambled[key], rtol=0, atol=1e-12, obj=key)


def test_targets_are_reproducible(run, prices, macro, nested):
    dates = run.targets["robo_3"].index[:6]
    again = bt.build_targets(bt.build_strategies(), dates, prices, macro, nested.predictions, nested.skill)
    for key in ALL_KEYS:
        pd.testing.assert_frame_equal(again.weights[key], run.targets[key].loc[dates], rtol=0, atol=1e-12)
        pd.testing.assert_series_equal(again.scales[key], run.scales[key].loc[dates], rtol=0, atol=1e-12)


# ------------------------------------------------------------------ simulation: drift and costs

def _toy_returns() -> pd.DataFrame:
    """Two assets over five days (Mon 6 Jan to Fri 10 Jan 2020); day 0 is the first rebalance."""
    index = pd.bdate_range("2020-01-06", periods=5)
    return pd.DataFrame({"A": [0.0, 0.10, 0.0, -0.02, 0.01], "B": [0.0, 0.0, 0.0, 0.04, -0.01]}, index=index)


def test_hand_calculation_of_drift_cost_and_turnover():
    returns = _toy_returns()
    targets = pd.DataFrame(0.5, index=[returns.index[0], returns.index[2]], columns=["A", "B"])
    sim = bt.simulate(returns, targets, returns.index[4], cost_bps=10)

    # Period 1: A gains 10% on day 1, so the 50/50 portfolio earns 5% and drifts to 52.38 / 47.62.
    drift_a, drift_b = 0.55 / 1.05, 0.50 / 1.05
    traded = abs(0.5 - drift_a) + abs(0.5 - drift_b)                    # about 4.76% of the portfolio
    cost = 10 / 1e4 * traded
    # Period 2: day 3 gross 0.5*(-2%) + 0.5*(+4%) = 1%; day 4 from the drifted weights 49/52.
    day4 = (0.49 * 1.01 + 0.52 * 0.99) / 1.01 - 1.0
    expected = [0.05, (1.0 + 0.0) * (1.0 - cost) - 1.0, 0.01, day4]
    np.testing.assert_allclose(sim.returns.to_numpy(), expected, rtol=0, atol=1e-15)
    assert list(sim.returns.index) == list(returns.index[1:])
    assert list(sim.turnover.index) == [returns.index[2]]
    assert sim.turnover.iloc[0] == pytest.approx(traded / 2.0, abs=1e-15)       # one-way: half of buys plus sells
    assert sim.turnover.iloc[0] == pytest.approx(0.0238095238, abs=1e-9)


def test_an_unchanged_portfolio_costs_nothing_and_a_single_rebalance_has_no_turnover():
    returns = _toy_returns()
    flat = returns * 0.0
    targets = pd.DataFrame([[0.3, 0.7], [0.3, 0.7]], index=[returns.index[0], returns.index[2]], columns=["A", "B"])
    sim = bt.simulate(flat, targets, returns.index[4], cost_bps=50)
    assert (sim.returns == 0.0).all() and sim.turnover.iloc[0] == 0.0
    only_one = bt.simulate(returns, targets.iloc[:1], returns.index[4], cost_bps=50)
    assert len(only_one.turnover) == 0 and len(only_one.returns) == 4


def test_inside_the_band_nothing_is_traded_and_the_drifted_holdings_carry_on():
    returns = _toy_returns()
    targets = pd.DataFrame(0.5, index=[returns.index[0], returns.index[2]], columns=["A", "B"])
    sim = bt.simulate(returns, targets, returns.index[4], cost_bps=10, band=0.05)

    # After day 1 the holdings are 52.4 / 47.6: 2.4 points off the new 50/50 target, inside the band.
    drift_a, drift_b = 0.55 / 1.05, 0.50 / 1.05
    day3 = drift_a * -0.02 + drift_b * 0.04
    after_a, after_b = drift_a * 0.98, drift_b * 1.04
    day4 = (after_a * 1.01 + after_b * 0.99) / (after_a + after_b) - 1.0
    np.testing.assert_allclose(sim.returns.to_numpy(), [0.05, 0.0, day3, day4], rtol=0, atol=1e-15)
    assert sim.turnover.iloc[0] == 0.0 and not sim.traded.iloc[0]          # no trade, no cost, no turnover


def test_a_band_narrower_than_the_drift_trades_exactly_like_full_rebalancing():
    returns = _toy_returns()
    targets = pd.DataFrame(0.5, index=[returns.index[0], returns.index[2]], columns=["A", "B"])
    narrow = bt.simulate(returns, targets, returns.index[4], cost_bps=10, band=0.02)       # drift is 2.4 points
    full = bt.simulate(returns, targets, returns.index[4], cost_bps=10, band=0.0)
    assert narrow.traded.iloc[0] and full.traded.iloc[0]
    pd.testing.assert_series_equal(narrow.returns, full.returns, rtol=0, atol=0)
    pd.testing.assert_series_equal(narrow.turnover, full.turnover, rtol=0, atol=0)


def test_the_band_is_measured_against_the_holdings_not_against_the_previous_target():
    index = pd.bdate_range("2020-01-06", periods=8)
    flat = pd.DataFrame(0.0, index=index, columns=["A", "B"])
    targets = pd.DataFrame([[0.50, 0.50], [0.54, 0.46], [0.58, 0.42]], index=[index[0], index[3], index[6]],
                           columns=["A", "B"])
    sim = bt.simulate(flat, targets, index[7], cost_bps=10, band=0.05)
    # 4 points off the holdings: keep them.  Then 8 points off (but only 4 off the previous target): trade.
    assert list(sim.traded) == [False, True]
    assert sim.turnover.iloc[0] == 0.0 and sim.turnover.iloc[1] == pytest.approx(0.08, abs=1e-15)
    assert sim.returns.loc[index[6]] == pytest.approx(-10 / 1e4 * 0.16, abs=1e-15)         # 16% of the portfolio traded
    assert (sim.returns.drop(index[6]) == 0.0).all()


def test_the_first_purchase_is_never_subject_to_the_band():
    returns = _toy_returns()
    targets = pd.DataFrame([[0.9, 0.1], [0.9, 0.1]], index=[returns.index[0], returns.index[2]], columns=["A", "B"])
    sim = bt.simulate(returns, targets, returns.index[4], cost_bps=10, band=0.99)
    assert sim.returns.iloc[0] == pytest.approx(0.9 * 0.10, abs=1e-15)               # fully invested at the target from day one


def test_simulation_must_end_after_the_last_rebalance():
    returns = _toy_returns()
    targets = pd.DataFrame(0.5, index=[returns.index[0], returns.index[2]], columns=["A", "B"])
    with pytest.raises(ValueError):
        bt.simulate(returns, targets, returns.index[2])


def test_equal_weight_daily_returns_match_buy_and_hold_on_real_prices(run, prices):
    """From a rebalance, equal weights held without trading are worth the average price relative."""
    targets = run.targets["equal_weight"]
    first, second = targets.index[0], targets.index[1]
    net = run.simulations["equal_weight"].returns
    period = prices.loc[first:second].iloc[1:]
    average_relative = (period / prices.loc[first]).mean(axis=1)
    value = (1.0 + net.loc[period.index]).cumprod()
    before_trade = period.index[:-1]
    np.testing.assert_allclose(value.loc[before_trade], average_relative.loc[before_trade], rtol=1e-12)

    drifted = (period.iloc[-1] / prices.loc[first]) / average_relative.iloc[-1] / len(TICKERS)
    traded = float((1.0 / len(TICKERS) - drifted).abs().sum())
    cost = TRANSACTION_COST_BPS / 1e4 * traded
    assert value.iloc[-1] == pytest.approx(average_relative.iloc[-1] * (1.0 - cost), rel=1e-12)
    assert run.simulations["equal_weight"].turnover.iloc[0] == pytest.approx(traded / 2.0, rel=1e-9)


def _share_count_wealth(prices: pd.DataFrame, targets: pd.DataFrame, end: pd.Timestamp, band: float,
                        cost_bps: float) -> tuple[float, list[bool]]:
    """Independent check of the simulation: hold share counts, test the band on market values, pay costs."""
    dates = list(targets.index)
    price = prices.to_numpy()
    at = {d: price[prices.index.get_loc(d)] for d in dates + [end]}
    wealth = 1.0
    shares = targets.iloc[0].to_numpy() * wealth / at[dates[0]]
    traded: list[bool] = []
    for k, date in enumerate(dates[1:], start=1):
        values = shares * at[date]
        wealth, weights = values.sum(), values / values.sum()
        new_target = targets.iloc[k].to_numpy()
        traded.append(bool(np.abs(new_target - weights).max() > band))
        if traded[-1]:
            wealth *= 1.0 - cost_bps / 1e4 * np.abs(new_target - weights).sum()
            shares = new_target * wealth / at[date]
    return float((shares * at[end]).sum()), traded


@pytest.mark.parametrize("key", ["robo_3", "robo_5", "abl_no_band", "equal_weight"])
def test_banded_simulation_agrees_with_an_independent_share_count_simulation(key, run, prices):
    strategy = {s.key: s for s in run.strategies}[key]
    wealth, traded = _share_count_wealth(prices, run.targets[key], run.end, strategy.band, TRANSACTION_COST_BPS)
    sim = run.simulations[key]
    assert list(sim.traded) == traded
    assert (1.0 + sim.returns).prod() == pytest.approx(wealth, rel=1e-9)


def test_the_band_cuts_turnover_and_the_number_of_trades_compared_with_rebalancing_in_full(run):
    banded, full = run.simulations["robo_3"], run.simulations["abl_no_band"]
    pd.testing.assert_frame_equal(run.targets["robo_3"], run.targets["abl_no_band"], rtol=0, atol=0)   # same targets
    assert banded.turnover.mean() < full.turnover.mean()
    assert full.traded.all() and 0 < banded.traded.sum() < len(banded.traded)
    assert (banded.turnover[~banded.traded] == 0.0).all() and (banded.turnover[banded.traded] > 0.0).all()


def test_strategies_without_a_band_trade_every_month(run):
    for key in BAND_FREE_KEYS:
        assert run.simulations[key].traded.all(), key


def test_transaction_costs_strictly_reduce_returns_for_every_strategy(run, prices):
    asset_returns = daily_returns(prices)
    for strategy in run.strategies:
        costly = run.simulations[strategy.key]
        free = bt.simulate(asset_returns, run.targets[strategy.key], run.end, cost_bps=0, band=strategy.band)
        assert (1.0 + costly.returns).prod() < (1.0 + free.returns).prod(), strategy.key
        assert (costly.returns <= free.returns + 1e-15).all(), strategy.key


def test_cost_drag_equals_the_product_of_the_per_rebalance_costs(run, prices):
    """Costs only scale the portfolio's value, so with and without costs the weights are the same."""
    asset_returns = daily_returns(prices)
    bands = {s.key: s.band for s in run.strategies}
    for key in ("robo_3", "equal_weight", "max_sharpe_sample"):
        free = bt.simulate(asset_returns, run.targets[key], run.end, cost_bps=0, band=bands[key])
        costly = run.simulations[key]
        ratio = (1.0 + costly.returns).prod() / (1.0 + free.returns).prod()
        expected = np.prod(1.0 - 2.0 * TRANSACTION_COST_BPS / 1e4 * costly.turnover.to_numpy())
        assert ratio == pytest.approx(expected, rel=1e-12), key


def test_every_strategy_has_a_return_for_every_trading_day_of_the_test(run, prices):
    expected = prices.index[(prices.index > run.start) & (prices.index <= run.end)]
    for key, sim in run.simulations.items():
        assert sim.returns.index.equals(expected), key
        assert np.isfinite(sim.returns.to_numpy()).all(), key
        assert len(sim.turnover) == len(run.targets[key]) - 1, key


# ------------------------------------------------------------------ metrics on synthetic series

def test_constant_daily_return_has_the_textbook_growth_and_no_risk():
    r = 0.0004
    m = _metrics(_series([r] * 252))
    assert m["cagr"] == pytest.approx((1 + r) ** 252 - 1, rel=1e-12)
    assert m["total_return"] == pytest.approx((1 + r) ** 252 - 1, rel=1e-12)
    assert m["volatility"] == pytest.approx(0.0, abs=1e-12)
    assert m["max_drawdown"] == 0.0 and m["calmar"] == 0.0
    assert m["sharpe"] == 0.0 and m["sortino"] == 0.0                    # no risk: ratios are defined as 0
    assert m["var_95"] == 0.0 and m["cvar_95"] == 0.0                    # there is no loss to report
    assert m["avg_turnover"] == 0.0


def test_cagr_uses_252_trading_days_per_year():
    two_years = _series([0.0003] * (2 * TRADING_DAYS))
    assert _metrics(two_years)["cagr"] == pytest.approx(1.0003 ** 252 - 1, rel=1e-12)
    half_year = _series([0.0003] * (TRADING_DAYS // 2))
    assert _metrics(half_year)["cagr"] == pytest.approx(1.0003 ** 252 - 1, rel=1e-12)


def test_volatility_and_sharpe_of_an_alternating_series():
    n = 100
    m = _metrics(_series([0.02, 0.0] * (n // 2)))
    daily_std = 0.01 * math.sqrt(n / (n - 1))
    assert m["volatility"] == pytest.approx(daily_std * math.sqrt(252), rel=1e-12)
    assert m["sharpe"] == pytest.approx(0.01 / daily_std * math.sqrt(252), rel=1e-12)
    assert m["cagr"] == pytest.approx((1.02 ** 50) ** (252 / n) - 1, rel=1e-12)


def test_sharpe_is_measured_on_returns_in_excess_of_the_risk_free_rate():
    n = 100
    r = _series([0.002, 0.0] * (n // 2))
    m = _metrics(r, rf=0.0004)
    daily_std = 0.001 * math.sqrt(n / (n - 1))
    assert m["sharpe"] == pytest.approx((0.001 - 0.0004) / daily_std * math.sqrt(252), rel=1e-12)
    assert m["volatility"] == pytest.approx(daily_std * math.sqrt(252), rel=1e-12)     # volatility is of raw returns


def test_sortino_penalises_only_the_downside():
    m = _metrics(_series([0.02, -0.01] * 50))
    downside = math.sqrt(0.5 * 0.01 ** 2)
    assert m["sortino"] == pytest.approx(0.005 / downside * math.sqrt(252), rel=1e-12)
    only_gains = _metrics(_series([0.02, 0.01] * 50))
    assert only_gains["sortino"] == 0.0                                  # no downside: ratio defined as 0


def test_max_drawdown_and_calmar_on_a_known_path():
    m = _metrics(_series([0.10, -0.20, 0.05]))
    assert m["max_drawdown"] == pytest.approx(-0.20, abs=1e-12)          # 1.1 -> 0.88 is a 20% fall
    assert m["calmar"] == pytest.approx(m["cagr"] / 0.20, rel=1e-12)


def test_drawdown_includes_a_loss_on_the_very_first_day():
    assert _metrics(_series([-0.05, 0.01, 0.01]))["max_drawdown"] == pytest.approx(-0.05, abs=1e-12)


def test_value_at_risk_and_expected_shortfall_on_a_uniform_grid():
    grid = _series(np.linspace(-0.02, 0.02, 101))
    m = _metrics(grid)
    assert m["var_95"] == pytest.approx(0.018, abs=1e-12)                # 5th percentile of the grid
    assert m["cvar_95"] == pytest.approx(0.019, abs=1e-12)               # mean of the six worst days
    assert m["cvar_95"] >= m["var_95"]


def test_best_and_worst_calendar_months_compound_the_daily_returns():
    r = pd.Series([0.01, 0.01, -0.02, -0.02, 0.005],
                  index=pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-04", "2020-03-02"]))
    m = _metrics(r)
    assert m["best_month"] == pytest.approx(1.01 ** 2 - 1, rel=1e-12)
    assert m["worst_month"] == pytest.approx(0.98 ** 2 - 1, rel=1e-12)


def test_a_risk_free_series_with_gaps_is_rejected_rather_than_hidden_in_a_zero_sharpe():
    returns = _series([0.001, -0.002, 0.003])
    short_rf = pd.Series(0.0001, index=returns.index[:2])
    with pytest.raises(ValueError, match="risk-free series"):
        bt.performance_metrics(returns, short_rf, pd.Series(dtype=float))


def test_average_turnover_is_the_mean_of_the_rebalance_turnovers():
    assert _metrics(_series([0.001, -0.001] * 10), turnover=[0.1, 0.3, 0.2])["avg_turnover"] == pytest.approx(0.2)


def test_equity_and_drawdown_curves():
    r = _series([0.10, -0.20, 0.05, 0.30])
    equity = bt.equity_curve(r, pd.Timestamp("2019-12-31"))
    assert equity.iloc[0] == 1.0 and equity.index[0] == pd.Timestamp("2019-12-31") and len(equity) == 5
    np.testing.assert_allclose(equity.to_numpy(), [1.0, 1.1, 0.88, 0.924, 1.2012], rtol=1e-12)
    drawdown = bt.drawdown_curve(equity)
    np.testing.assert_allclose(drawdown.to_numpy(), [0.0, 0.0, -0.2, -0.16, 0.0], atol=1e-12)


def test_weekly_dates_are_the_last_trading_day_of_each_week_plus_the_two_ends():
    index = pd.bdate_range("2020-01-01", "2020-02-28").drop(pd.Timestamp("2020-01-17"))   # a Friday holiday
    weekly = bt.weekly_dates(index)
    assert weekly[0] == index[0] and weekly[-1] == index[-1]
    assert pd.Timestamp("2020-01-16") in weekly and pd.Timestamp("2020-01-17") not in weekly
    assert pd.Timestamp("2020-01-24") in weekly and weekly.isin(index).all()
    assert weekly.is_monotonic_increasing and weekly.is_unique
    mid_week_end = bt.weekly_dates(pd.bdate_range("2020-01-06", "2020-01-22"))
    assert mid_week_end[-1] == pd.Timestamp("2020-01-22")                 # a Wednesday: the test's last day is kept


# ------------------------------------------------------------------ the JSON payload

def _floats(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _floats(item)
    elif isinstance(value, list):
        for item in value:
            yield from _floats(item)
    elif isinstance(value, float):
        yield value


def test_payload_has_the_spec_layout(payload):
    assert set(payload) == {"generated_at_utc", "start", "end", "cost_bps", "view_confidence", "rebalance_band",
                            "dates", "strategies", "risk_targeting", "model_selection", "view_skill"}
    assert payload["rebalance_band"] == REBALANCE_BAND
    assert payload["start"] == "2012-03-30" and payload["end"] == "2026-10-30"
    assert payload["cost_bps"] == TRANSACTION_COST_BPS and payload["view_confidence"] == VIEW_CONFIDENCE
    assert payload["dates"][0] == payload["start"] and payload["dates"][-1] == payload["end"]
    assert [s["key"] for s in payload["strategies"]] == ALL_KEYS
    for entry in payload["strategies"]:
        expected = {"key", "label", "group", "target_vol", "description", "metrics", "equity", "drawdown", "weights_last"}
        if entry["key"] in OVERLAY_KEYS:
            expected |= {"overlay_share", "avg_scale"}
        assert set(entry) == expected, entry["key"]
        assert isinstance(entry["description"], str) and entry["description"].endswith(".")
        assert set(entry["metrics"]) == METRIC_KEYS
        assert len(entry["equity"]) == len(entry["drawdown"]) == len(payload["dates"])
        assert entry["equity"][0] == 1.0 and entry["drawdown"][0] == 0.0
        assert max(entry["drawdown"]) <= 0.0
        assert list(entry["weights_last"]) == list(TICKERS)
        assert sum(entry["weights_last"].values()) == pytest.approx(1.0, abs=1e-5)


def test_payload_is_strict_json_with_floats_rounded_to_six_places(payload):
    text = json.dumps(payload, allow_nan=False)                           # raises on NaN or infinity
    assert all(math.isfinite(x) and round(x, 6) == x for x in _floats(json.loads(text)))


def test_payload_dates_are_weekly_trading_days(payload, prices):
    dates = pd.to_datetime(payload["dates"])
    assert dates.isin(prices.index).all() and dates.is_monotonic_increasing and dates.is_unique
    assert (np.diff(dates.to_numpy()).astype("timedelta64[D]").astype(int) <= 8).all()
    inner = dates[1:-1]
    assert (inner.day_of_week >= 3).all()                                   # Friday, or Thursday before a Friday holiday


def test_payload_equity_and_metrics_agree(payload, run):
    for entry in payload["strategies"]:
        metrics = entry["metrics"]
        assert entry["equity"][-1] == pytest.approx(1.0 + metrics["total_return"], abs=2e-6), entry["key"]
        assert min(entry["drawdown"]) >= metrics["max_drawdown"] - 1e-6, entry["key"]    # weekly points can miss a trough
        assert metrics["max_drawdown"] < 0 < metrics["volatility"], entry["key"]
        assert metrics["var_95"] <= metrics["cvar_95"] and metrics["worst_month"] < 0 < metrics["best_month"]
        assert 0.0 <= metrics["avg_turnover"] <= 1.0
    assert payload["strategies"][0]["metrics"]["avg_turnover"] < payload["strategies"][6]["metrics"]["avg_turnover"]


def test_payload_metrics_are_recomputable_from_the_simulated_returns(payload, run):
    for entry in payload["strategies"]:
        sim = run.simulations[entry["key"]]
        again = bt.performance_metrics(sim.returns, run.rf_daily, sim.turnover)
        for name, value in again.items():
            assert entry["metrics"][name] == pytest.approx(value, abs=1e-6), (entry["key"], name)


def test_overlay_statistics_are_the_share_of_months_de_risked_and_the_average_scale(payload, run):
    by_key = {s["key"]: s for s in payload["strategies"]}
    for key in OVERLAY_KEYS:
        scales = run.scales[key]
        assert by_key[key]["overlay_share"] == pytest.approx((scales < 1.0).mean(), abs=1e-6), key
        assert by_key[key]["avg_scale"] == pytest.approx(scales.mean(), abs=1e-6), key
        assert 0.0 < by_key[key]["overlay_share"] < 1.0 and 0.0 < by_key[key]["avg_scale"] < 1.0, key
    assert not {"overlay_share", "avg_scale"} & set(by_key["equal_weight"])
    assert not {"overlay_share", "avg_scale"} & set(by_key["abl_no_overlay"])


def test_risk_targeting_compares_realised_volatility_with_the_profile_target(payload):
    rows = payload["risk_targeting"]
    assert [r["level"] for r in rows] == [1, 2, 3, 4, 5]
    assert [r["name"] for r in rows] == [p["name"] for p in PROFILES]
    by_key = {s["key"]: s for s in payload["strategies"]}
    for row, profile in zip(rows, PROFILES):
        assert row["target_vol"] == profile["target_vol"]
        assert row["realized_vol"] == by_key[f"robo_{profile['level']}"]["metrics"]["volatility"]
        # The volatility is rounded to 6 places before it is divided by the target, which is worth up to 5e-7 / 0.04.
        assert row["ratio"] == pytest.approx(row["realized_vol"] / row["target_vol"], abs=2e-5)
    assert [r["realized_vol"] for r in rows] == sorted(r["realized_vol"] for r in rows)   # riskier profile, more risk


def test_model_selection_is_recorded_in_the_payload(payload, nested):
    assert payload["model_selection"] == nested.selection
    assert payload["model_selection"][0] == {"from": "2012-03-31", "vol": "har", "ret": "hist_mean"}


def test_view_skill_records_the_ic_that_sized_the_views_at_every_rebalance(payload, run, nested):
    path = payload["view_skill"]
    assert [item["from"] for item in path] == [bt.month_label(d).strftime("%Y-%m-%d") for d in run.targets["robo_3"].index]
    assert all(set(item) == {"from", "ic"} for item in path)
    np.testing.assert_allclose([item["ic"] for item in path],
                               [nested.skill.loc[bt.month_label(d)] for d in run.targets["robo_3"].index], atol=1e-6)
    assert all(item["ic"] == 0.0 for item in path[:fc.NESTED_MIN_HISTORY_MONTHS])
    assert all(0.0 < item["ic"] < 0.2 for item in path[fc.NESTED_MIN_HISTORY_MONTHS:])


# ------------------------------------------------------------------ continuity with the earlier designs

@pytest.mark.parametrize("key,record", [("abl_v1", V1_RESULT), ("abl_v2", V2_RESULT)])
def test_the_earlier_designs_still_reproduce_their_recorded_results(key, record, payload):
    """v1 (ML covariance, raw views) and v2 (Ledoit-Wolf core, raw views, overlay, band) are kept as ablations.

    Their numbers were recorded when those designs were the product; matching them to the
    precision recorded shows that the v3 change touched only the views and nothing else.
    """
    metrics = {s["key"]: s["metrics"] for s in payload["strategies"]}[key]
    for name, expected in record.items():
        assert metrics[name] == pytest.approx(expected, abs=RECORD_TOLERANCE[name]), (key, name)


def test_v3_is_v2_with_skill_scaled_views_and_it_trades_less(run):
    """The two share the strategy, overlay and band; they differ from the first month, in which v2 already acts on raw views."""
    v2, v3 = run.targets["abl_v2"], run.targets["robo_3"]
    quiet = v3.index[:fc.NESTED_MIN_HISTORY_MONTHS]
    assert (v2.loc[quiet] - v3.loc[quiet]).abs().max().max() > 1e-3
    assert {s.key: s.band for s in run.strategies}["abl_v2"] == REBALANCE_BAND
    assert run.simulations["abl_v2"].turnover.mean() > run.simulations["robo_3"].turnover.mean()


def test_committed_backtest_file_has_the_same_layout():
    path = Path(CACHE_DIR) / "backtest.json"
    if not path.exists():
        pytest.skip("run python -m robo.backtest to create data/cache/backtest.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [s["key"] for s in saved["strategies"]] == ALL_KEYS
    assert {"dates", "risk_targeting", "model_selection", "view_skill", "cost_bps", "view_confidence",
            "rebalance_band"} <= set(saved)
    assert all("description" in s for s in saved["strategies"])
    assert all(len(s["equity"]) == len(saved["dates"]) for s in saved["strategies"])
