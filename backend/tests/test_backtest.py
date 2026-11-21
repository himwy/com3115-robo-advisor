"""Tests for robo.backtest: calendar, weights, look-ahead, costs, drift, metrics and the JSON payload.

Metrics and the simulation are checked on small synthetic inputs whose answers can
be worked out by hand.  The weight, look-ahead and payload checks use one full run
on the committed data snapshot (about twenty seconds, shared by the whole module).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from robo import backtest as bt
from robo import forecast as fc
from robo.config import (
    BACKTEST_START,
    CACHE_DIR,
    COV_LOOKBACK_DAYS,
    MAX_WEIGHT,
    MONTHS,
    SAMPLE_MEAN_LOOKBACK_MONTHS,
    TICKERS,
    TRADING_DAYS,
    TRANSACTION_COST_BPS,
    VIEW_CONFIDENCE,
)
from robo.data import daily_returns, monthly_returns
from robo.optimizer import min_variance
from robo.risk_profile import PROFILES

ALL_KEYS = ["equal_weight", "sixty_forty", "max_sharpe_sample", "min_variance",
            "robo_1", "robo_2", "robo_3", "robo_4", "robo_5",
            "abl_no_ml", "abl_vol_only", "abl_conf_50", "abl_conf_100"]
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


def _weights_at(date: str, prices, macro, predictions) -> dict[str, pd.Series]:
    snapshot = bt.snapshot_at(pd.Timestamp(date), prices, macro, predictions)
    return {s.key: s.weights(snapshot) for s in bt.build_strategies()}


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
    assert set(run.targets) == set(ALL_KEYS)
    for key, targets in run.targets.items():
        assert targets.index.equals(dates), key
        assert list(targets.columns) == list(TICKERS), key


def test_weights_are_valid_at_every_rebalance(run):
    for key, targets in run.targets.items():
        w = targets.to_numpy()
        assert np.isfinite(w).all(), key
        assert (w >= 0.0).all(), key
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-9, err_msg=key)
        if key != "sixty_forty":                                         # 60/40 is a fixed rule, not capped
            assert (w <= MAX_WEIGHT + 1e-9).all(), key


def test_the_optimiser_never_needed_its_fallback(run):
    assert run.solver_fallbacks == 0


def test_fixed_rule_benchmarks_hold_the_same_weights_every_month(run):
    assert np.allclose(run.targets["equal_weight"], 1.0 / len(TICKERS))
    sixty_forty = run.targets["sixty_forty"]
    assert (sixty_forty["SPY"] == 0.6).all() and (sixty_forty["AGG"] == 0.4).all()
    assert (sixty_forty.drop(columns=["SPY", "AGG"]) == 0.0).all().all()


def test_each_profile_stays_inside_its_forecast_volatility_budget(prices, macro, nested):
    for date in SPOT_DATES:
        snapshot = bt.snapshot_at(pd.Timestamp(date), prices, macro, nested.predictions)
        floor = min_variance(snapshot.ml_cov)
        floor_vol = float(np.sqrt(floor @ snapshot.ml_cov @ floor))
        for profile in PROFILES:
            w = bt.harbour_weights(snapshot.ml_cov, snapshot.views, VIEW_CONFIDENCE, profile["target_vol"])
            vol = float(np.sqrt(w @ snapshot.ml_cov @ w))
            assert vol <= max(profile["target_vol"], floor_vol) + 1e-4, (date, profile["level"])


def test_ablations_switch_off_exactly_the_ingredient_they_name(prices, macro, nested):
    date = pd.Timestamp("2018-06-29")
    base = _weights_at(date, prices, macro, nested.predictions)
    flipped = nested.predictions.assign(ret_pred=0.02 - nested.predictions["ret_pred"])
    other_views = _weights_at(date, prices, macro, flipped)
    for key in ("abl_no_ml", "abl_vol_only", "equal_weight", "min_variance", "max_sharpe_sample"):
        pd.testing.assert_series_equal(base[key], other_views[key], rtol=0, atol=1e-12)
    for key in ("robo_3", "abl_conf_50", "abl_conf_100"):
        assert (base[key] - other_views[key]).abs().max() > 1e-3, key

    longer_vol = nested.predictions.assign(vol_pred=nested.predictions["vol_pred"] * 1.4)
    other_vol = _weights_at(date, prices, macro, longer_vol)
    pd.testing.assert_series_equal(base["abl_no_ml"], other_vol["abl_no_ml"], rtol=0, atol=1e-12)
    assert (base["abl_vol_only"] - other_vol["abl_vol_only"]).abs().max() > 1e-3


def test_more_confidence_in_the_views_moves_the_portfolio_further_from_the_no_views_one(prices, macro, nested):
    weights = _weights_at("2018-06-29", prices, macro, nested.predictions)
    gap = {k: (weights[k] - weights["abl_vol_only"]).abs().sum() for k in ("robo_3", "abl_conf_50", "abl_conf_100")}
    assert 0 < gap["robo_3"] < gap["abl_conf_50"] < gap["abl_conf_100"]


# ------------------------------------------------------------------ snapshot inputs

def test_snapshot_inputs_follow_the_documented_windows(prices, macro, nested):
    date = pd.Timestamp("2019-05-31")
    s = bt.snapshot_at(date, prices, macro, nested.predictions)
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


def test_only_month_end_trading_days_are_accepted(prices, macro, nested):
    for not_a_rebalance_day in ("2015-06-15", "2015-06-28", "2015-06-30 12:00"):   # mid-month, Sunday, off-calendar
        with pytest.raises(ValueError, match="not a month-end trading day"):
            bt.snapshot_at(pd.Timestamp(not_a_rebalance_day), prices, macro, nested.predictions)


def test_missing_forecasts_raise_a_clear_error(prices, macro, nested):
    with pytest.raises(KeyError, match="No ML forecasts"):
        bt.snapshot_at(pd.Timestamp("2026-10-30"), prices, macro, nested.predictions)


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
    full = _weights_at(cut, prices, macro, nested.predictions)
    truncated = _weights_at(cut, prices.loc[:cut], macro.loc[:cut], nested.predictions[labels <= label])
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
    real = _weights_at(cut, prices, macro, nested.predictions)
    scrambled = _weights_at(cut, noisy_prices, noisy_macro, noisy_preds)
    for key in ALL_KEYS:
        pd.testing.assert_series_equal(real[key], scrambled[key], rtol=0, atol=1e-12, obj=key)


def test_targets_are_reproducible(run, prices, macro, nested):
    dates = run.targets["robo_3"].index[:6]
    again, _ = bt.build_targets(bt.build_strategies(), dates, prices, macro, nested.predictions)
    for key in ALL_KEYS:
        pd.testing.assert_frame_equal(again[key], run.targets[key].loc[dates], rtol=0, atol=1e-12)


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


def test_transaction_costs_strictly_reduce_returns_for_every_strategy(run, prices):
    asset_returns = daily_returns(prices)
    for strategy in run.strategies:
        costly = run.simulations[strategy.key]
        free = bt.simulate(asset_returns, run.targets[strategy.key], run.end, cost_bps=0)
        assert (1.0 + costly.returns).prod() < (1.0 + free.returns).prod(), strategy.key
        assert (costly.returns <= free.returns + 1e-15).all(), strategy.key


def test_cost_drag_equals_the_product_of_the_per_rebalance_costs(run, prices):
    """Costs only scale the portfolio's value, so with and without costs the weights are the same."""
    asset_returns = daily_returns(prices)
    for key in ("robo_3", "equal_weight", "max_sharpe_sample"):
        free = bt.simulate(asset_returns, run.targets[key], run.end, cost_bps=0)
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
    assert set(payload) == {"generated_at_utc", "start", "end", "cost_bps", "view_confidence", "dates",
                            "strategies", "risk_targeting", "model_selection"}
    assert payload["start"] == "2012-03-30" and payload["end"] == "2026-10-30"
    assert payload["cost_bps"] == TRANSACTION_COST_BPS and payload["view_confidence"] == VIEW_CONFIDENCE
    assert payload["dates"][0] == payload["start"] and payload["dates"][-1] == payload["end"]
    assert [s["key"] for s in payload["strategies"]] == ALL_KEYS
    for entry in payload["strategies"]:
        assert set(entry) == {"key", "label", "group", "target_vol", "metrics", "equity", "drawdown", "weights_last"}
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


def test_risk_targeting_compares_realised_volatility_with_the_profile_target(payload):
    rows = payload["risk_targeting"]
    assert [r["level"] for r in rows] == [1, 2, 3, 4, 5]
    assert [r["name"] for r in rows] == [p["name"] for p in PROFILES]
    by_key = {s["key"]: s for s in payload["strategies"]}
    for row, profile in zip(rows, PROFILES):
        assert row["target_vol"] == profile["target_vol"]
        assert row["realized_vol"] == by_key[f"robo_{profile['level']}"]["metrics"]["volatility"]
        assert row["ratio"] == pytest.approx(row["realized_vol"] / row["target_vol"], abs=1e-5)
    assert [r["realized_vol"] for r in rows] == sorted(r["realized_vol"] for r in rows)   # riskier profile, more risk


def test_model_selection_is_recorded_in_the_payload(payload, nested):
    assert payload["model_selection"] == nested.selection
    assert payload["model_selection"][0] == {"from": "2012-03-31", "vol": "har", "ret": "hist_mean"}


def test_committed_backtest_file_has_the_same_layout():
    path = Path(CACHE_DIR) / "backtest.json"
    if not path.exists():
        pytest.skip("run python -m robo.backtest to create data/cache/backtest.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [s["key"] for s in saved["strategies"]] == ALL_KEYS
    assert {"dates", "risk_targeting", "model_selection", "cost_bps", "view_confidence"} <= set(saved)
    assert all(len(s["equity"]) == len(saved["dates"]) for s in saved["strategies"])
