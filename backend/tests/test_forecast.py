"""Tests for robo.forecast: feature and target construction, leakage, selection, forecasts.

The heavy walk-forward runs on prices cut at the end of 2016 so the suite stays
fast; the live-forecast test uses the full snapshot with the model choice fixed.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from robo import forecast as fc
from robo.config import MIN_TRAIN_MONTHS, RETRAIN_EVERY_MONTHS, TICKERS, TRADING_DAYS
from robo.data import daily_log_returns, load_macro, load_prices, monthly_returns, risk_free_daily

CUT = pd.Timestamp("2016-12-31")
LEAK_DATE = pd.Timestamp("2014-07-31")
PRED_COLS = [f"vol_{k}" for k in fc.VOL_CANDIDATES] + [f"ret_{k}" for k in fc.RET_CANDIDATES]


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    return load_prices()


@pytest.fixture(scope="module")
def macro() -> pd.DataFrame:
    return load_macro()


@pytest.fixture(scope="module")
def panel(prices, macro) -> pd.DataFrame:
    return fc.build_panel(prices, macro)


@pytest.fixture(scope="module")
def short(prices, macro):
    """Data to the end of 2016: its panel and the out-of-sample predictions of every candidate."""
    p, m = prices.loc[:CUT], macro.loc[:CUT]
    pan = fc.build_panel(p, m)
    return p, m, pan, fc._walk_forward(pan, MIN_TRAIN_MONTHS, RETRAIN_EVERY_MONTHS).oos


# ---------------------------------------------------------------- features

def test_panel_has_no_missing_values_and_all_tickers(panel):
    assert not panel.isna().any().any()
    assert list(panel.columns) == fc.FEATURE_COLUMNS + fc.TARGET_COLUMNS
    per_date = panel.groupby(level="date").size()
    assert (per_date == len(TICKERS)).all()


def test_panel_starts_after_the_252_day_warmup(panel, prices):
    first_complete_feature_day = prices.index[TRADING_DAYS]
    assert panel.index.get_level_values("date").min() >= first_complete_feature_day


def test_feature_values_match_a_manual_calculation(panel, prices):
    date, ticker = pd.Timestamp("2015-06-30"), "SPY"
    log_ret = daily_log_returns(prices)[ticker].loc[:date]
    row = panel.loc[(date, ticker)]
    assert row["lrv_21"] == pytest.approx(np.log(log_ret.iloc[-21:].std() * np.sqrt(TRADING_DAYS)))
    assert row["lrv_252"] == pytest.approx(np.log(log_ret.iloc[-252:].std() * np.sqrt(TRADING_DAYS)))
    downside = np.minimum(log_ret.iloc[-21:], 0.0)
    assert row["log_semivol_21"] == pytest.approx(np.log(np.sqrt((downside ** 2).mean() * TRADING_DAYS)))
    assert row["ret_1m"] == pytest.approx(prices[ticker].loc[:date].iloc[-1] / prices[ticker].loc[:date].iloc[-22] - 1)
    assert row["cls_Equity"] == 1.0 and row["cls_Bonds"] == 0.0


def test_features_asof_matches_panel_row_on_any_date(panel, prices, macro):
    # 2014-05-31 is a Saturday: the label maps to the Friday close, and so must features_asof.
    for date in (pd.Timestamp("2014-05-31"), pd.Timestamp("2019-12-31")):
        live = fc.features_asof(prices, macro, date)
        stored = panel.xs(date, level="date")[fc.FEATURE_COLUMNS]
        assert list(live.index) == list(TICKERS)
        pd.testing.assert_frame_equal(live.sort_index(), stored.sort_index(), check_names=False)


def test_features_asof_works_mid_month_for_the_latest_date(prices, macro):
    latest = fc.features_asof(prices, macro, prices.index[-1])
    assert latest.shape == (len(TICKERS), len(fc.FEATURE_COLUMNS))
    assert not latest.isna().any().any()


def test_features_asof_needs_enough_history(prices, macro):
    with pytest.raises(ValueError, match="Not enough history"):
        fc.features_asof(prices, macro, prices.index[100])


def test_features_ignore_the_future(prices, macro):
    """Scrambling every price after LEAK_DATE must not change a single earlier feature."""
    rng = np.random.default_rng(0)
    noisy_p, noisy_m = prices.copy(), macro.copy()
    future = prices.index > LEAK_DATE
    noisy_p.loc[future] *= rng.uniform(0.5, 1.5, size=(future.sum(), prices.shape[1]))
    noisy_m.loc[future, "VIX"] *= rng.uniform(0.5, 1.5, size=future.sum())
    clean = fc.features_asof(prices, macro, LEAK_DATE)
    scrambled = fc.features_asof(noisy_p, noisy_m, LEAK_DATE)
    pd.testing.assert_frame_equal(clean, scrambled)


# ----------------------------------------------------------------- targets

def test_targets_are_the_next_calendar_month(panel, prices, macro):
    log_ret = daily_log_returns(prices)
    rf = risk_free_daily(macro)
    for date, ticker in [(pd.Timestamp("2013-03-31"), "EEM"), (pd.Timestamp("2020-02-29"), "SPY"),
                         (pd.Timestamp("2025-08-31"), "TLT")]:
        nxt = date + pd.offsets.MonthEnd(1)
        month = (log_ret.index > date) & (log_ret.index <= nxt)
        assert panel.loc[(date, ticker), "rv_next"] == pytest.approx(
            log_ret.loc[month, ticker].std() * np.sqrt(TRADING_DAYS))
        rf_month = np.prod(1.0 + rf.loc[log_ret.index[month]]) - 1.0
        simple = monthly_returns(prices).loc[nxt, ticker]
        assert panel.loc[(date, ticker), "ret_next"] == pytest.approx(simple - rf_month)


def test_last_partial_month_is_dropped_but_scorable(prices, macro):
    """Data ending on 15 Dec 2016: December is incomplete, so the last training row is October."""
    p, m = prices.loc[:"2016-12-15"], macro.loc[:"2016-12-15"]
    pan = fc.build_panel(p, m)
    assert pan.index.get_level_values("date").max() == pd.Timestamp("2016-10-31")
    assert not pan.isna().any().any()
    assert fc.features_asof(p, m, p.index[-1]).shape[0] == len(TICKERS)


def test_full_snapshot_panel_keeps_only_finished_target_months(panel, prices):
    """The last row's target month has finished by the end of the data; the month after has not."""
    last_row = pd.DatetimeIndex([panel.index.get_level_values("date").max()])
    end = prices.index[-1]
    assert fc._month_closed(last_row + pd.offsets.MonthEnd(1), end).all()
    assert not fc._month_closed(last_row + pd.offsets.MonthEnd(2), end).any()


# ---------------------------------------------------------------- leakage

def test_predictions_do_not_use_the_future(short, prices, macro):
    """Cut the data at T and rebuild everything: every candidate's forecast at T is unchanged."""
    _, _, _, full = short
    p, m = prices.loc[:"2014-07-31"], macro.loc[:"2014-07-31"]
    cut_panel = fc.build_panel(p, m)
    assert cut_panel.index.get_level_values("date").max() == pd.Timestamp("2014-06-30")
    cut = fc._walk_forward(cut_panel, MIN_TRAIN_MONTHS, RETRAIN_EVERY_MONTHS).oos
    shared = cut.index
    assert pd.Timestamp("2014-06-30") in shared.get_level_values("date")
    pd.testing.assert_frame_equal(cut[PRED_COLS], full.loc[shared, PRED_COLS])


def test_predictions_ignore_scrambled_future_prices(short, prices, macro):
    """Replace every price after T with noise: forecasts made at or before T do not move."""
    p, m, _, full = short
    rng = np.random.default_rng(1)
    noisy_p, noisy_m = p.copy(), m.copy()
    future = p.index > LEAK_DATE
    noisy_p.loc[future] *= rng.uniform(0.5, 1.5, size=(future.sum(), p.shape[1]))
    noisy_m.loc[future, "VIX"] *= rng.uniform(0.5, 1.5, size=future.sum())
    noisy = fc._walk_forward(fc.build_panel(noisy_p, noisy_m), MIN_TRAIN_MONTHS, RETRAIN_EVERY_MONTHS).oos
    before = full.index.get_level_values("date") <= LEAK_DATE
    assert before.sum() > 0
    pd.testing.assert_frame_equal(noisy.loc[full.index[before], PRED_COLS], full.loc[before, PRED_COLS])
    after = ~before
    assert not np.allclose(noisy.loc[full.index[after], "vol_naive"], full.loc[after, "vol_naive"])


def test_training_rows_are_strictly_before_each_test_block(short):
    _, _, pan, _ = short
    months = pan.index.get_level_values("date").unique().sort_values()
    blocks = fc._blocks(len(months), MIN_TRAIN_MONTHS, RETRAIN_EVERY_MONTHS)
    assert blocks[0][0] == MIN_TRAIN_MONTHS
    assert all(b[0] - a[0] == RETRAIN_EVERY_MONTHS for a, b in zip(blocks, blocks[1:]))
    for block in blocks:
        train, test = fc._split(pan, months, block)
        assert train.index.get_level_values("date").max() < test.index.get_level_values("date").min()
        # Every training target ended on or before the first month being predicted.
        assert (train.index.get_level_values("date") + pd.offsets.MonthEnd(1)).max() <= months[block[0]]


def test_walk_forward_covers_every_month_after_the_minimum_window(short):
    _, _, pan, oos = short
    months = pan.index.get_level_values("date").unique().sort_values()
    predicted = oos.index.get_level_values("date").unique().sort_values()
    assert list(predicted) == list(months[MIN_TRAIN_MONTHS:])
    assert oos.groupby(level="date").size().eq(len(TICKERS)).all()
    assert not oos.isna().any().any()


def test_historical_mean_baseline_is_an_expanding_average(short):
    _, _, pan, oos = short
    months = pan.index.get_level_values("date").unique().sort_values()
    first_block_start = months[MIN_TRAIN_MONTHS]
    train = pan[pan.index.get_level_values("date") < first_block_start]
    expected = train.groupby(level="ticker")["ret_next"].mean()
    got = oos.xs(first_block_start, level="date")["ret_hist_mean"]
    pd.testing.assert_series_equal(got.sort_index(), expected.sort_index(), check_names=False)


# -------------------------------------------------------------- selection

def test_selection_rule_picks_min_qlike_and_max_ic_on_given_tables():
    vol = [{"key": "a", "qlike": 0.07}, {"key": "b", "qlike": 0.05}, {"key": "c", "qlike": 0.06}]
    ret = [{"key": "x", "ic_mean": 0.02}, {"key": "y", "ic_mean": 0.05}, {"key": "z", "ic_mean": -0.01}]
    assert fc.select_models(vol, ret) == {"vol": "b", "ret": "y"}


def test_selected_models_follow_the_rule_on_real_results(short):
    _, _, pan, oos = short
    payload = fc.walk_forward_evaluate(pan)
    vol_rows = payload["volatility"]["models"]
    ret_rows = payload["returns"]["models"]
    assert payload["volatility"]["selected"] == min(vol_rows, key=lambda r: r["qlike"])["key"]
    assert payload["returns"]["selected"] == max(ret_rows, key=lambda r: r["ic_mean"])["key"]
    preds = fc.walk_forward_predictions(pan)
    assert list(preds.columns) == ["vol_pred", "ret_pred"]
    np.testing.assert_allclose(preds["vol_pred"], oos[f"vol_{payload['volatility']['selected']}"])
    np.testing.assert_allclose(preds["ret_pred"], oos[f"ret_{payload['returns']['selected']}"])
    assert (preds["vol_pred"] > 0).all()


# ----------------------------------------------------------------- metrics

def test_qlike_is_zero_when_perfect_and_punishes_underprediction_more():
    actual = np.array([0.10, 0.20])
    assert fc.qlike_loss(actual, actual) == pytest.approx([0.0, 0.0])
    too_low, too_high = fc.qlike_loss(actual, actual * 0.8), fc.qlike_loss(actual, actual * 1.25)
    assert (too_low > too_high).all()


def test_volatility_metrics_for_perfect_and_constant_forecasts():
    actual = np.array([0.1, 0.2, 0.3, 0.4])
    perfect = fc.volatility_metrics(actual, actual)
    assert perfect == pytest.approx({"rmse": 0.0, "mae": 0.0, "r2": 1.0, "qlike": 0.0})
    assert fc.volatility_metrics(actual, np.full(4, actual.mean()))["r2"] == pytest.approx(0.0)


def test_return_metrics_reward_an_accurate_forecast():
    dates = pd.MultiIndex.from_product([pd.date_range("2020-01-31", periods=24, freq="ME"), list("ABCD")],
                                       names=["date", "ticker"])
    rng = np.random.default_rng(3)
    actual = rng.normal(0, 0.03, len(dates))
    oos = pd.DataFrame({"ret_next": actual, "ret_good": actual + rng.normal(0, 0.003, len(dates)),
                        "ret_hist_mean": np.zeros(len(dates))}, index=dates)
    metrics = fc.return_metrics(oos, "good")
    assert metrics["ic_mean"] > 0.9 and metrics["ic_tstat"] > 10
    assert metrics["r2_oos"] > 0.9
    assert metrics["hit_rate"] > 0.9


def test_constant_forecasts_carry_no_ranking_information():
    dates = pd.MultiIndex.from_product([pd.date_range("2020-01-31", periods=3, freq="ME"), list("ABC")],
                                       names=["date", "ticker"])
    oos = pd.DataFrame({"ret_next": [0.01, 0.02, 0.03] * 3, "ret_flat": 0.5}, index=dates)
    assert (fc._monthly_ic(oos, "flat") == 0.0).all()


# ----------------------------------------------------------- report payload

def test_evaluation_payload_has_the_documented_shape(short):
    _, _, pan, oos = short
    payload = fc._json_safe(fc.walk_forward_evaluate(pan))
    json.dumps(payload, allow_nan=False)
    assert {"generated_at_utc", "eval_start", "eval_end", "n_obs", "volatility", "returns"} <= payload.keys()
    assert payload["n_obs"] == len(oos)
    vol = payload["volatility"]
    assert [m["key"] for m in vol["models"]] == list(fc.VOL_CANDIDATES)
    assert {"key", "label", "rmse", "mae", "r2", "qlike"} <= vol["models"][0].keys()
    importance = [f["importance"] for f in vol["feature_importance"]]
    assert importance == sorted(importance, reverse=True)
    assert [row["ticker"] for row in vol["by_asset"]] == list(TICKERS)
    sample = vol["sample"]
    assert sample["ticker"] == "SPY"
    assert len(sample["dates"]) == len(sample["actual"]) == len(sample["predicted"]) == len(sample["naive"])
    ret = payload["returns"]
    assert [m["key"] for m in ret["models"]] == list(fc.RET_CANDIDATES)
    assert {"key", "label", "r2_oos", "ic_mean", "ic_tstat", "hit_rate"} <= ret["models"][0].keys()
    assert ret["models"][0]["r2_oos"] == pytest.approx(0.0)  # the baseline against itself
    assert isinstance(ret["note"], str) and len(ret["note"]) > 40


def test_sensible_models_beat_the_naive_volatility_forecast(short):
    _, _, _, oos = short
    naive = fc.volatility_metrics(oos["rv_next"], oos["vol_naive"])["qlike"]
    best = min(fc.volatility_metrics(oos["rv_next"], oos[f"vol_{k}"])["qlike"] for k in fc.VOL_CANDIDATES)
    assert best < naive


# ---------------------------------------------------------------- forecast

def test_forecast_returns_positive_volatility_for_all_fourteen_tickers(short):
    p, m, _, _ = short
    out = fc.forecast(p, m)
    assert out["asof"] == p.index[-1]
    for key in ("vol", "vol_hist", "views"):
        assert list(out[key].index) == list(TICKERS)
        assert np.isfinite(out[key]).all()
    assert (out["vol"] > 0).all() and (out["vol_hist"] > 0).all()
    assert out["selected"]["vol"] in fc.VOL_CANDIDATES and out["selected"]["ret"] in fc.RET_CANDIDATES


def test_forecast_on_the_latest_snapshot_with_fixed_models(prices, macro, panel):
    models = fc.fit_models(panel, prices.index[-1], selected={"vol": "ridge", "ret": "hist_mean"})
    out = fc.forecast(prices, macro, models=models)
    assert out["asof"] == prices.index[-1]
    assert (out["vol"] > 0).all() and len(out["vol"]) == len(TICKERS)
    expected_views = panel.groupby(level="ticker")["ret_next"].mean().reindex(list(TICKERS)) * 12
    np.testing.assert_allclose(out["views"], expected_views)


def test_fit_models_only_uses_targets_that_had_ended(panel):
    """Mid-June: May's target has finished, June's has not. On the last June weekday both have."""
    mid_june = fc._target_ended(panel, pd.Timestamp("2018-06-15"))
    assert mid_june.index.get_level_values("date").max() == pd.Timestamp("2018-04-30")
    end_june = fc._target_ended(panel, pd.Timestamp("2018-06-29"))
    assert end_june.index.get_level_values("date").max() == pd.Timestamp("2018-05-31")
