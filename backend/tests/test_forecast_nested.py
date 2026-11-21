"""Tests for nested (look-ahead free) model selection in robo.forecast.

The selection rule is tested on small synthetic score tables so the expected
answer is known by construction.  The end-to-end checks run the walk-forward on
data cut at the end of 2016 to keep the suite fast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from robo import forecast as fc
from robo.config import MIN_TRAIN_MONTHS, RETRAIN_EVERY_MONTHS

CUT = pd.Timestamp("2016-12-31")
REFIT = pd.Timestamp("2015-03-31")      # a refit date with 36 months of history behind it


def _scores(n_months: int, vol_best: str, ret_best: str, start: str = "2012-03-31"):
    """Synthetic monthly QLIKE and IC tables in which one named model is clearly best."""
    months = pd.date_range(start, periods=n_months, freq="ME")
    qlike = pd.DataFrame(0.10, index=months, columns=list(fc.VOL_CANDIDATES))
    qlike[vol_best] = 0.05
    ic = pd.DataFrame(0.0, index=months, columns=list(fc.RET_CANDIDATES))
    ic[ret_best] = 0.10
    return qlike, ic


@pytest.fixture(scope="module")
def short_panel(prices, macro) -> pd.DataFrame:
    return fc.build_panel(prices.loc[:CUT], macro.loc[:CUT])


@pytest.fixture(scope="module")
def short_nested(short_panel) -> fc.NestedPredictions:
    return fc.walk_forward_predictions_nested(short_panel)


@pytest.fixture(scope="module")
def short_oos(short_panel) -> pd.DataFrame:
    return fc._walk_forward(short_panel, MIN_TRAIN_MONTHS, RETRAIN_EVERY_MONTHS).oos


# ------------------------------------------------------------ the selection rule

def test_defaults_are_the_theory_based_models():
    assert fc.NESTED_DEFAULT_MODELS == {"vol": "har", "ret": "hist_mean"}
    assert fc.NESTED_MIN_HISTORY_MONTHS == 24


def test_defaults_are_used_until_24_months_of_history_exist():
    qlike, ic = _scores(30, vol_best="ridge", ret_best="hgb")
    refit_with_23 = qlike.index[23]       # months 0..22 lie before it
    refit_with_24 = qlike.index[24]
    assert fc._nested_choice(qlike, ic, refit_with_23, 24) == {"vol": "har", "ret": "hist_mean"}
    assert fc._nested_choice(qlike, ic, refit_with_24, 24) == {"vol": "ridge", "ret": "hgb"}


def test_choice_follows_lowest_qlike_and_highest_ic():
    qlike, ic = _scores(40, vol_best="random_forest", ret_best="ridge")
    assert fc._nested_choice(qlike, ic, qlike.index[-1], 24) == {"vol": "random_forest", "ret": "ridge"}


def test_choice_ignores_every_month_on_or_after_the_refit_date():
    qlike, ic = _scores(40, vol_best="ridge", ret_best="hgb")
    refit = qlike.index[30]
    before = fc._nested_choice(qlike, ic, refit, 24)
    # Make a different model overwhelmingly better from the refit month onwards.
    qlike.loc[qlike.index >= refit, "ewma"] = -5.0
    ic.loc[ic.index >= refit, "hist_mean"] = 5.0
    assert fc._nested_choice(qlike, ic, refit, 24) == before == {"vol": "ridge", "ret": "hgb"}
    # The same data does flip the choice once the refit date is late enough to see it.
    assert fc._nested_choice(qlike, ic, qlike.index[-1], 24) == {"vol": "ewma", "ret": "hist_mean"}


def test_history_scores_have_one_row_per_month_and_one_column_per_candidate(short_oos):
    qlike, ic = fc._history_scores(short_oos)
    months = short_oos.index.get_level_values("date").unique()
    assert list(qlike.index) == list(months) == list(ic.index)
    assert list(qlike.columns) == list(fc.VOL_CANDIDATES)
    assert list(ic.columns) == list(fc.RET_CANDIDATES)
    assert np.isfinite(qlike.to_numpy()).all() and np.isfinite(ic.to_numpy()).all()


# ------------------------------------------------------------ nested predictions

def test_predictions_have_the_layout_of_walk_forward_predictions(short_panel, short_nested):
    plain = fc.walk_forward_predictions(short_panel)
    assert list(short_nested.predictions.columns) == ["vol_pred", "ret_pred"]
    assert short_nested.predictions.index.equals(plain.index)
    assert np.isfinite(short_nested.predictions.to_numpy()).all()
    assert (short_nested.predictions["vol_pred"] > 0).all()


def test_selection_has_one_entry_per_annual_refit(short_nested):
    starts = pd.to_datetime([s["from"] for s in short_nested.selection])
    assert starts[0] == pd.Timestamp("2012-03-31")
    assert (np.diff(starts.to_period("M").astype(int)) == RETRAIN_EVERY_MONTHS).all()
    for entry in short_nested.selection:
        assert set(entry) == {"from", "vol", "ret"}
        assert entry["vol"] in fc.VOL_CANDIDATES and entry["ret"] in fc.RET_CANDIDATES


def test_first_two_refits_use_the_defaults(short_nested):
    # Refits in 2012-03 and 2013-03 have 0 and 12 months of history: fewer than 24.
    for entry in short_nested.selection[:2]:
        assert (entry["vol"], entry["ret"]) == ("har", "hist_mean")


def test_each_block_carries_the_forecasts_of_its_chosen_models(short_nested, short_oos):
    predictions, dates = short_nested.predictions, short_nested.predictions.index.get_level_values("date")
    starts = [pd.Timestamp(s["from"]) for s in short_nested.selection] + [pd.Timestamp.max]
    for entry, begin, end in zip(short_nested.selection, starts, starts[1:]):
        mask = (dates >= begin) & (dates < end)
        assert mask.any()
        expected = short_oos.loc[predictions.index[mask]]
        np.testing.assert_array_equal(predictions.loc[mask, "vol_pred"], expected[f"vol_{entry['vol']}"])
        np.testing.assert_array_equal(predictions.loc[mask, "ret_pred"], expected[f"ret_{entry['ret']}"])


def test_selection_agrees_with_a_direct_recomputation_from_past_months(short_nested, short_oos):
    """At each refit, rank the candidates by hand on the months before it and compare."""
    qlike, ic = fc._history_scores(short_oos)
    for entry in short_nested.selection:
        refit = pd.Timestamp(entry["from"])
        past = qlike[qlike.index < refit]
        if len(past) < fc.NESTED_MIN_HISTORY_MONTHS:
            continue
        assert entry["vol"] == past.mean().idxmin()
        assert entry["ret"] == ic[ic.index < refit].mean().idxmax()


# ------------------------------------------------------------ leakage

def test_cutting_the_data_later_does_not_change_earlier_choices_or_forecasts(prices, macro, short_panel,
                                                                              short_nested):
    full = fc.walk_forward_predictions_nested(fc.build_panel(prices, macro))
    n = len(short_nested.selection)
    assert full.selection[:n] == short_nested.selection
    shared = short_nested.predictions.index
    pd.testing.assert_frame_equal(full.predictions.loc[shared], short_nested.predictions)


def test_scrambled_future_rows_change_neither_the_choice_nor_earlier_forecasts(short_panel, short_nested):
    """Rewrite every row from the refit date onwards (features and outcomes); the choice at the refit must hold."""
    rng = np.random.default_rng(0)
    corrupted = short_panel.copy()
    future = corrupted.index.get_level_values("date") >= REFIT
    numeric = corrupted.columns.difference([c for c in corrupted.columns if c.startswith("cls_")])
    noise = rng.lognormal(0.0, 1.0, size=(int(future.sum()), len(numeric)))
    corrupted.loc[future, numeric] = corrupted.loc[future, numeric].to_numpy() * noise
    redone = fc.walk_forward_predictions_nested(corrupted)

    kept = [s for s in short_nested.selection if pd.Timestamp(s["from"]) <= REFIT]
    assert kept[-1]["from"] == "2015-03-31"
    assert redone.selection[:len(kept)] == kept
    before = short_nested.predictions.index.get_level_values("date") < REFIT
    pd.testing.assert_frame_equal(redone.predictions.loc[short_nested.predictions.index[before]],
                                  short_nested.predictions[before])


def test_a_panel_too_short_for_one_block_is_rejected(short_panel):
    months = short_panel.index.get_level_values("date").unique().sort_values()
    tiny = short_panel[short_panel.index.get_level_values("date") <= months[MIN_TRAIN_MONTHS - 1]]
    with pytest.raises(ValueError):
        fc.walk_forward_predictions_nested(tiny)
