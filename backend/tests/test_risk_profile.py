"""Tests for the suitability questionnaire and its scoring."""
from __future__ import annotations

import pytest

from robo.risk_profile import PROFILES, QUESTIONS, profile_for_level, score_answers

CAPACITY_IDS = ["age", "horizon", "income", "emergency_fund", "share_of_assets"]
WILLINGNESS_IDS = ["objective", "drawdown_reaction", "loss_tolerance", "experience"]
QUESTION = {q["id"]: q for q in QUESTIONS}


def value_with_points(qid: str, points: int) -> int:
    """The option value of question ``qid`` that earns exactly ``points``."""
    return next(o["value"] for o in QUESTION[qid]["options"] if o["points"] == points)


def make_answers(capacity: int = 4, willingness: int = 4, **overrides: int) -> dict[str, int]:
    """A full answer set earning ``capacity`` points on every capacity question and ``willingness`` on the rest."""
    answers = {qid: value_with_points(qid, capacity) for qid in CAPACITY_IDS}
    answers.update({qid: value_with_points(qid, willingness) for qid in WILLINGNESS_IDS})
    answers.update(overrides)
    return answers


HIGHEST = make_answers(4, 4)
LOWEST = make_answers(0, 0)


# ---------------------------------------------------------------- structure

def test_questions_have_the_ids_and_dimensions_in_the_spec():
    assert [q["id"] for q in QUESTIONS if q["dimension"] == "capacity"] == CAPACITY_IDS
    assert [q["id"] for q in QUESTIONS if q["dimension"] == "willingness"] == WILLINGNESS_IDS
    assert len(QUESTIONS) == 9


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: q["id"])
def test_every_question_has_four_or_five_options_scored_zero_to_four(question):
    options = question["options"]
    assert 4 <= len(options) <= 5
    assert [o["value"] for o in options] == list(range(len(options)))
    points = [o["points"] for o in options]
    assert min(points) == 0 and max(points) == 4
    assert all(0 <= p <= 4 for p in points)
    assert len({o["label"] for o in options}) == len(options)
    assert question["text"].endswith(("?", "."))
    assert question["help"]


def test_profiles_match_the_spec():
    assert [(p["level"], p["name"], p["target_vol"]) for p in PROFILES] == [
        (1, "Conservative", 0.04),
        (2, "Moderately Conservative", 0.07),
        (3, "Balanced", 0.10),
        (4, "Growth", 0.13),
        (5, "Aggressive", 0.16),
    ]
    assert all(p["description"] and p["typical_mix"] for p in PROFILES)


def test_option_values_used_by_the_rules_have_the_meaning_the_rules_assume():
    """The hard caps and warnings refer to option positions, so pin down what those positions say."""

    def label(qid: str, value: int) -> str:
        return QUESTION[qid]["options"][value]["label"]

    assert label("age", 4) == "65 or over"
    assert label("horizon", 0).startswith("Under 2 years")
    assert label("horizon", 1).startswith("2 to under 5 years")
    assert label("emergency_fund", 0) == "None"
    assert label("experience", 0).startswith("None")


# ------------------------------------------------------------------ scoring

def test_all_highest_answers_give_level_five():
    result = score_answers(HIGHEST)
    assert result["level"] == 5
    assert result["profile"]["name"] == "Aggressive"
    assert result["capacity"] == {"score": 100.0, "level": 5}
    assert result["willingness"] == {"score": 100.0, "level": 5}
    assert result["caps_applied"] == [] and result["warnings"] == []


def test_all_lowest_answers_give_level_one():
    result = score_answers(LOWEST)
    assert result["level"] == 1
    assert result["profile"]["target_vol"] == 0.04
    assert result["capacity"]["score"] == 0.0 and result["willingness"]["score"] == 0.0
    # The hard rules would also say level 1 or more, so none of them changes the outcome.
    assert result["binding"] == "both" and result["caps_applied"] == []


def test_scores_are_scaled_to_a_hundred_and_levels_come_from_twenty_point_bands():
    # 13 of 20 capacity points and 8 of 16 willingness points.
    answers = {
        "age": value_with_points("age", 4), "horizon": value_with_points("horizon", 3),
        "income": value_with_points("income", 2), "emergency_fund": value_with_points("emergency_fund", 2),
        "share_of_assets": value_with_points("share_of_assets", 2),
        "objective": value_with_points("objective", 2), "drawdown_reaction": value_with_points("drawdown_reaction", 2),
        "loss_tolerance": value_with_points("loss_tolerance", 2), "experience": value_with_points("experience", 2),
    }
    result = score_answers(answers)
    assert result["capacity"] == {"score": 65.0, "level": 4}
    assert result["willingness"] == {"score": 50.0, "level": 3}
    assert result["level"] == 3


def capacity_answers_with_total(total: int) -> dict[str, int]:
    """Best willingness answers, and capacity answers that add up to ``total`` of the 20 capacity points."""
    answers = make_answers(0, 4)
    remaining = total
    for qid in CAPACITY_IDS:
        points = min(4, remaining)
        answers[qid] = value_with_points(qid, points)
        remaining -= points
    return answers


@pytest.mark.parametrize(
    "total, level",
    [(0, 1), (3, 1), (4, 2), (7, 2), (8, 3), (11, 3), (12, 4), (15, 4), (16, 5), (20, 5)],
)
def test_capacity_levels_follow_twenty_point_bands(total, level):
    """3 of 20 points is a score of 15 (level 1), 4 is exactly 20 (level 2), 16 is exactly 80 (level 5)."""
    result = score_answers(capacity_answers_with_total(total))
    assert result["capacity"]["score"] == 5.0 * total
    assert result["capacity"]["level"] == level


# ------------------------------------------------------------------ binding

def test_lower_dimension_binds_when_willingness_is_low():
    result = score_answers(make_answers(capacity=4, willingness=0, experience=value_with_points("experience", 2)))
    assert result["capacity"]["level"] == 5
    assert result["willingness"]["level"] < 5
    assert result["level"] == result["willingness"]["level"]
    assert result["binding"] == "willingness"


def test_lower_dimension_binds_when_capacity_is_low():
    result = score_answers(make_answers(capacity=0, willingness=4))
    assert result["capacity"]["level"] == 1
    assert result["level"] == 1
    assert result["binding"] == "capacity"


def test_binding_is_both_when_the_dimensions_agree():
    result = score_answers(make_answers(capacity=2, willingness=2))
    assert result["capacity"]["level"] == result["willingness"]["level"] == 3
    assert result["binding"] == "both"


def test_level_is_always_the_minimum_of_the_two_dimensions_without_rules():
    for capacity in range(5):
        for willingness in range(1, 5):  # willingness 0 would trip the no-experience rule
            result = score_answers(make_answers(capacity, willingness))
            assert result["level"] == min(result["capacity"]["level"], result["willingness"]["level"])


# ---------------------------------------------------------------- hard caps

@pytest.mark.parametrize(
    "override, level, binding_message",
    [
        ({"horizon": 0}, 1, "Your horizon is under two years, so the profile is limited to Conservative."),
        (
            {"emergency_fund": 0},
            2,
            "You have no emergency fund, so the profile is limited to Moderately Conservative.",
        ),
        (
            {"experience": 0},
            3,
            "You have no investment experience, so the profile is limited to Balanced.",
        ),
    ],
    ids=["horizon", "emergency_fund", "experience"],
)
def test_each_hard_cap_triggers_with_its_own_message(override, level, binding_message):
    result = score_answers(make_answers(4, 4, **override))
    assert result["level"] == level
    assert result["binding"] == "rule"
    assert result["caps_applied"] == [binding_message]
    assert binding_message in result["reasons"]
    assert result["profile"]["level"] == level


def test_the_strictest_of_several_caps_decides_and_all_are_reported():
    result = score_answers(make_answers(4, 4, horizon=0, emergency_fund=0, experience=0))
    assert result["level"] == 1
    assert len(result["caps_applied"]) == 3


def test_a_cap_is_not_reported_when_the_scores_are_already_lower():
    result = score_answers(make_answers(0, 0, horizon=0))
    assert result["level"] == 1
    assert result["caps_applied"] == []
    assert result["binding"] == "both"


# ----------------------------------------------------------------- warnings

def test_inconsistent_answers_warn_when_levels_differ_by_two_or_more():
    result = score_answers(make_answers(capacity=4, willingness=1))
    assert result["capacity"]["level"] - result["willingness"]["level"] >= 2
    assert any("far apart" in w and "adviser" in w for w in result["warnings"])


def test_no_inconsistency_warning_when_levels_differ_by_one():
    # Capacity level 5 against willingness level 4.
    answers = make_answers(4, 4, loss_tolerance=value_with_points("loss_tolerance", 2),
                           experience=value_with_points("experience", 2))
    result = score_answers(answers)
    assert result["capacity"]["level"] - result["willingness"]["level"] == 1
    assert not any("far apart" in w for w in result["warnings"])


@pytest.mark.parametrize(
    "override",
    [{"horizon": 1}, {"horizon": 0}, {"experience": 0}],
    ids=["horizon_2_to_5y", "horizon_under_2y", "no_experience"],
)
def test_age_65_plus_with_short_horizon_or_no_experience_is_flagged_as_vulnerable(override):
    result = score_answers(make_answers(4, 4, age=4, **override))
    assert any("65 or over" in w and "licensed adviser" in w for w in result["warnings"])


def test_vulnerable_warning_names_both_reasons_when_both_apply():
    result = score_answers(make_answers(4, 4, age=4, horizon=1, experience=0))
    (warning,) = [w for w in result["warnings"] if "65 or over" in w]
    assert "five years" in warning and "no investment experience" in warning


@pytest.mark.parametrize(
    "override",
    [{"age": 4}, {"age": 3, "horizon": 0}, {"age": 3, "experience": 0}, {"age": 4, "horizon": 2}],
    ids=["65_long_horizon_experienced", "64_short_horizon", "64_no_experience", "65_five_year_horizon"],
)
def test_no_vulnerable_warning_outside_the_rule(override):
    result = score_answers(make_answers(4, 4, **override))
    assert not any("65 or over" in w for w in result["warnings"])


# ------------------------------------------------------------------ reasons

def test_reasons_explain_the_binding_dimension_and_the_answers_behind_it():
    answers = make_answers(4, 4, drawdown_reaction=0, loss_tolerance=1)
    result = score_answers(answers)
    text = " ".join(result["reasons"])
    assert result["binding"] == "willingness"
    assert "willingness to take risk is the lower" in text
    assert "Sell everything to avoid further losses" in text
    assert "Up to HKD 5,000 (5%)" in text


def test_reasons_for_a_capacity_limit_name_the_weak_financial_answers():
    result = score_answers(make_answers(4, 4, emergency_fund=1, share_of_assets=0))
    text = " ".join(result["reasons"])
    assert result["binding"] == "capacity"
    assert "capacity for loss is the lower" in text
    assert "your emergency savings" in text and "Over 75%" in text


def test_reasons_for_a_rule_say_what_the_scores_alone_would_have_given():
    result = score_answers(make_answers(4, 4, horizon=0))
    text = " ".join(result["reasons"])
    assert "suitability rule" in text and "Aggressive" in text


# --------------------------------------------------------------- validation

def test_missing_ids_are_named():
    answers = dict(HIGHEST)
    del answers["age"], answers["income"]
    with pytest.raises(ValueError, match=r"Missing answers for: age, income"):
        score_answers(answers)


def test_unknown_ids_are_named():
    with pytest.raises(ValueError, match=r"Unknown question ids: shoe_size"):
        score_answers({**HIGHEST, "shoe_size": 1})


@pytest.mark.parametrize("bad", [5, -1, 99, "2", 2.5, None, True], ids=repr)
def test_invalid_option_values_are_rejected(bad):
    with pytest.raises(ValueError, match=r"Invalid answer for 'age'"):
        score_answers({**HIGHEST, "age": bad})


def test_every_problem_is_reported_in_one_message():
    answers = dict(HIGHEST)
    del answers["horizon"]
    answers["age"] = 17
    answers["extra"] = 0
    with pytest.raises(ValueError) as error:
        score_answers(answers)
    message = str(error.value)
    assert "horizon" in message and "extra" in message and "'age'" in message


def test_answers_must_be_a_mapping():
    with pytest.raises(ValueError, match="mapping"):
        score_answers([0] * 9)  # type: ignore[arg-type]


# ------------------------------------------------------------------- shape

def test_result_has_the_documented_shape_and_does_not_change_the_input():
    answers = make_answers(3, 2)
    snapshot = dict(answers)
    result = score_answers(answers)
    assert answers == snapshot
    assert set(result) == {
        "level", "profile", "capacity", "willingness", "binding", "caps_applied", "reasons", "warnings",
    }
    assert set(result["profile"]) == {"level", "name", "target_vol", "description", "typical_mix"}
    assert result["binding"] in {"capacity", "willingness", "both", "rule"}
    assert result["reasons"] and all(isinstance(r, str) and r for r in result["reasons"])
    assert score_answers(answers) == result


def test_profile_for_level_returns_a_copy_and_rejects_bad_levels():
    profile = profile_for_level(3)
    assert profile["name"] == "Balanced"
    profile["name"] = "changed"
    assert PROFILES[2]["name"] == "Balanced"
    for bad in (0, 6, "3", True, None):
        with pytest.raises(ValueError):
            profile_for_level(bad)  # type: ignore[arg-type]
