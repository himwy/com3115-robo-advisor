"""Client risk profiling: the suitability questionnaire and how it is scored.

A suitability assessment answers one question: how much investment risk is it
appropriate for this person to take? Two separate things decide that, and
mixing them up is the classic mistake in retail advice:

* Capacity for loss is financial. It is how much of a fall the person can absorb
  without hurting their life: their age, how long the money can stay invested,
  how secure their income is, whether they hold an emergency fund, and how large
  this investment is relative to everything they own.
* Willingness to take risk is psychological. It is how the person says they
  would feel and act when markets fall: their objective, their reaction to a 20%
  drop, the loss they could live with, and their experience with investing.

Each dimension is scored from 0 to 100 and mapped to one of five profile levels.
The final level is the lower of the two, because a person should not be given
more risk than either their finances or their nerves can carry. This is the
standard approach in suitability practice (SFC Code of Conduct, paragraph 5.2,
requires advice to be suitable in light of the client's financial situation,
investment experience and objectives).

On top of the scores sit three hard rules that no combination of other answers
can override, and two warnings that flag answers needing a human adviser.

The module is pure Python with no state, so the same answers always give the
same result.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from numbers import Integral
from typing import NamedTuple

CAPACITY = "capacity"
WILLINGNESS = "willingness"

# Each question has options numbered 0, 1, 2, ... in the order shown on screen.
# The number is the value the client submits; "points" (0-4) is the risk score.
# Every question awards 0 to 4 points, so each question carries equal weight
# inside its dimension.


def _question(
    qid: str,
    text: str,
    help_text: str,
    dimension: str,
    options: list[tuple[str, int]],
) -> dict:
    """Build one question dict; the option value is its position in ``options``."""
    return {
        "id": qid,
        "text": text,
        "help": help_text,
        "dimension": dimension,
        "options": [
            {"value": value, "label": label, "points": points}
            for value, (label, points) in enumerate(options)
        ],
    }


QUESTIONS: list[dict] = [
    # ---- Capacity for loss: what the client's finances can absorb ----
    _question(
        "age",
        "What is your age?",
        "Younger investors have more years to recover from a fall and to earn new income.",
        CAPACITY,
        [
            ("Under 30", 4),
            ("30 to 44", 3),
            ("45 to 54", 2),
            ("55 to 64", 1),
            ("65 or over", 0),
        ],
    ),
    _question(
        "horizon",
        "How long do you expect to keep this money invested before you need a large part of it?",
        "A home down payment due in three years is a short horizon. Retirement in twenty-five years is a long one. "
        "Markets can stay low for several years, so short horizons call for less risk.",
        CAPACITY,
        [
            ("Under 2 years", 0),
            ("2 to under 5 years", 1),
            ("5 to under 10 years", 2),
            ("10 to under 20 years", 3),
            ("20 years or more", 4),
        ],
    ),
    _question(
        "income",
        "Which statement best describes your income?",
        "A steady income lets you keep investing, and avoid selling, when markets are down.",
        CAPACITY,
        [
            ("I have no regular income at present", 0),
            ("My income is irregular, for example commission, freelance or contract work", 1),
            ("I live on a pension or other fixed income that covers my living costs", 2),
            ("I have a stable salary from one employer", 3),
            ("I have a stable salary and a second source of income, such as rent or a partner's salary", 4),
        ],
    ),
    _question(
        "emergency_fund",
        "How many months of living expenses do you hold in cash or bank deposits, "
        "apart from the money you plan to invest?",
        "If you spend HKD 20,000 a month, six months is HKD 120,000. This buffer stops you being forced to sell "
        "investments at a bad moment.",
        CAPACITY,
        [
            ("None", 0),
            ("Less than 3 months", 1),
            ("3 to under 6 months", 2),
            ("6 to under 12 months", 3),
            ("12 months or more", 4),
        ],
    ),
    _question(
        "share_of_assets",
        "What share of your total savings and investments (not counting your home) does this investment represent?",
        "Putting most of what you own into one portfolio leaves little cushion if it falls.",
        CAPACITY,
        [
            ("Over 75%", 0),
            ("Over 50% up to 75%", 1),
            ("Over 25% up to 50%", 2),
            ("Over 10% up to 25%", 3),
            ("10% or less", 4),
        ],
    ),
    # ---- Willingness to take risk: how the client expects to feel and act ----
    _question(
        "objective",
        "Which statement best describes what you want from this investment?",
        "Higher expected growth always comes with larger and more frequent falls.",
        WILLINGNESS,
        [
            ("Protect my capital, with returns close to a bank deposit", 0),
            ("Steady income with very small ups and downs", 1),
            ("A balance between income and growth", 2),
            ("Long-term growth, accepting noticeable ups and downs", 3),
            ("The highest possible growth, accepting large swings and the chance of big losses", 4),
        ],
    ),
    _question(
        "drawdown_reaction",
        "Your HKD 100,000 portfolio falls 20% to HKD 80,000 within one month. What would you most likely do?",
        "Falls of this size have happened several times in the past twenty years, for example in 2008 and 2020.",
        WILLINGNESS,
        [
            ("Sell everything to avoid further losses", 0),
            ("Sell part of it to reduce my exposure", 1),
            ("Hold, but I would be worried and check it often", 2),
            ("Hold, because falls of this size are normal for investments", 3),
            ("Invest more while prices are lower", 4),
        ],
    ),
    _question(
        "loss_tolerance",
        "On HKD 100,000 invested, what is the largest loss over one year that you could accept "
        "without changing your plans?",
        "Think of money you would not need to find from somewhere else if the loss happened.",
        WILLINGNESS,
        [
            ("None, I cannot accept any loss", 0),
            ("Up to HKD 5,000 (5%)", 1),
            ("Up to HKD 10,000 (10%)", 2),
            ("Up to HKD 20,000 (20%)", 3),
            ("More than HKD 20,000 (over 20%)", 4),
        ],
    ),
    _question(
        "experience",
        "What is the most advanced type of investment you have held before?",
        "Choose the most advanced one. Experience of a real downturn teaches more than any questionnaire.",
        WILLINGNESS,
        [
            ("None, I have never invested", 0),
            ("Bank deposits only", 1),
            ("Funds or ETFs", 2),
            ("Individual stocks or bonds", 3),
            ("Derivatives, leveraged or inverse products", 4),
        ],
    ),
]

PROFILES: list[dict] = [
    {
        "level": 1,
        "name": "Conservative",
        "target_vol": 0.04,
        "description": (
            "Protecting your money comes first. Expect small price movements and returns not far above "
            "bank deposits and short-term bonds. Suits a short horizon or little room for loss."
        ),
        "typical_mix": "Mostly short-term bonds and cash-like ETFs, about 15% in equities",
    },
    {
        "level": 2,
        "name": "Moderately Conservative",
        "target_vol": 0.07,
        "description": (
            "Mainly stable assets with a modest share in growth assets. Expect an occasional fall of a few "
            "percent in a poor year, in return for results above deposits over time."
        ),
        "typical_mix": "Mostly investment-grade bonds, about 30% in equities and some gold",
    },
    {
        "level": 3,
        "name": "Balanced",
        "target_vol": 0.10,
        "description": (
            "A middle path between stability and growth. Expect clear ups and downs, and in a poor year "
            "a loss of around a tenth of the portfolio, in return for growth that aims to beat inflation."
        ),
        "typical_mix": "Roughly half equities and half bonds, with some gold and real estate",
    },
    {
        "level": 4,
        "name": "Growth",
        "target_vol": 0.13,
        "description": (
            "Growth is the main goal. A large share sits in equities, so falls of 15% or more in a poor year "
            "are possible. Suits a long horizon and a secure financial position."
        ),
        "typical_mix": "About 70% in equities, the rest in bonds, gold and real estate",
    },
    {
        "level": 5,
        "name": "Aggressive",
        "target_vol": 0.16,
        "description": (
            "Maximum long-term growth. The portfolio is almost entirely in equity-type assets, with falls of "
            "20% or more in a poor year and recoveries that can take years. Only for long horizons and strong finances."
        ),
        "typical_mix": (
            "Almost all equities across the US, other developed markets and emerging markets, "
            "with little in bonds"
        ),
    },
]

# Short noun phrases used to explain which answers drove the result.
_TOPICS = {
    "age": "your age",
    "horizon": "your investment horizon",
    "income": "your income",
    "emergency_fund": "your emergency savings",
    "share_of_assets": "the share of your assets being invested",
    "objective": "your investment objective",
    "drawdown_reaction": "your reaction to a 20% fall",
    "loss_tolerance": "the largest one-year loss you could accept",
    "experience": "your investment experience",
}

_QUESTION_BY_ID = {q["id"]: q for q in QUESTIONS}
_MAX_LEVEL = len(PROFILES)
_MAX_POINTS = 4    # every question awards 0 to 4 points
_LEVEL_WIDTH = 20  # each profile level covers 20 score points

# Option values (positions in the lists above) that the rules below look for.
_AGE_65_PLUS = 4
_HORIZON_UNDER_2_YEARS = 0
_HORIZON_UNDER_5_YEARS = (0, 1)
_NO_EMERGENCY_FUND = 0
_NO_EXPERIENCE = 0


class _HardCap(NamedTuple):
    """A suitability rule that limits the profile whatever the scores say."""

    applies: Callable[[Mapping[str, int]], bool]
    max_level: int
    cause: str


_HARD_CAPS = (
    _HardCap(lambda a: a["horizon"] == _HORIZON_UNDER_2_YEARS, 1, "Your horizon is under two years"),
    _HardCap(lambda a: a["emergency_fund"] == _NO_EMERGENCY_FUND, 2, "You have no emergency fund"),
    _HardCap(lambda a: a["experience"] == _NO_EXPERIENCE, 3, "You have no investment experience"),
)


def profile_for_level(level: int) -> dict:
    """Return a copy of the profile definition for ``level`` (1 to 5)."""
    if isinstance(level, bool) or not isinstance(level, Integral) or not 1 <= level <= _MAX_LEVEL:
        raise ValueError(f"Risk level must be a whole number from 1 to {_MAX_LEVEL}, got {level!r}.")
    return dict(PROFILES[int(level) - 1])


def _validate(answers: Mapping[str, int]) -> None:
    """Raise ValueError, naming every problem, unless each question has one valid answer."""
    if not isinstance(answers, Mapping):
        raise ValueError("Answers must be a mapping of question id to option value.")
    problems = []
    missing = [qid for qid in _QUESTION_BY_ID if qid not in answers]
    if missing:
        problems.append(f"Missing answers for: {', '.join(missing)}.")
    unknown = [str(qid) for qid in answers if qid not in _QUESTION_BY_ID]
    if unknown:
        problems.append(f"Unknown question ids: {', '.join(unknown)}.")
    for qid, question in _QUESTION_BY_ID.items():
        if qid not in answers:
            continue
        valid = [option["value"] for option in question["options"]]
        value = answers[qid]
        if isinstance(value, bool) or not isinstance(value, Integral) or value not in valid:
            problems.append(f"Invalid answer for '{qid}': {value!r} (valid values: {', '.join(map(str, valid))}).")
    if problems:
        raise ValueError(" ".join(problems))


def _points(qid: str, value: int) -> int:
    """Points awarded for choosing option ``value`` on question ``qid``."""
    return _QUESTION_BY_ID[qid]["options"][value]["points"]


def _label(qid: str, value: int) -> str:
    """Text of the option the client chose on question ``qid``."""
    return _QUESTION_BY_ID[qid]["options"][value]["label"]


def _dimension_score(answers: Mapping[str, int], dimension: str) -> float:
    """Points earned in a dimension as a percentage of the points available (0 to 100)."""
    ids = [q["id"] for q in QUESTIONS if q["dimension"] == dimension]
    earned = sum(_points(qid, answers[qid]) for qid in ids)
    available = sum(max(o["points"] for o in _QUESTION_BY_ID[qid]["options"]) for qid in ids)
    return 100.0 * earned / available


def _level_from_score(score: float) -> int:
    """Map a 0-100 score to a level: each 20-point band is one level, 80 and above is level 5."""
    return 1 + min(_MAX_LEVEL - 1, int(score // _LEVEL_WIDTH))


def _binding_limit(capacity_level: int, willingness_level: int, final_level: int) -> str:
    """Name what set the final level: a rule, the lower dimension, or both when they tie."""
    if final_level < min(capacity_level, willingness_level):
        return "rule"
    if capacity_level < willingness_level:
        return CAPACITY
    if willingness_level < capacity_level:
        return WILLINGNESS
    return "both"


def _caps_that_bind(answers: Mapping[str, int], scored_level: int) -> list[_HardCap]:
    """Hard rules that actually pull the level below what the scores alone would give."""
    return [cap for cap in _HARD_CAPS if cap.applies(answers) and cap.max_level < scored_level]


def _profile_name(level: int) -> str:
    return PROFILES[level - 1]["name"]


def _cap_message(cap: _HardCap) -> str:
    """Explain a binding rule in one sentence, naming the level it limits the client to."""
    return f"{cap.cause}, so the profile is limited to {_profile_name(cap.max_level)}."


def _warnings(answers: Mapping[str, int], capacity_level: int, willingness_level: int) -> list[str]:
    """Flags that call for a conversation with an adviser rather than a different score."""
    warnings = []
    if abs(capacity_level - willingness_level) >= 2:
        warnings.append(
            f"Your capacity for loss (level {capacity_level}) and your willingness to take risk "
            f"(level {willingness_level}) are far apart. The lower one is used, but an adviser should "
            "go through these answers with you before you invest."
        )
    if answers["age"] == _AGE_65_PLUS:
        reasons = []
        if answers["horizon"] in _HORIZON_UNDER_5_YEARS:
            reasons.append("expect to need the money within five years")
        if answers["experience"] == _NO_EXPERIENCE:
            reasons.append("have no investment experience")
        if reasons:
            warnings.append(
                f"You are 65 or over and {' and '.join(reasons)}, which can make a client more vulnerable "
                "to investment losses. Please speak to a licensed adviser before investing."
            )
    return warnings


def _weakest_and_strongest(answers: Mapping[str, int], dimensions: tuple[str, ...]) -> tuple[list[str], list[str]]:
    """Up to two answers that held the score down, and up to two that lifted it, as readable phrases."""
    chosen = [
        (_points(q["id"], answers[q["id"]]), q["id"])
        for q in QUESTIONS
        if q["dimension"] in dimensions
    ]
    def phrase(qid: str) -> str:
        return f"{_TOPICS[qid]} (\"{_label(qid, answers[qid])}\")"

    weakest = [phrase(qid) for points, qid in sorted(chosen, key=lambda item: item[0])[:2] if points < _MAX_POINTS]
    strongest = [phrase(qid) for points, qid in sorted(chosen, key=lambda item: -item[0])[:2] if points == _MAX_POINTS]
    return weakest, strongest


def _reasons(
    answers: Mapping[str, int],
    capacity: dict,
    willingness: dict,
    binding: str,
    scored_level: int,
    caps: list[_HardCap],
) -> list[str]:
    """Plain-English account of how the result came about and which answers drove it."""
    reasons = [
        f"Your capacity for loss scored {capacity['score']:.0f} out of 100 (level {capacity['level']}, "
        f"{_profile_name(capacity['level'])}) and your willingness to take risk scored {willingness['score']:.0f} "
        f"(level {willingness['level']}, {_profile_name(willingness['level'])})."
    ]
    if binding == CAPACITY:
        reasons.append(
            "Your capacity for loss is the lower of the two and sets your profile. Even if you are comfortable "
            "with swings, your finances limit how much risk is prudent."
        )
    elif binding == WILLINGNESS:
        reasons.append(
            "Your willingness to take risk is the lower of the two and sets your profile. Your finances could "
            "carry more risk, but a portfolio you would abandon in a fall does not serve you."
        )
    elif binding == "both":
        reasons.append("Your finances and your comfort with risk point to the same level, so both set your profile.")
    else:
        reasons.append(
            f"A suitability rule limits your profile (see below). Your scores alone would have supported "
            f"{_profile_name(scored_level)}."
        )
    reasons.extend(_cap_message(cap) for cap in caps)

    limiting = {CAPACITY: (CAPACITY,), WILLINGNESS: (WILLINGNESS,)}.get(binding, (CAPACITY, WILLINGNESS))
    weakest, strongest = _weakest_and_strongest(answers, limiting)
    if weakest:
        reasons.append("Answers that held your score down most: " + "; ".join(weakest) + ".")
    if strongest:
        reasons.append("Answers that supported a higher level: " + "; ".join(strongest) + ".")
    return reasons


def score_answers(answers: dict[str, int]) -> dict:
    """Turn questionnaire answers into a risk profile.

    ``answers`` maps each of the nine question ids to the chosen option value.
    The steps follow standard suitability practice:

    1. Score capacity for loss and willingness to take risk separately, each
       from 0 to 100, and convert each to a level from 1 to 5.
    2. Take the lower level, so neither finances nor temperament is overridden.
    3. Apply hard rules (horizon under two years, no emergency fund, no
       investment experience) that cap the level whatever the scores say. A rule
       is reported only when it actually lowers the result.
    4. Add warnings for inconsistent answers and for potentially vulnerable
       clients, which need an adviser's attention.

    Returns the dict documented in SPEC.md. ``binding`` says what decided the
    level: ``"capacity"``, ``"willingness"``, ``"both"`` when they tie, or
    ``"rule"`` when a hard cap pulled it lower still.

    Raises ValueError for missing or unknown question ids and for option values
    that are not offered for the question.
    """
    _validate(answers)
    capacity_score = _dimension_score(answers, CAPACITY)
    willingness_score = _dimension_score(answers, WILLINGNESS)
    capacity = {"score": round(capacity_score, 1), "level": _level_from_score(capacity_score)}
    willingness = {"score": round(willingness_score, 1), "level": _level_from_score(willingness_score)}

    scored_level = min(capacity["level"], willingness["level"])
    caps = _caps_that_bind(answers, scored_level)
    level = min([scored_level] + [cap.max_level for cap in caps])
    binding = _binding_limit(capacity["level"], willingness["level"], level)

    return {
        "level": level,
        "profile": profile_for_level(level),
        "capacity": capacity,
        "willingness": willingness,
        "binding": binding,
        "caps_applied": [_cap_message(cap) for cap in caps],
        "reasons": _reasons(answers, capacity, willingness, binding, scored_level, caps),
        "warnings": _warnings(answers, capacity["level"], willingness["level"]),
    }
