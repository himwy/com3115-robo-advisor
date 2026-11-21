"""Tests for the FastAPI app: every endpoint, validation, the audit trail, refresh and static serving.

Requests go through ``fastapi.testclient.TestClient``. The audit log is redirected
to a temporary file, the result files of the backtest and the model evaluation
are replaced by temporary fixtures, and the network is blocked, so the tests
neither depend on other scripts having run nor touch the real data folder.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from robo import advisor, api, data
from robo.api import app, create_app
from robo.config import MAX_WEIGHT, MODEL_VERSION, OVERLAY_ASSET, REBALANCE_BAND, TICKERS
from robo.risk_profile import PROFILES, QUESTIONS, score_answers

PORTFOLIO_KEYS = {
    "advice_id", "timestamp_utc", "asof", "level", "profile_name", "target_vol", "amount", "expected_return",
    "volatility", "sharpe", "risk_free", "holdings", "by_class", "frontier", "profile_points", "asset_points",
    "projection", "overlay", "method",
}
HOLDING_KEYS = {
    "ticker", "name", "asset_class", "weight", "core_weight", "amount", "prior_return", "ml_alpha", "ml_view",
    "posterior_return", "ml_vol", "hist_vol", "risk_contribution",
}
PROFILE_RESULT_KEYS = {
    "level", "profile", "capacity", "willingness", "binding", "caps_applied", "reasons", "warnings", "profile_id",
}
ADVICE_KEYS = {
    "event", "advice_id", "profile_id", "timestamp_utc", "level", "target_vol", "amount", "view_confidence",
    "method_default", "weights", "overlay_scale", "model_version", "data_asof",
}
PROFILE_EVENT_KEYS = {"event", "profile_id", "timestamp_utc", "answers", "result"}
BALANCED = {"level": 3, "amount": 100000, "target_vol": None, "view_confidence": 0.25, "profile_id": None}


@pytest.fixture(scope="module", autouse=True)
def _module_audit_log(tmp_path_factory: pytest.TempPathFactory):
    """Redirect the audit log while module-scoped fixtures run.

    Pytest sets up module-scoped fixtures before function-scoped ones, so the
    per-test redirect below would come too late for them and the real log would
    receive their records.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(advisor, "AUDIT_LOG_PATH", tmp_path_factory.mktemp("audit") / "advice_log.jsonl")
        yield


@pytest.fixture(autouse=True)
def audit_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give each test its own empty audit log so that tests never touch the real one."""
    path = tmp_path / "advice_log.jsonl"
    monkeypatch.setattr(advisor, "AUDIT_LOG_PATH", path)
    return path


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if anything tries to download market data."""
    def blocked(*args, **kwargs):
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(data, "_download", blocked)


@pytest.fixture(scope="module")
def client() -> TestClient:
    """A client for the real app. It is not used as a context manager, so no warm-up thread starts."""
    return TestClient(app)


@pytest.fixture(scope="module")
def balanced(client: TestClient) -> dict:
    """One Balanced portfolio response, shared by the tests that only inspect it."""
    response = client.post("/api/portfolio", json=BALANCED)
    assert response.status_code == 200
    return response.json()


# --------------------------------------------------------------------------
# Simple read-only endpoints
# --------------------------------------------------------------------------

def test_health_reports_status_version_and_data_date(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok", "version": MODEL_VERSION, "data_last_date": data.load_meta()["last_date"],
    }


def test_universe_lists_the_fourteen_etfs(client):
    assets = client.get("/api/universe").json()["assets"]
    assert [a["ticker"] for a in assets] == list(TICKERS)
    assert all(set(a) == {"ticker", "name", "asset_class", "description"} for a in assets)
    assert all(all(isinstance(v, str) and v for v in a.values()) for a in assets)


def test_questionnaire_has_nine_questions_without_scores_and_five_profiles(client):
    body = client.get("/api/questionnaire").json()
    assert [q["id"] for q in body["questions"]] == [q["id"] for q in QUESTIONS]
    assert len(body["questions"]) == 9
    for question in body["questions"]:
        assert set(question) == {"id", "text", "help", "dimension", "options"}
        assert question["dimension"] in {"capacity", "willingness"}
        assert len(question["options"]) >= 3
        assert all(set(option) == {"value", "label"} for option in question["options"])
    assert body["profiles"] == PROFILES
    assert [p["target_vol"] for p in body["profiles"]] == [0.04, 0.07, 0.10, 0.13, 0.16]


# --------------------------------------------------------------------------
# /api/profile
# --------------------------------------------------------------------------

def _answers(value: int = 2) -> dict[str, int]:
    return {question["id"]: value for question in QUESTIONS}


def test_profile_returns_the_scored_result_and_an_assessment_id(client):
    response = client.post("/api/profile", json={"answers": _answers(3)})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == PROFILE_RESULT_KEYS
    assert str(uuid.UUID(body["profile_id"], version=4)) == body["profile_id"]
    assert {key: value for key, value in body.items() if key != "profile_id"} == score_answers(_answers(3))


def test_every_assessment_gets_its_own_id(client):
    ids = {client.post("/api/profile", json={"answers": _answers(3)}).json()["profile_id"] for _ in range(3)}
    assert len(ids) == 3


def test_profile_applies_the_hard_caps(client):
    answers = _answers(4)
    answers["horizon"] = 0   # under two years
    result = client.post("/api/profile", json={"answers": answers}).json()
    assert result["level"] == 1
    assert result["binding"] == "rule"
    assert result["caps_applied"]


def test_profile_rejects_missing_unknown_and_invalid_answers_with_422(client, audit_log):
    missing = _answers()
    del missing["age"]
    response = client.post("/api/profile", json={"answers": missing})
    assert response.status_code == 422
    assert "age" in response.json()["detail"]

    unknown = {**_answers(), "favourite_colour": 1}
    assert client.post("/api/profile", json={"answers": unknown}).status_code == 422

    out_of_range = {**_answers(), "age": 99}
    assert client.post("/api/profile", json={"answers": out_of_range}).status_code == 422
    assert not audit_log.exists()   # a rejected assessment leaves no record


@pytest.mark.parametrize("body", [
    {}, {"answers": None}, {"answers": []}, {"answers": "x"},
    {"answers": {**{q["id"]: 1 for q in QUESTIONS}, "age": "old"}},
    {"answers": {**{q["id"]: 1 for q in QUESTIONS}, "age": 1.5}},
    {"answers": {**{q["id"]: 1 for q in QUESTIONS}, "age": True}},
], ids=repr)
def test_profile_rejects_malformed_bodies_with_422(client, body):
    assert client.post("/api/profile", json=body).status_code == 422


# --------------------------------------------------------------------------
# /api/portfolio
# --------------------------------------------------------------------------

def test_portfolio_has_the_documented_shape(balanced):
    assert set(balanced) == PORTFOLIO_KEYS
    assert str(uuid.UUID(balanced["advice_id"], version=4)) == balanced["advice_id"]
    assert (balanced["level"], balanced["profile_name"], balanced["target_vol"], balanced["amount"]) == (
        3, "Balanced", 0.10, 100000,
    )
    assert len(balanced["holdings"]) == 14
    assert all(set(h) == HOLDING_KEYS for h in balanced["holdings"])
    assert set(balanced["method"]) == {
        "covariance", "expected_returns", "view_confidence", "view_skill_ic", "tau", "risk_aversion", "max_weight",
        "rebalance_band", "model_version",
    }
    assert balanced["method"]["rebalance_band"] == REBALANCE_BAND
    assert set(balanced["overlay"]) == {"core_forecast_vol", "scale", "applied", "into", "explanation"}
    assert all(set(p) == {"volatility", "return"} for p in balanced["frontier"])
    assert all(set(p) == {"level", "name", "volatility", "return"} for p in balanced["profile_points"])
    assert all(set(p) == {"ticker", "volatility", "return"} for p in balanced["asset_points"])
    assert set(balanced["projection"]) == {"years", "p5", "p25", "p50", "p75", "p95"}
    assert all(set(c) == {"asset_class", "weight"} for c in balanced["by_class"])


def test_the_views_are_tilts_sized_by_the_return_models_skill(balanced):
    method = balanced["method"]
    assert method["expected_returns"] == (
        "Black-Litterman: equilibrium prior + skill-scaled ML views (alpha = IC x volatility x score)"
    )
    assert isinstance(method["view_skill_ic"], float) and 0.0 < method["view_skill_ic"] < 0.5
    for holding in balanced["holdings"]:
        assert isinstance(holding["ml_alpha"], float)
        assert holding["ml_view"] == pytest.approx(holding["prior_return"] + holding["ml_alpha"], abs=2e-6)
    assert max(abs(h["ml_alpha"]) for h in balanced["holdings"]) < 0.10      # a tilt of a few points, not the raw forecast


def test_portfolio_weights_are_valid_and_the_forecast_volatility_stays_within_the_budget(balanced):
    weights = [h["weight"] for h in balanced["holdings"]]
    assert sum(weights) == pytest.approx(1.0, abs=1e-6)
    assert all(w >= 0.0 for w in weights)
    assert weights == sorted(weights, reverse=True)
    assert sorted(h["ticker"] for h in balanced["holdings"]) == sorted(TICKERS)
    assert balanced["volatility"] <= 0.10 + 1e-4
    assert sum(h["risk_contribution"] for h in balanced["holdings"]) == pytest.approx(1.0, abs=1e-4)
    assert sum(c["weight"] for c in balanced["by_class"]) == pytest.approx(1.0, abs=1e-6)


def test_the_core_is_capped_and_only_the_overlay_asset_may_exceed_the_cap(balanced):
    assert sum(h["core_weight"] for h in balanced["holdings"]) == pytest.approx(1.0, abs=1e-6)
    assert all(0.0 <= h["core_weight"] <= MAX_WEIGHT + 1e-6 for h in balanced["holdings"])
    assert all(h["weight"] <= MAX_WEIGHT + 1e-6 for h in balanced["holdings"] if h["ticker"] != OVERLAY_ASSET)


def test_the_overlay_block_matches_the_weights(balanced):
    overlay = balanced["overlay"]
    assert overlay["into"] == OVERLAY_ASSET
    assert 0.0 < overlay["scale"] <= 1.0
    assert overlay["applied"] is (overlay["scale"] < 1.0)
    assert isinstance(overlay["explanation"], str) and "budget" in overlay["explanation"]
    for holding in balanced["holdings"]:
        shifted = (1.0 - overlay["scale"]) if holding["ticker"] == OVERLAY_ASSET else 0.0
        assert holding["weight"] == pytest.approx(overlay["scale"] * holding["core_weight"] + shifted, abs=5e-6)


def test_portfolio_frontier_ascends_and_the_projection_percentiles_are_ordered(balanced):
    volatilities = [p["volatility"] for p in balanced["frontier"]]
    returns = [p["return"] for p in balanced["frontier"]]
    assert volatilities == sorted(volatilities) and returns == sorted(returns)
    projection = balanced["projection"]
    assert projection["years"] == list(range(11))
    for year in range(11):
        bands = [projection[name][year] for name in ("p5", "p25", "p50", "p75", "p95")]
        assert bands == sorted(bands)
    assert projection["p50"][0] == 100000


def test_portfolio_response_is_strict_json(client):
    response = client.post("/api/portfolio", json=BALANCED)
    json.loads(response.text, parse_constant=lambda name: pytest.fail(f"{name} in response"))


def test_a_custom_target_and_an_override_are_honoured(client):
    custom = client.post("/api/portfolio", json={"target_vol": 0.08}).json()
    assert custom["profile_name"] == "Custom target"
    assert custom["level"] == 2
    assert custom["volatility"] <= 0.08 + 1e-4
    assert custom["amount"] == 100000   # the default

    overridden = client.post("/api/portfolio", json={"level": 5, "target_vol": 0.05}).json()
    assert overridden["profile_name"] == "Aggressive"
    assert overridden["target_vol"] == 0.05


def test_the_second_portfolio_request_takes_under_a_second(client, balanced):
    started = time.perf_counter()
    response = client.post("/api/portfolio", json={**BALANCED, "level": 4})
    assert response.status_code == 200
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize("body", [
    {}, {"level": None, "target_vol": None},
    {"level": 0}, {"level": 6}, {"level": 2.5}, {"level": "high"},
    {"level": 3, "amount": 999}, {"level": 3, "amount": 100_000_001}, {"level": 3, "amount": "lots"},
    {"level": 3, "target_vol": 0.019}, {"level": 3, "target_vol": 0.251},
    {"level": 3, "view_confidence": -0.1}, {"level": 3, "view_confidence": 1.1},
    {"level": 3, "profile_id": "not-a-uuid"}, {"level": 3, "profile_id": 7},
], ids=repr)
def test_invalid_portfolio_requests_get_422_and_leave_no_audit_record(client, audit_log, body):
    response = client.post("/api/portfolio", json=body)
    assert response.status_code == 422
    assert "detail" in response.json()
    assert not audit_log.exists()


def test_the_missing_target_message_is_plain_english(client):
    detail = client.post("/api/portfolio", json={}).json()["detail"]
    assert detail[0]["msg"] == "Provide a risk level (1 to 5) or a target volatility."


def test_no_recommendation_is_issued_if_the_advice_cannot_be_recorded(client, tmp_path, monkeypatch):
    monkeypatch.setattr(advisor, "AUDIT_LOG_PATH", tmp_path)   # a folder, not a file
    response = client.post("/api/portfolio", json=BALANCED)
    assert response.status_code == 503
    assert "could not be saved" in response.json()["detail"]
    assert "no recommendation" in response.json()["detail"]


def test_no_profile_is_issued_if_the_assessment_cannot_be_recorded(client, tmp_path, monkeypatch):
    monkeypatch.setattr(advisor, "AUDIT_LOG_PATH", tmp_path)   # a folder, not a file
    response = client.post("/api/profile", json={"answers": _answers()})
    assert response.status_code == 503
    assert "could not be saved" in response.json()["detail"]
    assert "no profile" in response.json()["detail"]


def test_portfolio_is_503_when_there_is_no_market_data(client, monkeypatch):
    def missing() -> dict:
        raise FileNotFoundError("meta.json")

    monkeypatch.setattr(advisor, "load_meta", missing)
    response = client.post("/api/portfolio", json=BALANCED)
    assert response.status_code == 503
    assert "python -m robo.data" in response.json()["detail"]


# --------------------------------------------------------------------------
# /api/audit
# --------------------------------------------------------------------------

def test_audit_starts_empty(client):
    assert client.get("/api/audit").json() == {"records": []}


def test_each_portfolio_call_adds_one_advice_record_newest_first(client, audit_log):
    ids = [client.post("/api/portfolio", json={**BALANCED, "level": level}).json()["advice_id"] for level in (1, 2, 3)]
    assert len(audit_log.read_text(encoding="utf-8").splitlines()) == 3

    records = client.get("/api/audit").json()["records"]
    assert [r["advice_id"] for r in records] == ids[::-1]
    assert [r["level"] for r in records] == [3, 2, 1]
    for record in records:
        assert set(record) == ADVICE_KEYS
        assert record["event"] == "advice"
        assert record["profile_id"] is None
        assert record["method_default"] is True
        assert record["model_version"] == MODEL_VERSION
        assert record["data_asof"] == data.load_meta()["last_date"]
        assert record["amount"] == 100000
        assert record["view_confidence"] == 0.25
        assert 0.0 < record["overlay_scale"] <= 1.0
        assert sum(record["weights"].values()) == pytest.approx(1.0, abs=1e-6)

    assert [r["advice_id"] for r in client.get("/api/audit?limit=2").json()["records"]] == ids[:0:-1]


def test_the_audit_record_matches_the_portfolio_that_was_returned(client):
    portfolio = client.post("/api/portfolio", json=BALANCED).json()
    record = client.get("/api/audit?limit=1").json()["records"][0]
    assert record["advice_id"] == portfolio["advice_id"]
    assert record["timestamp_utc"] == portfolio["timestamp_utc"]
    assert record["weights"] == {h["ticker"]: h["weight"] for h in portfolio["holdings"]}
    assert record["overlay_scale"] == portfolio["overlay"]["scale"]


def test_a_profile_call_adds_a_profile_record_that_the_advice_can_refer_to(client):
    answers = _answers(3)
    profile = client.post("/api/profile", json={"answers": answers}).json()
    client.post("/api/portfolio", json={**BALANCED, "level": profile["level"], "profile_id": profile["profile_id"]})

    advice, assessment = client.get("/api/audit").json()["records"]
    assert set(assessment) == PROFILE_EVENT_KEYS
    assert assessment["event"] == "profile"
    assert assessment["profile_id"] == profile["profile_id"]
    assert assessment["answers"] == answers
    assert assessment["result"]["level"] == profile["level"]
    assert set(assessment["result"]) == {"level", "capacity", "willingness", "binding", "caps_applied", "warnings"}
    assert advice["event"] == "advice"
    assert advice["profile_id"] == profile["profile_id"]


def test_the_firm_default_method_is_flagged_and_changes_to_it_are_visible_in_the_log(client):
    client.post("/api/portfolio", json=BALANCED)
    client.post("/api/portfolio", json={**BALANCED, "view_confidence": 0.7})
    client.post("/api/portfolio", json={**BALANCED, "target_vol": 0.08})
    client.post("/api/portfolio", json={"target_vol": 0.08})
    flags = [r["method_default"] for r in client.get("/api/audit").json()["records"]][::-1]
    assert flags == [True, False, False, False]


@pytest.mark.parametrize("limit", ["0", "201", "-1", "many"])
def test_audit_limit_must_be_between_1_and_200(client, limit):
    assert client.get(f"/api/audit?limit={limit}").status_code == 422


def test_audit_limit_bounds_are_accepted(client):
    assert client.get("/api/audit?limit=1").status_code == 200
    assert client.get("/api/audit?limit=200").status_code == 200


def test_audit_limit_applies_to_profile_events_too(client):
    for _ in range(3):
        client.post("/api/profile", json={"answers": _answers()})
    assert len(client.get("/api/audit?limit=2").json()["records"]) == 2


def test_audit_survives_a_corrupt_line(client, audit_log):
    client.post("/api/portfolio", json=BALANCED)
    with audit_log.open("ab") as handle:
        handle.write(b"garbage that is not json\n")
    client.post("/api/portfolio", json=BALANCED)
    response = client.get("/api/audit")
    assert response.status_code == 200
    assert len(response.json()["records"]) == 2


# --------------------------------------------------------------------------
# /api/backtest and /api/model (served from generated files)
# --------------------------------------------------------------------------

RESULT_ENDPOINTS = [
    ("/api/backtest", "BACKTEST_JSON", "python -m robo.backtest"),
    ("/api/model", "MODEL_EVAL_JSON", "python -m robo.forecast"),
]
RESULT_FILES = [(path, attribute) for path, attribute, _ in RESULT_ENDPOINTS]


@pytest.mark.parametrize(("path", "attribute"), RESULT_FILES)
def test_generated_results_are_served_as_they_are(client, tmp_path, monkeypatch, path, attribute):
    fixture = tmp_path / "results.json"
    content = {"generated_at_utc": "2026-11-21T00:00:00Z", "rows": [{"a": 1, "b": [0.5, 1.5]}], "note": "ok"}
    fixture.write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setattr(api, attribute, fixture)
    response = client.get(path)
    assert response.status_code == 200
    assert response.json() == content


@pytest.mark.parametrize(("path", "attribute", "command"), RESULT_ENDPOINTS)
def test_missing_results_give_503_with_the_command_to_run(client, tmp_path, monkeypatch, path, attribute, command):
    monkeypatch.setattr(api, attribute, tmp_path / "not_there.json")
    response = client.get(path)
    assert response.status_code == 503
    assert command in response.json()["detail"]
    assert "not been generated" in response.json()["detail"]


@pytest.mark.parametrize(("path", "attribute"), RESULT_FILES)
def test_damaged_results_give_503(client, tmp_path, monkeypatch, path, attribute):
    fixture = tmp_path / "broken.json"
    fixture.write_text('{"truncated": [1, 2', encoding="utf-8")
    monkeypatch.setattr(api, attribute, fixture)
    response = client.get(path)
    assert response.status_code == 503
    assert "could not be read" in response.json()["detail"]


def test_nan_and_infinity_in_a_results_file_are_sent_as_null(client, tmp_path, monkeypatch):
    fixture = tmp_path / "nan.json"
    fixture.write_text('{"values": [1.0, NaN, Infinity, -Infinity, 0.123456789]}', encoding="utf-8")
    monkeypatch.setattr(api, "BACKTEST_JSON", fixture)
    response = client.get("/api/backtest")
    assert response.status_code == 200
    assert response.json() == {"values": [1.0, None, None, None, 0.123457]}
    assert "NaN" not in response.text and "Infinity" not in response.text


def test_the_committed_backtest_has_the_view_skill_path_and_both_earlier_designs(client):
    """Reads the real file when it exists (it is committed); skipped on a fresh checkout without it."""
    if not api.BACKTEST_JSON.exists():
        pytest.skip("data/cache/backtest.json has not been generated")
    body = client.get("/api/backtest").json()
    assert body["view_skill"][0] == {"from": "2012-03-31", "ic": 0.0}
    assert all(set(item) == {"from", "ic"} for item in body["view_skill"])
    assert {"abl_v1", "abl_v2"} <= {strategy["key"] for strategy in body["strategies"]}


def test_the_committed_model_evaluation_has_the_documented_shape(client):
    """Reads the real file when it exists (it is committed); skipped on a fresh checkout without it."""
    if not api.MODEL_EVAL_JSON.exists():
        pytest.skip("data/cache/model_eval.json has not been generated")
    body = client.get("/api/model").json()
    assert {"generated_at_utc", "eval_start", "eval_end", "n_obs", "volatility", "returns"} <= set(body)


# --------------------------------------------------------------------------
# /api/market
# --------------------------------------------------------------------------

def test_market_overview_has_the_documented_shape(client):
    body = client.get("/api/market").json()
    assert set(body) == {"asof", "meta", "macro", "assets", "history", "correlation"}
    assert set(body["macro"]) == {"risk_free", "ten_year", "vix"}
    assert [a["ticker"] for a in body["assets"]] == list(TICKERS)
    assert all(
        set(a) == {"ticker", "name", "asset_class", "last_price", "ret_1m", "ret_1y", "vol_1y", "max_drawdown_1y"}
        for a in body["assets"]
    )
    assert set(body["history"]) == {"dates", "series"}
    assert all(len(values) == len(body["history"]["dates"]) for values in body["history"]["series"].values())
    assert len(body["correlation"]["matrix"]) == 14 and len(body["correlation"]["matrix"][0]) == 14


def test_market_is_503_when_there_is_no_market_data(client, monkeypatch):
    def missing() -> dict:
        raise FileNotFoundError("meta.json")

    monkeypatch.setattr(advisor, "load_meta", missing)
    response = client.get("/api/market")
    assert response.status_code == 503
    assert "snapshot is missing" in response.json()["detail"]


# --------------------------------------------------------------------------
# /api/refresh
# --------------------------------------------------------------------------

@pytest.fixture
def refresh_side_effects(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count cache invalidations and background warm-ups instead of really doing them."""
    calls = {"invalidate": 0, "warm_up": 0}

    def count(name: str):
        def record() -> None:
            calls[name] += 1
        return record

    monkeypatch.setattr(advisor, "invalidate_cache", count("invalidate"))
    monkeypatch.setattr(api, "_start_warm_up", count("warm_up"))
    return calls


def test_a_successful_refresh_returns_the_new_metadata_and_clears_the_caches(client, monkeypatch, refresh_side_effects):
    fresh = {
        "source": "test source", "fetched_at_utc": "2030-01-02T03:04:05Z", "first_date": "2006-03-01",
        "last_date": "2030-01-01", "rows": 123, "tickers": ["SPY"], "macro": ["IRX"],
    }
    monkeypatch.setattr(data, "refresh_snapshot", lambda: fresh)
    response = client.post("/api/refresh")
    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "meta": {k: fresh[k] for k in ("source", "fetched_at_utc", "first_date", "last_date")},
    }
    assert refresh_side_effects == {"invalidate": 1, "warm_up": 1}


def test_a_failed_refresh_keeps_the_existing_data_and_reports_the_error(client, monkeypatch, refresh_side_effects):
    """Uses the real refresh code; the download raises, as a lost connection would."""
    before = data.PRICES_CSV.read_bytes()

    def offline(*args, **kwargs):
        raise ConnectionError("network down")

    monkeypatch.setattr(data, "_download", offline)
    response = client.post("/api/refresh")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert body["error"] == "network down"
    assert body["meta"] == advisor.public_meta(data.load_meta())
    assert refresh_side_effects == {"invalidate": 0, "warm_up": 0}
    assert data.PRICES_CSV.read_bytes() == before


def test_a_refresh_error_without_a_message_still_names_the_problem(client, monkeypatch, refresh_side_effects):
    def fail() -> dict:
        raise TimeoutError()

    monkeypatch.setattr(data, "refresh_snapshot", fail)
    assert client.post("/api/refresh").json()["error"] == "TimeoutError"


def test_a_refresh_with_no_snapshot_on_disk_returns_empty_metadata(client, monkeypatch, refresh_side_effects):
    def fail() -> dict:
        raise RuntimeError("Yahoo Finance returned no data")

    def no_meta() -> dict:
        raise FileNotFoundError("meta.json")

    monkeypatch.setattr(data, "refresh_snapshot", fail)
    monkeypatch.setattr(data, "load_meta", no_meta)
    assert client.post("/api/refresh").json() == {"ok": False, "error": "Yahoo Finance returned no data", "meta": {}}


def test_a_second_refresh_while_one_is_running_is_declined(client, monkeypatch, refresh_side_effects):
    monkeypatch.setattr(data, "refresh_snapshot", lambda: pytest.fail("a second download must not start"))
    with api._refresh_lock:
        body = client.post("/api/refresh").json()
    assert body["ok"] is False
    assert "already running" in body["error"]


# --------------------------------------------------------------------------
# CORS
# --------------------------------------------------------------------------

@pytest.mark.parametrize("origin", ["http://localhost:5173", "http://127.0.0.1:5173"])
def test_the_development_front_end_may_call_the_api(client, origin):
    preflight = {
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }
    response = client.options("/api/portfolio", headers=preflight)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    assert client.get("/api/universe", headers={"Origin": origin}).headers["access-control-allow-origin"] == origin


def test_other_origins_are_not_allowed(client):
    response = client.get("/api/universe", headers={"Origin": "https://example.com"})
    assert "access-control-allow-origin" not in response.headers


# --------------------------------------------------------------------------
# Serving the built front-end
# --------------------------------------------------------------------------

@pytest.fixture
def dist(tmp_path: Path) -> Path:
    """A tiny stand-in for ``frontend/dist``, with a secret file next to it."""
    folder = tmp_path / "dist"
    (folder / "assets").mkdir(parents=True)
    (folder / "index.html").write_text("<html>single page app</html>", encoding="utf-8")
    (folder / "assets" / "app.js").write_text("console.log('app')", encoding="utf-8")
    (folder / "assets" / "style.css").write_text("body{}", encoding="utf-8")
    (folder / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("top secret", encoding="utf-8")
    return folder


def test_the_front_end_is_served_with_a_single_page_fallback(dist):
    site = TestClient(create_app(dist))
    for path in ("/", "/portfolio", "/some/deep/route"):
        response = site.get(path)
        assert response.status_code == 200
        assert "single page app" in response.text
        assert response.headers["content-type"].startswith("text/html")


def test_built_files_are_served_with_the_right_types(dist):
    site = TestClient(create_app(dist))
    script = site.get("/assets/app.js")
    assert script.status_code == 200 and script.text == "console.log('app')"
    assert "javascript" in script.headers["content-type"]
    assert site.get("/assets/style.css").headers["content-type"].startswith("text/css")
    assert site.get("/favicon.svg").headers["content-type"].startswith("image/svg+xml")


def test_a_missing_file_is_a_404_not_the_page(dist):
    assert TestClient(create_app(dist)).get("/assets/gone.js").status_code == 404


def test_the_front_end_never_shadows_the_api(dist):
    site = TestClient(create_app(dist))
    assert site.get("/api/universe").json()["assets"]
    assert site.get("/api/health").headers["content-type"] == "application/json"
    unknown = site.get("/api/does-not-exist")
    assert unknown.status_code == 404
    assert unknown.headers["content-type"] == "application/json"
    assert site.post("/api/profile", json={"answers": {}}).status_code == 422


def test_files_outside_the_front_end_folder_are_not_served(dist):
    site = TestClient(create_app(dist))
    for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt", "/assets/../../secret.txt"):
        assert "top secret" not in site.get(path).text


def test_without_a_built_front_end_only_the_api_is_served(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    for folder in (None, empty, tmp_path / "nowhere"):
        site = TestClient(create_app(folder))
        assert site.get("/").status_code == 404
        assert site.get("/api/universe").status_code == 200


# --------------------------------------------------------------------------
# Start-up warm-up and the command-line entry
# --------------------------------------------------------------------------

def test_start_up_warms_the_models_in_the_background_without_blocking(monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow_warm_up() -> None:
        started.set()
        release.wait(timeout=10)

    monkeypatch.setattr(advisor, "warm_up", slow_warm_up)
    with TestClient(create_app(None)) as site:
        assert started.wait(timeout=5), "warm-up did not start"
        assert not release.is_set()
        assert site.get("/api/universe").status_code == 200   # served while the warm-up is still running
        release.set()


@pytest.mark.parametrize("failure", [advisor.DataUnavailable("no data"), RuntimeError("boom")])
def test_a_failing_warm_up_does_not_stop_the_server(monkeypatch, failure):
    ran = threading.Event()

    def failing_warm_up() -> None:
        ran.set()
        raise failure

    monkeypatch.setattr(advisor, "warm_up", failing_warm_up)
    with TestClient(create_app(None)) as site:
        assert ran.wait(timeout=5)
        assert site.get("/api/universe").status_code == 200


def test_running_the_module_starts_uvicorn_on_the_local_port(monkeypatch):
    started = {}
    monkeypatch.setattr(api.uvicorn, "run", lambda application, **options: started.update(app=application, **options))
    api.main()
    assert started == {"app": app, "host": "127.0.0.1", "port": 8000}
