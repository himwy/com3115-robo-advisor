"""End-to-end checks of the whole product: the API against the front end's types, and a real browser against a real server.

Two groups of tests live here.

* The contract tests run with the normal suite. Every payload the API returns is
  read as the TypeScript interface the front end declares for it
  (``frontend/src/api/types.ts``, through ``ts_contract``), so a field that is
  renamed, dropped or retyped on one side fails here instead of in a browser.

* The browser tests are marked ``e2e``. They start the real server on a free port
  (with its audit log in a temporary folder), open the built front end in
  Chromium through Playwright, answer the questionnaire like a person, open every
  view, and fail on any browser console error or failed request. They are skipped
  unless ``HARBOUR_E2E=1`` is set, Playwright and a Chromium build are installed
  and ``frontend/dist`` has been built::

      pip install playwright && python -m playwright install chromium
      (cd frontend && npm run build)
      HARBOUR_E2E=1 .venv/Scripts/python.exe -m pytest backend/tests/test_e2e.py
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from robo import advisor
from robo.api import app
from robo.config import ROOT
from ts_contract import check_payload

# --------------------------------------------------------------------------
# Contract between the API and the front end's types
# --------------------------------------------------------------------------

#: Answers that give a Balanced profile with no caps and no warnings.
BALANCED_ANSWERS = {
    "age": 1,
    "horizon": 3,
    "income": 3,
    "emergency_fund": 3,
    "share_of_assets": 3,
    "objective": 2,
    "drawdown_reaction": 2,
    "loss_tolerance": 2,
    "experience": 2,
}


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """A client for the real app, with the audit log in a temporary folder."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(advisor, "AUDIT_LOG_PATH", tmp_path_factory.mktemp("audit") / "advice_log.jsonl")
        yield TestClient(app)


def assert_matches(type_name: str, payload: Any) -> None:
    problems = check_payload(type_name, payload)
    assert not problems, f"{type_name} does not match frontend/src/api/types.ts:\n" + "\n".join(problems)


@pytest.mark.parametrize(
    ("path", "type_name"),
    [
        ("/api/questionnaire", "QuestionnaireResponse"),
        ("/api/backtest", "BacktestResponse"),
        ("/api/market", "MarketResponse"),
        ("/api/model", "ModelResponse"),
    ],
)
def test_read_only_payloads_match_the_frontend_types(client, path, type_name):
    response = client.get(path)
    assert response.status_code == 200
    assert_matches(type_name, response.json())


def test_profile_payload_matches_the_frontend_types(client):
    response = client.post("/api/profile", json={"answers": BALANCED_ANSWERS})
    assert response.status_code == 200
    assert response.json()["level"] == 3
    assert_matches("ProfileResult", response.json())


@pytest.mark.parametrize(
    ("level", "view_confidence"),
    [(1, 0.25), (2, 0.25), (3, 0.25), (4, 0.25), (5, 0.25), (3, 0.0), (3, 1.0)],
)
def test_portfolio_payload_matches_the_frontend_types(client, level, view_confidence):
    profile = client.post("/api/profile", json={"answers": BALANCED_ANSWERS}).json()
    body = {"level": level, "amount": 100000, "target_vol": None, "view_confidence": view_confidence, "profile_id": profile["profile_id"]}
    response = client.post("/api/portfolio", json=body)
    assert response.status_code == 200
    assert_matches("PortfolioResponse", response.json())


def test_the_contract_check_notices_a_dropped_field(client):
    """The check is not vacuous: removing a field the front end relies on is reported."""
    payload = client.post("/api/portfolio", json={"level": 3}).json()
    del payload["method"]["view_skill_ic"]
    del payload["overlay"]
    problems = check_payload("PortfolioResponse", payload)
    assert any("view_skill_ic" in problem for problem in problems)
    assert any("overlay" in problem for problem in problems)


# --------------------------------------------------------------------------
# The browser tests
# --------------------------------------------------------------------------

DIST = ROOT / "frontend" / "dist"
START_TIMEOUT_S = 90
#: The first portfolio request waits for the one model fit, which takes about 12 to 20 seconds.
BROWSER_TIMEOUT_MS = 120_000

#: Starts the real app on the port given first, with the audit log written to the path given second.
SERVER_LAUNCHER = """
import sys
from pathlib import Path

import uvicorn

from robo import advisor, api

advisor.AUDIT_LOG_PATH = Path(sys.argv[2])
uvicorn.run(api.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
"""

VIEWS = ("profile", "portfolio", "backtest", "market", "model", "disclosures")
NON_STANDARD_NOTICE = "This is not Harbour's recommendation; it is recorded as a non-standard run."

browser_test = pytest.mark.skipif(os.environ.get("HARBOUR_E2E") != "1", reason="set HARBOUR_E2E=1 to run the browser tests")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def fetch_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """The real server on a free port, serving the built front end, with its audit log in a temporary folder."""
    if not (DIST / "index.html").is_file():
        pytest.skip("frontend/dist is missing; run `npm run build` in frontend/")
    folder = tmp_path_factory.mktemp("e2e_server")
    audit_log = folder / "advice_log.jsonl"
    port = free_port()
    log_file = (folder / "server.log").open("w")
    process = subprocess.Popen(
        [sys.executable, "-c", SERVER_LAUNCHER, str(port), str(audit_log)], cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + START_TIMEOUT_S
        while True:
            if process.poll() is not None:
                pytest.fail(f"the server exited with code {process.returncode}:\n{(folder / 'server.log').read_text()}")
            try:
                fetch_json(f"{base_url}/api/health")
                break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if time.monotonic() > deadline:
                    pytest.fail("the server did not start in time")
                time.sleep(0.5)
        yield {"base_url": base_url, "audit_log": audit_log}
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
        log_file.close()


@dataclass
class BrowserApp:
    """The open app: its address, the browser context, the main page, and anything that went wrong in the console or network."""

    base_url: str
    audit_log: Path
    context: Any
    page: Any
    problems: list[str] = field(default_factory=list)
    profile_id: str | None = None

    def watch(self, page: Any) -> None:
        """Collect console errors and warnings, uncaught exceptions and failed requests from a page."""
        page.set_default_timeout(BROWSER_TIMEOUT_MS)
        page.on("console", lambda message: self.problems.append(f"console {message.type}: {message.text}") if message.type in ("error", "warning") else None)
        page.on("pageerror", lambda error: self.problems.append(f"uncaught: {error}"))
        page.on("response", lambda response: self.problems.append(f"HTTP {response.status} for {response.url}") if response.status >= 400 else None)

    def assert_clean(self) -> None:
        assert not self.problems, "the browser reported problems:\n  " + "\n  ".join(self.problems)

    def open(self, view: str, page: Any = None) -> Any:
        page = page or self.page
        page.goto(f"{self.base_url}/#/{view}")
        page.wait_for_selector("h1.page-title")
        wait_loaded(page)
        return page


def wait_loaded(page: Any) -> None:
    """Wait until a view's data has arrived: the loading line is gone and nothing is refreshing."""
    page.wait_for_selector("text=/^Loading /", state="detached")
    page.wait_for_selector(".remote.is-updating", state="detached")


def page_text(page: Any) -> str:
    return page.inner_text("main")


def sideways_overflow(page: Any) -> bool:
    return bool(page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth"))


@pytest.fixture(scope="class")
def browser_app(server: dict[str, Any]) -> Iterator[BrowserApp]:
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except sync_api.Error as error:
            pytest.skip(f"Chromium is not installed ({str(error).splitlines()[0]}); run `python -m playwright install chromium`")
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        harbour = BrowserApp(server["base_url"], server["audit_log"], context, page)
        harbour.watch(page)
        yield harbour
        context.close()
        browser.close()


def complete_questionnaire(harbour: BrowserApp) -> None:
    """Answer the nine questions by clicking, submit them, and remember the profile reference the server issued."""
    page = harbour.open("profile")
    page.evaluate("window.localStorage.clear()")
    page.reload()
    page.wait_for_selector("fieldset.question")
    assert page.locator("fieldset.question").count() == 9
    assert page.get_by_role("button", name="See my risk profile").is_disabled()
    assert "0 of 9 answered" in page_text(page)

    for question_id, value in BALANCED_ANSWERS.items():
        page.locator("label.option", has=page.locator(f'input[name="{question_id}"][value="{value}"]')).click()
    assert "9 of 9 answered" in page_text(page)

    with page.expect_response(lambda response: response.url.endswith("/api/profile")) as scored:
        page.get_by_role("button", name="See my risk profile").click()
    result = scored.value.json()
    harbour.profile_id = result["profile_id"]
    page.wait_for_selector(".result__name")


@pytest.fixture
def scored(browser_app: BrowserApp) -> BrowserApp:
    """The app after the questionnaire has been answered (it is answered once, however the tests are ordered)."""
    if browser_app.profile_id is None:
        complete_questionnaire(browser_app)
    return browser_app


@pytest.mark.e2e
@browser_test
class TestHarbourInTheBrowser:
    def test_the_questionnaire_is_scored_and_the_result_explained(self, browser_app):
        complete_questionnaire(browser_app)
        page = browser_app.page
        assert page.inner_text(".result__name") == "Balanced"
        text = page_text(page)
        assert "Level 3 of 5" in text and "target volatility 10% a year" in text
        assert "Capacity for loss" in text and "Willingness to take risk" in text
        assert "Sets your limit" in text and "How this was worked out" in text
        assert re.fullmatch(r"[0-9a-f-]{36}", browser_app.profile_id)
        browser_app.assert_clean()

    def test_the_portfolio_shows_the_overlay_the_holdings_and_the_estimates(self, scored):
        page = scored.page
        with page.expect_response(lambda response: response.url.endswith("/api/portfolio")) as loaded:
            page.get_by_role("button", name="View portfolio").click()
        request = loaded.value.request.post_data_json
        portfolio = loaded.value.json()
        assert request["profile_id"] == scored.profile_id, "the portfolio request must carry the profile reference"
        assert request["level"] == 3 and request["view_confidence"] == 0.25
        wait_loaded(page)

        for heading in ("Risk overlay", "Holdings", "Allocation by asset class", "Efficient frontier", "Where the estimates come from", "10-year projection", "Method notes"):
            assert page.get_by_role("heading", name=heading, exact=True).is_visible(), heading
        text = page_text(page)

        overlay = portfolio["overlay"]
        assert overlay["explanation"] in text
        assert f"{overlay['scale'] * 100:.0f}%" in text
        top = portfolio["holdings"][0]
        assert f"{top['weight'] * 100:.1f}%" in text and top["ticker"] in text
        if overlay["applied"]:
            headers = page.locator("table").nth(0).locator("thead th").all_inner_texts()
            assert "Core mix" in headers and "Final weight" in headers
            assert "This portfolio sits" in text, "the frontier caption should say where the portfolio sits"
        assert "Model tilt" in text and "Market-implied return" in text and "Blended return" in text
        assert f"{portfolio['method']['view_skill_ic']:.2f}" in text, "the skill of the return model should be explained"
        assert "Sensitivity: weight given to the model's return forecasts (the recommendation uses 25%)" in text
        assert NON_STANDARD_NOTICE not in text
        assert "NaN" not in text and "undefined" not in text
        scored.assert_clean()

    def test_the_sensitivity_control_marks_a_non_standard_run(self, scored):
        page = scored.open("portfolio")
        with page.expect_response(lambda response: response.url.endswith("/api/portfolio")) as loaded:
            page.locator("label.segmented__option", has_text="100%").click()
        assert loaded.value.request.post_data_json["view_confidence"] == 1.0
        wait_loaded(page)
        assert NON_STANDARD_NOTICE in page_text(page)

        # The page keeps answers it has already received, so going back to the recommended weight makes no new request.
        page.locator("label.segmented__option", has_text="25%").click()
        wait_loaded(page)
        assert NON_STANDARD_NOTICE not in page_text(page)

        records = fetch_json(f"{scored.base_url}/api/audit?limit=50")["records"]
        advice = [r for r in records if r["event"] == "advice"]
        sensitivity = [r for r in advice if r["view_confidence"] == 1.0]
        assert sensitivity and all(r["method_default"] is False for r in sensitivity)
        standard = [r for r in advice if r["view_confidence"] == 0.25]
        assert standard and all(r["method_default"] is True for r in standard)
        assert all(r["profile_id"] == scored.profile_id for r in advice)
        profiles = [r for r in records if r["event"] == "profile" and r["profile_id"] == scored.profile_id]
        assert len(profiles) == 1 and profiles[0]["answers"] == BALANCED_ANSWERS
        scored.assert_clean()

    def test_the_backtest_tells_the_design_story_from_the_data(self, scored):
        backtest = fetch_json(f"{scored.base_url}/api/backtest")
        page = scored.open("backtest")
        page.wait_for_selector(".chart svg")
        text = page_text(page)

        for heading in (
            "Growth of HK$1", "Drawdowns", "Performance measures", "How each strategy is built", "Risk targeting",
            "How the design changed", "What each ingredient adds", "Skill of the return forecasts", "Which models the backtest used",
        ):
            assert page.get_by_role("heading", name=heading, exact=True).is_visible(), heading
        for strategy in backtest["strategies"]:
            assert strategy["label"] in text, strategy["key"]
            assert strategy["description"] in text, f"the description of {strategy['key']} is not shown"
        for key in ("abl_no_ml", "abl_vol_only", "abl_conf_50"):
            assert key not in page.content()

        by_key = {s["key"]: s["metrics"] for s in backtest["strategies"]}
        story = page.locator("section.panel", has=page.get_by_role("heading", name="How the design changed", exact=True)).inner_text()
        for version in ("Version 1", "Version 2", "Version 3"):
            assert version in story
        for key in ("abl_v1", "abl_v2", "robo_3"):
            assert f"{by_key[key]['sharpe']:.2f}" in story, key
        assert "From version 1 to version 2" in story and "From version 2 to version 3" in story
        assert f"{backtest['rebalance_band'] * 100:.0f} percentage points" in text
        overlay_share = next(s for s in backtest["strategies"] if s["key"] == "robo_3")["overlay_share"]
        assert f"{overlay_share * 100:.0f}%" in text
        first_views = next(p["from"] for p in backtest["view_skill"] if p["ic"] > 0)
        assert first_views in story, "the split at the first month with views should be shown"
        scored.assert_clean()

    def test_the_other_views_show_their_key_elements(self, scored):
        market = scored.open("market")
        market.wait_for_selector(".chart svg")
        text = page_text(market)
        for heading in ("Data status", "ETFs", "Five-year price history", "How the ETFs move together"):
            assert market.get_by_role("heading", name=heading, exact=True).is_visible(), heading
        assert "Yahoo Finance" in text and "Refresh market data" in text
        assert market.locator("table").nth(0).locator("tbody tr").count() == 14

        model = scored.open("model")
        model.wait_for_selector(".chart svg")
        for heading in ("Volatility forecasts", "Accuracy by ETF", "Return forecasts"):
            assert model.get_by_role("heading", name=heading, exact=True).is_visible(), heading
        assert "Selected" in page_text(model) and "What this means" in page_text(model)

        disclosures = scored.open("disclosures")
        text = page_text(disclosures)
        for heading in (
            "What Harbour is", "What a licensed service would need", "How your risk profile is set", "How answers and recommendations are recorded",
            "Identity and anti-money-laundering checks", "How much a person is involved", "How the portfolio is built", "Rebalancing",
            "Where the method can be wrong", "Past performance, backtests and projections", "Market data and its licence limits", "Contact and complaints",
        ):
            assert disclosures.get_by_role("heading", name=heading, exact=True).is_visible(), heading
        for sentence in (
            "not licensed", "not performed", "fully automated", "lower of the two", "audit log", "Financial Dispute Resolution Centre",
            "Yahoo Finance", "Type 4", "COM3115 project team",
        ):
            assert sentence in text, sentence
        scored.assert_clean()

    def test_deep_links_and_the_single_process_server_work(self, scored):
        for view, heading in (("portfolio", "Risk overlay"), ("backtest", "How the design changed"), ("disclosures", "Contact and complaints")):
            page = scored.context.new_page()
            scored.watch(page)
            scored.open(view, page)
            assert page.get_by_role("heading", name=heading, exact=True).is_visible(), view
            if view == "portfolio":
                assert "No risk profile yet" not in page_text(page), "the saved profile should survive a fresh page load"
            page.close()

        unknown = scored.context.new_page()
        scored.watch(unknown)
        unknown.goto(f"{scored.base_url}/#/nonsense")
        unknown.wait_for_selector("h1.page-title")
        assert unknown.inner_text("h1.page-title") == "Risk profile", "an unknown address should open the first view"
        unknown.close()

        with urllib.request.urlopen(f"{scored.base_url}/portfolio", timeout=30) as response:
            assert response.status == 200 and "text/html" in response.headers["Content-Type"]
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(f"{scored.base_url}/api/nothing", timeout=30)
        assert missing.value.code == 404
        scored.assert_clean()

    def test_no_view_scrolls_sideways_on_a_phone(self, scored):
        context = scored.context.browser.new_context(
            viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True, storage_state=scored.context.storage_state()
        )
        page = context.new_page()
        scored.watch(page)
        for view in VIEWS:
            scored.open(view, page)
            if view != "profile":
                page.wait_for_selector(".chart svg, .prose")
            assert not sideways_overflow(page), f"the {view} view scrolls sideways at 390px"
        context.close()
        scored.assert_clean()
