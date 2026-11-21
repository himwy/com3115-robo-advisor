"""Take the documentation screenshots of the running Harbour app.

It drives a real browser through the questionnaire, so the pictures show what a
person sees: the empty questionnaire, the scored result, and then every view
with the Balanced portfolio loaded. Desktop shots are 1440 x 900 viewports
captured full page; the portfolio is also captured at phone size, 390 x 844.

Usage, with the app running (``scripts/demo.sh`` or ``python -m robo.api``):

    .venv/Scripts/python.exe scripts/screenshots.py [--base-url http://127.0.0.1:8000] [--out docs/screenshots]

Needs Playwright and a Chromium build:
``pip install playwright`` then ``python -m playwright install chromium``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]

DESKTOP = {"width": 1440, "height": 900}
PHONE = {"width": 390, "height": 844}

#: Answers that give a Balanced (level 3) profile with no caps or warnings.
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

#: The first portfolio request waits for the one model fit, which can take half a minute on a slow machine.
FIRST_LOAD_MS = 120_000
LOAD_MS = 30_000


def settle(page: Page) -> None:
    """Wait for fonts, network and the short fade-in that follows a view change."""
    page.wait_for_load_state("networkidle")
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(600)


def wait_for_content(page: Page, timeout: int = LOAD_MS) -> None:
    """Wait until the view's data has arrived: the loading line is gone and nothing is updating."""
    page.wait_for_selector("text=/^Loading /", state="detached", timeout=timeout)
    page.wait_for_selector(".remote.is-updating", state="detached", timeout=timeout)


def answer_questionnaire(page: Page, answers: dict[str, int]) -> None:
    """Click one option per question, the way a person would."""
    for question_id, value in answers.items():
        option = page.locator("label.option", has=page.locator(f'input[name="{question_id}"][value="{value}"]'))
        option.click()


#: The disclaimer bar is fixed to the bottom of the window, so in a full-page capture it would sit in the middle of the
#: page over the content. For the picture it is placed at the end of the page instead.
FOOTER_AT_END = ".footer { position: static !important; }"


def shoot(page: Page, out: Path, name: str) -> Path:
    path = out / name
    settle(page)
    page.add_style_tag(content=FOOTER_AT_END)
    page.screenshot(path=str(path), full_page=True)
    print(f"wrote {path}")
    return path


def open_view(page: Page, base_url: str, view: str) -> None:
    page.goto(f"{base_url}/#/{view}")
    page.wait_for_selector("h1.page-title")


def overflows_sideways(page: Page) -> bool:
    """True if the page is wider than the viewport, which would force a horizontal scroll."""
    return bool(page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth"))


def desktop_shots(browser: Browser, base_url: str, out: Path) -> dict:
    """Questionnaire, result and every other view. Returns the browser storage, so the phone run can reuse the profile."""
    context: BrowserContext = browser.new_context(viewport=DESKTOP)
    page = context.new_page()
    page.set_default_timeout(LOAD_MS)
    errors: list[str] = []
    page.on("console", lambda message: errors.append(message.text) if message.type in ("error", "warning") else None)
    page.on("pageerror", lambda error: errors.append(str(error)))

    open_view(page, base_url, "profile")
    page.evaluate("window.localStorage.clear()")
    page.reload()
    page.wait_for_selector("fieldset.question")
    shoot(page, out, "01-profile-questionnaire.png")

    answer_questionnaire(page, BALANCED_ANSWERS)
    page.get_by_role("button", name="See my risk profile").click()
    page.wait_for_selector(".result__name")
    shoot(page, out, "02-profile-result.png")

    page.get_by_role("button", name="View portfolio").click()
    page.wait_for_selector("h1.page-title:text-is('Portfolio')")
    wait_for_content(page, FIRST_LOAD_MS)
    page.wait_for_selector(".chart svg")
    shoot(page, out, "03-portfolio.png")

    for view, name, ready in (
        ("backtest", "04-backtest.png", ".chart svg"),
        ("market", "05-market.png", ".chart svg"),
        ("model", "06-model.png", ".chart svg"),
        ("disclosures", "07-disclosures.png", ".prose"),
    ):
        open_view(page, base_url, view)
        wait_for_content(page)
        page.wait_for_selector(ready)
        shoot(page, out, name)

    state = context.storage_state()
    context.close()
    if errors:
        print("browser console problems:", *errors, sep="\n  ")
        sys.exit(1)
    return state


def phone_shot(browser: Browser, base_url: str, out: Path, state: dict) -> None:
    """The portfolio at phone size, with the profile from the desktop run."""
    context = browser.new_context(viewport=PHONE, device_scale_factor=2, is_mobile=True, has_touch=True, storage_state=state)
    page = context.new_page()
    page.set_default_timeout(LOAD_MS)
    open_view(page, base_url, "portfolio")
    wait_for_content(page)
    page.wait_for_selector(".chart svg")
    shoot(page, out, "08-portfolio-phone-390.png")
    if overflows_sideways(page):
        print("the portfolio page scrolls sideways at 390px")
        sys.exit(1)
    context.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "screenshots")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base_url = args.base_url.rstrip("/")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        state = desktop_shots(browser, base_url, args.out)
        phone_shot(browser, base_url, args.out, state)
        browser.close()


if __name__ == "__main__":
    main()
