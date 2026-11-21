"""HTTP interface to the Harbour advisor: a FastAPI application.

The API is a thin layer. It checks what the client sends, calls the advisor
service, and returns JSON. All maths lives in the modules it calls, which keeps
the rules in one place and the endpoints easy to test.

Design points:

* Validation. Request bodies are Pydantic models, so a bad request is answered
  with status 422 before any calculation starts. Missing market data is
  reported as 503 with a plain explanation.
* Record keeping. Every successful ``POST /api/profile`` and ``POST /api/portfolio``
  appends a line to the audit log (see ``advisor.record_profile`` and
  ``advisor.record_advice``). If the record cannot be written, nothing is
  returned: an assessment or advice that cannot be recorded should not be
  given.
* Strict JSON. Responses never contain NaN or infinity; they are sent as null.
* Speed. The slow step, fitting the machine-learning models, runs in a
  background thread at start-up, so the server accepts requests immediately and
  the first portfolio request is usually fast.
* One process for the whole demo. If the front-end has been built
  (``frontend/dist``) it is served at ``/``, with unknown page paths falling
  back to ``index.html`` so that client-side routing works.

Run it with ``python -m robo.api`` (127.0.0.1:8000) or ``uvicorn robo.api:app``.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import UUID

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StrictInt, model_validator
from pydantic_core import PydanticCustomError

from . import advisor, data
from .config import CACHE_DIR, MODEL_VERSION, ROOT, UNIVERSE, VIEW_CONFIDENCE
from .risk_profile import PROFILES, QUESTIONS, score_answers

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
PORT = 8000
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
FRONTEND_DIST = ROOT / "frontend" / "dist"
BACKTEST_JSON = CACHE_DIR / "backtest.json"
MODEL_EVAL_JSON = CACHE_DIR / "model_eval.json"

# Windows can map script and font extensions to the wrong type, which makes
# browsers refuse to run the front-end; state the types that matter explicitly.
for _suffix, _media_type in {
    ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2",
}.items():
    mimetypes.add_type(_media_type, _suffix)


class SafeJSONResponse(JSONResponse):
    """A JSON response that can never contain NaN or infinity, which strict JSON cannot express."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            advisor.json_safe(content), ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")


# --------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------

class ProfileRequest(BaseModel):
    """Questionnaire answers: question id to the chosen option's value (a whole number)."""

    answers: dict[str, StrictInt]


class PortfolioRequest(BaseModel):
    """What the client asks for: a risk level or a volatility target, plus the amount to invest.

    The limits are the advisor's own, so the API and the service agree on what is allowed.
    """

    level: int | None = Field(
        default=None, ge=1, le=5, description="Risk profile level, 1 (Conservative) to 5 (Aggressive)."
    )
    amount: float = Field(default=100_000, ge=advisor.MIN_AMOUNT, le=advisor.MAX_AMOUNT)
    target_vol: float | None = Field(
        default=None, ge=advisor.MIN_TARGET_VOL, le=advisor.MAX_TARGET_VOL,
        description="Annual volatility target; overrides the level's target.",
    )
    view_confidence: float = Field(default=VIEW_CONFIDENCE, ge=0.0, le=1.0)
    profile_id: UUID | None = Field(
        default=None,
        description="The profile_id returned by /api/profile, to link the advice to the assessment it followed.",
    )

    @model_validator(mode="after")
    def _needs_level_or_target(self) -> PortfolioRequest:
        if self.level is None and self.target_vol is None:
            raise PydanticCustomError("missing_target", "Provide a risk level (1 to 5) or a target volatility.")
        return self


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _public_question(question: dict) -> dict:
    """A questionnaire item as the client sees it: the scoring points stay on the server."""
    return {
        "id": question["id"],
        "text": question["text"],
        "help": question["help"],
        "dimension": question["dimension"],
        "options": [{"value": o["value"], "label": o["label"]} for o in question["options"]],
    }


def _read_generated_json(path: Path, what: str, command: str) -> Any:
    """Load a results file produced by a command-line script; answer 503 if it is missing or damaged."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(503, f"{what} have not been generated yet. Run `{command}` to create them.") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(503, f"{what} could not be read. Run `{command}` to create them again.") from exc


def _existing_meta() -> dict:
    """Metadata of the snapshot on disk, or an empty dict if there is none."""
    try:
        return advisor.public_meta(data.load_meta())
    except (OSError, ValueError):
        return {}


def _save_record(write: Callable[[], dict], what: str) -> dict:
    """Write an audit record, or refuse with 503 if the log cannot be written.

    ``what`` names the outcome that is withheld ("profile" or "recommendation").
    """
    try:
        return write()
    except OSError as exc:
        logger.exception("Could not write the audit log")
        raise HTTPException(
            503, f"The record could not be saved, so no {what} was issued. Please try again."
        ) from exc


def _warm_cache() -> None:
    """Fit the models in the background; failures are logged, never raised."""
    try:
        advisor.warm_up()
    except advisor.DataUnavailable as exc:
        logger.warning("Model warm-up skipped: %s", exc)
    except Exception:
        logger.exception("Model warm-up failed")


def _start_warm_up() -> None:
    """Start fitting the models in a daemon thread and return at once."""
    threading.Thread(target=_warm_cache, name="advisor-warm-up", daemon=True).start()


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------

router = APIRouter(prefix="/api")
_refresh_lock = threading.Lock()


@router.get("/health")
def health() -> dict:
    """Liveness check with the service version and the date of the latest market data."""
    return {"status": "ok", "version": MODEL_VERSION, "data_last_date": advisor.data_last_date()}


@router.get("/universe")
def universe() -> dict:
    """The investable ETFs with their asset class and a one-line description."""
    return {"assets": [asdict(asset) for asset in UNIVERSE]}


@router.get("/questionnaire")
def questionnaire() -> dict:
    """The suitability questions and the five risk profiles."""
    return {"questions": [_public_question(q) for q in QUESTIONS], "profiles": PROFILES}


@router.post("/profile")
def profile(body: ProfileRequest) -> dict:
    """Score questionnaire answers into a risk profile and record the assessment.

    The response is the ``risk_profile.score_answers`` result plus a
    ``profile_id`` that identifies the assessment in the audit log.
    """
    try:
        result = score_answers(body.answers)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    record = _save_record(lambda: advisor.record_profile(body.answers, result), "profile")
    return {**result, "profile_id": record["profile_id"]}


@router.post("/portfolio")
def portfolio(body: PortfolioRequest) -> dict:
    """Build a recommended portfolio and record it in the audit log."""
    result = advisor.build_portfolio(
        level=body.level, target_vol=body.target_vol, amount=body.amount, view_confidence=body.view_confidence
    )
    profile_id = None if body.profile_id is None else str(body.profile_id)
    _save_record(lambda: advisor.record_advice(result, profile_id), "recommendation")
    return result


@router.get("/backtest")
def backtest() -> dict:
    """Walk-forward backtest results, produced by ``python -m robo.backtest``."""
    return _read_generated_json(BACKTEST_JSON, "Backtest results", "python -m robo.backtest")


@router.get("/model")
def model() -> dict:
    """Out-of-sample evaluation of the forecasting models, produced by ``python -m robo.forecast``."""
    return _read_generated_json(MODEL_EVAL_JSON, "Model evaluation results", "python -m robo.forecast")


@router.get("/market")
def market() -> dict:
    """Latest market overview: macro backdrop, ETF summary, price history and correlations."""
    return advisor.market_overview()


@router.post("/refresh")
def refresh() -> dict:
    """Download fresh market data. On failure the existing snapshot is kept and reported."""
    if not _refresh_lock.acquire(blocking=False):
        return {"ok": False, "error": "A data refresh is already running.", "meta": _existing_meta()}
    try:
        meta = data.refresh_snapshot()
    except Exception as exc:  # network, parsing and file errors are all reported the same way
        logger.warning("Data refresh failed: %s", exc)
        return {"ok": False, "error": str(exc) or type(exc).__name__, "meta": _existing_meta()}
    finally:
        _refresh_lock.release()
    advisor.invalidate_cache()
    _start_warm_up()
    return {"ok": True, "meta": advisor.public_meta(meta)}


@router.get("/audit")
def audit(limit: int = Query(default=20, ge=1, le=200)) -> dict:
    """The most recent audit records (profile and advice events), newest first."""
    return {"records": advisor.read_audit(limit)}


# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------

def _serve_frontend(app: FastAPI, dist: Path) -> None:
    """Serve the built front-end from ``dist``; page paths fall back to ``index.html``.

    The catch-all route is added after the API routes, so it never shadows them.
    Unknown ``/api`` paths and missing files (a path with an extension) get a
    plain 404 instead of the page, and paths that would leave ``dist`` are ignored.
    """
    root = dist.resolve()
    index = root / "index.html"

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str) -> FileResponse:
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "Not found")
        candidate = (root / path).resolve()
        if candidate.is_file() and candidate.is_relative_to(root):
            return FileResponse(candidate)
        if Path(path).suffix:
            raise HTTPException(404, "Not found")
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Start fitting the models in the background without delaying start-up."""
    _start_warm_up()
    yield


def create_app(frontend_dist: Path | None = FRONTEND_DIST) -> FastAPI:
    """Build the application; ``frontend_dist`` is served at ``/`` if it contains a built front-end."""
    app = FastAPI(
        title="Harbour robo-advisor API",
        version=MODEL_VERSION,
        lifespan=_lifespan,
        default_response_class=SafeJSONResponse,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"]
    )

    @app.exception_handler(advisor.DataUnavailable)
    def data_unavailable(_: Request, exc: advisor.DataUnavailable) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(advisor.InvalidRequest)
    def invalid_request(_: Request, exc: advisor.InvalidRequest) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    app.include_router(router)
    if frontend_dist is not None and (frontend_dist / "index.html").is_file():
        _serve_frontend(app, frontend_dist)
    return app


app = create_app()


def main() -> None:
    """Run the API (and the front-end, if built) on http://127.0.0.1:8000."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
