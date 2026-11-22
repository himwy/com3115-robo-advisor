"""Assemble a self-contained Vercel deployment of Harbour in deploy/harbour-robo-advisor/.

The bundle holds only what the running website needs: the ``robo`` package, the
data snapshot and cached results, the built dashboard, and the runtime
libraries. Vercel builds it as one Python (FastAPI) function that serves both
the API and the dashboard.

Usage (from the repository root, after ``npm run build`` in frontend/):
    python scripts/build_vercel.py
    cd deploy/harbour-robo-advisor && vercel deploy --prod
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "harbour-robo-advisor"

# Runtime dependencies only (no notebooks, plotting, tests or data download).
REQUIREMENTS = """fastapi==0.165.0
uvicorn==0.54.0
pydantic==2.14.4
numpy==2.5.5
pandas==3.1.1
scipy==1.18.1
scikit-learn==1.9.1
"""

ENTRYPOINT = '''"""Vercel entrypoint: the Harbour FastAPI app, serving the API and the built dashboard."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "backend"))

# The deployment's file system is read-only except /tmp, so the audit log goes there.
os.environ.setdefault("HARBOUR_AUDIT_LOG", "/tmp/harbour/advice_log.jsonl")

from robo.api import app  # noqa: E402,F401
'''

DATA_FILES = ["prices.csv", "macro.csv", "meta.json", "cache/backtest.json", "cache/model_eval.json"]


def main() -> None:
    dist = ROOT / "frontend" / "dist" / "index.html"
    if not dist.exists():
        raise SystemExit("frontend/dist is missing: run `npm run build` in frontend/ first")

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    shutil.copytree(ROOT / "backend" / "robo", OUT / "backend" / "robo",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in DATA_FILES:
        target = OUT / "data" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "data" / name, target)
    shutil.copytree(ROOT / "frontend" / "dist", OUT / "frontend" / "dist")

    (OUT / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (OUT / "main.py").write_text(ENTRYPOINT, encoding="utf-8")
    (OUT / ".python-version").write_text("3.12\n", encoding="utf-8")

    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"Wrote {OUT} ({size / 1e6:.1f} MB before dependencies)")


if __name__ == "__main__":
    main()
