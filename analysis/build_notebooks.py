"""Build, execute and finish the three analysis notebooks, reproducibly.

The notebooks are written as plain Python files in ``notebook_src/`` using the
"percent" layout (a line ``# %%`` starts a code cell, ``# %% [markdown]`` starts a
text cell whose lines are comments).  That keeps the analysis code readable,
diff-able and runnable as an ordinary script.  This module turns each file into a
notebook with ``nbformat``, executes it in place with ``jupyter nbconvert`` so the
outputs are kept, and then fills in the numbers of the text cells.

Why the second step?  Every number in the prose (the "Key findings" and the
"What this means for Harbour" paragraphs) is written as a placeholder such as
``[[spy_vol:.1%]]``.  The analysis cells compute the value and register it in a
dictionary that the last cell publishes (``style.publish_findings``).  After the
run, the placeholders are replaced by the computed values, so no number in the
text is typed by hand and the text cannot disagree with the tables above it.

Usage, from the repository root::

    .venv/Scripts/python.exe analysis/build_notebooks.py            # all three
    .venv/Scripts/python.exe analysis/build_notebooks.py 02          # one, by number
    .venv/Scripts/python.exe analysis/build_notebooks.py --no-execute
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ANALYSIS_DIR = Path(__file__).resolve().parent
SOURCE_DIR = ANALYSIS_DIR / "notebook_src"
NOTEBOOKS = ("01_data_and_eda", "02_ml_forecasting", "03_portfolio_and_backtest")

FINDINGS_MIME = "application/vnd.harbour.findings+json"   # same constant as style.FINDINGS_MIME
EXECUTION_TIMEOUT_SECONDS = 1800
WRITE_ATTEMPTS = 5
CELL_MARKER = re.compile(r"^# %%(?P<markdown> \[markdown\])?\s*$")
PLACEHOLDER = re.compile(r"\[\[(?P<key>\w+)(?::(?P<spec>[^\]]+))?\]\]")


# ---------------------------------------------------------------------------
# Source file -> notebook
# ---------------------------------------------------------------------------

def write_notebook(notebook: NotebookNode, path: Path) -> None:
    """Save a notebook.  On Windows a file that was just written by the kernel can be held for a moment by
    the virus scanner or indexer, so a refused write is retried a few times before giving up."""
    for attempt in range(1, WRITE_ATTEMPTS + 1):
        try:
            nbformat.write(notebook, path)
            return
        except OSError:
            if attempt == WRITE_ATTEMPTS:
                raise
            time.sleep(attempt)


def _uncomment(lines: list[str]) -> str:
    """Text of a markdown cell: drop the leading ``# `` that makes each line a comment."""
    body = [line[2:] if line.startswith("# ") else line.removeprefix("#") for line in lines]
    return "\n".join(body).strip("\n")


def parse_percent_script(text: str) -> list[tuple[str, str]]:
    """Split a percent-format script into ``(kind, source)`` pairs, kind being "code" or "markdown"."""
    cells: list[tuple[str, str]] = []
    kind: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if kind is None:
            return
        source = _uncomment(buffer) if kind == "markdown" else "\n".join(buffer).strip("\n")
        if source:
            cells.append((kind, source))

    for line in text.splitlines():
        marker = CELL_MARKER.match(line)
        if marker:
            flush()
            kind, buffer = ("markdown" if marker.group("markdown") else "code"), []
        elif kind is not None:
            buffer.append(line)
    flush()
    return cells


def build_notebook(name: str) -> NotebookNode:
    """The unexecuted notebook for ``notebook_src/<name>.py``, with stable cell ids."""
    cells = []
    for index, (kind, source) in enumerate(parse_percent_script((SOURCE_DIR / f"{name}.py").read_text(encoding="utf-8"))):
        cell = new_markdown_cell(source) if kind == "markdown" else new_code_cell(source)
        cell["id"] = f"{name[:2]}-{index:03d}"
        cells.append(cell)
    notebook = new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
    return notebook


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def execute_in_place(path: Path) -> None:
    """Run every cell of the notebook in a fresh kernel and keep the outputs (``nbconvert --execute --inplace``)."""
    options = ["--to", "notebook", "--execute", "--inplace",
               f"--ExecutePreprocessor.timeout={EXECUTION_TIMEOUT_SECONDS}",
               "--ExecutePreprocessor.record_timing=False", str(path)]
    for module in ("jupyter", "nbconvert"):
        command = [sys.executable, "-m", module, *(["nbconvert"] if module == "jupyter" else []), *options]
        result = subprocess.run(command, cwd=ANALYSIS_DIR, capture_output=True, text=True, encoding="utf-8")
        if result.returncode == 0:
            return
        if "No module named" not in result.stderr:
            raise RuntimeError(f"Executing {path.name} failed:\n{result.stderr[-4000:]}")
    raise RuntimeError("Neither 'python -m jupyter' nor 'python -m nbconvert' is available in this environment.")


# ---------------------------------------------------------------------------
# Filling the text cells with the computed numbers
# ---------------------------------------------------------------------------

def extract_findings(notebook: NotebookNode) -> dict[str, float | str]:
    """The numbers published by the notebook's last cell (see ``style.publish_findings``)."""
    for output in notebook.cells[-1].get("outputs", []):
        if FINDINGS_MIME in output.get("data", {}):
            return dict(output["data"][FINDINGS_MIME])
    raise ValueError("The last cell of the notebook did not publish its findings.")


def fill_placeholders(text: str, findings: dict[str, float | str]) -> str:
    """Replace each ``[[name:format]]`` by the value ``name`` formatted with ``format``."""
    def replace(match: re.Match) -> str:
        key = match.group("key")
        if key not in findings:
            raise KeyError(f"Placeholder [[{key}]] has no computed value.")
        value = findings[key]
        spec = match.group("spec")
        if spec:
            return format(value, spec)
        return str(value) if isinstance(value, str) else format(value, "g")
    return PLACEHOLDER.sub(replace, text)


def finish_notebook(path: Path) -> int:
    """Fill the placeholders of an executed notebook and save it; returns how many were replaced."""
    notebook = nbformat.read(path, as_version=4)
    findings = extract_findings(notebook)
    replaced = 0
    for cell in notebook.cells:
        if cell.cell_type != "markdown":
            continue
        replaced += len(PLACEHOLDER.findall(cell.source))
        cell.source = fill_placeholders(cell.source, findings)
    nbformat.validate(notebook)
    write_notebook(notebook, path)
    return replaced


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    """Build every notebook (or the ones named by their number), execute them and fill in the numbers."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("only", nargs="*", help="notebook numbers to build, e.g. 01 03 (default: all)")
    parser.add_argument("--no-execute", action="store_true", help="write the notebooks without running them")
    args = parser.parse_args(argv)
    names = [n for n in NOTEBOOKS if not args.only or n[:2] in args.only]
    for name in names:
        path = ANALYSIS_DIR / f"{name}.ipynb"
        write_notebook(build_notebook(name), path)
        print(f"wrote {path.name}", flush=True)
        if args.no_execute:
            continue
        execute_in_place(path)
        print(f"executed {path.name}; filled {finish_notebook(path)} placeholders", flush=True)


if __name__ == "__main__":
    main()
