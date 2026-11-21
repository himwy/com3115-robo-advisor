"""One minimal chart style for every figure in the Harbour analysis.

The notebooks and the report share a restrained look: white background,
charcoal text, a single ink blue for Harbour, greys for everything else
(benchmarks, history, context) and a muted red that is reserved for losses.
There is no rainbow palette.  A chart should be readable in greyscale, and its
colour should carry meaning: blue is "the thing we built", red is "money lost".

Typical use inside a notebook::

    import style
    style.apply()
    fig, ax = plt.subplots()
    ...
    ax.set_title("Average pairwise correlation, daily returns")
    style.headline(fig, "Correlations rise in crises")
    style.save(fig, "eda_correlation_crisis")

``save`` writes a 160 dpi PNG into ``docs/figures``; ``publish_findings`` hands the
numbers quoted in a notebook's text back to ``build_notebooks.py``.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from robo.config import ASSET_BY_TICKER, FIGURES_DIR, TICKERS

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

INK = "#1F6C9F"          # Harbour series
INK_SOFT = "#9CC0DA"     # lighter tint of the ink, for fills and secondary Harbour series
CHARCOAL = "#2F3437"     # text and primary lines of reference series
GREY = "#787774"         # secondary text and context series
GRID = "#ECEBE9"         # hairline grid
LOSS = "#9F2F2D"         # losses, drawdowns, stress
LOSS_SOFT = "#E6BDBB"
BENCH = ("#4A4947", "#8E8D8A", "#BDBCB9")   # benchmark greys, dark to light
CLASS_COLOURS = {
    "Equity": INK,
    "Real estate": "#8DB3CF",
    "Bonds": GREY,
    "Cash-like": "#A3B899",
    "Commodities": "#B8892B",
}

FINDINGS_MIME = "application/vnd.harbour.findings+json"
FIGURE_DPI = 160

# Tints inside an asset class, from the darkest (the biggest, most typical ETF) to the lightest.
_RAMPS = {
    "Equity": ("#17506F", "#1F6C9F", "#4B8DB8", "#78A9CB", "#A5C6DD"),
    "Bonds": ("#4A4947", "#656461", "#82817E", "#9E9D9A", "#BAB9B6"),
}


def _asset_colours() -> dict[str, str]:
    """Colour of every ticker: a tint of its asset-class colour, so classes read as groups."""
    colours: dict[str, str] = {}
    seen: dict[str, int] = {}
    for ticker in TICKERS:
        cls = ASSET_BY_TICKER[ticker].asset_class
        index = seen.get(cls, 0)
        seen[cls] = index + 1
        ramp = _RAMPS.get(cls)
        colours[ticker] = ramp[index] if ramp else CLASS_COLOURS[cls]
    colours["DBC"] = "#D9B76A"   # a lighter tint of the commodity colour, to tell it from gold
    return colours


ASSET_COLOURS = _asset_colours()


def diverging_cmap() -> LinearSegmentedColormap:
    """Pale red through white to pale blue, for correlations and other signed quantities."""
    return LinearSegmentedColormap.from_list("harbour_diverging", ["#D98F8C", "#FFFFFF", "#7FA9C9"])


def sequential_cmap() -> LinearSegmentedColormap:
    """White to ink blue, for non-negative quantities such as portfolio weights."""
    return LinearSegmentedColormap.from_list("harbour_sequential", ["#FFFFFF", INK])


# ---------------------------------------------------------------------------
# Global matplotlib settings
# ---------------------------------------------------------------------------

def _font_family() -> list[str]:
    """First available of a few clean sans-serif fonts; DejaVu Sans ships with matplotlib."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred = [name for name in ("Segoe UI", "Helvetica Neue", "Arial") if name in available]
    return [*preferred[:1], "DejaVu Sans"]


def apply() -> None:
    """Install the Harbour look as the matplotlib default for this session."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 100,
        "savefig.dpi": FIGURE_DPI,
        "figure.constrained_layout.use": True,
        "font.family": _font_family(),
        "font.size": 9.5,
        "text.color": CHARCOAL,
        "axes.labelcolor": GREY,
        "axes.edgecolor": "#C9C8C5",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.titlesize": 10.5,
        "axes.titlecolor": CHARCOAL,
        "axes.titleweight": "regular",
        "axes.titlelocation": "left",
        "axes.prop_cycle": mpl.cycler(color=[INK, BENCH[0], BENCH[1], BENCH[2], LOSS]),
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.5,
        "image.cmap": "harbour_sequential",
    })
    for cmap in (diverging_cmap(), sequential_cmap()):
        try:
            mpl.colormaps.register(cmap, force=True)
        except TypeError:       # older matplotlib: no ``force`` argument
            plt.register_cmap(cmap=cmap)


# ---------------------------------------------------------------------------
# Helpers for building and saving figures
# ---------------------------------------------------------------------------

def headline(fig: Figure, finding: str) -> None:
    """Left-aligned figure title that states the finding (panel titles then describe each panel)."""
    fig.suptitle(finding, x=0.0, ha="left", fontsize=13, fontweight="bold", color=CHARCOAL)


def save(fig: Figure, name: str) -> Path:
    """Write ``docs/figures/<name>.png`` at 160 dpi and return the path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    target = FIGURES_DIR / f"{name}.png"
    fig.savefig(target, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    return target


def percent_axis(ax: Axes, axis: str = "y", decimals: int = 0) -> None:
    """Show an axis of fractions as percentages (0.05 becomes 5%)."""
    formatter = FuncFormatter(lambda value, _: f"{value * 100:.{decimals}f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


def shade_windows(ax: Axes, windows: Mapping[str, tuple[str, str]], colour: str = LOSS,
                  label: bool = True, alpha: float = 0.08) -> None:
    """Light shading over named date windows (crises), with the name inside the top of the axes."""
    for name, (start, end) in windows.items():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=colour, alpha=alpha, lw=0)
        if label:
            middle = pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2
            ax.text(middle, 0.985, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=7.5, color=GREY)


def label_line_ends(ax: Axes, x_end: pd.Timestamp, labels: Mapping[str, tuple[float, str]],
                    min_gap: float, pad_days: float = 40.0, log: bool = False) -> None:
    """Write a label at the right-hand end of each line and push neighbours apart so none overlap.

    ``labels`` maps a text to ``(y at the end of the line, colour)``.  ``min_gap`` is the smallest
    distance between two labels: in data units, or as a ratio (1.1 = 10% apart) on a log axis.
    """
    ordered = sorted(labels.items(), key=lambda item: item[1][0])
    placed: list[float] = []
    for _, (y, _colour) in ordered:
        if not placed:
            placed.append(y)
        else:
            placed.append(max(y, placed[-1] * min_gap if log else placed[-1] + min_gap))
    x_text = pd.Timestamp(x_end) + pd.Timedelta(days=pad_days)
    for (text, (_, colour)), y_text in zip(ordered, placed):
        ax.text(x_text, y_text, text, color=colour, va="center", ha="left", fontsize=8)


def _is_dark(colour: str) -> bool:
    """True if white text is more readable than charcoal text on this background colour."""
    red, green, blue = mpl.colors.to_rgb(colour)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.45


def stack_weights(ax: Axes, table: pd.DataFrame, label_min: float = 0.06, shown_min: float = 0.005) -> list[str]:
    """Horizontal stacked bars of portfolio weights: one bar per row of ``table``, one column per ticker.

    Every ETF keeps its own colour (a tint of its asset class) across all charts.  A bar segment
    wider than ``label_min`` carries its ticker; ETFs that never exceed ``shown_min`` are left out.
    Returns the tickers drawn, in stacking order, so the caller can add a legend.
    """
    shown = [ticker for ticker in table.columns if table[ticker].max() > shown_min]
    left = np.zeros(len(table))
    for ticker in shown:
        widths = table[ticker].to_numpy(dtype=float)
        colour = ASSET_COLOURS[ticker]
        ax.barh(range(len(table)), widths, left=left, color=colour, edgecolor="white", linewidth=0.6, height=0.62, label=ticker)
        for row, (start, width) in enumerate(zip(left, widths)):
            if width >= label_min:
                ax.text(start + width / 2, row, ticker, ha="center", va="center", fontsize=8,
                        color="white" if _is_dark(colour) else CHARCOAL)
        left += widths
    ax.set_yticks(range(len(table)), list(table.index), fontsize=8.5)
    ax.invert_yaxis()
    percent_axis(ax, axis="x")
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    return shown


def table_style(frame: pd.DataFrame, formats: Mapping[str, str] | str | None = None):
    """A quiet pandas Styler: hairline rules, no heavy header, numbers right-aligned."""
    styler = frame.style
    if formats is not None:
        styler = styler.format(formats, na_rep="")
    return styler.set_table_styles([
        {"selector": "th", "props": [("font-weight", "600"), ("color", CHARCOAL), ("border-bottom", "1px solid #C9C8C5"),
                                     ("text-align", "right"), ("padding", "3px 10px")]},
        {"selector": "td", "props": [("padding", "3px 10px"), ("text-align", "right"), ("color", CHARCOAL),
                                     ("border-bottom", f"1px solid {GRID}")]},
        {"selector": "th.row_heading", "props": [("text-align", "left")]},
    ])


def publish_findings(findings: Mapping[str, float | int | str]) -> None:
    """Show the numbers quoted in the notebook's text and hand them to ``build_notebooks.py``.

    The text cells of a notebook are templates with ``[[name:format]]`` placeholders.  Every
    number in them comes from this dictionary, which the analysis cells fill as they compute,
    so the prose cannot drift away from the results.
    """
    table = pd.DataFrame({"value": pd.Series(dict(findings), dtype="object")})
    display(table)
    display({FINDINGS_MIME: {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v))
                             for k, v in findings.items()}}, raw=True)
