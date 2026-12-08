"""Figure style and table/figure writers shared by all questions.

Colors follow a fixed categorical order (never cycled) with recessive grid/axes; figures are
static PDFs for the LaTeX report, so every multi-series figure carries a legend or direct labels.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import FIGURES, TABLES  # noqa: E402

# categorical slots, fixed order (validated light-mode palette)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = ("#1757ac", "#efefef", "#dc3c3d")  # blue <-> gray <-> red

# One color per model, kept identical in every figure of the report (identity follows the model).
MODEL_COLORS = {"LR": C[0], "CategoricalNB": C[1], "kNN": C[2], "GaussianNB": C[3],
                "DT": C[4], "RF": C[5], "AdaBoost": C[6], "GB": C[7], "Dummy": "#8c8c8c"}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.size": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 2, "lines.markersize": 5,
        "axes.prop_cycle": matplotlib.cycler(color=C),
    })


apply_style()


def save_fig(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.pdf"
    fig.savefig(path)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    return path


def save_table(df: pd.DataFrame, name: str, *, index: bool = False, precision: int = 3) -> Path:
    """Write <name>.csv (full precision) and <name>.tex (booktabs tabular, LaTeX-escaped)."""
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index)
    out = df if index else df.reset_index(drop=True)
    sty = out.style.format(precision=precision, escape="latex", na_rep="--")
    sty = sty.format_index(escape="latex", axis=1)
    if not index:
        sty = sty.hide(axis="index")
    tex = sty.to_latex(hrules=True, column_format="l" * (out.shape[1] + (1 if index else 0)))
    path = TABLES / f"{name}.tex"
    path.write_text(tex, encoding="utf-8")
    return path
