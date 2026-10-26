r"""Parallel-slope variance figure across design factors.

Reads ``cell_summary.csv`` and writes ``parallel_slopes`` under
``figure_dir("chi_variables", "variance_factor_effects")``: a metric × factor
grid of \(\sigma_{\mathrm{within}}\), \(\sigma_{\mathrm{between}}\), and
\(\sigma\). The ordinate is that standard deviation of \(\log\chi\) (natural
log); rows are labeled by the logged metric. CSV columns stay ``s_*``. Color,
line style and marker all encode the component; the row label names the metric.

Medians are taken over the orthogonal design factors at each level. Levels are
equally spaced (categorical), matching ``geomean_main_effects.py`` so the two
grids read side by side.

Usage::

    python variance_factor_effects.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    DATA_LINEWIDTH,
    FACTORS,
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    figure_dir,
    metric_label,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)

METRICS = ("f_ratio", "abs_TF_ratio", "PGA_ratio", "PSA_ratio", "Ia_ratio")

FACTOR_XLABELS = {
    "Vs1": r"$V_{s1}$ (m/s)",
    "Height": r"$H$ (m)",
    "CoV": "CoV",
    "rH": r"$r_h$ (m)",
    "aHV": r"$a_{hv}$",
}

# Okabe-Ito blue / vermilion plus Tol wine: separable under protan, deutan and
# tritan vision; line style and marker repeat the encoding for grayscale print.
# σ_between is an open square so it stays distinct where it sits on σ.
COMP_STYLES = {
    "s_W_bar": {
        "color": "#0072B2",
        "ls": "-",
        "marker": "o",
        "mfc": "#0072B2",
        "label": r"$\sigma_{\mathrm{within}}$",
    },
    "s_mu": {
        "color": "#D55E00",
        "ls": ":",
        "marker": "s",
        "mfc": "white",
        "label": r"$\sigma_{\mathrm{between}}$",
    },
    "s_total": {
        "color": "#882255",
        "ls": "--",
        "marker": "D",
        "mfc": "#882255",
        "label": r"$\sigma$",
    },
}
LINE_KW = {"markersize": 3.5, "lw": DATA_LINEWIDTH, "alpha": 0.95}
MARKER_EDGE_WIDTH = 0.8

GRID_ALPHA = 0.18
# Subplot margins (figure fraction); the shared sigma label is centered on them.
MARGINS = {"left": 0.124, "right": 0.992, "bottom": 0.078, "top": 0.955}
# Headroom above the data (fraction of the row range) keeps panel letters clear.
YPAD_LOW, YPAD_HIGH = 0.10, 0.30
LEGEND_FRAME = {
    "frameon": True,
    "fancybox": False,
    "framealpha": 0.75,
    "facecolor": "white",
    "edgecolor": "none",
    "borderpad": 0.25,
}


def load_cell_summary() -> pd.DataFrame:
    path = figure_dir("chi_variables", "central_variability") / "cell_summary.csv"
    df = pd.read_csv(path)
    if "metric" not in df.columns:
        raise ValueError(f"Expected 'metric' column in {path}")
    return df


def _format_level(value: float) -> str:
    return f"{int(value)}" if float(value).is_integer() else f"{value:g}"


def plot_parallel_slopes(df: pd.DataFrame, out_dir: Path) -> None:
    nrows, ncols = len(METRICS), len(FACTORS)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize(aspect=0.88), sharex="col", sharey="row")
    fig.subplots_adjust(**MARGINS, wspace=0.07, hspace=0.10)
    fig.text(
        0.006,
        (MARGINS["bottom"] + MARGINS["top"]) / 2,
        r"$\sigma$",
        rotation=90,
        ha="left",
        va="center",
        fontsize=LABEL_FONTSIZE,
    )

    for r, metric in enumerate(METRICS):
        sub = df[df["metric"] == metric]
        row_vals: list[float] = []
        for c, factor in enumerate(FACTORS):
            ax = axes[r, c]
            grouped = sub.groupby(sub[factor].astype(float))[list(COMP_STYLES)].median()
            levels = grouped.index.to_numpy()
            for col, style in COMP_STYLES.items():
                meds = grouped[col].to_numpy()
                ax.plot(
                    range(len(levels)),
                    meds,
                    color=style["color"],
                    ls=style["ls"],
                    marker=style["marker"],
                    markerfacecolor=style["mfc"],
                    markeredgecolor=style["color"],
                    markeredgewidth=MARKER_EDGE_WIDTH,
                    zorder=5,
                    **LINE_KW,
                )
                row_vals.extend(meds[np.isfinite(meds)].tolist())

            # Equally spaced levels: a_hv = 1, 10, 50 is unreadable on a linear axis.
            ax.set_xlim(-0.4, len(levels) - 0.6)
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels([_format_level(v) for v in levels])
            ax.grid(True, which="major", axis="y", alpha=GRID_ALPHA, lw=0.6)
            ax.set_axisbelow(True)
            add_panel_label(ax, r * ncols + c, alpha=0.75)

            if c == 0:
                ax.set_ylabel(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(labelleft=False)
            if r == nrows - 1:
                ax.set_xlabel(FACTOR_XLABELS[factor], fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(labelbottom=False)

        if row_vals:
            lo, hi = min(row_vals), max(row_vals)
            span = max(hi - lo, 1e-3)
            # sharey="row"
            axes[r, 0].set_ylim(max(0.0, lo - YPAD_LOW * span), hi + YPAD_HIGH * span)

    # Tick labels differ in width per row; pin every row title to one x position.
    fig.align_ylabels(axes[:, 0])

    handles = [
        Line2D(
            [0],
            [0],
            color=s["color"],
            ls=s["ls"],
            marker=s["marker"],
            markerfacecolor=s["mfc"],
            markeredgecolor=s["color"],
            markeredgewidth=MARKER_EDGE_WIDTH,
            label=s["label"],
            **LINE_KW,
        )
        for s in COMP_STYLES.values()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        fontsize=TICK_LABELSIZE,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=4,
        **LEGEND_FRAME,
    )
    save_figure(fig, "parallel_slopes", out_dir=out_dir)
    plt.close(fig)


def main() -> None:
    df = load_cell_summary()
    out_dir = figure_dir("chi_variables", "variance_factor_effects")
    print(f"Loaded cell_summary.csv (rows={len(df):,}); writing parallel_slopes → {out_dir}")
    plot_parallel_slopes(df, out_dir)


if __name__ == "__main__":
    main()
