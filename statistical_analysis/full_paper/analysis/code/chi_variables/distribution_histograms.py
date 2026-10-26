"""Histograms of \\(\\log\\chi_{ij}\\) (natural log) with matching Normal curves.

Bars and the Normal curve are relative density: probability density divided by
the peak of the fitted Normal, so the curve peaks at 1 and every panel shares
one y-axis.

Single figure, rows = samples (never pooled with each other), columns = metrics:

- top — ``center_node_all_seeds``: center node, all seeds (between-seed)
- bottom — ``one_seed_all_nodes``: representative seed, all nodes (within-seed)

Writes ``hist_distributions.pdf`` under
``figure_dir("chi_variables", "distribution_histograms")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

_FULL = Path(__file__).resolve().parents[3]
_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_FULL))
sys.path.insert(0, str(_CODE))

from _shared import METRICS, Sample, load_ratios, log_response, select_sample  # noqa: E402
from config import (  # noqa: E402
    DATA_LINEWIDTH,
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    figure_dir,
    metric_color,
    metric_label,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)

N_BINS = 30
HIST_ALPHA = 0.55
BIN_EDGE_LW = 0.5
Y_HEADROOM = 1.22  # room above the tallest bar for the panel letter
GRID_ALPHA = 0.18
FIT_COLOR = "0.15"

ROWS: tuple[tuple[Sample, str], ...] = (
    ("center_node_all_seeds", "Center node,\nall seeds"),
    ("one_seed_all_nodes", "One seed,\nall nodes"),
)


def _normal_peak(y: np.ndarray) -> float:
    sd = float(np.std(y, ddof=0))
    if not np.isfinite(sd) or sd <= 0:
        return np.nan
    return 1.0 / (sd * np.sqrt(2.0 * np.pi))


def _normal_relative(y: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Fitted Normal as a relative density (its peak is 1)."""
    mu = float(np.mean(y))
    sd = float(np.std(y, ddof=0))
    if not np.isfinite(sd) or sd <= 0:
        return np.zeros_like(xs)
    return np.exp(-0.5 * ((xs - mu) / sd) ** 2)


def _hist_relative(y: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Histogram density divided by the fitted Normal peak."""
    density, _ = np.histogram(y, bins=bins, density=True)
    peak = _normal_peak(y)
    if not np.isfinite(peak) or peak <= 0:
        return np.zeros_like(density)
    return density / peak


def main() -> None:
    df = load_ratios()
    # s = "center_node_all_seeds"  # Define the sample identifier 's'
    samples = {s: select_sample(df, s) for s, _ in ROWS}

    metrics = list(METRICS)
    ncols = len(metrics)
    fig, axes = plt.subplots(
        len(ROWS),
        ncols,
        figsize=figsize(aspect=0.6),
        sharex="col",
        sharey=True,
        constrained_layout=False,
    )
    # One shared y-axis, so the gaps only need to separate panels, not tick labels.
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.14, top=0.90, wspace=0.22, hspace=0.22)
    ymax = 1.0

    for c, metric in enumerate(metrics):
        ys = {}
        for s, _ in ROWS:
            y = log_response(samples[s], metric)
            ys[s] = y[np.isfinite(y)]
        lo, hi = np.percentile(np.concatenate(list(ys.values())), [0.5, 99.5])
        bins = np.linspace(lo, hi, N_BINS)
        xs = np.linspace(lo, hi, 400)

        for row, (sample, row_title) in enumerate(ROWS):
            ax = axes[row, c]
            y = ys[sample]
            heights = _hist_relative(y, bins)
            ax.bar(
                bins[:-1],
                heights,
                width=np.diff(bins),
                align="edge",
                facecolor=to_rgba(metric_color(metric), HIST_ALPHA),
                edgecolor=metric_color(metric),
                linewidth=BIN_EDGE_LW,
            )
            curve = _normal_relative(y, xs)
            ax.plot(xs, curve, color=FIT_COLOR, lw=DATA_LINEWIDTH * 0.9, ls="--")
            ymax = max(ymax, float(np.nanmax(heights)), float(np.nanmax(curve)))
            if row == len(ROWS) - 1:
                ax.set_xlabel(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE)
            if c == 0:
                ax.set_ylabel(f"{row_title}\nRelative density", fontsize=LABEL_FONTSIZE)
            ax.set_xlim(lo, hi)
            ax.grid(True, axis="y", alpha=GRID_ALPHA, lw=0.5)
            ax.set_axisbelow(True)
            add_panel_label(ax, row * ncols + c, alpha=0.75)
    axes[0, 0].set_ylim(0, ymax * Y_HEADROOM)

    fig.legend(
        handles=[
            Line2D([0], [0], color=FIT_COLOR, lw=DATA_LINEWIDTH * 0.9, ls="--", label="Normal fit")
        ],
        loc="upper right",
        fontsize=TICK_LABELSIZE,
        bbox_to_anchor=(0.99, 1.0),
        frameon=True,
        fancybox=False,
        framealpha=0.75,
        facecolor="white",
        edgecolor="none",
        borderpad=0.25,
    )
    save_figure(
        fig, "hist_distributions", out_dir=figure_dir("chi_variables", "distribution_histograms")
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
