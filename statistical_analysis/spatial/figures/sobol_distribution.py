"""Distribution of the pilot soils.

The interior is the first 64 scrambled Sobol points (seed 42) through the
truncated marginals. The 43 boundary cells are the adopted design. The open
marker is campaign point 23, the first experiment (one point × 150 seeds).
Diagonal panels are marginal counts.

The second figure uses the derived axes the column is run with:
impedance ratio Vs2/Vs1 (density is the same in both layers),
vertical correlation length rV = rH/aHV, and the nominal quarter-wave
frequency f0 = Vs1/(4 H).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

SPATIAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SPATIAL))
sys.path.insert(0, str(SPATIAL / "analysis" / "code"))
from boundary_design import BOUNDARY_DIR, INPUTS, interior_points  # noqa: E402
from config import (  # noqa: E402
    TOL_BRIGHT,
    apply_full_paper_style,
    figsize,
    figure_dir,
    publish,
    save_figure,
)

apply_full_paper_style(auto_format=False, frame="open", grid=False)

FACTORS = (
    ("Vs1", r"$V_{S1}$ (m/s)"),
    ("H", r"$H$ (m)"),
    ("CoV", "CoV"),
    ("rH", r"$r_H$ (m)"),
    ("aHV", r"$a_{HV}$"),
    ("Vs2", r"$V_{S2}$ (m/s)"),
)
DERIVED = (
    ("impedance", r"$V_{S2}/V_{S1}$"),
    ("rV", r"$r_V$ (m)"),
    ("f0_nominal", r"Nominal $f_0$ (Hz)"),
)
GROUPS = (
    ("interior", TOL_BRIGHT["blue"], "Interior"),
    ("boundary", TOL_BRIGHT["red"], "Boundary"),
)
MANIFEST = SPATIAL / "analysis" / "manifest" / "manifest_256x150.csv"
FIRST_POINT = 23


def _with_derived(points: pd.DataFrame) -> pd.DataFrame:
    out = points.copy()
    out["impedance"] = out["Vs2"] / out["Vs1"]
    out["rV"] = out["rH"] / out["aHV"]
    out["f0_nominal"] = out["Vs1"] / (4.0 * out["H"])
    return out


def _soils() -> pd.DataFrame:
    interior = pd.DataFrame(interior_points(), columns=list(INPUTS))
    interior["group"] = "interior"
    boundary = pd.read_csv(BOUNDARY_DIR / "boundary_43_adopted.csv", usecols=list(INPUTS))
    boundary["group"] = "boundary"
    return _with_derived(pd.concat([interior, boundary], ignore_index=True))


def _first_experiment() -> pd.DataFrame:
    """Campaign point 23: the one-point × 150-seed experiment."""
    row = pd.read_csv(MANIFEST).drop_duplicates("point_index")
    row = row.loc[row["point_index"] == FIRST_POINT, list(INPUTS)]
    if len(row) != 1:
        raise RuntimeError(f"point {FIRST_POINT} not found in {MANIFEST.name}")
    return _with_derived(row)


def _corner(
    points: pd.DataFrame,
    first: pd.DataFrame,
    factors: tuple[tuple[str, str], ...],
    height: float,
) -> plt.Figure:
    n = len(factors)
    fig, axes = plt.subplots(n, n, figsize=figsize(height), sharex="col")
    grid = np.atleast_2d(axes) if n == 1 else axes
    for i, (yi, ylab) in enumerate(factors):
        for j, (xj, xlab) in enumerate(factors):
            ax = grid[i, j]
            if i < j:
                ax.axis("off")
                continue
            if i == j:
                edges = np.histogram_bin_edges(
                    np.concatenate([points.loc[points["group"] == name, xj] for name, _, _ in GROUPS]),
                    bins=12,
                )
                for name, color, _ in GROUPS:
                    sample = points.loc[points["group"] == name, xj]
                    ax.hist(sample, bins=edges, color=color, alpha=0.85, histtype="stepfilled")
                ax.set_ylabel("Count" if j == 0 else "")
            else:
                for name, color, _ in GROUPS:
                    part = points[points["group"] == name]
                    ax.scatter(
                        part[xj],
                        part[yi],
                        s=16 if name == "interior" else 28,
                        c=color,
                        alpha=0.9,
                        linewidths=0,
                        zorder=3 if name == "interior" else 4,
                        rasterized=True,
                    )
                ax.scatter(
                    first[xj],
                    first[yi],
                    s=36,
                    facecolors="none",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=5,
                )
            if i == n - 1:
                ax.set_xlabel(xlab)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
            if j == 0 and i != j:
                ax.set_ylabel(ylab)
            elif j == 0 and i == j:
                ax.set_ylabel("Count")
            if j > 0:
                ax.tick_params(labelleft=False)
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markersize=5, label=label)
        for _, color, label in GROUPS
    ]
    handles.append(
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor="black",
            markersize=6,
            label="Point 23",
        )
    )
    legend = fig.legend(handles=handles, loc="upper right", frameon=False, bbox_to_anchor=(0.98, 0.98))
    legend.set_title("64 + 43")
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.10, top=0.96, wspace=0.18, hspace=0.18)
    return fig


def main() -> None:
    points = _soils()
    first = _first_experiment()
    for factors, height, stem in (
        (FACTORS, 6.6, "sobol_distribution"),
        (DERIVED, 4.8, "sobol_derived"),
    ):
        fig = _corner(points, first, factors, height)
        written = save_figure(fig, stem, out_dir=figure_dir("sobol_distribution"))
        publish(written)
        plt.close(fig)


if __name__ == "__main__":
    main()
