"""Conditional dispersion for the two strongest interactions of each head.

Five rows, one response metric. Four columns: the two largest second-order
effects on sigma_between, then the two largest on sigma_within. Rank is the
range of the centered second-order ALE. The horizontal axis is the factor
with the larger one-dimensional effect; the three series are the other
factor. Each point averages the predicted dispersion over the remaining
factors. Segments join simulated levels only.

Writes ``ale_variability_interactions.pdf`` under
``figure_dir("chi_shap", "ale_variability_interactions")``.
"""

from __future__ import annotations

import string
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ale_effects import grid_sample  # noqa: E402
from common import FEATURE_DISPLAY, METRICS, NGB_FEATURES, format_level, out_dir  # noqa: E402
from heads import HEAD_SHORT, head_predictor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    apply_full_paper_style,
    factor_color,
    figure_dir,
    metric_label,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)

# Ranked by second-order ALE range. Order within a pair is not the axis order.
TOP_PAIRS: dict[tuple[str, str], tuple[tuple[str, str], tuple[str, str]]] = {
    ("f_ratio", "sigma_between"): (("CoV_z", "aHV_z"), ("CoV_z", "rH_z")),
    ("f_ratio", "sigma_within"): (("Height_z", "CoV_z"), ("CoV_z", "aHV_z")),
    ("abs_TF_ratio", "sigma_between"): (("Height_z", "aHV_z"), ("Vs1_z", "aHV_z")),
    ("abs_TF_ratio", "sigma_within"): (("Vs1_z", "Height_z"), ("Height_z", "aHV_z")),
    ("PGA_ratio", "sigma_between"): (("Vs1_z", "aHV_z"), ("CoV_z", "rH_z")),
    ("PGA_ratio", "sigma_within"): (("Vs1_z", "Height_z"), ("Height_z", "aHV_z")),
    ("PSA_ratio", "sigma_between"): (("Vs1_z", "aHV_z"), ("CoV_z", "rH_z")),
    ("PSA_ratio", "sigma_within"): (("Vs1_z", "Height_z"), ("CoV_z", "aHV_z")),
    ("Ia_ratio", "sigma_between"): (("Vs1_z", "aHV_z"), ("CoV_z", "rH_z")),
    ("Ia_ratio", "sigma_within"): (("Vs1_z", "Height_z"), ("Vs1_z", "rH_z")),
}
HEADS = ("sigma_between", "sigma_within")
RANGE_TARGET = {"sigma_between": "sigma_mu", "sigma_within": "sigma_W_rms"}
MARKERS = ("o", "s", "D")


def level_shades(color: str) -> list[str]:
    """Tint, base, and shade of one hue. The darkest shade is the highest level."""
    rgb = np.array(mcolors.to_rgb(color))
    return [
        mcolors.to_hex(rgb * 0.55 + 0.45),
        mcolors.to_hex(rgb),
        mcolors.to_hex(rgb * 0.45),
    ]


def _marginal_ranges() -> dict[tuple[str, str, str], float]:
    path = figure_dir("chi_shap", "ale_dispersion") / "ale_dispersion_effect_range.csv"
    table = pd.read_csv(path)
    return {
        (row.metric, row.target, row.feature): float(row.effect_range)
        for row in table.itertuples(index=False)
    }


def _orient(ranges: dict[tuple[str, str, str], float], metric: str, head: str, pair: tuple[str, str]) -> tuple[str, str]:
    """Put the factor with the larger one-dimensional effect on the x-axis."""
    target = RANGE_TARGET[head]
    left, right = pair
    if ranges[(metric, target, left)] >= ranges[(metric, target, right)]:
        return left, right
    return right, left


def compute_conditional(raw: dict[str, np.ndarray], ranges: dict[tuple[str, str, str], float]) -> pd.DataFrame:
    """Mean predicted dispersion at each retained factor pair."""
    X, _ = grid_sample()
    index = {feature: i for i, feature in enumerate(NGB_FEATURES)}
    rows: list[dict] = []
    cached: dict[tuple[str, str], np.ndarray] = {}
    for metric in METRICS:
        for head in HEADS:
            key = (metric, head)
            if key not in cached:
                print(f"predict {head} {metric} ...")
                cached[key] = np.asarray(head_predictor(head, metric)(X), dtype=float)
            pred = cached[key]
            for rank, pair in enumerate(TOP_PAIRS[key], start=1):
                x_feature, series_feature = _orient(ranges, metric, head, pair)
                x_values = X[:, index[x_feature]]
                series_values = X[:, index[series_feature]]
                x_codes = np.unique(x_values)
                series_codes = np.unique(series_values)
                for ix, x_level in enumerate(raw[x_feature]):
                    for js, series_level in enumerate(raw[series_feature]):
                        mask = (x_values == x_codes[ix]) & (series_values == series_codes[js])
                        rows.append(
                            {
                                "metric": metric,
                                "head": head,
                                "rank": rank,
                                "x_feature": x_feature,
                                "series_feature": series_feature,
                                "x_level": float(x_level),
                                "series_level": float(series_level),
                                "conditional": float(pred[mask].mean()),
                                "grid_mean": float(pred.mean()),
                            }
                        )
    return pd.DataFrame(rows)


def _panel(table: pd.DataFrame, metric: str, head: str, rank: int) -> pd.DataFrame:
    return table[
        (table["metric"] == metric) & (table["head"] == head) & (table["rank"] == rank)
    ]


def plot_grid(table: pd.DataFrame, out: Path) -> None:
    """Five metrics by the two strongest interactions of each dispersion head."""
    fig = plt.figure(figsize=(7.0, 7.0))
    gs = fig.add_gridspec(
        len(METRICS),
        5,
        width_ratios=[1, 1, 0.08, 1, 1],
        hspace=0.58,
        wspace=0.10,
        left=0.090,
        right=0.995,
        top=0.950,
        bottom=0.045,
    )
    # Column 2 of the gridspec is a narrow gap so the within-seed tick labels
    # do not run into the between-seed panels.
    slots = (0, 1, 3, 4)
    axes = np.empty((len(METRICS), 4), dtype=object)
    for row in range(len(METRICS)):
        for col, slot in enumerate(slots):
            axes[row, col] = fig.add_subplot(gs[row, slot])
    letters = iter(string.ascii_lowercase)
    for row, metric in enumerate(METRICS):
        for block, head in enumerate(HEADS):
            panels = [_panel(table, metric, head, rank) for rank in (1, 2)]
            ymax = max(float(panel["conditional"].max()) for panel in panels)
            # Headroom above the data holds the one-row legend.
            limit = ymax * 1.32
            for rank, panel in enumerate(panels):
                col = block * 2 + rank
                ax = axes[row, col]
                letter = next(letters)
                x_feature = str(panel["x_feature"].iloc[0])
                series_feature = str(panel["series_feature"].iloc[0])
                x_levels = np.sort(panel["x_level"].unique())
                series_levels = np.sort(panel["series_level"].unique())
                colors = level_shades(factor_color(series_feature))
                xpos = np.arange(len(x_levels))
                for js, series_level in enumerate(series_levels):
                    piece = panel[panel["series_level"] == series_level].set_index("x_level")
                    y = np.array([float(piece.loc[level, "conditional"]) for level in x_levels])
                    ax.plot(
                        xpos,
                        y,
                        color=colors[js],
                        marker=MARKERS[js],
                        markersize=3.4,
                        linewidth=0.9,
                        label=format_level(series_level),
                        zorder=3,
                    )
                ax.axhline(
                    float(panel["grid_mean"].iloc[0]),
                    color="0.45",
                    linewidth=0.6,
                    linestyle=":",
                    zorder=1,
                )
                ax.set_ylim(0.0, limit)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.set_xlim(-0.35, len(x_levels) - 0.65)
                ax.tick_params(labelsize=6, pad=1, length=2.0, width=0.5)
                ax.set_xticks(xpos, [format_level(level) for level in x_levels])
                ax.set_xlabel(FEATURE_DISPLAY[x_feature], fontsize=7, labelpad=1.0)
                if col not in (0, 2):
                    ax.tick_params(axis="y", labelleft=False)
                pair = rf"{FEATURE_DISPLAY[x_feature]}$\times${FEATURE_DISPLAY[series_feature]}"
                ax.set_title(f"({letter}) {pair}", fontsize=7, pad=1)
                legend = ax.legend(
                    loc="upper center",
                    ncol=len(series_levels),
                    fontsize=5.5,
                    frameon=False,
                    borderpad=0.1,
                    borderaxespad=0.15,
                    handlelength=1.4,
                    columnspacing=0.8,
                    handletextpad=0.3,
                )
                legend.set_zorder(5)
    between = Bbox.union([axes[0, 0].get_position(), axes[0, 1].get_position()])
    within = Bbox.union([axes[0, 2].get_position(), axes[0, 3].get_position()])
    fig.text(
        between.x0 + between.width / 2,
        0.978,
        HEAD_SHORT["sigma_between"],
        ha="center",
        va="center",
        fontsize=LABEL_FONTSIZE,
    )
    fig.text(
        within.x0 + within.width / 2,
        0.978,
        HEAD_SHORT["sigma_within"],
        ha="center",
        va="center",
        fontsize=LABEL_FONTSIZE,
    )
    top_row = axes[0, 0].get_position()
    bottom_row = axes[-1, 0].get_position()
    fig.text(
        0.010,
        (top_row.y1 + bottom_row.y0) / 2,
        "Conditional standard deviation for:",
        rotation=90,
        ha="center",
        va="center",
        fontsize=LABEL_FONTSIZE,
    )
    for row, metric in enumerate(METRICS):
        bounds = axes[row, 0].get_position()
        fig.text(
            0.038,
            bounds.y0 + bounds.height / 2,
            metric_label(metric),
            rotation=90,
            ha="center",
            va="center",
            fontsize=8,
        )
    save_figure(fig, "ale_variability_interactions", out_dir=out)
    plt.close(fig)


def main() -> None:
    out = out_dir("ale_variability_interactions")
    surface_path = out / "conditional_dispersion.csv"
    ranges = _marginal_ranges()
    if surface_path.is_file() and "--force" not in sys.argv and "rank" in pd.read_csv(surface_path, nrows=0).columns:
        table = pd.read_csv(surface_path)
    else:
        _, raw = grid_sample()
        table = compute_conditional(raw, ranges)
        table.to_csv(surface_path, index=False)
    plot_grid(table, out)
    print(f"Wrote {out / 'ale_variability_interactions.pdf'}")


if __name__ == "__main__":
    main()
