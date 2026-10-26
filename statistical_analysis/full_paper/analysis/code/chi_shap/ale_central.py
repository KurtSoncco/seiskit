"""ALE matrix for between-design effects on the central response.

Rows are the five response metrics and columns are the five design factors.
Each panel shows the centered accumulated local effect (ALE) on the NGBoost
location head mu at the three simulated factor levels.  Effects are shown as
markers only because the design does not support interpolation between levels.

Writes ``ale_central.pdf`` and ``ale_central.csv`` under
``figure_dir("chi_shap", "ale_central")``.
"""

from __future__ import annotations

import string
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ale_effects import ale_1d, grid_sample  # noqa: E402
from common import FEATURE_DISPLAY, METRICS, NGB_FEATURES, format_level, out_dir  # noqa: E402
from heads import head_predictor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    apply_full_paper_style,
    factor_color,
    metric_label,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)


def _nice_symmetric_limit(value: float) -> float:
    """Return a compact symmetric axis limit greater than *value*."""
    value = max(float(value), 1e-6)
    exponent = np.floor(np.log10(value))
    scale = 10.0**exponent
    normalized = value / scale
    for step in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0):
        if normalized <= step:
            return float(step * scale)
    return float(10.0 * scale)


def compute_curves() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate location-head ALE curves on the balanced design grid."""
    X, raw = grid_sample()
    rows: list[dict] = []
    for metric in METRICS:
        predict = head_predictor("mu", metric)
        for j, feature in enumerate(NGB_FEATURES):
            levels, effects = ale_1d(predict, X, j)
            for level_z, level, effect in zip(levels, raw[feature], effects):
                rows.append(
                    {
                        "metric": metric,
                        "feature": feature,
                        "level_z": float(level_z),
                        "level": float(level),
                        "effect": float(effect),
                    }
                )
    return pd.DataFrame(rows), raw


def plot_matrix(curves: pd.DataFrame, raw: dict[str, np.ndarray], out: Path) -> None:
    """Plot metrics by factors, with a common ALE scale within each row."""
    n_rows = len(METRICS)
    n_cols = len(NGB_FEATURES)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(7.0, 5.55),
        squeeze=False,
        sharex="col",
        gridspec_kw={"hspace": 0.16, "wspace": 0.10},
    )

    row_limits = {}
    for metric in METRICS:
        maximum = curves.loc[curves["metric"] == metric, "effect"].abs().max()
        row_limits[metric] = _nice_symmetric_limit(1.08 * maximum)

    for row, metric in enumerate(METRICS):
        limit = row_limits[metric]
        for col, feature in enumerate(NGB_FEATURES):
            ax = axes[row, col]
            panel = curves[
                (curves["metric"] == metric) & (curves["feature"] == feature)
            ].sort_values("level_z")
            x = np.arange(len(panel))
            ax.plot(
                x,
                panel["effect"],
                linestyle="none",
                marker="o",
                markersize=4.2,
                color=factor_color(feature),
                zorder=2,
            )
            ax.axhline(0.0, color="0.55", linewidth=0.55, linestyle=":", zorder=1)
            ax.set_xlim(-0.45, len(panel) - 0.55)
            ax.set_ylim(-limit, limit)
            ax.set_yticks([-limit, 0.0, limit])
            ax.tick_params(labelsize=TICK_LABELSIZE)
            # Keep the letter inside the axes. The shared helper right-aligns
            # its text, which previously pushed these letters onto the y ticks.
            ax.text(
                0.04,
                0.96,
                f"({string.ascii_lowercase[row * n_cols + col]})",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                fontweight="bold",
                fontfamily="sans-serif",
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                },
                zorder=10,
                clip_on=True,
            )

            if row == 0:
                ax.set_title(FEATURE_DISPLAY[feature], fontsize=LABEL_FONTSIZE, pad=2)
            if col == 0:
                label = ax.set_ylabel(
                    metric_label(metric, log=True),
                    fontsize=LABEL_FONTSIZE,
                    rotation=90,
                    ha="center",
                    va="center",
                )
                # Same axes coordinate on every row, so the vertical labels
                # share one column despite different tick-label widths.
                label.set_transform(ax.transAxes)
                ax.yaxis.set_label_coords(-0.42, 0.5)
            else:
                ax.tick_params(axis="y", left=False, labelleft=False)

            if row == n_rows - 1:
                ax.set_xticks(
                    x,
                    [format_level(value) for value in raw[feature]],
                    fontsize=TICK_LABELSIZE,
                )
            else:
                ax.tick_params(axis="x", bottom=False, labelbottom=False)

    fig.supxlabel("Simulated factor level", y=0.008, fontsize=LABEL_FONTSIZE)
    fig.subplots_adjust(left=0.102, right=0.995, top=0.955, bottom=0.075)
    save_figure(fig, "ale_central", out_dir=out)
    plt.close(fig)


def main() -> None:
    out = out_dir("ale_central")
    curves, raw = compute_curves()
    curves.to_csv(out / "ale_central.csv", index=False)
    plot_matrix(curves, raw, out)
    print(f"Wrote {out / 'ale_central.pdf'}")


if __name__ == "__main__":
    main()
