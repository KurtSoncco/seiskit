"""Overlay ALE matrix for the two dispersion heads.

Rows are the five response metrics and columns are the five design factors.
Each panel shows the centered accumulated local effect at the three simulated
factor levels for both heads:

- filled circles — ``sigma_between``, the scale of the seed-mean model;
- open squares — ``sigma_within``, the RMS within-seed SD (observed cell RMS
  for ``f_ratio``).

Curves are read from the existing dispersion ALE table so the overlay uses the
same effects as ``ale_dispersion``. Layout matches ``ale_central``.

Writes ``ale_variability.pdf`` under ``figure_dir("chi_shap", "ale_variability")``.
"""

from __future__ import annotations

import string
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ale_central import _nice_symmetric_limit  # noqa: E402
from common import METRICS, NGB_FEATURES, format_level, out_dir  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    apply_full_paper_style,
    factor_color,
    figure_dir,
    metric_label,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)

HEADS = {
    "sigma_mu": {
        "marker": "o",
        "offset": -0.12,
        "filled": True,
        "label": r"$\sigma_{\mathrm{between}}$",
        "stem": "ale_between",
    },
    "sigma_W_rms": {
        "marker": "s",
        "offset": 0.12,
        "filled": False,
        "label": r"$\sigma_{\mathrm{within}}$",
        "stem": "ale_within",
    },
}
MARKER_SIZE = 4.2
COLUMN_TITLES = {
    "Vs1_z": r"$V_{s1}$ (m/s)",
    "Height_z": r"$H$ (m)",
    "CoV_z": "CoV",
    "rH_z": r"$r_h$ (m)",
    "aHV_z": r"$a_{hv}$",
}


def load_curves(target: str | None = None) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Return dispersion ALE rows, with raw factor levels in design order."""
    path = figure_dir("chi_shap", "ale_dispersion") / "ale_dispersion_curves.csv"
    curves = pd.read_csv(path)
    if target is not None:
        curves = curves.loc[curves["target"] == target].copy()
        if curves.empty:
            raise ValueError(f"No rows for target {target!r} in {path}")
    raw = {
        feature: (
            curves.loc[curves["feature"] == feature, ["level_z", "level"]]
            .drop_duplicates()
            .sort_values("level_z")["level"]
            .to_numpy(dtype=float)
        )
        for feature in NGB_FEATURES
    }
    return curves, raw


def _panel_letter_anchor(
    xs: np.ndarray, effects: np.ndarray, limit: float
) -> tuple[float, float, str, str]:
    """Put the panel letter in a corner that does not sit on a marker."""
    if xs.size == 0:
        return 0.04, 0.96, "left", "top"
    span = max(float(xs.max() - xs.min()), 1e-9)
    left = xs <= xs.min() + 0.35 * span
    right = xs >= xs.max() - 0.35 * span
    near_top = effects > 0.42 * limit
    near_bottom = effects < -0.42 * limit
    if not np.any(left & near_top):
        return 0.04, 0.96, "left", "top"
    if not np.any(right & near_top):
        return 0.96, 0.96, "right", "top"
    if not np.any(left & near_bottom):
        return 0.04, 0.04, "left", "bottom"
    return 0.96, 0.04, "right", "bottom"


def plot_overlay(curves: pd.DataFrame, raw: dict[str, np.ndarray], out: Path) -> None:
    """Plot both heads on one 5×5, with a common ALE scale within each row."""
    n_rows = len(METRICS)
    n_cols = len(NGB_FEATURES)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(7.0, 5.85),
        squeeze=False,
        sharex="col",
        gridspec_kw={"hspace": 0.16, "wspace": 0.10},
    )

    row_limits = {}
    for metric in METRICS:
        maximum = curves.loc[curves["metric"] == metric, "effect"].abs().max()
        limit = _nice_symmetric_limit(1.08 * maximum)
        row_limits[metric] = float(np.ceil(limit * 100.0 - 1e-12) / 100.0)

    for row, metric in enumerate(METRICS):
        limit = row_limits[metric]
        for col, feature in enumerate(NGB_FEATURES):
            ax = axes[row, col]
            color = factor_color(feature)
            panel = curves[
                (curves["metric"] == metric) & (curves["feature"] == feature)
            ]
            all_x: list[float] = []
            all_effects: list[float] = []
            n_levels = 3
            for target, spec in HEADS.items():
                series = panel.loc[panel["target"] == target].sort_values("level_z")
                if series.empty:
                    continue
                x = np.arange(len(series), dtype=float) + spec["offset"]
                n_levels = len(series)
                effects = series["effect"].to_numpy(dtype=float)
                all_x.extend(x.tolist())
                all_effects.extend(effects.tolist())
                ax.plot(
                    x,
                    effects,
                    linestyle="none",
                    marker=spec["marker"],
                    markersize=MARKER_SIZE,
                    color=color,
                    markerfacecolor=color if spec["filled"] else "white",
                    markeredgecolor=color,
                    markeredgewidth=0.8,
                    zorder=2,
                )
            ax.axhline(0.0, color="0.55", linewidth=0.55, linestyle=":", zorder=1)
            ax.set_xlim(-0.45, n_levels - 0.55)
            ax.set_ylim(-limit, limit)
            ax.set_yticks([-limit, 0.0, limit])
            ax.set_yticklabels(
                [f"{-limit:.2f}", f"{0.0:.2f}", f"{limit:.2f}"],
                fontsize=TICK_LABELSIZE,
            )
            ax.tick_params(labelsize=TICK_LABELSIZE)
            label_x, label_y, label_ha, label_va = _panel_letter_anchor(
                np.asarray(all_x, dtype=float),
                np.asarray(all_effects, dtype=float),
                limit,
            )
            ax.text(
                label_x,
                label_y,
                f"({string.ascii_lowercase[row * n_cols + col]})",
                transform=ax.transAxes,
                ha=label_ha,
                va=label_va,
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
                ax.set_title(COLUMN_TITLES[feature], fontsize=LABEL_FONTSIZE, pad=2)
            if col == 0:
                ax.set_ylabel(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(axis="y", left=False, labelleft=False)

            if row == n_rows - 1:
                ax.set_xticks(
                    np.arange(n_levels),
                    [format_level(value) for value in raw[feature]],
                    fontsize=TICK_LABELSIZE,
                )
            else:
                ax.tick_params(axis="x", bottom=False, labelbottom=False)

    handles = [
        Line2D(
            [0],
            [0],
            ls="none",
            marker=spec["marker"],
            color="0.25",
            markerfacecolor="0.25" if spec["filled"] else "white",
            markeredgecolor="0.25",
            markeredgewidth=0.8,
            markersize=MARKER_SIZE,
            label=spec["label"],
        )
        for spec in HEADS.values()
    ]
    fig.subplots_adjust(left=0.13, right=0.995, top=0.86, bottom=0.075)
    fig.align_ylabels(axes[:, 0])
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.995),
        ncol=2,
        frameon=False,
        fontsize=LABEL_FONTSIZE,
        handletextpad=0.4,
        columnspacing=1.6,
        borderaxespad=0.1,
    )
    fig.supxlabel("Simulated factor level", y=0.008, fontsize=LABEL_FONTSIZE)
    save_figure(fig, "ale_variability", out_dir=out)
    plt.close(fig)


def main() -> None:
    curves, raw = load_curves()
    out = out_dir("ale_variability")
    curves.to_csv(out / "ale_variability.csv", index=False)
    plot_overlay(curves, raw, out)
    print(f"Wrote {out / 'ale_variability.pdf'}")
    for target, spec in HEADS.items():
        head = curves.loc[curves["target"] == target]
        if head.empty:
            continue
        head_out = out_dir(spec["stem"])
        head.to_csv(head_out / f"{spec['stem']}.csv", index=False)


if __name__ == "__main__":
    main()
