"""Friedman H of the two dispersion heads, metrics by factor pairs.

Two stacked heatmaps, sigma_between above sigma_within, drawn exactly as the
location-head heatmap (``interaction_central.py``) but on one shared color
scale so the panels compare directly. The largest pair of each row is boxed.
The f0 sigma_within values are those of the observed per-cell RMS.

Writes ``friedman_H_variability.pdf`` and ``friedman_H_variability.csv`` under
``figure_dir("chi_shap", "ale_variability_interactions")``.
"""

from __future__ import annotations

import string
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import out_dir  # noqa: E402
from heads import HEAD_SHORT  # noqa: E402
from interaction_central import H_LABEL, draw_friedman, h_matrix, load_head_h  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    apply_full_paper_style,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)

HEADS = ("sigma_between", "sigma_within")
# Above the largest dispersion H (0.71, sigma_between of Ia).
H_MAX = 0.75


def plot_friedman_pair(tabs: dict[str, pd.DataFrame], out: Path) -> None:
    fig, axes = plt.subplots(len(HEADS), 1, figsize=(7.0, 5.3))
    fig.subplots_adjust(left=0.098, right=0.898, top=0.966, bottom=0.088, hspace=0.20)
    for k, (ax, head) in enumerate(zip(axes, HEADS)):
        image = draw_friedman(ax, h_matrix(tabs[head]), H_MAX, pair_labels=k == len(HEADS) - 1)
        ax.set_title(
            f"({string.ascii_lowercase[k]}) {HEAD_SHORT[head]}",
            fontsize=LABEL_FONTSIZE,
            pad=3,
        )
    top = axes[0].get_position()
    bottom = axes[-1].get_position()
    cax = fig.add_axes((0.918, bottom.y0, 0.018, top.y1 - bottom.y0))
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label(H_LABEL, fontsize=LABEL_FONTSIZE)
    cbar.ax.tick_params(labelsize=TICK_LABELSIZE, length=2.0, width=0.6)
    save_figure(fig, "friedman_H_variability", out_dir=out)
    plt.close(fig)


def main() -> None:
    out = out_dir("ale_variability_interactions")
    tabs = {head: load_head_h(head) for head in HEADS}
    over = max(float(tab["H"].max()) for tab in tabs.values())
    if over > H_MAX:
        raise RuntimeError(f"Friedman H {over:.3f} exceeds the color limit {H_MAX}.")
    pd.concat(tabs.values(), ignore_index=True).to_csv(
        out / "friedman_H_variability.csv", index=False
    )
    plot_friedman_pair(tabs, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
