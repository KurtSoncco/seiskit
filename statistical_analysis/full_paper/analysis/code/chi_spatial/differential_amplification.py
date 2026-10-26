"""Differential amplification between two points (Paper 2 application).

For two supports of a structure (bridge piers, pipeline anchors, a long
building) at separation \\(h\\) on the same realisation, the amplification
mismatch is \\(D(h) = Y_i - Y_{i+h}\\) with \\(Y=\\ln\\chi\\). Per design cell and
metric, over all node pairs at lag \\(h\\) and all seeds:

- \\(\\mathrm{SD}[D(h)]\\) (the square root of twice the within-seed semivariogram),
- \\(P(|D|>\\ln 1.25)\\) and \\(P(|D|>\\ln 1.5)\\): probability that the two supports
  see amplifications differing by more than 25 % / 50 %.

Seed means cancel in \\(D\\), so only the within-seed field matters; the result
is conditional on the 101-node (±100 m) array, with lags up to 100 m.

Writes ``figure_dir("chi_spatial", "differential_amplification")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_FULL = Path(__file__).resolve().parents[3]
_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_FULL))
sys.path.insert(0, str(_CODE))

from _shared import DX_M, FACTORS, load_ratios  # noqa: E402
from chi_spatial.hole_sign_check import cube  # noqa: E402
from config import (  # noqa: E402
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

apply_full_paper_style(auto_format=False, frame="open", grid=False)

APP_METRICS = ("abs_TF_ratio", "PGA_ratio", "PSA_ratio", "Ia_ratio")
LAGS = np.array([1, 5, 10, 25, 50])
THRESH = {"p_gt_25pct": np.log(1.25), "p_gt_50pct": np.log(1.5)}


def pair_stats(Y: np.ndarray) -> pd.DataFrame:
    rows = []
    for L in LAGS:
        D = Y[:, :-L, :] - Y[:, L:, :]
        flat = D.reshape(D.shape[0], -1)
        row = {"lag_m": L * DX_M, "sd_D": flat.std(axis=1, ddof=1)}
        for k, t in THRESH.items():
            row[k] = (np.abs(flat) > t).mean(axis=1)
        rows.append(row)
    return rows


def main() -> None:
    out = figure_dir("chi_spatial", "differential_amplification")
    raw = load_ratios()
    tabs = []
    for metric in APP_METRICS:
        print(f"differential amplification {metric} …")
        Y, cells = cube(raw, metric)
        for r in pair_stats(Y):
            t = cells.copy()
            t.insert(0, "metric", metric)
            t["lag_m"] = r["lag_m"]
            t["sd_D"] = r["sd_D"]
            for k in THRESH:
                t[k] = r[k]
            tabs.append(t)
    tab = pd.concat(tabs, ignore_index=True)
    tab.to_csv(out / "differential_by_cell.csv", index=False)

    q = (
        tab.groupby(["metric", "lag_m"], sort=False)[["sd_D", "p_gt_25pct", "p_gt_50pct"]]
        .quantile([0.1, 0.5, 0.9])
        .unstack()
        .reset_index()
    )
    q.columns = ["_".join(str(x) for x in c if x != "") for c in q.columns]
    q.to_csv(out / "differential_quantiles.csv", index=False)
    lev = (
        tab[np.isclose(tab["lag_m"], 50.0)]
        .melt(
            id_vars=["metric", "p_gt_50pct"],
            value_vars=FACTORS,
            var_name="factor",
            value_name="level",
        )
        .groupby(["metric", "factor", "level"])["p_gt_50pct"]
        .median()
        .unstack("level")
        .reset_index()
    )
    lev.to_csv(out / "p50pct_at_50m_by_level.csv", index=False)
    plot(tab, out)
    lines = [
        "# Differential amplification between two points",
        "",
        r"\(D(h)=\ln\chi_i-\ln\chi_{i+h}\) within a seed; pooled over node pairs and seeds per cell. "
        "Columns: 10th / 50th / 90th percentile across the 243 cells.",
        "",
        q.to_markdown(index=False, floatfmt=".3f"),
        "",
        r"## Median \(P(|D|>\ln 1.5)\) at \(h\) = 50 m by factor level",
        "",
        lev.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(q.round(3).to_string())
    print(f"Wrote {out}")


def plot(tab: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=figsize(height=2.2))
    for metric in APP_METRICS:
        g = tab[tab["metric"] == metric].groupby("lag_m")
        for ax, col in zip(axes, ("sd_D", "p_gt_50pct")):
            med, lo, hi = g[col].median(), g[col].quantile(0.1), g[col].quantile(0.9)
            ax.plot(
                med.index,
                med.values,
                "o-",
                ms=2.5,
                lw=0.9,
                color=metric_color(metric),
                label=metric_label(metric, log=True),
            )
            ax.fill_between(
                med.index, lo.values, hi.values, color=metric_color(metric), alpha=0.15, lw=0
            )
    axes[0].set_ylabel(r"SD of $D(h)$", fontsize=LABEL_FONTSIZE)
    axes[1].set_ylabel(r"$P(|D|>\ln 1.5)$", fontsize=LABEL_FONTSIZE)
    axes[0].legend(fontsize=TICK_LABELSIZE, frameon=False)
    for i, ax in enumerate(axes):
        ax.set_xlabel(r"separation $h$ (m)", fontsize=LABEL_FONTSIZE)
        ax.tick_params(labelsize=TICK_LABELSIZE)
        add_panel_label(ax, i)
    fig.tight_layout(pad=0.35)
    save_figure(fig, "differential_amplification", out_dir=out)
    plt.close(fig)


if __name__ == "__main__":
    main()
