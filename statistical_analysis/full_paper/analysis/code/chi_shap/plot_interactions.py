"""Friedman H of the three hierarchical heads (Fig19).

\\(H_{jk}=\\sqrt{\\sum(f_{jk}-f_j-f_k)^2/\\sum f_{jk}^2}\\) from centered 1D/2D partial
dependence at the three observed levels, computed for all 10 factor pairs on
the 243-cell grid (PD over the full factorial is exact for this design).

One 5×3 figure: rows = metrics, columns = μ, σ_between, σ_within; bars share
pair order (by mean H over all panels) and H limits. The f0 σ_within panel is
the observed per-cell RMS.

Writes ``interactions.pdf``, ``friedman_H_pairs.csv`` and ``summary.md`` under
``figure_dir("chi_shap", "interactions")``.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ale_effects import grid_sample  # noqa: E402
from common import FEATURE_DISPLAY, METRICS, NGB_FEATURES, out_dir  # noqa: E402
from heads import (  # noqa: E402
    HEAD_LABELS,
    HEADS,
    head_available,
    head_predictor,
    mark_not_modelled,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    metric_color,
    metric_label,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="boxed", grid=False)

PAIRS = list(itertools.combinations(NGB_FEATURES, 2))


def _levels(X: np.ndarray, j: int) -> np.ndarray:
    return np.unique(X[:, j][np.isfinite(X[:, j])])


def pdp_1d(predict_fn, X: np.ndarray, j: int, grid: np.ndarray) -> np.ndarray:
    vals = np.empty(grid.size, dtype=float)
    Xw = X.copy()
    for i, g in enumerate(grid):
        Xw[:, j] = g
        vals[i] = float(np.mean(predict_fn(Xw)))
    return vals - float(np.mean(vals))


def pdp_2d(predict_fn, X: np.ndarray, j: int, k: int, gj: np.ndarray, gk: np.ndarray) -> np.ndarray:
    vals = np.empty((gj.size, gk.size), dtype=float)
    Xw = X.copy()
    for a, vj in enumerate(gj):
        for b, vk in enumerate(gk):
            Xw[:, j] = vj
            Xw[:, k] = vk
            vals[a, b] = float(np.mean(predict_fn(Xw)))
    return vals - float(np.mean(vals))


def friedman_h(predict_fn, X: np.ndarray, j: int, k: int) -> float:
    gj, gk = _levels(X, j), _levels(X, k)
    f_j, f_k = pdp_1d(predict_fn, X, j, gj), pdp_1d(predict_fn, X, k, gk)
    f_jk = pdp_2d(predict_fn, X, j, k, gj, gk)
    den = float(np.sum(f_jk**2))
    if den <= 1e-16:
        return float("nan")
    resid = f_jk - f_j[:, None] - f_k[None, :]
    return float(np.sqrt(max(float(np.sum(resid**2)) / den, 0.0)))


def compute() -> pd.DataFrame:
    X, _ = grid_sample()
    idx = {f: i for i, f in enumerate(NGB_FEATURES)}
    rows = []
    for metric in METRICS:
        for head in HEADS:
            if not head_available(head, metric):
                continue
            fn = head_predictor(head, metric)
            print(f"Friedman H {head} {metric} …")
            for fi, fj in PAIRS:
                rows.append(
                    {
                        "metric": metric,
                        "head": head,
                        "feature_i": fi,
                        "feature_j": fj,
                        "H": friedman_h(fn, X, idx[fi], idx[fj]),
                    }
                )
    tab = pd.DataFrame(rows)
    tab["rank"] = (
        tab.groupby(["metric", "head"])["H"].rank(ascending=False, method="min").astype(int)
    )
    return tab


def _pair_label(a: str, b: str) -> str:
    return f"{FEATURE_DISPLAY[a]} × {FEATURE_DISPLAY[b]}"


def plot(tab: pd.DataFrame, out: Path) -> None:
    order = (
        tab.groupby(["feature_i", "feature_j"])["H"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    labels = [_pair_label(a, b) for a, b in order]
    h_max = float(np.nanmax(tab["H"]))
    h_lim = 0.25 * np.ceil(1.15 * h_max / 0.25 + 1e-9) if h_max > 0 else 0.25
    n_r, n_c = len(METRICS), len(HEADS)
    fig, axes = plt.subplots(
        n_r, n_c, figsize=figsize(height=6.6), squeeze=False, sharex=True, sharey=True
    )
    y = np.arange(len(order), dtype=float)
    for r, metric in enumerate(METRICS):
        for c, head in enumerate(HEADS):
            ax = axes[r, c]
            add_panel_label(ax, r * n_c + c, x=0.97, y=0.96, alpha=0.75)
            if r == 0:
                ax.set_title(HEAD_LABELS[head], fontsize=LABEL_FONTSIZE, pad=4)
            if c == 0:
                ax.set_ylabel(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE)
            if not head_available(head, metric):
                mark_not_modelled(ax)
                continue
            sub = tab[(tab["metric"] == metric) & (tab["head"] == head)].set_index(
                ["feature_i", "feature_j"]
            )
            h = np.array([sub.loc[p, "H"] for p in order], dtype=float)
            ok = np.isfinite(h)
            ax.barh(y[ok], h[ok], color=metric_color(metric), height=0.68, edgecolor="none")
            ax.set_yticks(y, labels, fontsize=TICK_LABELSIZE - 0.5)
            ax.set_xlim(0.0, h_lim)
            ax.set_ylim(-0.6, len(order) - 0.4)
            ax.tick_params(labelsize=TICK_LABELSIZE, length=2.0, width=0.6, pad=1.2)
            if r == n_r - 1:
                ax.set_xlabel(r"Friedman $\mathbf{H}$", fontsize=LABEL_FONTSIZE)
    fig.tight_layout(pad=0.35, h_pad=0.5, w_pad=0.4)
    save_figure(fig, "interactions", out_dir=out)
    plt.close(fig)


def main() -> None:
    out = out_dir("interactions")
    path = out / "friedman_H_pairs.csv"
    tab = pd.read_csv(path) if path.is_file() and "--force" not in sys.argv else None
    wanted = {(m, h) for m in METRICS for h in HEADS if head_available(h, m)}
    if tab is None or set(zip(tab["metric"], tab["head"])) != wanted:
        tab = compute()
        tab.to_csv(path, index=False)
    plot(tab, out)
    top = tab.sort_values(["head", "metric", "rank"]).groupby(["head", "metric"]).head(3)
    lines = [
        "# Friedman H of the three hierarchical heads (Fig19)",
        "",
        "## Definitions",
        "",
        r"- Friedman \(\mathbf{H}_{jk}=\sqrt{\sum(f_{jk}-f_j-f_k)^2/\sum f_{jk}^2}\) from centered "
        "1D/2D partial dependence at the three observed levels, on the 243-cell grid; all 10 pairs.",
        r"- Columns: \(\mu\), \(\sigma_{\mathrm{between}}\), \(\sigma_{\mathrm{within}}\) "
        r"(f0: observed per-cell RMS), all in units of \(\log\chi\).",
        r"- Friedman \(\mathbf{H}\) is relative: a large value on a head with small main effects "
        "can be a small absolute interaction (see `ale_2d/ale_2d_range.csv`).",
        "",
        "## Top 3 pairs per head and metric",
        "",
        top.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
