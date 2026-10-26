"""Held-out CRPS and PIT calibration for the two hierarchical NGBoost models.

Reads ``test_predictions.csv`` of the seed-mean model (target μ_seeds,j) and the
within-seed spread model (target log σ_within,j), both on the shared held-out seeds,
and draws one 2 × 5 PIT figure (rows = models, columns = metrics). f0 has no
within-seed spread model. Writes under ``figure_dir("chi_ngboost", "calibration")``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import METRICS, out_dir  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    PANEL_LABEL_SIZE,
    TICK_LABELSIZE,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    figure_dir,
    metric_color,
    metric_label,
    save_figure,
)

warnings.filterwarnings("ignore")

N_PIT_BINS = 20
INV_SQRT_PI = 1.0 / np.sqrt(np.pi)
MODELS = (
    ("seed_mean", ("seed_mean",), "y", r"Seed mean $\mu_{\mathrm{seeds},j}$"),
    ("spread_within", ("spread", "within"), "Z", r"$\log\sigma_{\mathrm{within},j}$"),
)


def crps_normal(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form CRPS for a Normal predictive distribution (Gneiting et al.)."""
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-8)
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    z = (y - mu) / sigma
    return sigma * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - INV_SQRT_PI)


def pit_normal(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-8)
    return stats.norm.cdf((np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / sigma)


def main() -> None:
    apply_full_paper_style(auto_format=True, frame="open", grid=False)
    out = out_dir("calibration")
    preds = {
        key: pd.read_csv(figure_dir("chi_ngboost", *sub) / "test_predictions.csv")
        for key, sub, _, _ in MODELS
    }
    rows = []
    fig, axes = plt.subplots(len(MODELS), len(METRICS), figsize=figsize(height=3.1), squeeze=False)
    for r, (key, _, ycol, row_label) in enumerate(MODELS):
        for c, metric in enumerate(METRICS):
            ax = axes[r, c]
            p = preds[key][preds[key]["metric"] == metric]
            add_panel_label(ax, r * len(METRICS) + c, fontsize=PANEL_LABEL_SIZE)
            if p.empty:
                ax.text(
                    0.5,
                    0.5,
                    "not modelled\n(frequency\nresolution)",
                    ha="center",
                    va="center",
                    fontsize=TICK_LABELSIZE,
                    transform=ax.transAxes,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(f"{row_label}\ndensity", fontsize=LABEL_FONTSIZE)
                continue
            pit = pit_normal(p[ycol], p["mu"], p["sigma"])
            crps = crps_normal(p[ycol], p["mu"], p["sigma"])
            ks = stats.kstest(pit, "uniform")
            rows.append(
                {
                    "model": key,
                    "metric": metric,
                    "n_holdout": int(len(p)),
                    "mean_crps": float(np.mean(crps)),
                    "mean_pit": float(np.mean(pit)),
                    "std_pit": float(np.std(pit, ddof=0)),
                    "ks_stat": float(ks.statistic),
                    "ks_pvalue": float(ks.pvalue),
                }
            )
            ax.hist(
                pit,
                bins=N_PIT_BINS,
                range=(0.0, 1.0),
                density=True,
                color=metric_color(metric),
                edgecolor="white",
                linewidth=0.4,
            )
            ax.axhline(1.0, color="0.35", linewidth=0.6, linestyle="--")
            ax.set_xlim(0.0, 1.0)
            ax.tick_params(labelsize=TICK_LABELSIZE)
            if r == 0:
                ax.set_title(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE)
            if r == len(MODELS) - 1:
                ax.set_xlabel("PIT", fontsize=LABEL_FONTSIZE)
            if c == 0:
                ax.set_ylabel(f"{row_label}\ndensity", fontsize=LABEL_FONTSIZE)
    fig.tight_layout(pad=0.4)
    save_figure(fig, "pit_histograms", out_dir=out)
    plt.close(fig)

    tab = pd.DataFrame(rows)
    tab.to_csv(out / "crps_pit_summary.csv", index=False)
    lines = [
        "# CRPS and PIT on held-out seeds — hierarchical NGBoost",
        "",
        r"- Seed-mean model: \(\mu_{\mathrm{seeds},j}\sim\mathcal N(\mu(\theta),\sigma_{\mathrm{between}}^2(\theta))\).",
        r"- Within-seed spread model: \(\log\sigma_{\mathrm{within},j}\sim\mathcal N(m(\theta),v^2(\theta))\); "
        "f0 not modelled.",
        "- Both are scored on one row per (cell, held-out seed). Those rows are independent "
        "realizations, unlike node rows within one seed.",
        r"- CRPS closed form for a Normal; PIT \(u=\Phi((y-\mu)/\sigma)\); KS against Uniform(0,1).",
        "",
        tab.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(tab.to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
