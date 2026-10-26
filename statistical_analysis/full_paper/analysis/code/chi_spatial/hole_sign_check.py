"""Hole-effect sign check across all 243 cells (gate for Paper 2).

A single-cell \\(\\bar\\rho(100\\,\\mathrm{m})=-0.138\\) with 100 seeds is about 1.4
standard errors from zero, and a finite demeaned array goes negative on its own.
Before any hole-effect claim this script asks whether the negative lobe is
consistent across cells.

1. **Ensemble estimator** (no spatial demeaning). Per cell × metric, the
   between-seed correlation \\(\\rho_{ik}\\) (``spatial_coherence.py``) averaged
   over node pairs at lag \\(h\\) gives \\(\\bar\\rho(h)\\), \\(h=10,20,\\ldots,200\\) m.
   A seed bootstrap (``N_BOOT`` resamples of the 100 seeds) gives its SE.
   Per metric: number of cells with \\(\\bar\\rho(100\\,\\mathrm m)<0\\) and with
   \\(\\bar\\rho<-2\\,\\mathrm{SE}\\), a binomial sign test, breakdown by factor
   level, and the same for the most negative lag of each cell (the bootstrap
   recomputes that minimum, so the selection of the lag is included).
2. **Demeaning control.** The within-seed demeaned ACF of one profile is
   biased negative on a finite array. For each cell, an exponential kernel
   (no hole) is fitted to the ensemble \\(\\bar\\rho(h)\\); its exact expected
   demeaned ACF on the 101-node array is compared with the empirical
   within-seed demeaned ACF at 100 m.

Seeds are shared across cells (same seed index → same random stream), so
cells are not independent and the binomial p-value is optimistic.

Writes ``figure_dir("chi_spatial", "hole_sign_check")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

_FULL = Path(__file__).resolve().parents[3]
_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_FULL))
sys.path.insert(0, str(_CODE))

from _shared import (  # noqa: E402
    DX_M,
    FACTORS,
    METRICS,
    N_NODES,
    N_SEEDS,
    load_ratios,
    log_response,
)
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

apply_full_paper_style(auto_format=True, frame="open", grid=False)

N_BOOT = 200
BOOT_SEED = 0
LAG_STEP_NODES = 5
LAGS = np.arange(LAG_STEP_NODES, N_NODES, LAG_STEP_NODES)
LAGS_M = LAGS * DX_M
H_REF_M = 100.0
REF_IDX = int(np.flatnonzero(np.isclose(LAGS_M, H_REF_M))[0])


def cube(raw: pd.DataFrame, metric: str) -> tuple[np.ndarray, pd.DataFrame]:
    """(K, N_x, N_s) array of Y and the cell table (sorted by factors)."""
    df = raw[[*FACTORS, "node", "seed"]].copy()
    df["Y"] = log_response(raw, metric)
    df = df.sort_values([*FACTORS, "node", "seed"])
    cells = df[list(FACTORS)].drop_duplicates().reset_index(drop=True)
    if len(df) != len(cells) * N_NODES * N_SEEDS:
        raise ValueError(f"incomplete node × seed grid for {metric}: {len(df)} rows")
    Y = df["Y"].to_numpy().reshape(len(cells), N_NODES, N_SEEDS)
    if np.isnan(Y).any():
        node_mean = np.nanmean(Y, axis=2, keepdims=True)
        Y = np.where(np.isnan(Y), node_mean, Y)
    return Y, cells


def lag_mean_rho(Y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Between-seed ρ̄(h) at LAGS for seed weights *w* (N_s,): returns (K, n_lags)."""
    n = w.sum()
    m = (Y * w).sum(axis=2, keepdims=True) / n
    D = Y - m
    C = np.einsum("kis,kjs->kij", D * w, D, optimize=True) / n
    s = np.sqrt(np.clip(np.einsum("kii->ki", C), 1e-30, None))
    R = C / (s[:, :, None] * s[:, None, :])
    return np.stack([np.einsum("kii->k", R[:, :-L, L:]) / (N_NODES - L) for L in LAGS], axis=1)


def within_demeaned_acf(Y: np.ndarray) -> np.ndarray:
    """Seed-averaged demeaned within-seed ACF at LAGS: (K, n_lags)."""
    D = Y - Y.mean(axis=1, keepdims=True)
    c0 = (D**2).mean(axis=1)
    out = []
    for L in LAGS:
        cL = (D[:, :-L, :] * D[:, L:, :]).sum(axis=1) / N_NODES
        out.append((cL / c0).mean(axis=1))
    return np.stack(out, axis=1)


def expected_demeaned_acf(a_m: float) -> np.ndarray:
    """Exact E[demeaned ACF] at LAGS on the N_x array for ρ(h) = exp(-h/a)."""
    x = DX_M * np.arange(N_NODES)
    C = np.exp(-np.abs(x[:, None] - x[None, :]) / a_m)
    row = C.mean(axis=1)
    Cd = C - row[:, None] - row[None, :] + C.mean()
    c0 = np.trace(Cd) / N_NODES
    return np.array([np.trace(Cd, offset=L) / N_NODES for L in LAGS]) / c0


def fit_exp(rho_bar: np.ndarray) -> float:
    """Exponential scale a (m) fitted to ensemble ρ̄(h) over the LAGS."""

    def loss(log_a):
        return float(np.sum((np.exp(-LAGS_M / np.exp(log_a)) - rho_bar) ** 2))

    res = optimize.minimize_scalar(loss, bounds=(np.log(1.0), np.log(2000.0)), method="bounded")
    return float(np.exp(res.x))


def run_metric(raw: pd.DataFrame, metric: str, W: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    Y, cells = cube(raw, metric)
    point = lag_mean_rho(Y, np.ones(N_SEEDS))
    boot = np.stack([lag_mean_rho(Y, w) for w in W], axis=0)
    se = boot.std(axis=0, ddof=1)
    min_idx = point.argmin(axis=1)
    boot_min = boot.min(axis=2)
    within = within_demeaned_acf(Y)
    a = np.array([fit_exp(r) for r in point])
    expected = np.stack([expected_demeaned_acf(x) for x in a])

    tab = cells.copy()
    tab.insert(0, "metric", metric)
    tab["rho_100"] = point[:, REF_IDX]
    tab["se_100"] = se[:, REF_IDX]
    tab["z_100"] = tab["rho_100"] / tab["se_100"]
    tab["rho_min"] = point.min(axis=1)
    tab["lag_min_m"] = LAGS_M[min_idx]
    tab["rho_min_boot_hi"] = np.quantile(boot_min, 0.975, axis=0)
    tab["exp_a_m"] = a
    tab["within_acf_100"] = within[:, REF_IDX]
    tab["expected_demeaned_100"] = expected[:, REF_IDX]
    tab["within_minus_expected_100"] = tab["within_acf_100"] - tab["expected_demeaned_100"]

    curves = []
    for k in range(len(cells)):
        for li, h in enumerate(LAGS_M):
            curves.append(
                {
                    "metric": metric,
                    **cells.iloc[k].to_dict(),
                    "lag_m": float(h),
                    "rho_bar": float(point[k, li]),
                    "se": float(se[k, li]),
                    "within_acf": float(within[k, li]),
                    "expected_demeaned": float(expected[k, li]),
                }
            )
    return tab, pd.DataFrame(curves)


def summarise(tab: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, lev_rows = [], []
    for metric, g in tab.groupby("metric", sort=False):
        k = len(g)
        n_neg = int((g["rho_100"] < 0).sum())
        rows.append(
            {
                "metric": metric,
                "n_cells": k,
                "n_neg_100": n_neg,
                "n_sig_neg_100": int((g["z_100"] < -2).sum()),
                "n_sig_pos_100": int((g["z_100"] > 2).sum()),
                "sign_test_p": float(stats.binomtest(n_neg, k, 0.5).pvalue),
                "median_rho_100": float(g["rho_100"].median()),
                "median_se_100": float(g["se_100"].median()),
                "n_min_sig_neg": int((g["rho_min_boot_hi"] < 0).sum()),
                "median_lag_min_m": float(g["lag_min_m"].median()),
                "median_within_acf_100": float(g["within_acf_100"].median()),
                "median_expected_demeaned_100": float(g["expected_demeaned_100"].median()),
                "median_within_minus_expected_100": float(g["within_minus_expected_100"].median()),
            }
        )
        for f in FACTORS:
            for lv, gl in g.groupby(f, sort=True):
                lev_rows.append(
                    {
                        "metric": metric,
                        "factor": f,
                        "level": float(lv),
                        "n_cells": len(gl),
                        "frac_neg_100": float((gl["rho_100"] < 0).mean()),
                        "frac_sig_neg_100": float((gl["z_100"] < -2).mean()),
                        "median_rho_100": float(gl["rho_100"].median()),
                        "frac_min_sig_neg": float((gl["rho_min_boot_hi"] < 0).mean()),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(lev_rows)


def plot(tab: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, len(METRICS), figsize=figsize(height=2.0), sharey=True)
    for c, metric in enumerate(METRICS):
        ax = axes[c]
        g = tab[tab["metric"] == metric].sort_values("rho_100")
        x = np.arange(len(g))
        ax.errorbar(
            x,
            g["rho_100"],
            yerr=2 * g["se_100"],
            fmt="o",
            ms=1.4,
            lw=0.4,
            color=metric_color(metric),
            ecolor="0.7",
        )
        ax.axhline(0.0, color="0.3", lw=0.6, ls="--")
        ax.set_title(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE)
        ax.set_xticks([])
        ax.set_xlabel("cells (sorted)", fontsize=TICK_LABELSIZE)
        if c == 0:
            ax.set_ylabel(r"$\bar\rho(100\,\mathrm{m})\pm2\,\mathrm{SE}$", fontsize=LABEL_FONTSIZE)
        add_panel_label(ax, c)
    fig.tight_layout(pad=0.35)
    save_figure(fig, "rho100_by_cell", out_dir=out)
    plt.close(fig)


def main() -> None:
    out = figure_dir("chi_spatial", "hole_sign_check")
    raw = load_ratios()
    rng = np.random.default_rng(BOOT_SEED)
    W = np.stack(
        [np.bincount(rng.integers(0, N_SEEDS, N_SEEDS), minlength=N_SEEDS) for _ in range(N_BOOT)]
    ).astype(float)
    tabs, curves = [], []
    for metric in METRICS:
        print(f"hole sign check {metric} …")
        t, c = run_metric(raw, metric, W)
        tabs.append(t)
        curves.append(c)
    tab = pd.concat(tabs, ignore_index=True)
    tab.to_csv(out / "hole_sign_by_cell.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(out / "rho_lag_curves.csv", index=False)
    summ, lev = summarise(tab)
    summ.to_csv(out / "hole_sign_summary.csv", index=False)
    lev.to_csv(out / "hole_sign_by_level.csv", index=False)
    plot(tab, out)

    lines = [
        "# Hole-effect sign check across all design cells",
        "",
        "## Definitions",
        "",
        r"- \(\bar\rho(h)\): between-seed correlation \(\rho_{ik}\) averaged over node pairs at "
        r"lag \(h\) (ensemble estimator, no spatial demeaning); lags 10–200 m every 10 m.",
        rf"- SE: seed bootstrap ({N_BOOT} resamples of the {N_SEEDS} seeds).",
        r"- `n_neg_100` / `n_sig_neg_100`: cells with \(\bar\rho(100\,\mathrm m)<0\) / "
        r"\(<-2\,\mathrm{SE}\); `sign_test_p`: two-sided binomial test of `n_neg_100` vs 1/2.",
        r"- `n_min_sig_neg`: cells whose most negative \(\bar\rho(h)\) stays below 0 at the "
        "bootstrap 97.5% quantile of the per-resample minimum (lag selection included).",
        r"- Demeaning control: `expected_demeaned_100` is the exact expected within-seed "
        r"demeaned ACF at 100 m for an exponential kernel (no hole) fitted to \(\bar\rho(h)\); "
        "`within_acf_100` is the empirical seed-averaged demeaned ACF.",
        "- Seeds are shared across cells, so cells are not independent; the binomial p-value "
        "is optimistic.",
        "",
        "## Summary",
        "",
        summ.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## By factor level",
        "",
        lev.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(summ.round(3).to_string())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
