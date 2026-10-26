"""Wide-domain confirmation of the negative correlation lobe (Paper 2 gate, part 2).

``hole_sign_check`` finds the ensemble \\(\\bar\\rho(h)\\) of ln SA and ln I_a
negative at 80–100 m in most cells on the 101-node (±100 m) array of a 500 m
variable zone. This script repeats the ensemble estimator on the wide-domain
runs (``data_generation/wide_domain``: 1000 m variable zone, 401 nodes at 2 m,
±400 m; Vs1 = 230 m/s, aHV = 10; 27 cells × 100 seeds) at lags 10–400 m and
compares each cell with the matching main-dataset cell at lags ≤ 200 m.

The lobe is confirmed for a metric when, in the wide domain, the most negative
\\(\\bar\\rho(h)\\) stays below zero at the bootstrap 97.5% quantile in most
cells, at a lag close to the main-dataset lag, and \\(\\bar\\rho\\) returns towards
zero (or oscillates) beyond it rather than staying negative to 400 m.

Input: ``WIDE_PATH`` (``master`` group with the columns of ``join_master.h5``:
Vs1, Height, CoV, rH, aHV, channel, seed and the five χ ratios; channel
0..400 along the surface array), produced by the same peak/TF extraction as
the main dataset. ``--self-test`` instead runs the code on the 27 matching
cells of the main dataset (101 nodes) and checks it against ``hole_sign_check``.

Writes ``figure_dir("chi_spatial", "wide_domain_hole")``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_FULL = Path(__file__).resolve().parents[3]
_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_FULL))
sys.path.insert(0, str(_CODE))

from _shared import DX_M, FACTORS, METRICS, load_ratios, log_response  # noqa: E402
from config import (  # noqa: E402
    BOX_ROOT,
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

WIDE_PATH = BOX_ROOT / "peak_analysis" / "wide_domain" / "join_wide.h5"
WIDE_CELLS = {"Vs1": 230.0, "aHV": 10.0}
N_BOOT = 200
BOOT_SEED = 0
LAG_STEP_NODES = 5


def cube(raw: pd.DataFrame, metric: str, n_nodes: int) -> tuple[np.ndarray, pd.DataFrame]:
    df = raw[[*FACTORS, "node", "seed"]].copy()
    df["Y"] = log_response(raw, metric)
    df = df.sort_values([*FACTORS, "node", "seed"])
    cells = df[list(FACTORS)].drop_duplicates().reset_index(drop=True)
    n_seeds = df["seed"].nunique()
    if len(df) != len(cells) * n_nodes * n_seeds:
        raise ValueError(f"incomplete node × seed grid for {metric}: {len(df)} rows")
    Y = df["Y"].to_numpy().reshape(len(cells), n_nodes, n_seeds)
    if np.isnan(Y).any():
        Y = np.where(np.isnan(Y), np.nanmean(Y, axis=2, keepdims=True), Y)
    return Y, cells


def lag_mean_rho(Y: np.ndarray, w: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Between-seed ρ̄(h) for seed weights *w*: (K, n_lags)."""
    n_nodes = Y.shape[1]
    n = w.sum()
    D = Y - (Y * w).sum(axis=2, keepdims=True) / n
    out = np.empty((Y.shape[0], len(lags)))
    for k in range(Y.shape[0]):
        C = (D[k] * w) @ D[k].T / n
        s = np.sqrt(np.clip(np.diag(C), 1e-30, None))
        R = C / np.outer(s, s)
        out[k] = [np.trace(R, offset=L) / (n_nodes - L) for L in lags]
    return out


def run_metric(
    raw: pd.DataFrame, metric: str, n_nodes: int, W: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lags = np.arange(LAG_STEP_NODES, n_nodes, LAG_STEP_NODES)
    lags_m = lags * DX_M
    Y, cells = cube(raw, metric, n_nodes)
    point = lag_mean_rho(Y, np.ones(Y.shape[2]), lags)
    boot = np.stack([lag_mean_rho(Y, w, lags) for w in W])
    se = boot.std(axis=0, ddof=1)
    tab = cells.copy()
    tab.insert(0, "metric", metric)
    i100 = int(np.flatnonzero(np.isclose(lags_m, 100.0))[0])
    tab["rho_100"] = point[:, i100]
    tab["z_100"] = point[:, i100] / se[:, i100]
    tab["rho_min"] = point.min(axis=1)
    tab["lag_min_m"] = lags_m[point.argmin(axis=1)]
    tab["rho_min_boot_hi"] = np.quantile(boot.min(axis=2), 0.975, axis=0)
    far = lags_m > 200.0
    tab["rho_mean_beyond_200"] = point[:, far].mean(axis=1) if far.any() else np.nan
    curves = pd.DataFrame(
        [
            {
                "metric": metric,
                **cells.iloc[k].to_dict(),
                "lag_m": float(h),
                "rho_bar": float(point[k, i]),
                "se": float(se[k, i]),
            }
            for k in range(len(cells))
            for i, h in enumerate(lags_m)
        ]
    )
    return tab, curves


def compare_with_main(tab: pd.DataFrame) -> pd.DataFrame:
    main = pd.read_csv(figure_dir("chi_spatial", "hole_sign_check") / "hole_sign_by_cell.csv")
    keep = ["metric", *FACTORS, "rho_100", "rho_min", "lag_min_m", "rho_min_boot_hi"]
    m = tab[keep].merge(main[keep], on=["metric", *FACTORS], suffixes=("_wide", "_main"))
    rows = []
    for metric, g in m.groupby("metric", sort=False):
        rows.append(
            {
                "metric": metric,
                "n_cells": len(g),
                "n_min_sig_neg_wide": int((g["rho_min_boot_hi_wide"] < 0).sum()),
                "n_min_sig_neg_main": int((g["rho_min_boot_hi_main"] < 0).sum()),
                "median_lag_min_wide_m": float(g["lag_min_m_wide"].median()),
                "median_lag_min_main_m": float(g["lag_min_m_main"].median()),
                "median_rho_min_wide": float(g["rho_min_wide"].median()),
                "median_rho_min_main": float(g["rho_min_main"].median()),
                "median_rho100_wide_minus_main": float(
                    (g["rho_100_wide"] - g["rho_100_main"]).median()
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_curves(curves: pd.DataFrame, out: Path, stem: str) -> None:
    fig, axes = plt.subplots(1, len(METRICS), figsize=figsize(height=1.9), sharey=True)
    for c, metric in enumerate(METRICS):
        ax = axes[c]
        g = curves[curves["metric"] == metric]
        for _, gc in g.groupby(list(FACTORS)):
            ax.plot(gc["lag_m"], gc["rho_bar"], color=metric_color(metric), lw=0.4, alpha=0.4)
        med = g.groupby("lag_m")["rho_bar"].median()
        ax.plot(med.index, med.values, color="0.1", lw=1.0)
        ax.axhline(0.0, color="0.4", lw=0.5, ls="--")
        ax.axvline(100.0, color="0.7", lw=0.5, ls=":")
        ax.set_title(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE)
        ax.set_xlabel(r"$h$ (m)", fontsize=LABEL_FONTSIZE)
        if c == 0:
            ax.set_ylabel(r"$\bar\rho(h)$", fontsize=LABEL_FONTSIZE)
        ax.tick_params(labelsize=TICK_LABELSIZE)
        add_panel_label(ax, c)
    fig.tight_layout(pad=0.35)
    save_figure(fig, stem, out_dir=out)
    plt.close(fig)


def load_wide(self_test: bool) -> tuple[pd.DataFrame, int]:
    if self_test:
        raw = load_ratios()
        for f, v in WIDE_CELLS.items():
            raw = raw[np.isclose(raw[f], v)]
        return raw.reset_index(drop=True), 101
    raw = load_ratios(WIDE_PATH)
    return raw, int(raw["node"].nunique())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    out = figure_dir("chi_spatial", "wide_domain_hole")
    if not args.self_test and not WIDE_PATH.exists():
        msg = (
            f"Wide-domain table not found: {WIDE_PATH}\n"
            "Run data_generation/wide_domain (2,700 sims), extract χ ratios with the main "
            "peak/TF pipeline into that file, then rerun. Use --self-test to validate the code."
        )
        (out / "summary.md").write_text(
            "# Wide-domain hole check\n\n" + msg + "\n", encoding="utf-8"
        )
        print(msg)
        return
    raw, n_nodes = load_wide(args.self_test)
    rng = np.random.default_rng(BOOT_SEED)
    n_s = raw["seed"].nunique()
    W = np.stack(
        [np.bincount(rng.integers(0, n_s, n_s), minlength=n_s) for _ in range(N_BOOT)]
    ).astype(float)
    tabs, curves = [], []
    for metric in METRICS:
        print(f"wide-domain ρ̄(h) {metric} (N_x = {n_nodes}) …")
        t, c = run_metric(raw, metric, n_nodes, W)
        tabs.append(t)
        curves.append(c)
    tab = pd.concat(tabs, ignore_index=True)
    cur = pd.concat(curves, ignore_index=True)
    tag = "self_test" if args.self_test else "wide"
    tab.to_csv(out / f"{tag}_by_cell.csv", index=False)
    cur.to_csv(out / f"{tag}_rho_curves.csv", index=False)
    comp = compare_with_main(tab)
    comp.to_csv(out / f"{tag}_vs_main.csv", index=False)
    plot_curves(cur, out, f"{tag}_rho_curves")
    lines = [
        f"# Wide-domain hole check ({'self-test on main dataset' if args.self_test else 'wide domain'})",
        "",
        f"N_x = {n_nodes}, N_s = {n_s}, {N_BOOT} seed bootstraps; Vs1 = 230 m/s, aHV = 10.",
        "",
        comp.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    if args.self_test:
        lines += [
            "Self-test: `_wide` and `_main` columns should agree (same data, same estimator).",
            "",
        ]
    (out / f"summary_{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print(comp.round(3).to_string())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
