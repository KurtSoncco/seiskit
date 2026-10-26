"""f0 within-seed spread: zero fraction and frequency-bin resolution (descriptive).

f0 is the peak of a transfer function sampled on a 1000-point log grid from
0.1 to 10 Hz (``seiskit/ttf/TTF.py``), so \\(\\log f_0\\) moves in steps of
\\(\\Delta=\\log(100)/999\\approx0.0046\\) (natural log). The 1D f0 is one value per cell, so
within a cell every \\(\\log f_0^N\\) should sit on a lattice of spacing \\(\\Delta\\).

This script checks that, then reports

- the fraction of (cell, seed) with \\(\\sigma_{\\mathrm{within},j}=0\\) (all 101 nodes in one bin),
  overall and by factor level;
- distinct bins per seed and per cell, and nonzero \\(\\sigma_{\\mathrm{within},j}\\) in units of \\(\\Delta\\).

The zeros are not modelled (no hurdle). Writes
``figure_dir("chi_variables", "f0_resolution")``.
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

from _shared import FACTORS, N_NODES, SPREAD_ZERO_TOL, load_ratios, log_response  # noqa: E402
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    add_panel_label,
    apply_full_paper_style,
    factor_color,
    figsize,
    figure_dir,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)

F_MIN, F_MAX, N_FREQ = 0.1, 10.0, 1000
LOG_STEP = float(np.log(F_MAX / F_MIN) / (N_FREQ - 1))
FACTOR_DISPLAY = {
    "Vs1": r"$V_{s1}$ (m/s)",
    "Height": r"$H$ (m)",
    "CoV": "CoV",
    "rH": r"$r_h$ (m)",
    "aHV": r"$a_{hv}$",
}


def per_cell(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed_rows, cell_rows = [], []
    for keys, g in df.groupby(list(FACTORS), sort=True):
        y = g["Y"].to_numpy()
        ok = np.isfinite(y)
        r = (y[ok] - y[ok].min()) / LOG_STEP
        off = np.abs(r - np.round(r))
        uniq = np.unique(np.round(r).astype(int))
        cell_rows.append(
            {
                **dict(zip(FACTORS, keys)),
                "n_unique_bins": int(uniq.size),
                "bin_span": int(uniq.max() - uniq.min()),
                "lattice_offset_max": float(off.max()),
                "lattice_offset_median": float(np.median(off)),
            }
        )
        for seed, gs in g.groupby("seed", sort=True):
            ys = gs["Y"].to_numpy()
            ys = ys[np.isfinite(ys)]
            s_w = float(np.std(ys, ddof=0))
            bins = np.unique(np.round((ys - y[ok].min()) / LOG_STEP).astype(int))
            seed_rows.append(
                {
                    **dict(zip(FACTORS, keys)),
                    "seed": int(seed),
                    "s_W": s_w,
                    "s_W_over_step": s_w / LOG_STEP,
                    "zero": s_w < SPREAD_ZERO_TOL,
                    "n_bins_seed": int(bins.size),
                }
            )
    return pd.DataFrame(cell_rows), pd.DataFrame(seed_rows)


def by_level(seeds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FACTORS:
        for lv, g in seeds.groupby(f, sort=True):
            rows.append(
                {
                    "factor": f,
                    "level": float(lv),
                    "frac_zero": float(g["zero"].mean()),
                    "median_bins_per_seed": float(g["n_bins_seed"].median()),
                    "median_s_W_over_step_nonzero": float(
                        g.loc[~g["zero"], "s_W_over_step"].median()
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_levels(lev: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, len(FACTORS), figsize=figsize(height=1.9), sharey=True)
    for k, f in enumerate(FACTORS):
        ax = axes[k]
        sub = lev[lev["factor"] == f]
        pos = np.arange(len(sub))
        ax.bar(pos, sub["frac_zero"], color=factor_color(f"{f}_z"), width=0.6)
        ax.set_xticks(pos, [f"{v:g}" for v in sub["level"]], fontsize=TICK_LABELSIZE)
        ax.set_xlabel(FACTOR_DISPLAY[f], fontsize=LABEL_FONTSIZE)
        if k == 0:
            ax.set_ylabel(
                r"fraction of seeds with $\sigma_{\mathrm{within},j}=0$", fontsize=LABEL_FONTSIZE
            )
        add_panel_label(ax, k)
    fig.tight_layout(pad=0.35)
    save_figure(fig, "f0_zero_fraction", out_dir=out)
    plt.close(fig)


def main() -> None:
    out = figure_dir("chi_variables", "f0_resolution")
    raw = load_ratios()
    df = raw[[*FACTORS, "node", "seed"]].copy()
    df["Y"] = log_response(raw, "f_ratio")
    cells, seeds = per_cell(df)
    lev = by_level(seeds)
    cells.to_csv(out / "f0_resolution_by_cell.csv", index=False)
    seeds.to_csv(out / "f0_spread_by_seed.csv", index=False)
    lev.to_csv(out / "f0_zero_by_level.csv", index=False)
    plot_levels(lev, out)

    nz = seeds.loc[~seeds["zero"], "s_W_over_step"]
    overall = pd.DataFrame(
        [
            {
                "log_step": LOG_STEP,
                "frac_zero": float(seeds["zero"].mean()),
                "n_seed_rows": int(len(seeds)),
                "lattice_offset_max_all_cells": float(cells["lattice_offset_max"].max()),
                "unique_bins_per_cell_min": int(cells["n_unique_bins"].min()),
                "unique_bins_per_cell_max": int(cells["n_unique_bins"].max()),
                "bins_per_seed_median": float(seeds["n_bins_seed"].median()),
                "nonzero_s_W_over_step_min": float(nz.min()),
                "nonzero_s_W_over_step_median": float(nz.median()),
            }
        ]
    )
    overall.to_csv(out / "f0_resolution_overall.csv", index=False)
    on_lattice = float(cells["lattice_offset_max"].max()) < 1e-3
    lines = [
        "# f0 within-seed spread and frequency-bin resolution",
        "",
        "## Definitions",
        "",
        rf"- Grid: {N_FREQ}-point log grid {F_MIN:g}–{F_MAX:g} Hz; "
        rf"\(\Delta=\log({F_MAX / F_MIN:g})/{N_FREQ - 1}={LOG_STEP:.5f}\) (\(\log\) = natural log).",
        r"- Lattice check: within each cell, \((\log f_0^N-\min\log f_0^N)/\Delta\) should be an integer; "
        "`lattice_offset_max` is the largest distance to the nearest integer.",
        rf"- \(\sigma_{{\mathrm{{within}},j}}\): SD of \(\log f_0^N\) across the {N_NODES} nodes of one "
        rf"seed (ddof = 0); zero = \(\sigma_{{\mathrm{{within}},j}}<{SPREAD_ZERO_TOL:g}\) (all nodes in one bin).",
        "- Not modelled: the zeros are a resolution floor, not a separate physical state.",
        "",
        "## Result",
        "",
        f"- Every cell lies on the Δ lattice: {'yes' if on_lattice else 'no'} "
        f"(max offset {cells['lattice_offset_max'].max():.2e} steps).",
        f"- Fraction of (cell, seed) with σ_within,j = 0: {seeds['zero'].mean():.3f}.",
        f"- Distinct bins per cell (all nodes × seeds): {cells['n_unique_bins'].min()}–"
        f"{cells['n_unique_bins'].max()}; per seed: median {seeds['n_bins_seed'].median():.0f}.",
        f"- Nonzero σ_within,j in units of Δ: min {nz.min():.2f}, median {nz.median():.2f}.",
        "",
        overall.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## By factor level",
        "",
        lev.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
