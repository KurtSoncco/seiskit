r"""Held-out residual correlation between the seed-mean and within-spread models.

The two Normal NGBoost fits do not model
\(\mathrm{Cov}(\mu_{\mathrm{seeds},j},\log\sigma_{\mathrm{within},j}\mid\theta)\).
The variance sum \(\sigma^2=\sigma^2_{\mathrm{between}}+\mathrm{E}[\sigma^2_{\mathrm{within}}]\)
holds without it (law of total variance), but treating \(\log\chi_{ij}\mid\theta\) as
one Normal does not: a seed that is both high and wide skews the mixture.

For every metric with both models, on the shared held-out seeds:

- \(r_{\mu,j}=\mu_{\mathrm{seeds},j}-\hat\mu(\theta)\) and
  \(r_{W,j}=\log\sigma_{\mathrm{within},j}-\hat m(\theta)\);
- Pearson \(\rho\) of the two inside each cell (25 held-out seeds);
- the Fisher-z mean of the per-cell \(\rho\) and its z score against 0;
- the pooled \(\rho\) of the standardised residuals over all held-out rows.

Second check on the composition: per cell, the model second moment
\(\exp(2\hat m+2\hat v^2)\) against the empirical mean of \(\sigma^2_{\mathrm{within},j}\)
over all seeds. A Normal on \(\log\sigma_{\mathrm{within},j}\) with large \(\hat v\)
inflates that moment by \(\exp(2\hat v^2)\) when the log SD is skewed or bimodal.

Writes ``figure_dir("chi_ngboost", "residual_independence")``: ``per_cell.csv``,
``summary.csv``, ``moment_check.csv``, ``summary.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import METRICS, NGB_FEATURES  # noqa: E402
from hierarchy import (  # noqa: E402
    SPREAD_WITHIN_METRICS_EXCLUDED,
    cell_grid,
    load_model,
    load_seed_table,
    predict_loc_scale,
    seed_split,
)

from config import figure_dir  # noqa: E402

RHO_CRIT_25 = 0.396  # two-sided 5% critical |ρ| for n = 25


def residuals(metric: str) -> pd.DataFrame:
    df = load_seed_table(metric)
    _, te = seed_split(df)
    d = df.iloc[te].reset_index(drop=True)
    X = d[NGB_FEATURES].to_numpy(dtype=float)
    mu, s_mu = predict_loc_scale(load_model("seed_mean", metric), X)
    m, v = predict_loc_scale(load_model("spread_within", metric), X)
    out = d[["cell", "seed"]].copy()
    out["r_mu"] = d["mu_j"].to_numpy() - mu
    out["r_W"] = d["Z_W"].to_numpy() - m
    out["z_mu"] = out["r_mu"] / s_mu
    out["z_W"] = out["r_W"] / v
    return out


def moment_check(metric: str) -> dict[str, float]:
    df = load_seed_table(metric)
    grid = cell_grid(df)
    m, v = predict_loc_scale(load_model("spread_within", metric), grid[NGB_FEATURES].to_numpy(dtype=float))
    emp = df.groupby("cell")["s_W_sq"].mean().loc[grid["cell"]].to_numpy()
    ratio = np.exp(2.0 * m + 2.0 * v**2) / emp
    return {
        "metric": metric,
        "median_v": float(np.median(v)),
        "max_v": float(v.max()),
        "median_ratio": float(np.median(ratio)),
        "q90_ratio": float(np.quantile(ratio, 0.90)),
        "max_ratio": float(ratio.max()),
        "frac_cells_ratio_gt_2": float(np.mean(ratio > 2.0)),
    }


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    out = figure_dir("chi_ngboost", "residual_independence")
    out.mkdir(parents=True, exist_ok=True)
    cell_rows, rows, mom_rows = [], [], []
    for metric in METRICS:
        if metric in SPREAD_WITHIN_METRICS_EXCLUDED:
            continue
        mom_rows.append(moment_check(metric))
        r = residuals(metric)
        per = (
            r.groupby("cell")[["r_mu", "r_W"]]
            .apply(lambda g: pd.Series({"n": len(g), "rho": _rho(g["r_mu"].to_numpy(), g["r_W"].to_numpy())}))
            .reset_index()
        )
        per.insert(0, "metric", metric)
        cell_rows.append(per)
        rho = per["rho"].dropna().to_numpy()
        n = int(per["n"].median())
        zf = np.arctanh(np.clip(rho, -0.999999, 0.999999))
        z_mean = float(zf.mean())
        rows.append(
            {
                "metric": metric,
                "n_cells": len(rho),
                "seeds_per_cell": n,
                "median_rho_cell": float(np.median(rho)),
                "q10_rho_cell": float(np.quantile(rho, 0.10)),
                "q90_rho_cell": float(np.quantile(rho, 0.90)),
                "fisher_mean_rho": float(np.tanh(z_mean)),
                "fisher_z_score": z_mean * np.sqrt((n - 3) * len(rho)),
                "frac_cells_abs_rho_gt_crit": float(np.mean(np.abs(rho) > RHO_CRIT_25)),
                "pooled_rho_standardised": _rho(r["z_mu"].to_numpy(), r["z_W"].to_numpy()),
            }
        )
        print(f"{metric}: median ρ_cell {rows[-1]['median_rho_cell']:+.3f}, "
              f"Fisher mean {rows[-1]['fisher_mean_rho']:+.3f} (z={rows[-1]['fisher_z_score']:+.1f})")

    summ = pd.DataFrame(rows)
    pd.concat(cell_rows).to_csv(out / "per_cell.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    mom = pd.DataFrame(mom_rows)
    mom.to_csv(out / "moment_check.csv", index=False)
    lines = [
        "# Held-out residual correlation: seed-mean vs within-spread model",
        "",
        r"- \(r_\mu=\mu_{\mathrm{seeds},j}-\hat\mu(\theta)\), \(r_W=\log\sigma_{\mathrm{within},j}-\hat m(\theta)\), held-out seeds only.",
        r"- `median_rho_cell`, `q10`/`q90`: Pearson \(\rho\) inside each cell across its held-out seeds.",
        r"- `fisher_mean_rho`: \(\tanh\) of the mean Fisher \(z\) over cells; `fisher_z_score` tests it against 0 "
        r"(independent cells, \(\mathrm{SE}=1/\sqrt{(n-3)N_{\mathrm{cells}}}\)).",
        rf"- `frac_cells_abs_rho_gt_crit`: share of cells with \(|\rho|>{RHO_CRIT_25}\) (5% two-sided, n=25); 0.05 under independence.",
        r"- `pooled_rho_standardised`: \(\rho\) of \(r_\mu/\hat\sigma_{\mathrm{between}}\) and \(r_W/\hat v\) over all held-out rows.",
        r"- The variance sum does not need \(\rho=0\); the single-Normal predictive for \(\log\chi_{ij}\) does.",
        "",
        summ.to_markdown(index=False, floatfmt=".3f"),
        "",
        r"## Second moment of the within head",
        "",
        r"`ratio` = \(\exp(2\hat m+2\hat v^2)\) / empirical mean of \(\sigma^2_{\mathrm{within},j}\) over the "
        r"100 seeds of a cell (243 cells). Near 1 means the Normal on \(\log\sigma_{\mathrm{within},j}\) "
        "also gives the right variance for the composition.",
        "",
        mom.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
