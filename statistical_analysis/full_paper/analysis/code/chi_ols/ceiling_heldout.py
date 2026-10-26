"""Same-sample R² ceilings on the held-out seeds, with a seed bootstrap.

A held-out \\(R^2\\) can exceed a ceiling only when the two are computed on
different samples. Here both use the same held-out seeds (shared split), and
one seed bootstrap (seeds resampled with replacement, the same draw for every
cell) gives intervals on \\(R^2\\), the ceiling, their gap and the efficiency.

Three claims, each with its own noise (θ-only predictors):

- ``seed_mean``  — target \\(\\mu_{\\mathrm{seeds},j}\\); prediction \\(\\hat\\mu(\\theta)\\) of
  the seed-mean NGBoost; noise \\(\\sigma_{\\mathrm{between}}^2\\).
- ``single_Y``   — target \\(\\log\\chi_{ij}\\) at every node of a held-out seed; prediction
  \\(\\hat\\mu(\\theta)\\); noise \\(\\sigma^2=\\sigma_{\\mathrm{within}}^2+\\sigma_{\\mathrm{between}}^2\\).
- ``ln_s_W``     — target \\(\\log\\sigma_{\\mathrm{within},j}\\); prediction \\(\\hat m(\\theta)\\) of
  the within-seed spread NGBoost; noise = between-seed variance of
  \\(\\log\\sigma_{\\mathrm{within},j}\\). For f0, \\(\\sigma_{\\mathrm{within},j}\\) is from
  the sub-bin (parabolic) peak.

Node-level sums use the per-seed sufficient statistics
\\(\\sum_i (\\log\\chi_{ij}-c)^2 = N_{\\mathrm{nodes}}\\,[\\sigma_{\\mathrm{within},j}^2 +
(\\mu_{\\mathrm{seeds},j}-c)^2]\\) (\\(\\sigma_{\\mathrm{within},j}\\) with ddof = 0).
The ceiling is the \\(R^2\\) of the oracle that predicts the true cell mean; its
noise uses the within-cell seed variance with the \\(n/(n-1)\\) correction.

Also checks \\(\\sigma_{\\mathrm{between}}^2\\approx\\sigma^2/n_{\\mathrm{eff}}\\) per cell
(variance table vs ACF-based \\(n_{\\mathrm{eff}}\\) from ``spatial_in_ols.py``).

Writes ``figure_dir("chi_ols", "ceiling_heldout")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FACTORS, METRICS, N_NODES, out_dir  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1] / "chi_ngboost"))
from config import figure_dir  # noqa: E402
from hierarchy import (  # noqa: E402
    SPREAD_WITHIN_METRICS_EXCLUDED,
    load_seed_table,
    seed_mean_dir,
    seed_split,
)

N_BOOT = 1000
BOOT_SEED = 0
CELL_SUMMARY = figure_dir("chi_variables", "central_variability") / "cell_summary.csv"
NEFF_PATH = figure_dir("chi_ols", "spatial_in_ols") / "neff_by_cell.csv"


def _matrix(df: pd.DataFrame, col: str, cells: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    piv = df.pivot(index="cell", columns="seed", values=col)
    return piv.loc[cells, seeds].to_numpy(dtype=float)


def r2_stats(
    y: np.ndarray, pred: np.ndarray, W: np.ndarray, extra: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """R², oracle ceiling and efficiency for weight rows *W* (B × S).

    *y*: K × S targets (seed-level); *pred*: K predictions; *extra*: K × S
    per-seed within-seed variance added to every squared deviation (single-Y).
    """
    K = y.shape[0]
    n = W.sum(axis=1)
    sy = y @ W.T
    syy = (y**2) @ W.T
    m = sy / n
    within = syy - n * m**2
    g = m.mean(axis=0)
    ss_tot = syy.sum(axis=0) - n * K * g**2
    ss_res = (syy - 2.0 * pred[:, None] * sy + n * pred[:, None] ** 2).sum(axis=0)
    ss_noise = within.sum(axis=0) * n / (n - 1.0)
    if extra is not None:
        add = (extra @ W.T).sum(axis=0)
        ss_tot, ss_res, ss_noise = ss_tot + add, ss_res + add, ss_noise + add
    r2 = 1.0 - ss_res / ss_tot
    ceiling = 1.0 - ss_noise / ss_tot
    return {"r2": r2, "ceiling": ceiling, "gap": ceiling - r2, "efficiency": r2 / ceiling}


def _summ(point: dict, boot: dict, claim: str, metric: str) -> dict:
    """Bias-shifted percentile intervals.

    Resampled seeds contain duplicates, so the oracle noise of a resample is
    biased low by about (n−1)/n and the raw percentiles sit above the point
    estimate; each bootstrap distribution is shifted by its mean bias.
    """
    out = {"claim": claim, "metric": metric}
    for k in ("r2", "ceiling", "gap", "efficiency"):
        theta = float(point[k][0])
        shifted = boot[k] - (float(np.mean(boot[k])) - theta)
        out[k] = theta
        out[f"{k}_lo"] = float(np.quantile(shifted, 0.025))
        out[f"{k}_hi"] = float(np.quantile(shifted, 0.975))
        if k == "efficiency":
            out["p_efficiency_gt_1"] = float(np.mean(shifted > 1.0))
        if k == "gap":
            out["gap_boot_bias"] = float(np.mean(boot[k]) - theta)
    return out


def ceilings() -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(BOOT_SEED)
    W_boot = None
    sm_cells = pd.read_csv(seed_mean_dir() / "cell_predictions.csv")
    sw_cells = pd.read_csv(figure_dir("chi_ngboost", "spread", "within") / "cell_predictions.csv")
    for metric in METRICS:
        df = load_seed_table(metric)
        _, te = seed_split(df)
        test = df.iloc[te]
        cells = np.sort(test["cell"].unique())
        seeds = np.sort(test["seed"].unique())
        S = len(seeds)
        if W_boot is None:
            idx = rng.integers(0, S, size=(N_BOOT, S))
            W_boot = np.stack([np.bincount(r, minlength=S) for r in idx]).astype(float)
        W_one = np.ones((1, S))

        mu = _matrix(test, "mu_j", cells, seeds)
        sw2 = _matrix(test, "s_W_sq", cells, seeds)
        pred_mu = (
            sm_cells[sm_cells["metric"] == metric].set_index("cell").loc[cells, "mu"].to_numpy()
        )
        rows.append(
            _summ(r2_stats(mu, pred_mu, W_one), r2_stats(mu, pred_mu, W_boot), "seed_mean", metric)
        )
        rows.append(
            _summ(
                r2_stats(mu, pred_mu, W_one, extra=sw2),
                r2_stats(mu, pred_mu, W_boot, extra=sw2),
                "single_Y",
                metric,
            )
        )
        if metric not in SPREAD_WITHIN_METRICS_EXCLUDED:
            z = _matrix(test, "Z_W", cells, seeds)
            pred_z = (
                sw_cells[sw_cells["metric"] == metric].set_index("cell").loc[cells, "mu"].to_numpy()
            )
            rows.append(
                _summ(r2_stats(z, pred_z, W_one), r2_stats(z, pred_z, W_boot), "ln_s_W", metric)
            )
    return pd.DataFrame(rows)


def neff_check() -> tuple[pd.DataFrame, pd.DataFrame]:
    """σ_μ² (variance table) vs σ²_total / n_eff (ACF) per cell."""
    cs = pd.read_csv(CELL_SUMMARY)
    ne = pd.read_csv(NEFF_PATH)
    keys = [*FACTORS, "metric"]
    tab = cs[[*keys, "s_W_bar", "s_mu", "s_total"]].merge(
        ne[[*keys, "cell", "n_eff", "acf_model_used"]], on=keys, how="left"
    )
    tab["sigma2_mu"] = tab["s_mu"] ** 2
    tab["sigma2_total_over_neff"] = tab["s_total"] ** 2 / tab["n_eff"]
    tab["ratio"] = tab["sigma2_total_over_neff"] / tab["sigma2_mu"]
    tab["n_eff_implied"] = tab["s_total"] ** 2 / tab["sigma2_mu"]
    rows = []
    for metric, g in tab.groupby("metric", sort=False):
        ok = np.isfinite(g["ratio"]) & (g["ratio"] > 0)
        lr = np.log(g.loc[ok, "ratio"])
        a = np.log(g.loc[ok, "sigma2_mu"])
        b = np.log(g.loc[ok, "sigma2_total_over_neff"])
        rows.append(
            {
                "metric": metric,
                "n_cells": int(ok.sum()),
                "ratio_median": float(np.exp(np.median(lr))),
                "ratio_q25": float(np.exp(np.quantile(lr, 0.25))),
                "ratio_q75": float(np.exp(np.quantile(lr, 0.75))),
                "frac_within_factor_2": float(np.mean(np.abs(lr) <= np.log(2.0))),
                "log_corr": float(np.corrcoef(a, b)[0, 1]),
                "n_eff_acf_median": float(g.loc[ok, "n_eff"].median()),
                "n_eff_implied_median": float(g.loc[ok, "n_eff_implied"].median()),
            }
        )
    return tab, pd.DataFrame(rows)


def main() -> None:
    out = out_dir("ceiling_heldout")
    ceil = ceilings()
    ceil.to_csv(out / "ceiling_heldout.csv", index=False)
    cells, neff = neff_check()
    cells.to_csv(out / "neff_check_by_cell.csv", index=False)
    neff.to_csv(out / "neff_check_summary.csv", index=False)

    def ci(r, k, d=3):
        return f"{r[k]:.{d}f} [{r[k + '_lo']:.{d}f}, {r[k + '_hi']:.{d}f}]"

    show = pd.DataFrame(
        {
            "claim": ceil["claim"],
            "metric": ceil["metric"],
            "R2": [ci(r, "r2") for _, r in ceil.iterrows()],
            "ceiling": [ci(r, "ceiling") for _, r in ceil.iterrows()],
            "gap": [ci(r, "gap") for _, r in ceil.iterrows()],
            "efficiency": [ci(r, "efficiency") for _, r in ceil.iterrows()],
            "P(eff>1)": ceil["p_efficiency_gt_1"].round(3),
        }
    )
    lines = [
        "# Same-sample R² ceilings on held-out seeds",
        "",
        "## Definitions",
        "",
        "- Sample: the shared held-out seeds (25 per cell); every R² and ceiling below uses it.",
        rf"- Bootstrap: {N_BOOT} resamples of the held-out seeds (same seeds in every cell); "
        "95% percentile intervals after shifting each bootstrap distribution by its mean "
        "bias (resamples with duplicate seeds understate the oracle noise by about "
        "(n−1)/n; `gap_boot_bias` in the CSV).",
        "- Seeds are shared across cells, so cell-mean errors are correlated and the "
        "realised gap can be negative by chance; an interval that contains 0 (efficiency "
        "interval containing 1) means R² is indistinguishable from the ceiling.",
        r"- `seed_mean`: target \(\mu_{\mathrm{seeds},j}\), prediction \(\hat\mu(\theta)\); ceiling noise "
        r"\(\sigma_{\mathrm{between}}^2\).",
        rf"- `single_Y`: target \(\log\chi_{{ij}}\) at all \(N_{{\mathrm{{nodes}}}}={N_NODES}\) nodes, "
        r"prediction \(\hat\mu(\theta)\); ceiling noise "
        r"\(\sigma^2=\sigma_{\mathrm{within}}^2+\sigma_{\mathrm{between}}^2\).",
        r"- `ln_s_W`: target \(\log\sigma_{\mathrm{within},j}\), prediction \(\hat m(\theta)\); "
        "f0 uses the sub-bin (parabolic) peak.",
        "- Ceiling = R² of the oracle that predicts the true cell mean; gap = ceiling − R².",
        "",
        "## Ceilings",
        "",
        show.to_markdown(index=False),
        "",
        r"## \(\sigma_{\mathrm{between}}^2\) vs \(\sigma^2/n_{\mathrm{eff}}\)",
        "",
        r"`ratio` = \(\sigma^2/(n_{\mathrm{eff}}\sigma_{\mathrm{between}}^2)\) per cell "
        r"(variance table with ddof = 0; \(n_{\mathrm{eff}}\) from the fitted within-seed ACF). "
        r"`n_eff_implied` = \(\sigma^2/\sigma_{\mathrm{between}}^2\). Ratio < 1 means the ACF "
        r"\(n_{\mathrm{eff}}\) overstates the independent information in the footprint: the "
        "ACF is fitted to demeaned single-seed profiles, which removes the long-wavelength "
        r"(footprint-wide) variance that makes up \(\sigma_{\mathrm{between}}^2\). For rescaling to "
        r"another aperture use `n_eff_implied`, which reproduces \(\sigma_{\mathrm{between}}^2\) by "
        "construction.",
        "",
        neff.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(show.to_string())
    print(neff.round(3).to_string())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
