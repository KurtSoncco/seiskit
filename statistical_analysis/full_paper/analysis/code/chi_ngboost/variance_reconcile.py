"""Footprint table and model–identity reconciliation for the hierarchy.

1. Footprint table (per cell × metric): \\(\\sigma\\), \\(\\sigma_{\\mathrm{within}}\\),
   \\(\\sigma_{\\mathrm{between}}\\), \\(f_{\\mathrm{between}}\\) and both effective sizes
   (\\(n_{\\mathrm{eff}}^{\\mathrm{ACF}}\\) from the fitted within-seed ACF,
   \\(n_{\\mathrm{eff}}^{\\mathrm{ens}}=\\sigma^2/\\sigma^2_{\\mathrm{between}}\\)). The split
   \\(\\sigma^2=\\sigma^2_{\\mathrm{within}}+\\sigma^2_{\\mathrm{between}}\\) belongs to a 200 m
   footprint (\\(N_{\\mathrm{nodes}}=101\\) nodes at 2 m); these columns let a reader rescale.
2. Reconciliation: the two NGBoost models imply \\(\\hat\\sigma_{\\mathrm{between}}^2\\)
   (seed-mean scale) and \\(\\hat\\sigma^2_{\\mathrm{within}}=\\exp(2m+2v^2)\\) (location
   *and* scale of the \\(\\log\\sigma_{\\mathrm{within},j}\\) model). Both are compared per
   cell with the variance table; \\(\\exp(2m)\\) alone is shown to quantify the bias of
   ignoring \\(v\\). Metrics in ``WITHIN_HEAD_EMPIRICAL`` (f0) have no model
   \\(\\hat\\sigma^2_{\\mathrm{within}}\\); their footprint row is the observed value.

Writes ``figure_dir("chi_ngboost", "variance_reconcile")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FACTORS, METRICS, N_NODES, NGB_FEATURES  # noqa: E402
from config import figure_dir  # noqa: E402
from hierarchy import (  # noqa: E402
    SPREAD_WITHIN_METRICS_EXCLUDED,
    WITHIN_HEAD_EMPIRICAL,
    cell_grid,
    load_model,
    load_seed_table,
    predict_loc_scale,
)

CELL_SUMMARY = figure_dir("chi_variables", "central_variability") / "cell_summary.csv"
NEFF_PATH = figure_dir("chi_ols", "spatial_in_ols") / "neff_by_cell.csv"
DX_M = 2.0


def footprint_table() -> pd.DataFrame:
    cs = pd.read_csv(CELL_SUMMARY)
    ne = pd.read_csv(NEFF_PATH)
    keys = [*FACTORS, "metric"]
    grid = cell_grid(load_seed_table(METRICS[0]))[["cell", *FACTORS]]
    tab = (
        cs[[*keys, "s_total", "s_W_bar", "s_mu", "frac_mu"]]
        .merge(ne[[*keys, "n_eff"]], on=keys, how="left")
        .merge(grid, on=list(FACTORS), how="left")
    )
    tab = tab.rename(
        columns={
            "s_total": "sigma_total",
            "s_W_bar": "s_W_rms",
            "s_mu": "sigma_mu",
            "n_eff": "n_eff_acf",
        }
    )
    tab["n_eff_ens"] = tab["sigma_total"] ** 2 / tab["sigma_mu"] ** 2
    tab["footprint_m"] = DX_M * (N_NODES - 1)
    return tab[
        [
            "metric",
            "cell",
            *FACTORS,
            "footprint_m",
            "sigma_total",
            "s_W_rms",
            "sigma_mu",
            "frac_mu",
            "n_eff_acf",
            "n_eff_ens",
        ]
    ]


def reconcile(foot: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for metric in METRICS:
        grid = cell_grid(load_seed_table(metric))
        X = grid[NGB_FEATURES].to_numpy(dtype=float)
        _, sig_mu = predict_loc_scale(load_model("seed_mean", metric), X)
        part = grid[["cell", *FACTORS]].copy()
        part["metric"] = metric
        part["sigma2_mu_model"] = sig_mu**2
        if metric in SPREAD_WITHIN_METRICS_EXCLUDED or metric in WITHIN_HEAD_EMPIRICAL:
            part["s2_W_model"] = np.nan
            part["s2_W_model_naive"] = np.nan
        else:
            m, v = predict_loc_scale(load_model("spread_within", metric), X)
            part["s2_W_model"] = np.exp(2.0 * m + 2.0 * v**2)
            part["s2_W_model_naive"] = np.exp(2.0 * m)
        rows.append(part)
    pred = pd.concat(rows, ignore_index=True)
    tab = foot.merge(pred.drop(columns="cell"), on=["metric", *FACTORS], how="left")
    tab["sigma2_mu_emp"] = tab["sigma_mu"] ** 2
    tab["s2_W_emp"] = tab["s_W_rms"] ** 2
    tab["sigma2_total_emp"] = tab["sigma_total"] ** 2
    tab["sigma2_total_model"] = tab["sigma2_mu_model"] + tab["s2_W_model"]

    def stats_for(emp: str, mod: str) -> dict:
        ok = np.isfinite(tab[emp]) & np.isfinite(tab[mod]) & (tab[emp] > 0) & (tab[mod] > 0)
        out = []
        for metric, g in tab[ok].groupby("metric", sort=False):
            lr = np.log(g[mod] / g[emp])
            le, lm = np.log(g[emp]), np.log(g[mod])
            r2 = 1.0 - float(np.sum((le - lm) ** 2) / np.sum((le - le.mean()) ** 2))
            out.append(
                {
                    "metric": metric,
                    "median_ratio": float(np.exp(np.median(lr))),
                    "ratio_q05": float(np.exp(np.quantile(lr, 0.05))),
                    "ratio_q95": float(np.exp(np.quantile(lr, 0.95))),
                    "r2_log": r2,
                }
            )
        return out

    summ = []
    for label, emp, mod in (
        ("sigma2_mu", "sigma2_mu_emp", "sigma2_mu_model"),
        ("s2_W: exp(2m+2v^2)", "s2_W_emp", "s2_W_model"),
        ("s2_W: exp(2m) (ignores v)", "s2_W_emp", "s2_W_model_naive"),
        ("sigma2_total", "sigma2_total_emp", "sigma2_total_model"),
    ):
        summ.extend({"quantity": label, **r} for r in stats_for(emp, mod))
    return tab, pd.DataFrame(summ)


def footprint_summary(foot: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, g in foot.groupby("metric", sort=False):
        row = {"metric": metric}
        for col in ("sigma_total", "s_W_rms", "sigma_mu", "frac_mu", "n_eff_acf", "n_eff_ens"):
            row[f"{col}_median"] = float(g[col].median())
            row[f"{col}_q25"] = float(g[col].quantile(0.25))
            row[f"{col}_q75"] = float(g[col].quantile(0.75))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    out = figure_dir("chi_ngboost", "variance_reconcile")
    foot = footprint_table()
    foot.to_csv(out / "footprint_by_cell.csv", index=False)
    fsum = footprint_summary(foot)
    fsum.to_csv(out / "footprint_summary.csv", index=False)
    rec, rsum = reconcile(foot)
    rec.to_csv(out / "reconcile_by_cell.csv", index=False)
    rsum.to_csv(out / "reconcile_summary.csv", index=False)

    def iqr(r, c, d=3):
        return f"{r[c + '_median']:.{d}f} [{r[c + '_q25']:.{d}f}, {r[c + '_q75']:.{d}f}]"

    show = pd.DataFrame(
        {
            "metric": fsum["metric"],
            "sigma": [iqr(r, "sigma_total") for _, r in fsum.iterrows()],
            "sigma_within": [iqr(r, "s_W_rms") for _, r in fsum.iterrows()],
            "sigma_between": [iqr(r, "sigma_mu") for _, r in fsum.iterrows()],
            "f_between": [iqr(r, "frac_mu", 2) for _, r in fsum.iterrows()],
            "n_eff_ens": [iqr(r, "n_eff_ens", 1) for _, r in fsum.iterrows()],
            "n_eff_ACF": [iqr(r, "n_eff_acf", 1) for _, r in fsum.iterrows()],
        }
    )
    lines = [
        "# Footprint table and variance reconciliation",
        "",
        "## Footprint",
        "",
        rf"The split \(\sigma^2=\sigma^2_{{\mathrm{{within}}}}+\sigma^2_{{\mathrm{{between}}}}\) "
        rf"is defined on a {DX_M * (N_NODES - 1):.0f} m footprint "
        rf"(\(N_{{\mathrm{{nodes}}}}={N_NODES}\) nodes at {DX_M:g} m). "
        r"\(\mu_{\mathrm{seeds},j}\) is the footprint mean of \(\log\chi_{ij}\) and "
        r"\(\log\chi_{ij}-\mu_{\mathrm{seeds},j}\) the residual inside it, so "
        r"\(\sigma_{\mathrm{between}}\) and \(\sigma_{\mathrm{within}}\) describe a 200 m site, "
        r"not the soil alone. For a stationary field "
        r"\(\sigma^2_{\mathrm{between}}=\sigma^2/n_{\mathrm{eff}}\): at another aperture \(L'\), "
        r"\(\sigma'^2_{\mathrm{between}}\approx\sigma^2/n_{\mathrm{eff}}(L')\) and "
        r"\(\sigma'^2_{\mathrm{within}}\approx\sigma^2-\sigma'^2_{\mathrm{between}}\).",
        "",
        r"- `n_eff_ens` = \(\sigma^2/\sigma^2_{\mathrm{between}}\) (ensemble).",
        "- `n_eff_ACF` = effective size from the fitted within-seed ACF "
        "(`chi_ols/spatial_in_ols`); demeaned profiles lose the footprint-wide variance, "
        "so it overstates the independent information (`chi_ols/ceiling_heldout`).",
        "- Median [IQR] over the 243 cells; per-cell values in `footprint_by_cell.csv`.",
        "",
        show.to_markdown(index=False),
        "",
        "## Model reconciliation",
        "",
        r"Model-implied \(\hat\sigma^2_{\mathrm{between}}\) (seed-mean scale) and "
        r"\(\hat\sigma^2_{\mathrm{within}}=\exp(2m+2v^2)\) vs the variance table, per cell. "
        r"`exp(2m)` drops the scale \(v\) of the \(\log\sigma_{\mathrm{within},j}\) model and "
        r"underestimates \(\sigma^2_{\mathrm{within}}\) by the factor \(\exp(-2v^2)\). "
        r"f0 has no \(\log\sigma_{\mathrm{within},j}\) model.",
        "",
        rsum.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(show.to_string())
    print(rsum.round(3).to_string())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
