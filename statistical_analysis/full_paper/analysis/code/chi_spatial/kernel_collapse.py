"""Paper 2 core: kernel model selection, h95 collapse, and a coefficient model for ρ(ξ; θ).

Inputs: ``spatial_acf/acf_fit_params.csv`` (per cell × metric WLS fits of the
within-seed demeaned ACF on lags ≤ 100 m) and, when present,
``hole_sign_check/hole_sign_by_cell.csv``.

1. **Model selection per cell.** AIC is read from the fits; BIC is
   \\(\\mathrm{AIC} - 2k + k\\ln n_{\\mathrm{bins}}\\) with \\(k=2\\) (Exp, Gauss) and
   \\(k=4\\) (CosWM). Counts of the best family under each criterion.
2. **Collapse.** \\(h_{95}/r_H\\) against \\(r_H/\\lambda_0\\) with
   \\(\\lambda_0 = 4H\\) (quarter-wavelength column), \\(h_{95}\\) from the BIC-best
   family. OLS \\(\\ln(h_{95}/r_H) = \\alpha + \\beta\\ln(r_H/\\lambda_0)\\) is compared
   with OLS on all five log factors; cells with \\(h_{95}\\) censored at the
   search limit are dropped and counted.
3. **Coefficient model.** OLS of each log kernel parameter on the log factors
   (Exp \\(a\\); CosWM \\(\\nu, s, b\\)) gives \\(\\theta(\\xi)\\) and hence
   \\(\\rho(h;\\theta(\\xi))\\); LOO-cell R² is reported for each parameter.

The ACF fits use a 101-node array (±100 m); kernel parameters and h95 are
footprint-conditional, and the demeaned ACF is biased negative at long lags
(see ``hole_sign_check``).

Writes ``figure_dir("chi_spatial", "kernel_collapse")``.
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

from _shared import FACTORS, METRICS  # noqa: E402
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    figure_dir,
    metric_label,
    save_figure,
)

apply_full_paper_style(auto_format=False, frame="open", grid=False)

FAMILIES = {"exp": 2, "gauss": 2, "coswm": 4}
PARAMS = {
    "a_m_exp": "Exp $a$",
    "nu_coswm": r"CosWM $\nu$",
    "scale_s_m_coswm": "CosWM $s$",
    "period_b_m_coswm": "CosWM $b$",
}
MOTION_FREQ_HZ = 3.0
HEIGHT_COLORS = {15.0: "#4C72B0", 50.0: "#DD8452", 100.0: "#55A868"}


def load_fits() -> pd.DataFrame:
    df = pd.read_csv(figure_dir("chi_spatial", "spatial_acf") / "acf_fit_params.csv")
    n = df["n_bins_fitted"].astype(float)
    for fam, k in FAMILIES.items():
        df[f"bic_{fam}"] = df[f"aic_{fam}"] - 2 * k + k * np.log(n)
    for crit in ("aic", "bic"):
        cols = [f"{crit}_{f}" for f in FAMILIES]
        vals = df[cols].to_numpy(dtype=float)
        ok = np.isfinite(vals).any(axis=1)
        best = np.full(len(df), "", dtype=object)
        best[ok] = np.array(list(FAMILIES))[
            np.nanargmin(np.where(np.isfinite(vals[ok]), vals[ok], np.inf), axis=1)
        ]
        df[f"best_{crit}"] = best
    df["h95_best_bic"] = [
        r[f"h95_m_{r['best_bic']}"] if r["best_bic"] else np.nan for _, r in df.iterrows()
    ]
    df["h95_cens_best_bic"] = [
        bool(r[f"h95_censored_{r['best_bic']}"]) if r["best_bic"] else True
        for _, r in df.iterrows()
    ]
    df["lambda0_m"] = 4.0 * df["Height"]
    df["x_rh_lambda"] = df["rH"] / df["lambda0_m"]
    df["y_h95_rh"] = df["h95_best_bic"] / df["rH"]
    return df


def selection_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, g in df.groupby("metric", sort=False):
        row = {"metric": metric, "n_cells": len(g)}
        for crit in ("aic", "bic"):
            for fam in FAMILIES:
                row[f"{crit}_best_{fam}"] = int((g[f"best_{crit}"] == fam).sum())
        d = g["bic_coswm"] - g[["bic_exp", "bic_gauss"]].min(axis=1)
        row["median_dBIC_coswm_vs_best2p"] = float(d.median())
        row["median_r2_coswm"] = float(g["r2_wls_coswm"].median())
        row["median_r2_exp"] = float(g["r2_wls_exp"].median())
        rows.append(row)
    return pd.DataFrame(rows)


def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Coefficients, in-sample R², leave-one-out R² (hat-matrix shortcut)."""
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    H = A @ np.linalg.pinv(A.T @ A) @ A.T
    loo = resid / np.clip(1.0 - np.diag(H), 1e-12, None)
    sst = float(((y - y.mean()) ** 2).sum())
    return beta, 1.0 - float((resid**2).sum()) / sst, 1.0 - float((loo**2).sum()) / sst


def collapse_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, g in df.groupby("metric", sort=False):
        ok = (~g["h95_cens_best_bic"]) & np.isfinite(g["y_h95_rh"]) & (g["y_h95_rh"] > 0)
        u = g[ok]
        y = np.log(u["y_h95_rh"].to_numpy())
        b1, r2_1, loo_1 = _ols(np.log(u[["x_rh_lambda"]].to_numpy()), y)
        b5, r2_5, loo_5 = _ols(np.log(u[FACTORS].to_numpy(dtype=float)), y)
        rows.append(
            {
                "metric": metric,
                "n_used": int(ok.sum()),
                "n_censored": int((~ok).sum()),
                "alpha": float(b1[0]),
                "beta": float(b1[1]),
                "R2_collapse": r2_1,
                "R2_collapse_loo": loo_1,
                "R2_5factor": r2_5,
                "R2_5factor_loo": loo_5,
                "median_h95_m": float(u["h95_best_bic"].median()),
            }
        )
    return pd.DataFrame(rows)


def coefficient_model(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    coef_rows, fit_rows = [], []
    for metric, g in df.groupby("metric", sort=False):
        for p in PARAMS:
            fam = p.rsplit("_", 1)[1]
            ok = g[f"fit_ok_{fam}"].astype(bool) & np.isfinite(g[p]) & (g[p] > 0)
            u = g[ok]
            beta, r2, loo = _ols(np.log(u[FACTORS].to_numpy(dtype=float)), np.log(u[p].to_numpy()))
            fit_rows.append(
                {
                    "metric": metric,
                    "parameter": p,
                    "n_cells": int(ok.sum()),
                    "R2": r2,
                    "R2_loo": loo,
                    "median_value": float(u[p].median()),
                }
            )
            coef_rows.append(
                {
                    "metric": metric,
                    "parameter": p,
                    "intercept": float(beta[0]),
                    **{f"b_ln_{f}": float(b) for f, b in zip(FACTORS, beta[1:])},
                }
            )
    return pd.DataFrame(coef_rows), pd.DataFrame(fit_rows)


def plot_collapse(df: pd.DataFrame, coll: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, len(METRICS), figsize=figsize(height=1.9), sharey=True)
    for c, metric in enumerate(METRICS):
        ax = axes[c]
        g = df[(df["metric"] == metric) & ~df["h95_cens_best_bic"]]
        for H, col in HEIGHT_COLORS.items():
            gh = g[g["Height"] == H]
            ax.scatter(
                gh["x_rh_lambda"],
                gh["y_h95_rh"],
                s=3,
                color=col,
                alpha=0.6,
                lw=0,
                label=f"$H$ = {H:.0f} m",
            )
        r = coll[coll["metric"] == metric].iloc[0]
        xs = np.geomspace(g["x_rh_lambda"].min(), g["x_rh_lambda"].max(), 50)
        ax.plot(xs, np.exp(r["alpha"]) * xs ** r["beta"], color="0.2", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE)
        ax.text(
            0.04,
            0.04,
            rf"$R^2$={r['R2_collapse']:.2f}",
            transform=ax.transAxes,
            fontsize=TICK_LABELSIZE,
        )
        ax.set_xlabel(r"$r_H/\lambda_0$", fontsize=LABEL_FONTSIZE)
        if c == 0:
            ax.set_ylabel(r"$h_{95}/r_H$", fontsize=LABEL_FONTSIZE)
        add_panel_label(ax, c)
    axes[0].legend(
        fontsize=TICK_LABELSIZE,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.1),
        handletextpad=0.2,
        markerscale=2,
    )
    fig.tight_layout(pad=0.35)
    save_figure(fig, "kernel_collapse", out_dir=out)
    plt.close(fig)


def main() -> None:
    out = figure_dir("chi_spatial", "kernel_collapse")
    df = load_fits()
    sel = selection_table(df)
    coll = collapse_table(df)
    coef, fit = coefficient_model(df)
    df[
        [
            *FACTORS,
            "metric",
            "best_aic",
            "best_bic",
            "bic_exp",
            "bic_gauss",
            "bic_coswm",
            "h95_best_bic",
            "h95_cens_best_bic",
            "lambda0_m",
            "x_rh_lambda",
            "y_h95_rh",
        ]
    ].to_csv(out / "kernel_by_cell.csv", index=False)
    sel.to_csv(out / "model_selection.csv", index=False)
    coll.to_csv(out / "collapse_fit.csv", index=False)
    coef.to_csv(out / "kernel_coefficients.csv", index=False)
    fit.to_csv(out / "kernel_coefficient_fit.csv", index=False)
    plot_collapse(df, coll, out)

    hole_dir = figure_dir("chi_spatial", "hole_sign_check")
    hole_md = "(not run)"
    if (hole_dir / "hole_sign_summary.csv").exists():
        hole_md = pd.read_csv(hole_dir / "hole_sign_summary.csv").to_markdown(
            index=False, floatfmt=".3f"
        )
        cells = pd.read_csv(hole_dir / "hole_sign_by_cell.csv")
        by_vs = (
            cells.groupby(["metric", "Vs1"], sort=False)
            .agg(
                median_lag_min_m=("lag_min_m", "median"),
                median_rho_min=("rho_min", "median"),
                frac_rho100_neg=("rho_100", lambda x: float((x < 0).mean())),
            )
            .reset_index()
        )
        by_vs["lambda_3Hz_m"] = by_vs["Vs1"] / MOTION_FREQ_HZ
        by_vs.to_csv(out / "hole_lag_by_vs1.csv", index=False)
        hole_md += (
            "\n\nLag of the most negative ensemble \\(\\bar\\rho(h)\\) by Vs1, with the "
            f"input wavelength \\(\\lambda = V_{{s1}}/{MOTION_FREQ_HZ:.0f}\\) Hz:\n\n"
            + by_vs.to_markdown(index=False, floatfmt=".3f")
        )
    lines = [
        "# Kernel selection, h95 collapse and coefficient model",
        "",
        "Within-seed demeaned ACF fits on lags ≤ 100 m of the 101-node (±100 m) array. "
        r"\(\lambda_0 = 4H\). BIC = AIC − 2k + k ln n_bins (k = 2 Exp/Gauss, 4 CosWM).",
        "",
        "## Best family per cell",
        "",
        sel.to_markdown(index=False, floatfmt=".3f"),
        "",
        r"## Collapse \(\ln(h_{95}/r_H) = \alpha + \beta\ln(r_H/\lambda_0)\)",
        "",
        "h95 from the BIC-best family; censored cells dropped. `R2_5factor` is OLS on all five "
        "log factors (upper reference for any one-variable collapse). `_loo` is leave-one-cell-out.",
        "",
        coll.to_markdown(index=False, floatfmt=".3f"),
        "",
        r"## Coefficient model \(\ln\theta = c + \sum_f b_f \ln \xi_f\)",
        "",
        fit.to_markdown(index=False, floatfmt=".3f"),
        "",
        coef.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Hole-effect gate (`hole_sign_check`)",
        "",
        hole_md,
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(sel.to_string())
    print(coll.round(3).to_string())
    print(fit.round(3).to_string())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
