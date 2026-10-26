"""Export every manuscript table from the analysis outputs (single source) + ARTIFACT_MAP.md.

Each table reads only the CSVs written by the scripts that compute its
numbers; nothing is typed in by hand except the column headers, captions and
the editable mechanism column of the synthesis table.

Paper 1 (hierarchical NGBoost; ``manuscript/tables/``)

- ``tab2_ceiling_heldout``  ← ``chi_ols/ceiling_heldout/ceiling_heldout.csv``
- ``tab3_footprint``        ← ``chi_ngboost/variance_reconcile/footprint_summary.csv``
- ``tab4_f0_resolution``    ← ``chi_variables/f0_resolution/``
- ``tab5_model_adequacy``   ← ``chi_ngboost/{seed_mean,spread/within}/holdout_metrics.csv``,
  ``chi_ngboost/leave_cell_out/leave_cell_out.csv``
- ``tab6_synthesis``        ← ``chi_shap/shap_heads/shap_importance.csv``,
  ``chi_shap/ale_effects/ale_effect_range.csv``
- ``tab7_heteroscedasticity`` ← ``chi_variables/metric_heteroscedasticity/``
- ``tabA1_reconcile``       ← ``chi_ngboost/variance_reconcile/reconcile_summary.csv``,
  ``chi_ols/ceiling_heldout/neff_check_summary.csv``
- ``tabA2_spread_between``  ← ``chi_ngboost/spread/between/holdout_metrics.csv``,
  ``chi_shap/spread_effects/spread_between_shap_importance.csv``

Paper 2 (spatial structure; ``manuscript/paper2/tables/``)

- ``tab1_acf_selection``    ← ``chi_spatial/kernel_collapse/{model_selection,collapse_fit}.csv``
- ``tab2_hole_sign``        ← ``chi_spatial/hole_sign_check/hole_sign_summary.csv``
- ``tab3_kernel_model``     ← ``chi_spatial/kernel_collapse/{collapse_fit,kernel_coefficient_fit}.csv``
- ``tab4_coherency``        ← ``chi_spatial/lagged_coherency/lagged_coherency_summary.csv``
- ``tab5_differential``     ← ``chi_spatial/differential_amplification/differential_quantiles.csv``
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

_FULL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_FULL))

from config import BOX_ROOT, METRICS  # noqa: E402

FIG = BOX_ROOT / "full_paper" / "figures"
OUT = _FULL / "manuscript"
TABLES = OUT / "tables"
TABLES2 = OUT / "paper2" / "tables"
FACTORS = ["Vs1", "Height", "CoV", "rH", "aHV"]
FACTOR_TEX = {
    "Vs1": r"$V_{s1}$",
    "Height": r"$H$",
    "CoV": r"$CoV$",
    "rH": r"$r_h$",
    "aHV": r"$a_{hv}$",
}
HEAD_TEX = {
    "mu": r"$\mu$",
    "sigma_between": r"$\sigma_{\mathrm{between}}$",
    "sigma_within": r"$\sigma_{\mathrm{within}}$",
}
MECHANISM = {
    "Vs1": r"Impedance contrast and $f_0=V_{s1}/4H$; sets the site-average amplification",
    "Height": r"Resonant period with $V_{s1}$; site-average and $\lvert TF\rvert$ dispersion",
    "CoV": r"Scattering strength; main driver of both dispersions $\sigma_{\mathrm{between}}$ and $\sigma_{\mathrm{within}}$",
    "rH": r"Correlation scale of the field; raises $\sigma_{\mathrm{between}}$ (fewer independent patches in the footprint)",
    "aHV": r"Anisotropy; layered fields ($a_{hv}$ large) reduce within-seed dispersion",
}


def _metric_tex(m: str) -> str:
    return {
        "f_ratio": r"$f_0^N$",
        "abs_TF_ratio": r"$\lvert TF\rvert_0^N$",
        "PGA_ratio": r"$PGA^N$",
        "PSA_ratio": r"$SA^N$",
        "Ia_ratio": r"$I_a^N$",
    }[m]


def _booktabs(
    header: list[str], rows: list[list[str]], caption: str, label: str, align: str | None = None
) -> str:
    align = align or ("l" + "c" * (len(header) - 1))
    lines = [
        r"\begin{table*}[!ht]",
        rf"\caption{{{caption}\label{{{label}}}}}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}" + align + r"@{}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
        *[" & ".join(r) + r" \\" for r in rows],
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def _ci(x: float, lo: float, hi: float, spec: str = ".3f") -> str:
    return f"{x:{spec}} [{lo:{spec}}, {hi:{spec}}]"


def _write(path: Path, tex: str, csv: pd.DataFrame | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tex, encoding="utf-8")
    if csv is not None:
        csv.to_csv(path.with_suffix(".csv"), index=False)
    return path


# ---------------------------------------------------------------------------
# Paper 1
# ---------------------------------------------------------------------------
def table2_ceiling() -> Path:
    c = pd.read_csv(FIG / "chi_ols" / "ceiling_heldout" / "ceiling_heldout.csv")
    groups = (
        (
            "seed_mean",
            r"Seed-mean model, target $\mu_{\mathrm{seeds},j}$, ceiling noise $\sigma_{\mathrm{between}}^2$",
        ),
        (
            "ln_s_W",
            r"Within-seed model, target $\log\sigma_{\mathrm{within},j}$, "
            r"ceiling noise $=$ seed-to-seed variance of $\log\sigma_{\mathrm{within},j}$",
        ),
    )
    body: list[str] = []
    for i, (claim, banner) in enumerate(groups):
        if i:
            body.append(r"\midrule")
        body.append(r"\multicolumn{4}{@{}l}{" + banner + r"} \\")
        for m in METRICS:
            r = c[(c["claim"] == claim) & (c["metric"] == m)]
            if r.empty:
                cells = [_metric_tex(m), "—", "—", "—"]
            else:
                row = r.iloc[0]
                cells = [
                    _metric_tex(m),
                    _ci(row["r2"], row["r2_lo"], row["r2_hi"]),
                    _ci(row["ceiling"], row["ceiling_lo"], row["ceiling_hi"]),
                    _ci(row["efficiency"], row["efficiency_lo"], row["efficiency_hi"]),
                ]
            body.append(" & ".join(cells) + r" \\")
    caption = (
        r"Held-out $R^2$ of the two NGBoost location heads on the same held-out seeds. "
        r"Seed-mean model: target $\mu_{\mathrm{seeds},j}$, the spatial average of $\log\chi_{ij}$; "
        r"the ceiling noise is $\sigma_{\mathrm{between}}^2$. Within-seed model: target "
        r"$\log\sigma_{\mathrm{within},j}$; the ceiling noise is the seed-to-seed variance of that "
        r"log standard deviation. $R^2_{\mathrm{ceiling}}$ predicts every held-out seed by the true "
        r"average of its design cell. Efficiency $=R^2/R^2_{\mathrm{ceiling}}$. Brackets: 95\% "
        r"seed-bootstrap intervals (1000 resamples, bias-shifted percentiles). The scale heads "
        r"$\sigma_{\mathrm{between}}(\boldsymbol\theta)$ and $v(\boldsymbol\theta)$ are not scored here. "
        r"For $f_0^N$, $\sigma_{\mathrm{within},j}$ is computed from the parabolic sub-bin peak, "
        r"because the bin-picked value is often zero (Table~\ref{tab:f0_resolution}); at "
        r"$H=50$ and $100\,\mathrm{m}$ that spread is below one frequency bin."
    )
    tex = "\n".join(
        [
            r"\begin{table*}[!ht]",
            rf"\caption{{{caption}\label{{tab:ceiling_heldout}}}}",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccc@{}}",
            r"\toprule",
            r"Metric & $R^2$ NGBoost & $R^2_{\mathrm{ceiling}}$ & Efficiency \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table*}",
            "",
        ]
    )
    claims = [claim for claim, _ in groups]
    return _write(TABLES / "tab2_ceiling_heldout.tex", tex, c[c["claim"].isin(claims)])


def table3_footprint() -> Path:
    f = pd.read_csv(FIG / "chi_ngboost" / "variance_reconcile" / "footprint_summary.csv").set_index(
        "metric"
    )

    def iqr(m: str, col: str, spec: str = ".3f") -> str:
        r = f.loc[m]
        return f"{r[col + '_median']:{spec}} ({r[col + '_q25']:{spec}}–{r[col + '_q75']:{spec}})"

    rows = [
        [
            _metric_tex(m),
            iqr(m, "sigma_total"),
            iqr(m, "s_W_rms"),
            iqr(m, "sigma_mu"),
            iqr(m, "frac_mu", ".2f"),
            iqr(m, "n_eff_acf", ".1f"),
            iqr(m, "n_eff_ens", ".1f"),
        ]
        for m in METRICS
    ]
    tex = _booktabs(
        [
            "Metric",
            r"$\sigma$",
            r"$\sigma_{\mathrm{within}}$",
            r"$\sigma_{\mathrm{between}}$",
            r"$f_{\mathrm{between}}$",
            r"$n_{\mathrm{eff}}^{\mathrm{ACF}}$",
            r"$n_{\mathrm{eff}}^{\mathrm{ens}}$",
        ],
        rows,
        r"Variance decomposition $\sigma^2=\sigma_{\mathrm{within}}^2+\sigma_{\mathrm{between}}^2$ "
        r"of $\log\chi_{ij}$ for the 200~m recorded footprint ($N_{\mathrm{nodes}}=101$ nodes at 2~m). "
        r"Median (interquartile range) over the 243 design cells. "
        r"$f_{\mathrm{between}}=\sigma_{\mathrm{between}}^2/\sigma^2$. "
        r"$n_{\mathrm{eff}}^{\mathrm{ACF}}$: effective number of independent nodes from the "
        r"within-seed ACF; $n_{\mathrm{eff}}^{\mathrm{ens}}=\sigma^2/\sigma_{\mathrm{between}}^2$. "
        r"$\sigma_{\mathrm{between}}$ and $\sigma_{\mathrm{within}}$ are properties of this footprint: "
        r"a longer array lowers $\sigma_{\mathrm{between}}$ and raises $\sigma_{\mathrm{within}}$; "
        r"rescale with $n_{\mathrm{eff}}^{\mathrm{ens}}$, not "
        r"$n_{\mathrm{eff}}^{\mathrm{ACF}}$ (Table~\ref{tab:reconcile}).",
        "tab:footprint",
    )
    return _write(TABLES / "tab3_footprint.tex", tex, f.reset_index())


def table4_f0() -> Path:
    base = FIG / "chi_variables" / "f0_resolution"
    ov = pd.read_csv(base / "f0_resolution_overall.csv").iloc[0]
    lev = pd.read_csv(base / "f0_zero_by_level.csv")
    rows = [
        [
            "All",
            "—",
            f"{ov['frac_zero']:.3f}",
            f"{ov['bins_per_seed_median']:.0f}",
            f"{ov['nonzero_s_W_over_step_median']:.2f}",
        ]
    ]
    for _, r in lev.iterrows():
        rows.append(
            [
                FACTOR_TEX[r["factor"]],
                f"{r['level']:g}",
                f"{r['frac_zero']:.3f}",
                f"{r['median_bins_per_seed']:.0f}",
                f"{r['median_s_W_over_step_nonzero']:.2f}",
            ]
        )
    tex = _booktabs(
        [
            "Factor",
            "Level",
            r"$P(\sigma_{\mathrm{within},j}=0)$",
            "Bins per seed",
            r"$\sigma_{\mathrm{within},j}/\Delta$ (nonzero)",
        ],
        rows,
        rf"Frequency resolution of $f_0^N$. Peaks lie on a 1000-point log grid, "
        rf"$\Delta=\log(100)/999={ov['log_step']:.5f}$ in $\log f$ (max lattice offset "
        rf"{ov['lattice_offset_max_all_cells']:.1e}). $P(\sigma_{{\mathrm{{within}},j}}=0)$: fraction "
        r"of seeds whose $N_{\mathrm{nodes}}$ "
        r"nodes share one bin; bins per seed: median number of distinct bins; last column: median "
        r"nonzero within-seed spread in units of $\Delta$. Reported descriptively; $f_0$ within-seed "
        r"dispersion is not modelled.",
        "tab:f0_resolution",
    )
    return _write(TABLES / "tab4_f0_resolution.tex", tex, lev)


def table5_adequacy() -> Path:
    ng = FIG / "chi_ngboost"
    hold = {
        "seed_mean": pd.read_csv(ng / "seed_mean" / "holdout_metrics.csv").set_index("metric"),
        "spread_within": pd.read_csv(ng / "spread" / "within" / "holdout_metrics.csv").set_index(
            "metric"
        ),
    }
    lco = pd.read_csv(ng / "leave_cell_out" / "leave_cell_out.csv").set_index(["model", "metric"])
    model_tex = {
        "seed_mean": r"$\mu_{\mathrm{seeds},j}$",
        "spread_within": r"$\log\sigma_{\mathrm{within},j}$",
    }
    rows, csv = [], []
    for model, h in hold.items():
        for m in METRICS:
            if m not in h.index:
                continue
            if (model, m) not in lco.index:
                # e.g. f_ratio has no within-spread model / LCO row
                continue
            r = h.loc[m]
            lco_row = lco.loc[(model, m)]
            if not isinstance(r, pd.Series) or not isinstance(lco_row, pd.Series):
                raise ValueError(f"Expected unique metric rows for {model}/{m}")
            lco_row = cast(pd.Series, lco_row)
            rows.append(
                [
                    _metric_tex(m),
                    model_tex[model],
                    f"{r['r2_mean']:.3f}",
                    f"{r['crps']:.3f}",
                    f"{r['pit_ks']:.3f}",
                    f"{r['pi90_coverage']:.3f}",
                    _ci(r["frac_below_q05"], r["frac_below_q05_lo"], r["frac_below_q05_hi"]),
                    _ci(r["frac_above_q95"], r["frac_above_q95_lo"], r["frac_above_q95_hi"]),
                    f"{lco_row['loc_r2_cell_ngb']:.3f} / {lco_row['loc_r2_cell_ols']:.3f}",
                    f"{lco_row['logscale_r2_cell_ngb']:.3f} / {lco_row['logscale_r2_cell_ols']:.3f}",
                ]
            )
            csv.append(
                {
                    "model": model,
                    "metric": m,
                    **r.to_dict(),
                    **{f"lco_{k}": v for k, v in lco_row.to_dict().items()},
                }
            )
    tex = _booktabs(
        [
            "Metric",
            "Target",
            r"$R^2$",
            "CRPS",
            "PIT KS",
            "PI90",
            r"$P(<q_{05})$",
            r"$P(>q_{95})$",
            r"LCO loc.",
            r"LCO log-scale",
        ],
        rows,
        r"Adequacy of the hierarchical NGBoost models. Columns 3--8: held-out seeds "
        r"(25 of $N_{\mathrm{seeds}}=100$ per cell); $P(<q_{05})$ and $P(>q_{95})$ are the one-sided empirical "
        r"exceedance rates of the predicted 5\% and 95\% Normal quantiles (nominal 0.05 each; "
        r"Wilson 95\% intervals). LCO: leave-cell-out (five folds of whole design cells); "
        r"cell-level $R^2$ of the location head and of the log-scale head for NGBoost / additive "
        r"one-hot OLS on the same folds.",
        "tab:model_adequacy",
        align="llcccccccc",
    )
    return _write(TABLES / "tab5_model_adequacy.tex", tex, pd.DataFrame(csv))


def table6_synthesis() -> Path:
    imp = pd.read_csv(FIG / "chi_shap" / "shap_heads" / "shap_importance.csv")
    ale = pd.read_csv(FIG / "chi_shap" / "ale_effects" / "ale_effect_range.csv")
    imp["factor"] = imp["feature"].str.replace("_z", "", regex=False)
    ale["factor"] = ale["feature"].str.replace("_z", "", regex=False)
    rank = imp.groupby(["target", "factor"])["rank"].mean().unstack("target")
    amp = ale.groupby(["head", "factor"])["effect_range"].mean().unstack("head")
    heads = list(HEAD_TEX)
    rows, csv = [], []
    for f in FACTORS:
        rows.append(
            [
                FACTOR_TEX[f],
                *[f"{rank.loc[f, h]:.1f}" for h in heads],
                *[f"{amp.loc[f, h]:.2f}" for h in heads],
                MECHANISM[f],
            ]
        )
        csv.append(
            {
                "factor": f,
                **{f"shap_rank_{h}": rank.loc[f, h] for h in heads},
                **{f"ale_range_{h}": amp.loc[f, h] for h in heads},
                "mechanism": MECHANISM[f],
            }
        )
    tex = _booktabs(
        [
            "Factor",
            *[f"Rank {HEAD_TEX[h]}" for h in heads],
            *[f"ALE {HEAD_TEX[h]}" for h in heads],
            "Mechanism (editable)",
        ],
        rows,
        r"What drives each head. Rank: mean rank of exact interventional SHAP importance "
        r"(1 = most important), averaged over the five metrics. ALE: three-level ALE range on the scale of the head "
        r"(units of $\log\chi$ for all three), averaged over metrics. "
        r"$\sigma_{\mathrm{between}}$: between-seed SD of the site average $\mu_{\mathrm{seeds},j}$ "
        r"(scale head of the seed-mean model); $\sigma_{\mathrm{within}}=e^{m+v^2}$: RMS within-seed "
        r"(node-to-node) SD, from the location $m$ and scale $v$ of the "
        r"$\log\sigma_{\mathrm{within},j}$ model; for $f_0^N$ the observed per-cell RMS, because "
        r"its $\log\sigma_{\mathrm{within},j}$ is bimodal and the Normal overstates the second moment.",
        "tab:synthesis",
        align="lcccccc" + "p{5.2cm}",
    )
    return _write(TABLES / "tab6_synthesis.tex", tex, pd.DataFrame(csv))


def table7_heteroscedasticity() -> Path:
    root = FIG / "chi_variables" / "metric_heteroscedasticity"
    cells = pd.read_csv(root / "hetero_by_cell.csv")
    factors = pd.read_csv(root / "hetero_by_factor.csv")
    levene = factors[factors["test"] == "levene_cell_std"]
    rows, csv = [], []
    for m in METRICS:
        metric_cells = cells[cells["metric"] == m]
        metric_factors = levene[levene["metric"] == m].sort_values("eta2", ascending=False)
        dominant = metric_factors.iloc[0]
        row = {
            "metric": m,
            "node_homoscedastic_pct": 100 * metric_cells["nodes_homoscedastic"].mean(),
            "seed_homoscedastic_pct": 100 * metric_cells["seeds_homoscedastic"].mean(),
            "median_seed_std_ratio": metric_cells["seed_std_ratio"].median(),
            "dominant_factor": dominant["factor"],
            "eta2": dominant["eta2"],
            "levene_p": dominant["p"],
        }
        csv.append(row)
        rows.append(
            [
                _metric_tex(m),
                f"{row['node_homoscedastic_pct']:.1f}",
                f"{row['seed_homoscedastic_pct']:.1f}",
                f"{row['median_seed_std_ratio']:.2f}",
                FACTOR_TEX[str(row["dominant_factor"])],
                f"{row['eta2']:.3f}",
            ]
        )
    tex = _booktabs(
        [
            "Metric",
            r"Node gate pass (\%)",
            r"Seed gate pass (\%)",
            r"Median seed SD ratio",
            "Dominant factor",
            r"$\eta^2$",
        ],
        rows,
        r"Heteroscedasticity diagnostics on $\log\chi$ over 243 design cells. "
        r"Gate-pass columns give the percentage of cells in which the median-centered "
        r"Levene test did not reject equal variance at $\alpha=0.05$ across nodes or seeds. "
        r"The seed SD ratio is the within-cell ratio of the largest to smallest "
        r"seed-level spatial standard deviation (median over cells). The dominant factor "
        r"has the largest $\eta^2$ for cell-level standard deviation; its Levene test "
        r"rejects equal dispersion for every metric shown. Neighboring nodes are spatially "
        r"correlated, so node-level tests are interpreted descriptively.",
        "tab:heteroscedasticity",
        align="lccccc",
    )
    return _write(TABLES / "tab7_heteroscedasticity.tex", tex, pd.DataFrame(csv))


def tableA1_reconcile() -> Path:
    rec = pd.read_csv(FIG / "chi_ngboost" / "variance_reconcile" / "reconcile_summary.csv")
    neff = pd.read_csv(FIG / "chi_ols" / "ceiling_heldout" / "neff_check_summary.csv").set_index(
        "metric"
    )
    qty_tex = {
        "sigma2_mu": r"$\hat\sigma_{\mathrm{between}}^2$ vs $\sigma_{\mathrm{between}}^2$",
        "s2_W: exp(2m+2v^2)": r"$e^{2m+2v^2}$ vs $\sigma_{\mathrm{within}}^2$",
        "s2_W: exp(2m) (ignores v)": r"$e^{2m}$ vs $\sigma_{\mathrm{within}}^2$",
        "sigma2_total": r"$\hat\sigma_{\mathrm{between}}^2+e^{2m+2v^2}$ vs $\sigma^2$",
    }
    rows = []
    for q, tex_q in qty_tex.items():
        sub = rec[rec["quantity"] == q].set_index("metric")
        for m in METRICS:
            if m not in sub.index:
                continue
            r = sub.loc[m]
            rows.append(
                [
                    _metric_tex(m),
                    tex_q,
                    f"{r['median_ratio']:.3f}",
                    f"[{r['ratio_q05']:.2f}, {r['ratio_q95']:.2f}]",
                    f"{r['r2_log']:.3f}",
                ]
            )
    for m in METRICS:
        r = neff.loc[m]
        rows.append(
            [
                _metric_tex(m),
                r"$\sigma^2/n_{\mathrm{eff}}^{\mathrm{ACF}}$ vs $\sigma_{\mathrm{between}}^2$",
                f"{r['ratio_median']:.3f}",
                f"[{r['ratio_q25']:.2f}, {r['ratio_q75']:.2f}]",
                f"{r['log_corr']:.3f}",
            ]
        )
    tex = _booktabs(
        ["Metric", "Model vs data", "Median ratio", "Range", r"$R^2$ / corr (log)"],
        rows,
        r"Reconciliation of the heads with the decomposition, per design cell. $m$ and $v$ are "
        r"the location and scale heads of the $\log\sigma_{\mathrm{within},j}$ model, so "
        r"$\sigma_{\mathrm{within}}^2=\mathrm{E}[\sigma_{\mathrm{within},j}^2]=e^{2m+2v^2}$; dropping $v$ "
        r"($e^{2m}$) underestimates $\sigma_{\mathrm{within}}^2$. "
        r"Range: 5--95\% over cells (last block: interquartile range and log correlation). "
        r"The last block shows that $\sigma^2/n_{\mathrm{eff}}^{\mathrm{ACF}}$ "
        r"is far below $\sigma_{\mathrm{between}}^2$: the ACF-based $n_{\mathrm{eff}}$ does not predict the "
        r"seed-mean noise.",
        "tab:reconcile",
        align="llccc",
    )
    return _write(TABLES / "tabA1_reconcile.tex", tex, rec)


def tableA2_spread_between() -> Path:
    h = pd.read_csv(FIG / "chi_ngboost" / "spread" / "between" / "holdout_metrics.csv").set_index(
        "metric"
    )
    imp = pd.read_csv(FIG / "chi_shap" / "spread_effects" / "spread_between_shap_importance.csv")
    top = (
        imp[imp["rank"] == 1]
        .set_index(["metric", "target"])["feature"]
        .str.replace("_z", "", regex=False)
    )
    rows = []
    for m in METRICS:
        r = h.loc[m]
        rows.append(
            [
                _metric_tex(m),
                f"{r['r2_mean']:.3f}",
                f"{r['crps']:.3f}",
                f"{r['pit_ks']:.3f}",
                f"{r['pi90_coverage']:.3f}",
                FACTOR_TEX[top.loc[(m, "mu_B")]],
                FACTOR_TEX[top.loc[(m, "log_sigma_B")]],
            ]
        )
    tex = _booktabs(
        [
            "Metric",
            r"$R^2$",
            "CRPS",
            "PIT KS",
            "PI90",
            r"Top factor $\mathrm{E}[\log\sigma_{\mathrm{nodes},i}]$",
            r"Top factor $\log\mathrm{SD}[\log\sigma_{\mathrm{nodes},i}]$",
        ],
        rows,
        r"Appendix: NGBoost model of the between-seed spread at a node, $\log\sigma_{\mathrm{nodes},i}$ "
        r"(SD of $\log\chi_{ij}$ over seeds at node $i$; all nodes, "
        r"held-out node blocks), and the most important factor by exact SHAP for its location "
        r"and log-scale heads.",
        "tab:spread_between",
    )
    return _write(TABLES / "tabA2_spread_between.tex", tex, h.reset_index())


# ---------------------------------------------------------------------------
# Paper 2
# ---------------------------------------------------------------------------
def p2_table1_selection() -> Path:
    kc = FIG / "chi_spatial" / "kernel_collapse"
    sel = pd.read_csv(kc / "model_selection.csv").set_index("metric")
    col = pd.read_csv(kc / "collapse_fit.csv").set_index("metric")
    rows = []
    for m in METRICS:
        s = sel.loc[m]
        rows.append(
            [
                _metric_tex(m),
                f"{s['aic_best_exp']}/{s['aic_best_gauss']}/{s['aic_best_coswm']}",
                f"{s['bic_best_exp']}/{s['bic_best_gauss']}/{s['bic_best_coswm']}",
                f"{s['median_dBIC_coswm_vs_best2p']:.0f}",
                f"{s['median_r2_exp']:.3f}",
                f"{s['median_r2_coswm']:.3f}",
                f"{col.loc[m, 'median_h95_m']:.1f}",
            ]
        )
    tex = _booktabs(
        [
            "Metric",
            "AIC best (Exp/Gauss/CosWM)",
            "BIC best",
            r"Median $\Delta$BIC",
            r"$R^2$ Exp",
            r"$R^2$ CosWM",
            r"Median $h_{95}$ (m)",
        ],
        rows,
        r"Per-cell kernel selection for the within-seed demeaned ACF of $Y=\ln\chi$ (lags $\le$ 100~m, "
        r"243 cells). Counts of cells where each family has the lowest AIC / BIC; $\Delta$BIC: CosWM "
        r"minus the better two-parameter family (negative favours CosWM). $h_{95}$ from the BIC-best "
        r"family. The demeaned ACF is biased negative at long lags on a finite array "
        r"(Table~\ref{tab:hole_sign}), which favours the oscillating CosWM form.",
        "tab:acf_selection",
    )
    return _write(TABLES2 / "tab1_acf_selection.tex", tex, sel.reset_index())


def p2_table2_hole() -> Path:
    s = pd.read_csv(FIG / "chi_spatial" / "hole_sign_check" / "hole_sign_summary.csv").set_index(
        "metric"
    )
    rows = []
    for m in METRICS:
        r = s.loc[m]
        if not isinstance(r, pd.Series):
            raise ValueError(f"Expected a unique metric row for {m}")
        r = cast(pd.Series, r)
        rows.append(
            [
                _metric_tex(m),
                f"{int(r['n_neg_100'])}",
                f"{int(r['n_sig_neg_100'])}",
                f"{int(r['n_sig_pos_100'])}",
                f"{r['median_rho_100']:.3f}",
                f"{int(r['n_min_sig_neg'])}",
                f"{r['median_lag_min_m']:.0f}",
                f"{r['median_within_acf_100']:.3f}",
                f"{r['median_expected_demeaned_100']:.3f}",
            ]
        )
    tex = _booktabs(
        [
            "Metric",
            r"$\bar\rho_{100}<0$",
            r"$<-2$SE",
            r"$>+2$SE",
            r"Median $\bar\rho_{100}$",
            r"Min.\ $<0$ (sig.)",
            r"Lag of min.\ (m)",
            r"Demeaned ACF$_{100}$",
            "No-hole expectation",
        ],
        rows,
        r"Sign of the negative correlation lobe across the 243 cells. $\bar\rho(h)$: between-seed "
        r"correlation averaged over node pairs at lag $h$ (no spatial demeaning); SE from 200 seed "
        r"bootstraps. Min.\ $<0$ (sig.): cells whose most negative $\bar\rho(h)$ stays below zero at "
        r"the bootstrap 97.5\% quantile of the per-resample minimum. Last two columns: median "
        r"within-seed demeaned ACF at 100~m and its exact expectation for an exponential kernel with "
        r"no hole on the same 101-node array (the demeaning bias). Seeds are shared across cells, "
        r"so cell counts are not independent.",
        "tab:hole_sign",
    )
    return _write(TABLES2 / "tab2_hole_sign.tex", tex, s.reset_index())


def p2_table3_kernel() -> Path:
    kc = FIG / "chi_spatial" / "kernel_collapse"
    col = pd.read_csv(kc / "collapse_fit.csv").set_index("metric")
    fit = pd.read_csv(kc / "kernel_coefficient_fit.csv").set_index(["metric", "parameter"])
    params = ["a_m_exp", "nu_coswm", "scale_s_m_coswm", "period_b_m_coswm"]
    rows = []
    for m in METRICS:
        c = col.loc[m]
        rows.append(
            [
                _metric_tex(m),
                f"{c['beta']:.2f}",
                f"{c['R2_collapse_loo']:.2f}",
                f"{c['R2_5factor_loo']:.2f}",
                *[f"{fit.loc[(m, p), 'R2_loo']:.2f}" for p in params],
            ]
        )
    tex = _booktabs(
        [
            "Metric",
            r"$\beta$",
            r"$R^2$ collapse",
            r"$R^2$ 5 factors",
            r"Exp $a$",
            r"CosWM $\nu$",
            r"CosWM $s$",
            r"CosWM $b$",
        ],
        rows,
        r"Kernel scaling and coefficient model (leave-one-cell-out $R^2$). Collapse: "
        r"$\ln(h_{95}/r_H)=\alpha+\beta\ln(r_H/\lambda_0)$, $\lambda_0=4H$; 5 factors: OLS of "
        r"$\ln(h_{95}/r_H)$ on the five log factors. Last four columns: OLS of each log kernel "
        r"parameter on the log factors, the coefficient model for $\rho(\xi;\theta)$.",
        "tab:kernel_model",
    )
    return _write(TABLES2 / "tab3_kernel_model.tex", tex, fit.reset_index())


def p2_table4_coherency() -> Path:
    s = pd.read_csv(FIG / "chi_spatial" / "lagged_coherency" / "lagged_coherency_summary.csv")
    cells = s[FACTORS].drop_duplicates()
    rows = []
    for _, c in cells.iterrows():
        g = s[np.logical_and.reduce([np.isclose(s[f], c[f]) for f in FACTORS])].set_index("xi_m")
        rows.append(
            [
                *[f"{c[f]:g}" for f in FACTORS],
                *[f"{g.loc[x, 'band_mean_ensemble']:.3f}" for x in (10.0, 20.0, 50.0, 100.0)],
                f"{g.loc[100.0, 'min_ensemble']:.3f}",
                f"{g.loc[100.0, 'band_mean_lagged']:.3f}",
            ]
        )
    floor = s["floor_ensemble"].median()
    tex = _booktabs(
        [
            *[FACTOR_TEX[f] for f in FACTORS],
            r"$\xi$=10",
            r"$\xi$=20",
            r"$\xi$=50",
            r"$\xi$=100",
            r"Min ($\xi$=100)",
            r"Per-record ($\xi$=100)",
        ],
        rows,
        rf"Coherency of surface acceleration from the raw time histories (40 seeds per cell; "
        rf"separations $\xi$ in m). Ensemble coherency: cross-spectra averaged over seeds, "
        rf"band-averaged in $\tanh^{{-1}}$ space over the band where the input spectrum is $\ge$ 5\% "
        rf"of its peak; zero-coherence floor {floor:.2f}. Per-record lagged coherency (frequency "
        r"smoothing only) is $\approx 1$ for a deterministic transient in a linear model. The input "
        r"is a vertically incident plane wave, so coherency loss comes from the random soil only.",
        "tab:coherency",
        align="ccccc" + "c" * 6,
    )
    return _write(TABLES2 / "tab4_coherency.tex", tex, s)


def p2_table5_differential() -> Path:
    q = pd.read_csv(
        FIG / "chi_spatial" / "differential_amplification" / "differential_quantiles.csv"
    )
    rows = []
    for m in ("abs_TF_ratio", "PGA_ratio", "PSA_ratio", "Ia_ratio"):
        for h in (20.0, 50.0, 100.0):
            r = q[(q["metric"] == m) & np.isclose(q["lag_m"], h)].iloc[0]
            rows.append(
                [
                    _metric_tex(m),
                    f"{h:.0f}",
                    f"{r['sd_D_0.5']:.3f} ({r['sd_D_0.1']:.3f}–{r['sd_D_0.9']:.3f})",
                    f"{r['p_gt_25pct_0.5']:.3f} ({r['p_gt_25pct_0.1']:.3f}–{r['p_gt_25pct_0.9']:.3f})",
                    f"{r['p_gt_50pct_0.5']:.3f} ({r['p_gt_50pct_0.1']:.3f}–{r['p_gt_50pct_0.9']:.3f})",
                ]
            )
    tex = _booktabs(
        [
            "Metric",
            r"$h$ (m)",
            r"SD of $D(h)$",
            r"$P(\lvert D\rvert>\ln 1.25)$",
            r"$P(\lvert D\rvert>\ln 1.5)$",
        ],
        rows,
        r"Differential amplification between two points at separation $h$ on the same realisation, "
        r"$D(h)=\ln\chi_i-\ln\chi_{i+h}$. Median (10th--90th percentile) over the 243 cells; e.g. "
        r"$P(\lvert D\rvert>\ln 1.5)$ is the probability that two supports see amplifications that "
        r"differ by more than 50\%.",
        "tab:differential",
        align="lcccc",
    )
    return _write(TABLES2 / "tab5_differential.tex", tex, q)


# ---------------------------------------------------------------------------
def write_artifact_map() -> Path:
    lines = [
        "# Paper artifact map",
        "",
        "Generated by `manuscript/export_tables.py`. Figure base: `complete/full_paper/figures/`.",
        "Superseded outputs are in `figures/_legacy/`.",
        "",
        "## Paper 1 — hierarchical NGBoost of χ (site average, between-seed and within-seed dispersion)",
        "",
        "| Item | Path | Source script |",
        "|------|------|---------------|",
        "| Fig1 | `model_scheme/model_scheme_array.pdf` | `figures/model_scheme.py` |",
        "| Fig2 | `descriptions/ricker_wave.pdf` | `figures/descriptions/ricker_wave.py` |",
        "| Fig3 | `vs_rh_realizations/vs_rh_realizations.pdf` | `figures/vs_rh_realizations.py` |",
        "| Fig4 | `qualitative/center_node_all_seeds/3x3/tf_raw_3x3_h50_vs1_230.pdf` | `analysis/qualitative/run_tf.py` |",
        "| Fig5 | `qualitative/one_seed_all_nodes/3x3/tf_raw_3x3_h50_vs1_230.pdf` | `analysis/qualitative/run_tf.py` |",
        "| Fig6 | `chi_variables/factor_violins/chi_violins_center_node_all_seeds.pdf` | `chi_variables/factor_violins.py` |",
        "| Fig7 | `chi_variables/factor_violins/chi_violins_one_seed_all_nodes.pdf` | `chi_variables/factor_violins.py` |",
        "| Fig8 | `chi_variables/distribution_histograms/hist_distributions.pdf` | `chi_variables/distribution_histograms.py` |",
        "| Fig9 | `chi_variables/central_f0_samples/central_f0_samples_factors.pdf` | `chi_variables/central_f0_samples.py` |",
        "| Fig10 | `chi_variables/variance_factor_effects/parallel_slopes.pdf` | `chi_variables/variance_factor_effects.py` |",
        "| Fig11 | `chi_variables/factor_effect_shares/factor_effect_shares.pdf` | `chi_variables/factor_effect_shares.py` |",
        "| Fig12 | `chi_shap/ale_central/ale_central.pdf` | `chi_shap/ale_central.py` |",
        "| Fig13 | `chi_shap/ale_variability/ale_variability.pdf` (σ_between + σ_within overlay) | `chi_shap/ale_variability.py` |",
        "| Fig16 | `chi_shap/shap_beeswarm/shap_beeswarm.pdf` (μ, σ_between, σ_within × 5 metrics) | `chi_shap/shap_ngboost.py`, `shap_beeswarm.py` |",
        "| App1 | `chi_variables/mean_variance_adequacy/mean_variance_adequacy.pdf` | `chi_variables/mean_variance_adequacy.py` |",
        "| Table2 | `manuscript/tables/tab2_ceiling_heldout.tex` | `chi_ols/ceiling_heldout.py` |",
        "| Table3 | `manuscript/tables/tab3_footprint.tex` | `chi_ngboost/variance_reconcile.py` |",
        "| Table4 | `manuscript/tables/tab4_f0_resolution.tex` | `chi_variables/f0_resolution.py` |",
        "| Table5 | `manuscript/tables/tab5_model_adequacy.tex` | `train_seed_mean.py`, `train_spread.py`, `tail_rates.py`, `leave_cell_out.py` |",
        "| Table6 | `manuscript/tables/tab6_synthesis.tex` | `chi_shap/shap_ngboost.py`, `ale_effects.py` |",
        "| Table7 | `manuscript/tables/tab7_heteroscedasticity.tex` | `chi_variables/metric_heteroscedasticity.py` |",
        "| TableA1 | `manuscript/tables/tabA1_reconcile.tex` | `variance_reconcile.py`, `ceiling_heldout.py` |",
        "| TableA2 | `manuscript/tables/tabA2_spread_between.tex` | `train_spread.py`, `chi_shap/spread_effects.py` |",
        "",
        "## Paper 2 — spatial structure of χ (conditional on the wide-domain check)",
        "",
        "| Item | Path | Source script |",
        "|------|------|---------------|",
        "| Fig1 | `chi_spatial/spatial_acf/spatial_acf_<metric>.pdf` | `chi_spatial/spatial_acf.py`, `plot_spatial_acf.py` |",
        "| Fig2 | `chi_spatial/spatial_coherence/coherence_vs_lag_*.pdf` | `chi_spatial/spatial_coherence.py` |",
        "| Fig3 | `chi_spatial/hole_sign_check/rho100_by_cell.pdf` | `chi_spatial/hole_sign_check.py` |",
        "| Fig4 | `chi_spatial/kernel_collapse/kernel_collapse.pdf` | `chi_spatial/kernel_collapse.py` |",
        "| Fig5 | `chi_spatial/lagged_coherency/lagged_coherency.pdf` | `chi_spatial/lagged_coherency.py` |",
        "| Fig6 | `chi_spatial/differential_amplification/differential_amplification.pdf` | `chi_spatial/differential_amplification.py` |",
        "| Fig7 | `chi_spatial/wide_domain_hole/wide_rho_curves.pdf` (after the wide-domain runs) | `chi_spatial/wide_domain_hole.py` |",
        "| Table1 | `manuscript/paper2/tables/tab1_acf_selection.tex` | `chi_spatial/kernel_collapse.py` |",
        "| Table2 | `manuscript/paper2/tables/tab2_hole_sign.tex` | `chi_spatial/hole_sign_check.py` |",
        "| Table3 | `manuscript/paper2/tables/tab3_kernel_model.tex` | `chi_spatial/kernel_collapse.py` |",
        "| Table4 | `manuscript/paper2/tables/tab4_coherency.tex` | `chi_spatial/lagged_coherency.py` |",
        "| Table5 | `manuscript/paper2/tables/tab5_differential.tex` | `chi_spatial/differential_amplification.py` |",
        "",
    ]
    path = OUT / "ARTIFACT_MAP.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


STALE = ("tab2_r_ceiling.tex", "tab3_acf.tex", "tab4_literature_coherence.tex")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    TABLES2.mkdir(parents=True, exist_ok=True)
    for name in STALE:
        (TABLES / name).unlink(missing_ok=True)
    builders = [
        table2_ceiling,
        table3_footprint,
        table4_f0,
        table5_adequacy,
        table6_synthesis,
        table7_heteroscedasticity,
        tableA1_reconcile,
        tableA2_spread_between,
        p2_table1_selection,
        p2_table2_hole,
        p2_table3_kernel,
        p2_table4_coherency,
        p2_table5_differential,
    ]
    for b in builders:
        print(f"Wrote {b()}")
    print(f"Wrote {write_artifact_map()}")


if __name__ == "__main__":
    main()
