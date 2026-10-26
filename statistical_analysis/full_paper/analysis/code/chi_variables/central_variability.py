"""Per-design-cell geometric means and seed/node variance splits for χ ratios.

Loads ``join_master.h5`` 1D-normalized ratios, and for each of 243 design cells
× 5 metrics computes:

- Geomeans: per seed (across nodes), per node (across seeds), overall
- Law-of-total-variance splits (log scale): seed-conditioned and node-conditioned
- Descriptive within/between averages and naive-sum diagnostic (Box parity)

Writes CSV + markdown under ``figure_dir("chi_variables", "central_variability")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import BOX_ROOT, figure_dir

DATA_PATH = BOX_ROOT / "peak_analysis" / "join_master.h5"
METRICS = ("f_ratio", "abs_TF_ratio", "PGA_ratio", "PSA_ratio", "Ia_ratio")
FACTORS = ["Vs1", "Height", "CoV", "rH", "aHV"]
N_NODES = 101
N_SEEDS = 100
N_CELLS = 243
GAP_TOL = 1e-9


def load_ratios(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load joined ratio table; rename channel → node."""
    cols = [
        "Vs1",
        "Height",
        "CoV",
        "rH",
        "aHV",
        "channel",
        "seed",
        *METRICS,
    ]
    with h5py.File(path, "r") as f:
        g = f["master"]
        df = pd.DataFrame({c: g[c][:] for c in cols})
    return df.rename(columns={"channel": "node"})


def _pop_var(x: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    """Population variance (ddof=0), ignoring NaNs."""
    return np.nanvar(x, axis=axis, ddof=0)


def _samp_var(x: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    """Sample variance (ddof=1), ignoring NaNs."""
    return np.nanvar(x, axis=axis, ddof=1)


def assess_cell_metric(
    df_cell: pd.DataFrame,
    metric: str,
    cell_keys: dict,
) -> tuple[dict, list[dict], list[dict]]:
    """Return (cell_summary_row, within_per_seed_rows, between_per_node_rows)."""
    chi = df_cell.pivot(index="node", columns="seed", values=metric)
    arr = chi.to_numpy(dtype=float)
    nodes = chi.index.to_numpy()
    seeds = chi.columns.to_numpy()

    # Log scale; non-positive / non-finite → NaN
    with np.errstate(invalid="ignore", divide="ignore"):
        Y = np.where(np.isfinite(arr) & (arr > 0), np.log(arr), np.nan)

    n_finite = int(np.isfinite(Y).sum())
    flat = Y[np.isfinite(Y)]
    chi_flat = arr[np.isfinite(arr) & (arr > 0)]

    empty = {
        **cell_keys,
        "metric": metric,
        "n_nodes": int(len(nodes)),
        "n_seeds": int(len(seeds)),
        "n_finite": n_finite,
        "chi_geom": np.nan,
        "ln_chi_bar": np.nan,
        "chi_mean": np.nan,
        "chi_median": np.nan,
        "s_W_bar": np.nan,
        "s_mu": np.nan,
        "s_B_bar": np.nan,
        "s_nu": np.nan,
        "s_total": np.nan,
        "frac_W_seed": np.nan,
        "frac_mu": np.nan,
        "frac_B_node": np.nan,
        "frac_nu": np.nan,
        "s_T_naive": np.nan,
        "s_T_gap": np.nan,
        "s_interaction": np.nan,
        "frac_interaction": np.nan,
        "ratio_W_over_mu": np.nan,
        "ratio_B_over_nu": np.nan,
        "s_W_bar_ddof1": np.nan,
        "s_mu_ddof1": np.nan,
        "s_B_bar_ddof1": np.nan,
        "s_nu_ddof1": np.nan,
        "s_total_ddof1": np.nan,
        "G_seed_p10": np.nan,
        "G_seed_p90": np.nan,
        "G_node_p10": np.nan,
        "G_node_p90": np.nan,
        "decomp_ok": False,
    }
    if flat.size < 8:
        return empty, [], []

    # Means: axis 0 = node, axis 1 = seed
    mu_j = np.nanmean(Y, axis=0)  # (N_s,) per seed
    nu_i = np.nanmean(Y, axis=1)  # (N_x,) per node
    Y_bar = float(np.nanmean(Y))

    s2_W_j = _pop_var(Y, axis=0)  # within seed (across nodes)
    s2_B_i = _pop_var(Y, axis=1)  # across seeds (at fixed node)
    s2_W_bar = float(np.nanmean(s2_W_j))
    s2_B_bar = float(np.nanmean(s2_B_i))
    s2_mu = float(_pop_var(mu_j[np.isfinite(mu_j)]))
    s2_nu = float(_pop_var(nu_i[np.isfinite(nu_i)]))
    s2_total = float(_pop_var(flat))

    # Additive two-way fit residual: Y_ij - mu_j - nu_i + Y_bar
    mu_grid = mu_j[np.newaxis, :]
    nu_grid = nu_i[:, np.newaxis]
    resid = Y - mu_grid - nu_grid + Y_bar
    s2_interaction = float(_pop_var(resid[np.isfinite(resid)]))

    s2_naive = s2_W_bar + s2_B_bar
    s_total = float(np.sqrt(s2_total)) if s2_total >= 0 else np.nan
    s_T_naive = float(np.sqrt(s2_naive)) if s2_naive >= 0 else np.nan
    s_T_gap = (
        float(s_T_naive - s_total) if np.isfinite(s_T_naive) and np.isfinite(s_total) else np.nan
    )

    seed_recon = s2_W_bar + s2_mu
    node_recon = s2_B_bar + s2_nu
    decomp_ok = abs(seed_recon - s2_total) < max(GAP_TOL, 1e-6 * max(s2_total, 1e-30)) and abs(
        node_recon - s2_total
    ) < max(GAP_TOL, 1e-6 * max(s2_total, 1e-30))

    def _frac(num: float) -> float:
        if not np.isfinite(s2_total) or s2_total <= 0:
            return np.nan
        return float(num / s2_total)

    # ddof=1 counterparts (sensitivity)
    s2_W_j_1 = _samp_var(Y, axis=0)
    s2_B_i_1 = _samp_var(Y, axis=1)
    s2_W_bar_1 = float(np.nanmean(s2_W_j_1))
    s2_B_bar_1 = float(np.nanmean(s2_B_i_1))
    mu_ok = mu_j[np.isfinite(mu_j)]
    nu_ok = nu_i[np.isfinite(nu_i)]
    s2_mu_1 = float(_samp_var(mu_ok)) if mu_ok.size > 1 else np.nan
    s2_nu_1 = float(_samp_var(nu_ok)) if nu_ok.size > 1 else np.nan
    s2_total_1 = float(_samp_var(flat)) if flat.size > 1 else np.nan

    G_seed = np.exp(mu_j)
    G_node = np.exp(nu_i)
    G_seed_f = G_seed[np.isfinite(G_seed)]
    G_node_f = G_node[np.isfinite(G_node)]

    summary = {
        **cell_keys,
        "metric": metric,
        "n_nodes": int(np.isfinite(nu_i).sum()),
        "n_seeds": int(np.isfinite(mu_j).sum()),
        "n_finite": n_finite,
        "chi_geom": float(np.exp(Y_bar)),
        "ln_chi_bar": Y_bar,
        "chi_mean": float(np.mean(chi_flat)) if chi_flat.size else np.nan,
        "chi_median": float(np.median(chi_flat)) if chi_flat.size else np.nan,
        "s_W_bar": float(np.sqrt(s2_W_bar)),
        "s_mu": float(np.sqrt(s2_mu)),
        "s_B_bar": float(np.sqrt(s2_B_bar)),
        "s_nu": float(np.sqrt(s2_nu)),
        "s_total": s_total,
        "frac_W_seed": _frac(s2_W_bar),
        "frac_mu": _frac(s2_mu),
        "frac_B_node": _frac(s2_B_bar),
        "frac_nu": _frac(s2_nu),
        "s_T_naive": s_T_naive,
        "s_T_gap": s_T_gap,
        "s_interaction": float(np.sqrt(s2_interaction)),
        "frac_interaction": _frac(s2_interaction),
        "ratio_W_over_mu": float(s2_W_bar / s2_mu) if s2_mu > 0 else np.nan,
        "ratio_B_over_nu": float(s2_B_bar / s2_nu) if s2_nu > 0 else np.nan,
        "s_W_bar_ddof1": float(np.sqrt(s2_W_bar_1)),
        "s_mu_ddof1": float(np.sqrt(s2_mu_1)) if np.isfinite(s2_mu_1) else np.nan,
        "s_B_bar_ddof1": float(np.sqrt(s2_B_bar_1)),
        "s_nu_ddof1": float(np.sqrt(s2_nu_1)) if np.isfinite(s2_nu_1) else np.nan,
        "s_total_ddof1": float(np.sqrt(s2_total_1)) if np.isfinite(s2_total_1) else np.nan,
        "G_seed_p10": float(np.percentile(G_seed_f, 10)) if G_seed_f.size else np.nan,
        "G_seed_p90": float(np.percentile(G_seed_f, 90)) if G_seed_f.size else np.nan,
        "G_node_p10": float(np.percentile(G_node_f, 10)) if G_node_f.size else np.nan,
        "G_node_p90": float(np.percentile(G_node_f, 90)) if G_node_f.size else np.nan,
        "decomp_ok": bool(decomp_ok),
    }

    within_rows: list[dict] = []
    for j, seed in enumerate(seeds):
        if not np.isfinite(mu_j[j]):
            continue
        within_rows.append(
            {
                **cell_keys,
                "metric": metric,
                "seed": int(seed) if np.isfinite(seed) else seed,
                "mu_j": float(mu_j[j]),
                "chi_geom_j": float(np.exp(mu_j[j])),
                "s_W_sq": float(s2_W_j[j]),
                "s_W": float(np.sqrt(s2_W_j[j])),
                "n_nodes": int(np.isfinite(Y[:, j]).sum()),
            }
        )

    between_rows: list[dict] = []
    for i, node in enumerate(nodes):
        if not np.isfinite(nu_i[i]):
            continue
        between_rows.append(
            {
                **cell_keys,
                "metric": metric,
                "node": int(node) if np.isfinite(node) else node,
                "nu_i": float(nu_i[i]),
                "chi_geom_i": float(np.exp(nu_i[i])),
                "s_B_sq": float(s2_B_i[i]),
                "s_B": float(np.sqrt(s2_B_i[i])),
                "n_seeds": int(np.isfinite(Y[i, :]).sum()),
            }
        )

    return summary, within_rows, between_rows


def build_summary_md(cell_df: pd.DataFrame) -> str:
    lines = [
        "# Central tendency and variability summary",
        "",
        "Per-design-cell log-χ geometric means and variance components "
        f"(`{'`, `'.join(METRICS)}`) from `join_master.h5`.",
        "",
        f"- Design cells: **{N_CELLS}** (`{'`, `'.join(FACTORS)}`)",
        f"- Within cell: **{N_NODES}** nodes × **{N_SEEDS}** seeds",
        "- Non-positive / non-finite χ values are dropped before taking logs",
        "- Primary variances use population moments (ddof = 0); "
        "`*_ddof1` columns in `cell_summary.csv` use sample moments (ddof = 1)",
        "",
        "## Output files",
        "",
        "| File | Rows | Contents |",
        "|------|-----:|----------|",
        "| `cell_summary.csv` | one per cell × metric "
        f"({N_CELLS} × {len(METRICS)} = {N_CELLS * len(METRICS)}) | "
        "Design factors, overall geomean $\\exp(\\mu)$, log-mean $\\mu$, linear mean/median, "
        "rms components $\\sigma_{\\mathrm{within}}$, $\\sigma_{\\mathrm{between}}$, "
        "$\\sigma_{\\mathrm{nodes}}$, $\\mathrm{SD}(\\mu_{\\mathrm{nodes}})$, $\\sigma$, "
        "fractions, naive-sum diagnostic, interaction residual, "
        "P10–P90 of seed/node geomeans, `decomp_ok` |",
        "| `within_per_seed.csv` | one per cell × metric × seed | "
        "Per-seed log-mean $\\mu_{\\mathrm{seeds},j}$, geomean $\\exp(\\mu_{\\mathrm{seeds},j})$, "
        "within-seed variance $\\sigma^{2}_{\\mathrm{within},j}$ and SD $\\sigma_{\\mathrm{within},j}$ |",
        "| `between_per_node.csv` | one per cell × metric × node | "
        "Per-node log-mean $\\mu_{\\mathrm{nodes},i}$, geomean $\\exp(\\mu_{\\mathrm{nodes},i})$, "
        "across-seed variance $\\sigma^{2}_{\\mathrm{nodes},i}$ and SD $\\sigma_{\\mathrm{nodes},i}$ |",
        "| `summary.md` | this file | Equations, CSV guide, "
        "median summaries and conclusions across cells |",
        "",
        "## Notation",
        "",
        "Canonical symbols: "
        "`statistical_analysis/full_paper/analysis/NOTATION.md`. "
        "Fix one design cell and one metric $\\chi$. Index **nodes** by "
        "$i = 1,\\ldots,N_{\\mathrm{nodes}}$ ($N_{\\mathrm{nodes}} = 101$) and **seeds** by "
        "$j = 1,\\ldots,N_{\\mathrm{seeds}}$ ($N_{\\mathrm{seeds}} = 100$). Every statistic "
        "is computed on $\\log\\chi_{ij}$, where $\\log$ is the natural log.",
        "",
        "All sums below are over finite $\\log\\chi_{ij}$ only. Population (ddof = 0) "
        "means and variances divide by the count of terms (not $N-1$).",
        "",
        "### Central tendency",
        "",
        "**Seed log-mean** (average across nodes at fixed seed) and **seed geomean**:",
        "",
        r"$$",
        r"\mu_{\mathrm{seeds},j} = \frac{1}{N_{\mathrm{nodes}}}\sum_{i=1}^{N_{\mathrm{nodes}}} \log\chi_{ij},"
        r"\qquad "
        r"\exp(\mu_{\mathrm{seeds},j}).",
        r"$$",
        "",
        "**Node log-mean** (average across seeds at fixed node) and **node geomean**:",
        "",
        r"$$",
        r"\mu_{\mathrm{nodes},i} = \frac{1}{N_{\mathrm{seeds}}}\sum_{j=1}^{N_{\mathrm{seeds}}} \log\chi_{ij},"
        r"\qquad "
        r"\exp(\mu_{\mathrm{nodes},i}).",
        r"$$",
        "",
        "**Grand log-mean** and **overall geomean** (CSV: `ln_chi_bar`, `chi_geom`):",
        "",
        r"$$",
        r"\mu = \frac{1}{N_{\mathrm{nodes}} N_{\mathrm{seeds}}}"
        r"\sum_{i=1}^{N_{\mathrm{nodes}}}\sum_{j=1}^{N_{\mathrm{seeds}}} \log\chi_{ij},"
        r"\qquad "
        r"\exp(\mu).",
        r"$$",
        "",
        "On a complete balanced grid $\\mu$ is also the mean of the "
        "$\\mu_{\\mathrm{seeds},j}$ and the mean of the $\\mu_{\\mathrm{nodes},i}$.",
        "",
        "Also reported in `cell_summary.csv`:",
        "",
        r"- Arithmetic mean: $\overline{\chi} = \mathrm{mean}_{ij}(\chi_{ij})$ (`chi_mean`)",
        r"- Median: $\mathrm{median}_{ij}(\chi_{ij})$ (`chi_median`)",
        r"- P10 and P90 of the seed geomeans $\exp(\mu_{\mathrm{seeds},j})$ "
        r"and node geomeans $\exp(\mu_{\mathrm{nodes},i})$",
        "",
        "### Within-seed and across-seed conditional variances",
        "",
        "**Within-seed** variance (node scatter at fixed seed $j$):",
        "",
        r"$$",
        r"\sigma^{2}_{\mathrm{within},j} ="
        r"\frac{1}{N_{\mathrm{nodes}}}\sum_{i=1}^{N_{\mathrm{nodes}}} (\log\chi_{ij} - \mu_{\mathrm{seeds},j})^2.",
        r"$$",
        "",
        "Pooled over seeds (CSV rms form `s_W_bar` $= \\sigma_{\\mathrm{within}}$):",
        "",
        r"$$",
        r"\sigma^{2}_{\mathrm{within}} ="
        r"\frac{1}{N_{\mathrm{seeds}}}\sum_{j=1}^{N_{\mathrm{seeds}}} \sigma^{2}_{\mathrm{within},j}.",
        r"$$",
        "",
        "**Across-seed** variance at fixed node $i$ (appendix node split):",
        "",
        r"$$",
        r"\sigma^{2}_{\mathrm{nodes},i} ="
        r"\frac{1}{N_{\mathrm{seeds}}}\sum_{j=1}^{N_{\mathrm{seeds}}} (\log\chi_{ij} - \mu_{\mathrm{nodes},i})^2,"
        r"\qquad "
        r"\sigma^{2}_{\mathrm{nodes}} ="
        r"\frac{1}{N_{\mathrm{nodes}}}\sum_{i=1}^{N_{\mathrm{nodes}}} \sigma^{2}_{\mathrm{nodes},i}"
        r"\quad(\texttt{s\_B\_bar}).",
        r"$$",
        "",
        "### Law of total variance (primary splits)",
        "",
        "**Total variance** of all log entries (CSV `s_total` $= \\sigma$):",
        "",
        r"$$",
        r"\sigma^{2} ="
        r"\frac{1}{N_{\mathrm{nodes}} N_{\mathrm{seeds}}}"
        r"\sum_{i=1}^{N_{\mathrm{nodes}}}\sum_{j=1}^{N_{\mathrm{seeds}}} (\log\chi_{ij} - \mu)^2.",
        r"$$",
        "",
        "**Between-seed variance**, the variance of the seed means "
        "(CSV `s_mu` $= \\sigma_{\\mathrm{between}}$):",
        "",
        r"$$",
        r"\sigma^{2}_{\mathrm{between}} ="
        r"\frac{1}{N_{\mathrm{seeds}}}\sum_{j=1}^{N_{\mathrm{seeds}}} (\mu_{\mathrm{seeds},j} - \mu)^2.",
        r"$$",
        "",
        "**Variance of node means** (CSV `s_nu`; appendix node split):",
        "",
        r"$$",
        r"\mathrm{Var}(\mu_{\mathrm{nodes}}) ="
        r"\frac{1}{N_{\mathrm{nodes}}}\sum_{i=1}^{N_{\mathrm{nodes}}} (\mu_{\mathrm{nodes},i} - \mu)^2.",
        r"$$",
        "",
        "**Seed split** (within a realization vs across realizations):",
        "",
        r"$$",
        r"\sigma^{2} = \sigma^{2}_{\mathrm{within}} + \sigma^{2}_{\mathrm{between}}.",
        r"$$",
        "",
        "**Node split** (appendix):",
        "",
        r"$$",
        r"\sigma^{2} = \sigma^{2}_{\mathrm{nodes}} + \mathrm{Var}(\mu_{\mathrm{nodes}}).",
        r"$$",
        "",
        "Both identities hold exactly on a complete grid (every seed has the same number "
        "of nodes and every variance uses the $1/N$ normalization); `decomp_ok` is `True` "
        r"when both reconstructions match $\sigma^{2}$.",
        "",
        "### Fractions",
        "",
        r"$$",
        r"f_{\mathrm{within}} = \frac{\sigma^{2}_{\mathrm{within}}}{\sigma^{2}},"
        r"\qquad "
        r"f_{\mathrm{between}} = \frac{\sigma^{2}_{\mathrm{between}}}{\sigma^{2}},",
        r"$$",
        "",
        r"$$",
        r"f_{\mathrm{nodes}} = \frac{\sigma^{2}_{\mathrm{nodes}}}{\sigma^{2}},"
        r"\qquad "
        r"f_{\mu_{\mathrm{nodes}}} = \frac{\mathrm{Var}(\mu_{\mathrm{nodes}})}{\sigma^{2}}.",
        r"$$",
        "",
        "CSV columns: `frac_W_seed`, `frac_mu`, `frac_B_node`, `frac_nu`. "
        "Within each split the two fractions sum to 1.",
        "",
        "### Naive sum (diagnostic only)",
        "",
        "Averaging the two conditional variances and adding them does "
        "**not** recover $\\sigma^{2}$ in general:",
        "",
        r"$$",
        r"\sigma^{2}_{\mathrm{naive}}"
        r"= \sigma^{2}_{\mathrm{within}} + \sigma^{2}_{\mathrm{nodes}},"
        r"\qquad "
        r"\sigma_{\mathrm{gap}} = \sigma_{\mathrm{naive}} - \sigma.",
        r"$$",
        "",
        "CSV: `s_T_naive`, `s_T_gap`. Prefer the law-of-total-variance "
        "fractions above for interpretation.",
        "",
        "### Interaction residual",
        "",
        "Additive two-way fit residual",
        "",
        r"$$",
        r"R_{ij} = \log\chi_{ij} - \mu_{\mathrm{seeds},j} - \mu_{\mathrm{nodes},i} + \mu,",
        r"$$",
        "",
        r"with $\sigma^{2}_{R} = \mathrm{Var}_{ij}(R_{ij})$ "
        r"(CSV `s_interaction` $= \sigma_{R}$, "
        r"`frac_interaction` $= \sigma^{2}_{R}/\sigma^{2}$). "
        "Large $f_R$ flags seed×node structure beyond additive main effects.",
        "",
        "### Dominance ratios",
        "",
        r"$$",
        r"\frac{\sigma^{2}_{\mathrm{within}}}{\sigma^{2}_{\mathrm{between}}}"
        r"\quad(\texttt{ratio\_W\_over\_mu}),"
        r"\qquad "
        r"\frac{\sigma^{2}_{\mathrm{nodes}}}{\mathrm{Var}(\mu_{\mathrm{nodes}})}"
        r"\quad(\texttt{ratio\_B\_over\_nu}).",
        r"$$",
        "",
        "## Per-metric medians across cells",
        "",
        "| Metric | median $\\exp(\\mu)$ | median $\\sigma$ | "
        "median $f_{\\mathrm{between}}$ | median $f_{\\mathrm{within}}$ | "
        "median $f_{\\mu_{\\mathrm{nodes}}}$ | median $f_{\\mathrm{nodes}}$ | decomp_ok |",
        "|--------|---------:|---------------:|--------------:|--------------:|"
        "--------------:|--------------:|----------:|",
    ]

    conclusions: list[str] = []
    for metric in METRICS:
        m = cell_df[cell_df["metric"] == metric]
        n = len(m)
        med = m.median(numeric_only=True)
        n_ok = int(m["decomp_ok"].sum()) if "decomp_ok" in m.columns else 0
        lines.append(
            "| {} | {:.4g} | {:.4g} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {} / {} |".format(
                metric,
                med.get("chi_geom", np.nan),
                med.get("s_total", np.nan),
                med.get("frac_mu", np.nan),
                med.get("frac_W_seed", np.nan),
                med.get("frac_nu", np.nan),
                med.get("frac_B_node", np.nan),
                n_ok,
                n,
            )
        )

        f_mu = float(med.get("frac_mu", np.nan))
        f_W = float(med.get("frac_W_seed", np.nan))
        f_nu = float(med.get("frac_nu", np.nan))
        f_B = float(med.get("frac_B_node", np.nan))
        G = float(med.get("chi_geom", np.nan))
        sT = float(med.get("s_total", np.nan))

        if np.isfinite(f_mu) and np.isfinite(f_W):
            if f_mu >= f_W:
                seed_dom = (
                    f"seed-to-seed shifts of the depth-averaged level "
                    f"($f_{{\\mathrm{{between}}}}={f_mu:.2f} \\ge f_{{\\mathrm{{within}}}}={f_W:.2f}$)"
                )
            else:
                seed_dom = (
                    f"within-seed depth scatter "
                    f"($f_{{\\mathrm{{within}}}}={f_W:.2f} > f_{{\\mathrm{{between}}}}={f_mu:.2f}$)"
                )
        else:
            seed_dom = "seed split fractions unavailable"

        if np.isfinite(f_nu) and np.isfinite(f_B):
            if f_B >= f_nu:
                node_dom = (
                    f"seed noise at fixed depth "
                    f"($f_{{\\mathrm{{nodes}}}}={f_B:.2f} \\ge f_{{\\mu_{{\\mathrm{{nodes}}}}}}={f_nu:.2f}$)"
                )
            else:
                node_dom = (
                    f"systematic node-to-node structure "
                    f"($f_{{\\mu_{{\\mathrm{{nodes}}}}}}={f_nu:.2f} > f_{{\\mathrm{{nodes}}}}={f_B:.2f}$)"
                )
        else:
            node_dom = "node split fractions unavailable"

        conclusions.append(
            f"- **`{metric}`**: median geomean $\\exp(\\mu) \\approx {G:.4g}$, "
            f"median $\\sigma \\approx {sT:.4g}$. "
            f"Seed-conditioned variability is dominated by {seed_dom}. "
            f"Node-conditioned variability is dominated by {node_dom}."
        )

    lines.extend(["", "## Conclusions", ""])
    lines.extend(conclusions)
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    print(f"Loading {DATA_PATH} …")
    df = load_ratios()
    print(f"Loaded {len(df):,} rows")

    _CODE = Path(__file__).resolve().parent.parent
    if str(_CODE) not in sys.path:
        sys.path.insert(0, str(_CODE))
    from _shared import parallel_map  # noqa: E402

    grouped = list(df.groupby(FACTORS, sort=True))

    def _one(item):
        keys, df_cell = item
        cell_keys = dict(zip(FACTORS, keys if isinstance(keys, tuple) else (keys,)))
        cell_rows, within_rows, between_rows = [], [], []
        for metric in METRICS:
            summary, within, between = assess_cell_metric(df_cell, metric, cell_keys)
            cell_rows.append(summary)
            within_rows.extend(within)
            between_rows.extend(between)
        return cell_rows, within_rows, between_rows

    results = parallel_map(_one, grouped, desc="central_variability cells")
    cell_rows: list[dict] = []
    within_rows: list[dict] = []
    between_rows: list[dict] = []
    for c, w, b in results:
        cell_rows.extend(c)
        within_rows.extend(w)
        between_rows.extend(b)

    cell_df = pd.DataFrame.from_records(cell_rows)
    within_df = pd.DataFrame.from_records(within_rows)
    between_df = pd.DataFrame.from_records(between_rows)

    col_order = [
        *FACTORS,
        "metric",
        "n_nodes",
        "n_seeds",
        "n_finite",
        "chi_geom",
        "ln_chi_bar",
        "chi_mean",
        "chi_median",
        "s_W_bar",
        "s_mu",
        "s_B_bar",
        "s_nu",
        "s_total",
        "frac_W_seed",
        "frac_mu",
        "frac_B_node",
        "frac_nu",
        "s_T_naive",
        "s_T_gap",
        "s_interaction",
        "frac_interaction",
        "ratio_W_over_mu",
        "ratio_B_over_nu",
        "s_W_bar_ddof1",
        "s_mu_ddof1",
        "s_B_bar_ddof1",
        "s_nu_ddof1",
        "s_total_ddof1",
        "G_seed_p10",
        "G_seed_p90",
        "G_node_p10",
        "G_node_p90",
        "decomp_ok",
    ]
    cell_df = cell_df[col_order]

    out_dir = figure_dir("chi_variables", "central_variability")
    cell_path = out_dir / "cell_summary.csv"
    within_path = out_dir / "within_per_seed.csv"
    between_path = out_dir / "between_per_node.csv"
    md_path = out_dir / "summary.md"

    cell_df.to_csv(cell_path, index=False)
    within_df.to_csv(within_path, index=False)
    between_df.to_csv(between_path, index=False)

    summary = build_summary_md(cell_df)
    md_path.write_text(summary, encoding="utf-8")

    print()
    print(summary)
    print(f"Wrote {cell_path} ({len(cell_df):,} rows)")
    print(f"Wrote {within_path} ({len(within_df):,} rows)")
    print(f"Wrote {between_path} ({len(between_df):,} rows)")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
