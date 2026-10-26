"""Train NGBoost spread models over all replicates (Z = log of an SD of log χ).

- ``within``  — target \\(Z_W = \\log\\sigma_{\\mathrm{within},j}\\), one row per
  (cell, seed) over all 100 seeds; \\(\\sigma_{\\mathrm{within},j}\\) = SD of
  \\(\\log\\chi\\) across the 101 nodes of that seed. Holdout = held-out seeds
  (shared split). This is the within-seed model of the hierarchy
  (``hierarchy.py``): its location and scale heads give the
  \\(\\sigma_{\\mathrm{within}}=\\exp(m+v^2)\\) panel. For f0 the target is the
  spread of the sub-bin (parabolic) peak; the bin-picked spread is often 0
  (``chi_variables/f0_interpolate.py``).
- ``between`` — target \\(Z_B = \\log\\sigma_{\\mathrm{nodes},i}\\), one row per
  (cell, node) over all 101 nodes; \\(\\sigma_{\\mathrm{nodes},i}\\) = SD of
  \\(\\log\\chi\\) across the 100 seeds at that node. Holdout = held-out contiguous
  node blocks. Appendix only: for a laterally stationary field the mean of
  \\(\\sigma^2_{\\mathrm{nodes},i}\\) restates the total variance \\(\\sigma^2\\).

Both use the five z-scored design factors and the learner settings of
``train_ngboost.py``. \\(\\mu\\) is the typical log spread and \\(\\sigma\\) its
replicate-to-replicate variability. Outputs go to
``figure_dir("chi_ngboost", "spread", <kind>)``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_crps_pit import crps_normal  # noqa: E402
from common import (  # noqa: E402
    CENTER_NODE,
    EARLY_STOPPING_ROUNDS,
    FACTORS,
    HIER_MAX_ESTIMATORS,
    METRICS,
    N_NODES,
    N_SEEDS,
    NGB_FEATURES,
    NODE_BLOCK,
    SPREAD_KINDS,
    SPREAD_LABELS,
    SPREAD_REPLICATE,
    SPREAD_ZERO_TOL,
    VAL_FRAC,
    VAL_SEED,
    load_spread,
    r2_score,
    rmse,
    spread_dir,
    spread_model_path,
    spread_split,
)
from hierarchy import SPREAD_WITHIN_METRICS_EXCLUDED  # noqa: E402
from tail_rates import tail_rates  # noqa: E402
from train_ngboost import fit_one, normal_nll, pi_coverage, predict_params  # noqa: E402

warnings.filterwarnings("ignore")


def representative_id(df: pd.DataFrame, kind: str) -> int:
    """Seed 1 (lowest seed) for within; center node for between."""
    if kind == "within":
        return int(df["seed"].min())
    return CENTER_NODE


def _empirical_sigma_ratio(df: pd.DataFrame, sigma_cell: pd.Series) -> float:
    """Median over cells of σ̂ / SD of Z across replicates (ddof=0)."""
    s_emp = df.loc[np.isfinite(df["Z"])].groupby("cell")["Z"].std(ddof=0)
    s_emp = s_emp[s_emp > 0]
    return float(np.median(sigma_cell.loc[s_emp.index].to_numpy() / s_emp.to_numpy()))


def kind_metrics(kind: str) -> list[str]:
    if kind == "within":
        return [m for m in METRICS if m not in SPREAD_WITHIN_METRICS_EXCLUDED]
    return list(METRICS)


def _merge_previous(path: Path, new: pd.DataFrame, refit: list[str]) -> pd.DataFrame:
    """Keep earlier rows of metrics not refit, in METRICS order."""
    if not path.is_file():
        return new
    old = pd.read_csv(path)
    both = pd.concat([old[~old["metric"].isin(refit)], new], ignore_index=True)
    order = {m: i for i, m in enumerate(METRICS)}
    return both.sort_values("metric", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)


def train_kind(kind: str, only: list[str] | None = None) -> None:
    out = spread_dir(kind)
    rep_col = SPREAD_REPLICATE[kind]
    rows, pit_rows, pred_rows, cell_rows = [], [], [], []
    split_info: dict | None = None
    meta = {
        "kind": kind,
        "features": NGB_FEATURES,
        "max_estimators": HIER_MAX_ESTIMATORS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "metrics": {},
        "skipped_metrics": [m for m in METRICS if m not in kind_metrics(kind)],
    }
    fit_metrics = [m for m in kind_metrics(kind) if only is None or m in only]
    if only is not None and (out / "train_meta.json").is_file():
        prev = json.loads((out / "train_meta.json").read_text(encoding="utf-8"))
        meta["metrics"] = {k: v for k, v in prev.get("metrics", {}).items() if k not in fit_metrics}

    for metric in fit_metrics:
        print(f"=== spread [{kind}] {metric} ===")
        df = load_spread(kind, metric)
        if df["zero"].any():
            raise ValueError(
                f"{metric} has {int(df['zero'].sum())} spreads below {SPREAD_ZERO_TOL:g}; "
                "zero spreads are reported descriptively, not modelled."
            )
        tr, te = spread_split(df, kind)
        groups = df["group"].to_numpy()
        gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=VAL_SEED)
        fit_rel, val_rel = next(gss.split(tr, groups=groups[tr]))
        fit_idx, val_idx = tr[fit_rel], tr[val_rel]
        if split_info is None:
            split_info = {
                "kind": kind,
                "rows": f"cell x {rep_col}",
                "holdout_groups": "seed" if kind == "within" else f"node_block_{NODE_BLOCK}",
                "n_rows": int(len(df)),
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "test_groups": sorted(int(g) for g in np.unique(groups[te])),
                "val_groups": sorted(int(g) for g in np.unique(groups[val_idx])),
                "representative": {rep_col: representative_id(df, kind)},
            }

        X = df[NGB_FEATURES].to_numpy(dtype=float)
        z = df["Z"].to_numpy(dtype=float)

        t0 = time.perf_counter()
        model, n_trees = fit_one(
            X[fit_idx], z[fit_idx], X[val_idx], z[val_idx], n_estimators=HIER_MAX_ESTIMATORS
        )
        joblib.dump(model, spread_model_path(kind, metric))
        fit_s = time.perf_counter() - t0
        print(f"  trees={n_trees}  {fit_s:.1f}s")

        mu, sigma = predict_params(model, X)
        pit = stats.norm.cdf((z - mu) / np.maximum(sigma, 1e-8))

        r2 = r2_score(z[te], mu[te])
        cells = df.drop_duplicates("cell").set_index("cell")
        mu_c, sig_c = predict_params(model, cells[NGB_FEATURES].to_numpy(dtype=float))
        rows.append(
            {
                "kind": kind,
                "metric": metric,
                "n_trees": n_trees,
                "fit_seconds": fit_s,
                "n_fit": int(len(fit_idx)),
                "n_test": int(len(te)),
                "nll": normal_nll(z[te], mu[te], sigma[te]),
                "r2_mean": r2,
                "rmse": rmse(z[te], mu[te]),
                "pi90_coverage": pi_coverage(z[te], mu[te], sigma[te], alpha=0.10),
                "crps": float(np.mean(crps_normal(z[te], mu[te], sigma[te]))),
                "pit_ks": float(stats.kstest(pit[te], "uniform").statistic),
                **tail_rates(z[te], mu[te], sigma[te]),
                "median_sigma_over_s": _empirical_sigma_ratio(
                    df, pd.Series(sig_c, index=cells.index)
                ),
            }
        )

        base = df[["cell", *FACTORS, rep_col]].copy()
        base.insert(0, "metric", metric)
        base["Z"], base["mu"], base["sigma"], base["pit"] = z, mu, sigma, pit
        rep = base[rep_col] == representative_id(df, kind)
        pit_rows.append(base.loc[rep])
        pred_rows.append(base.iloc[te].copy())

        cell_tab = cells[list(FACTORS)].reset_index()
        cell_tab.insert(0, "metric", metric)
        cell_tab["mu"], cell_tab["sigma"] = mu_c, sig_c
        cell_rows.append(cell_tab)
        meta["metrics"][metric] = {"n_trees": n_trees, "fit_seconds": fit_s}

    tables = {
        "holdout_metrics.csv": pd.DataFrame(rows),
        "representative_pit.csv": pd.concat(pit_rows),
        "test_predictions.csv": pd.concat(pred_rows),
        "cell_predictions.csv": pd.concat(cell_rows),
    }
    if only is not None:
        tables = {k: _merge_previous(out / k, v, fit_metrics) for k, v in tables.items()}
    for name, tab in tables.items():
        tab.to_csv(out / name, index=False)
    hold = tables["holdout_metrics.csv"]
    (out / "split.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    pit_all = tables["representative_pit.csv"]
    rep_id = split_info["representative"][rep_col]
    rep_stats = (
        pit_all.groupby("metric", sort=False)["pit"]
        .agg(
            median="median",
            frac_below_0p25=lambda p: float(np.mean(p < 0.25)),
            frac_above_0p75=lambda p: float(np.mean(p > 0.75)),
        )
        .reset_index()
    )
    if kind == "within":
        scope = (
            rf"- Rows: (cell, seed), all \(N_{{\mathrm{{seeds}}}}={N_SEEDS}\) seeds. "
            rf"\(\sigma_{{\mathrm{{within}},j}}\) = SD of \(\log\chi\) across the {N_NODES} nodes "
            "of one seed (ddof=0)."
        )
        holdout = "- Holdout: 25 held-out seeds (shared split, same as the seed-mean model)."
        sig_txt = (
            r"\(\hat\sigma\) = seed-to-seed variability of \(\log\sigma_{\mathrm{within},j}\)."
        )
        skip_txt = (
            "- f0: the bin-picked peak is on a 1000-point log grid (0.1–10 Hz), so its "
            r"\(\sigma_{\mathrm{within},j}\) is often 0; the target uses the parabolic sub-bin "
            "peak (`chi_variables/f0_interp`). At H = 50 and 100 m that spread is below one bin."
        )
    else:
        scope = (
            rf"- Rows: (cell, node), all \(N_{{\mathrm{{nodes}}}}={N_NODES}\) nodes. "
            rf"\(\sigma_{{\mathrm{{nodes}},i}}\) = SD of \(\log\chi\) across the {N_SEEDS} seeds "
            "at one node (ddof=0). Appendix only."
        )
        holdout = rf"- Holdout: 25% of contiguous {NODE_BLOCK}-node blocks."
        sig_txt = r"\(\hat\sigma\) = node-to-node variability of \(\log\sigma_{\mathrm{nodes},i}\)."
        skip_txt = ""
    lines = [
        f"# Spread model — {SPREAD_LABELS[kind]}",
        "",
        "## Definitions",
        "",
        scope,
        r"- Model: Normal NGBoost on \(Z\) (log of the SD; \(\log\) = natural log) with the "
        "five z-scored design factors "
        "(no node feature); learner settings as in `train_ngboost.py`.",
        rf"- \(\exp\hat\mu\) = typical spread; {sig_txt}",
        holdout,
        skip_txt,
        r"- \(R^2\) is not compared with a ceiling here; same-sample ceilings with "
        "seed-bootstrap intervals are in `chi_ols/ceiling_heldout`.",
        r"- `frac_below_q05` / `frac_above_q95`: held-out fraction below / above the "
        "predicted 5% / 95% quantile (nominal 0.05 each), with Wilson 95% intervals.",
        r"- `median_sigma_over_s`: median over cells of \(\hat\sigma\) / SD of \(Z\) across replicates.",
        rf"- `representative_pit.csv`: PIT of {rep_col} {rep_id} in each cell "
        "(a training replicate, so the check is in-sample).",
        "",
        "## Holdout metrics",
        "",
        hold.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"## Representative {rep_col} ({rep_col} {rep_id}) PIT across cells",
        "",
        rep_stats.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kind", choices=[*SPREAD_KINDS, "all"], default="all")
    p.add_argument(
        "--metric",
        action="append",
        choices=METRICS,
        help="Refit only these metrics (repeatable); other metrics' outputs are kept.",
    )
    args = p.parse_args()
    for kind in SPREAD_KINDS if args.kind == "all" else (args.kind,):
        train_kind(kind, args.metric)


if __name__ == "__main__":
    main()
