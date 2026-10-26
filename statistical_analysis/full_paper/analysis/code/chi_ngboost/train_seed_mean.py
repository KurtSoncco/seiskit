"""Train the between-seed model of the hierarchy: Normal NGBoost on seed means μ_seeds,j.

One row per (cell, seed): μ_seeds,j = mean of log χ over the N_nodes nodes of
seed j. The 100 seed means per cell are independent replicates, so the
node-level spatial correlation that inflates PIT/KS on node rows does not enter.

- Location head μ(θ): site-average response of a 200 m footprint.
- Scale head σ_between(θ): between-seed SD of that footprint average.

Holdout = the shared held-out seeds. Writes models to
``figure_dir("chi_ngboost", "seed_mean", "models")`` and metrics/predictions
to ``figure_dir("chi_ngboost", "seed_mean")``.
"""

from __future__ import annotations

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
    EARLY_STOPPING_ROUNDS,
    FACTORS,
    HIER_MAX_ESTIMATORS,
    METRICS,
    N_NODES,
    N_SEEDS,
    NGB_FEATURES,
    VAL_FRAC,
    VAL_SEED,
    r2_score,
    rmse,
)
from hierarchy import (  # noqa: E402
    cell_grid,
    load_seed_table,
    seed_mean_dir,
    seed_mean_model_path,
    seed_split,
)
from tail_rates import tail_rates  # noqa: E402
from train_ngboost import fit_one, normal_nll, pi_coverage, predict_params  # noqa: E402

warnings.filterwarnings("ignore")


def main() -> None:
    out = seed_mean_dir()
    rows, pred_rows, cell_rows = [], [], []
    meta = {
        "target": "mu_j (seed mean of ln chi over nodes)",
        "features": NGB_FEATURES,
        "max_estimators": HIER_MAX_ESTIMATORS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "metrics": {},
    }
    split_info = None
    for metric in METRICS:
        print(f"=== seed-mean NGBoost {metric} ===")
        df = load_seed_table(metric)
        tr, te = seed_split(df)
        groups = df["group"].to_numpy()
        gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=VAL_SEED)
        fit_rel, val_rel = next(gss.split(tr, groups=groups[tr]))
        fit_idx, val_idx = tr[fit_rel], tr[val_rel]
        if split_info is None:
            split_info = {
                "rows": "cell x seed",
                "n_rows": int(len(df)),
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "test_seeds": sorted(int(g) for g in np.unique(groups[te])),
                "val_seeds": sorted(int(g) for g in np.unique(groups[val_idx])),
            }

        X = df[NGB_FEATURES].to_numpy(dtype=float)
        y = df["mu_j"].to_numpy(dtype=float)
        t0 = time.perf_counter()
        model, n_trees = fit_one(
            X[fit_idx], y[fit_idx], X[val_idx], y[val_idx], n_estimators=HIER_MAX_ESTIMATORS
        )
        fit_s = time.perf_counter() - t0
        joblib.dump(model, seed_mean_model_path(metric))
        print(f"  trees={n_trees}  {fit_s:.1f}s")

        mu, sigma = predict_params(model, X)
        pit = stats.norm.cdf((y - mu) / np.maximum(sigma, 1e-12))
        emp = df.groupby("cell")["mu_j"].agg(mean="mean", sd=lambda v: float(np.std(v, ddof=0)))
        grid = cell_grid(df)
        mu_c, sig_c = predict_params(model, grid[NGB_FEATURES].to_numpy(dtype=float))
        sig_ratio = sig_c / np.maximum(emp.loc[grid["cell"], "sd"].to_numpy(), 1e-12)
        rows.append(
            {
                "metric": metric,
                "n_trees": n_trees,
                "fit_seconds": fit_s,
                "n_fit": int(len(fit_idx)),
                "n_test": int(len(te)),
                "nll": normal_nll(y[te], mu[te], sigma[te]),
                "r2_mean": r2_score(y[te], mu[te]),
                "rmse": rmse(y[te], mu[te]),
                "crps": float(np.mean(crps_normal(y[te], mu[te], sigma[te]))),
                "pit_ks": float(stats.kstest(pit[te], "uniform").statistic),
                "pi90_coverage": pi_coverage(y[te], mu[te], sigma[te], alpha=0.10),
                **tail_rates(y[te], mu[te], sigma[te]),
                "median_sigma_over_s": float(np.median(sig_ratio)),
            }
        )
        base = df[["cell", *FACTORS, "seed"]].copy()
        base.insert(0, "metric", metric)
        base["y"], base["mu"], base["sigma"], base["pit"] = y, mu, sigma, pit
        pred_rows.append(base.iloc[te])

        cell_tab = grid[["cell", *FACTORS]].copy()
        cell_tab.insert(0, "metric", metric)
        cell_tab["mu"], cell_tab["sigma_mu"] = mu_c, sig_c
        cell_tab["mu_emp"] = emp.loc[grid["cell"], "mean"].to_numpy()
        cell_tab["sigma_mu_emp"] = emp.loc[grid["cell"], "sd"].to_numpy()
        cell_rows.append(cell_tab)
        meta["metrics"][metric] = {"n_trees": n_trees, "fit_seconds": fit_s}

    hold = pd.DataFrame(rows)
    hold.to_csv(out / "holdout_metrics.csv", index=False)
    pd.concat(pred_rows).to_csv(out / "test_predictions.csv", index=False)
    pd.concat(cell_rows).to_csv(out / "cell_predictions.csv", index=False)
    (out / "split.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    lines = [
        "# Seed-mean NGBoost (between-seed model of the hierarchy)",
        "",
        "## Definitions",
        "",
        rf"- Rows: (cell, seed), all \(N_{{\mathrm{{seeds}}}}={N_SEEDS}\) seeds × 243 cells. Target "
        rf"\(\mu_{{\mathrm{{seeds}},j}} = N_{{\mathrm{{nodes}}}}^{{-1}}\sum_i \log\chi_{{ij}}\) over the "
        rf"\(N_{{\mathrm{{nodes}}}}={N_NODES}\) nodes (\(\log\) = natural log).",
        r"- Model: \(\mu_{\mathrm{seeds},j}\mid\theta\sim\mathcal N(\mu(\theta),\sigma_{\mathrm{between}}^2(\theta))\), "
        "Normal NGBoost on the five z-scored design factors; learner settings as in `train_ngboost.py`.",
        r"- \(\sigma_{\mathrm{between}}\) is the between-seed SD of the 200 m footprint average. "
        "It shrinks as the footprint grows; see `chi_ngboost/variance_reconcile`.",
        "- Holdout: shared held-out seeds (25%).",
        r"- `frac_below_q05` / `frac_above_q95`: one-sided tail rates (nominal 0.05 each).",
        r"- `median_sigma_over_s`: median over cells of \(\hat\sigma_{\mathrm{between}}\) / empirical "
        r"SD of \(\mu_{\mathrm{seeds},j}\) (ddof=0, all seeds).",
        r"- \(R^2\) here is not compared with a ceiling; same-sample ceilings with seed-bootstrap "
        "intervals are in `chi_ols/ceiling_heldout`.",
        "",
        "## Holdout metrics",
        "",
        hold.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
