r"""Predictive benchmark: one pooled Normal NGBoost vs the two-head composition.

Both predict one \(\log\chi_{ij}\) (any node of an unseen seed) from the five design
factors \(\theta\) alone; neither sees the seed or the node.

- ``pooled``   — Normal NGBoost fitted directly on node×seed rows of
  \(\log\chi_{ij}\). Same learner and tree budget as the hierarchy
  (``HIER_MAX_ESTIMATORS`` with early stopping); fit rows are a
  ``TRAIN_SUBSAMPLE_FRAC`` subsample of the training seeds (by seed), as in
  ``train_ngboost.py --partition pooled``. The design has 243 distinct \(\theta\),
  so each cell still has hundreds of fit rows.
- ``two_head`` — \(\mathcal N\big(\hat\mu(\theta),\ \hat\sigma^2_{\mathrm{between}}(\theta)
  +\exp(2\hat m+2\hat v^2)\big)\) from the seed-mean and within-spread models.

Scored on every node of the shared held-out seeds: mean CRPS, mean NLL, central
50% and 90% coverage, and the one-sided rates below \(q_{0.05}\) / above \(q_{0.95}\).
Rows from one seed are spatially correlated, so these are averages, not
independent-sample tests. The true conditional law is a mixture over seeds;
both predictives are its Normal approximation.

Writes ``figure_dir("chi_ngboost", "pooled_benchmark")``.

Usage::

    python pooled_benchmark.py                 # all metrics
    python pooled_benchmark.py --metric PGA_ratio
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
    FACTORS,
    HIER_MAX_ESTIMATORS,
    METRICS,
    NGB_FEATURES,
    TRAIN_SUBSAMPLE_FRAC,
    TRAIN_SUBSAMPLE_SEED,
    VAL_FRAC,
    VAL_SEED,
    add_design_columns,
    load_or_make_split,
    load_ratios,
    log_response,
)
from _shared import WITHIN_PER_SEED_PATH  # noqa: E402
from hierarchy import (  # noqa: E402
    WITHIN_HEAD_EMPIRICAL,
    cell_grid,
    load_model,
    load_seed_table,
    predict_loc_scale,
)
from train_ngboost import _subsample_train, fit_one, normal_nll  # noqa: E402

from config import figure_dir  # noqa: E402

warnings.filterwarnings("ignore")


def _scores(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> dict[str, float]:
    z = (y - mu) / np.maximum(sd, 1e-12)
    z75, z95 = stats.norm.ppf([0.75, 0.95])
    return {
        "crps": float(np.mean(crps_normal(y, mu, sd))),
        "nll": normal_nll(y, mu, sd),
        "cov50": float(np.mean(np.abs(z) <= z75)),
        "cov90": float(np.mean(np.abs(z) <= z95)),
        "below_q05": float(np.mean(z < -z95)),
        "above_q95": float(np.mean(z > z95)),
        "median_sd": float(np.median(sd)),
    }


def two_head_cells(metric: str) -> pd.DataFrame:
    grid = cell_grid(load_seed_table(metric))
    X = grid[NGB_FEATURES].to_numpy(dtype=float)
    mu, s_b = predict_loc_scale(load_model("seed_mean", metric), X)
    m, v = predict_loc_scale(load_model("spread_within", metric), X)
    out = grid[list(FACTORS)].copy()
    out["mu_2h"] = mu
    out["sd_2h"] = np.sqrt(s_b**2 + np.exp(2.0 * m + 2.0 * v**2))
    if metric in WITHIN_HEAD_EMPIRICAL:
        pub = pd.read_csv(WITHIN_PER_SEED_PATH)
        pub = pub[(pub["metric"] == metric) & pub["seed"].isin(train_seeds())]
        s2 = pub.groupby(list(FACTORS), as_index=False)["s_W_sq"].mean()
        out = out.merge(s2, on=list(FACTORS), how="left", validate="one_to_one")
        out["sd_2h_obs"] = np.sqrt(s_b**2 + out["s_W_sq"].to_numpy())
    return out


def train_seeds() -> np.ndarray:
    df = load_seed_table(METRICS[0])
    tr, _ = load_or_make_split(df)
    return np.unique(df["seed"].to_numpy()[tr])


def run(metrics: list[str]) -> None:
    out = figure_dir("chi_ngboost", "pooled_benchmark")
    (out / "models").mkdir(parents=True, exist_ok=True)
    print("loading join_master …", flush=True)
    df = add_design_columns(load_ratios(), include_node_z=False)
    tr, te = load_or_make_split(df)
    groups = df["seed"].to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=VAL_SEED)
    fit_rel, val_rel = next(gss.split(tr, groups=groups[tr]))
    fit_sub = _subsample_train(tr[fit_rel], groups, TRAIN_SUBSAMPLE_FRAC, TRAIN_SUBSAMPLE_SEED)
    val_sub = _subsample_train(tr[val_rel], groups, TRAIN_SUBSAMPLE_FRAC, TRAIN_SUBSAMPLE_SEED + 1)
    X = df[NGB_FEATURES].to_numpy(dtype=float)
    test_keys = df.iloc[te][list(FACTORS)].reset_index(drop=True)
    print(f"fit rows {len(fit_sub):,}, val rows {len(val_sub):,}, test rows {len(te):,}", flush=True)

    res_path = out / "benchmark.csv"
    prev = pd.read_csv(res_path) if res_path.is_file() else pd.DataFrame()
    rows, h_rows, meta = [], [], {}
    for metric in metrics:
        y = log_response(df, metric)
        ok_f, ok_v = np.isfinite(y[fit_sub]), np.isfinite(y[val_sub])
        t0 = time.perf_counter()
        model, n_trees = fit_one(
            X[fit_sub][ok_f], y[fit_sub][ok_f], X[val_sub][ok_v], y[val_sub][ok_v],
            n_estimators=HIER_MAX_ESTIMATORS,
        )
        fit_s = time.perf_counter() - t0
        joblib.dump(model, out / "models" / f"pooled_{metric}.pkl")
        print(f"{metric}: pooled trees={n_trees} in {fit_s:.0f}s", flush=True)
        meta[metric] = {"n_trees": n_trees, "fit_seconds": fit_s}

        y_te = y[te]
        ok = np.isfinite(y_te)
        mu_p, sd_p = predict_loc_scale(model, X[te])
        th = test_keys.merge(two_head_cells(metric), on=list(FACTORS), how="left", validate="many_to_one")
        mu_2, sd_2 = th["mu_2h"].to_numpy(), th["sd_2h"].to_numpy()
        if np.isnan(mu_2).any():
            raise ValueError(f"{metric}: two-head prediction missing for some held-out rows")
        h = test_keys["Height"].to_numpy()
        preds = [("pooled", mu_p, sd_p), ("two_head", mu_2, sd_2)]
        if "sd_2h_obs" in th:
            preds.append(("two_head_obs_within", mu_2, th["sd_2h_obs"].to_numpy()))
        for name, mu, sd in preds:
            rows.append({"metric": metric, "model": name, "n_test": int(ok.sum()), **_scores(y_te[ok], mu[ok], sd[ok])})
            for hv in np.unique(h):
                k = ok & (h == hv)
                h_rows.append({"metric": metric, "model": name, "Height": hv, **_scores(y_te[k], mu[k], sd[k])})
        p, t = rows[-len(preds)], rows[-len(preds) + 1]
        print(
            f"  CRPS pooled {p['crps']:.4f} vs two-head {t['crps']:.4f}; "
            f"cov90 {p['cov90']:.3f} vs {t['cov90']:.3f}",
            flush=True,
        )

    res = pd.DataFrame(rows)
    by_h = pd.DataFrame(h_rows)
    if not prev.empty:
        res = pd.concat([prev[~prev["metric"].isin(metrics)], res], ignore_index=True)
        prev_h = pd.read_csv(out / "benchmark_by_height.csv")
        by_h = pd.concat([prev_h[~prev_h["metric"].isin(metrics)], by_h], ignore_index=True)
    order = {m: i for i, m in enumerate(METRICS)}
    res = res.sort_values(["metric", "model"], key=lambda s: s.map(order) if s.name == "metric" else s)
    by_h = by_h.sort_values(["metric", "Height", "model"], key=lambda s: s.map(order) if s.name == "metric" else s)
    res.to_csv(res_path, index=False)
    by_h.to_csv(out / "benchmark_by_height.csv", index=False)

    wide = res.pivot(index="metric", columns="model", values="crps").reindex([m for m in METRICS if m in set(res["metric"])])
    wide["crps_ratio_two_head_over_pooled"] = wide["two_head"] / wide["pooled"]
    meta_path = out / "meta.json"
    old_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    old_meta.update(meta)
    meta_path.write_text(json.dumps(old_meta, indent=2), encoding="utf-8")
    lines = [
        "# Pooled Normal NGBoost vs two-head composition",
        "",
        r"- Target: \(\log\chi_{ij}\) at every node of the held-out seeds; features: the five z-scored design factors only.",
        rf"- `pooled`: Normal NGBoost on node×seed rows ({TRAIN_SUBSAMPLE_FRAC:.0%} of training rows by seed; "
        f"≤{HIER_MAX_ESTIMATORS} trees, early stopping).",
        r"- `two_head`: \(\mathcal N(\hat\mu,\ \hat\sigma^2_{\mathrm{between}}+\exp(2\hat m+2\hat v^2))\) from the seed-mean and within-spread models.",
        r"- `two_head_obs_within` (f0 only): as `two_head`, with \(\exp(2\hat m+2\hat v^2)\) replaced by the observed "
        r"per-cell mean of \(\sigma^2_{\mathrm{within},j}\) over the training seeds (published bin-picked f0).",
        "- `cov50`/`cov90`: central-interval coverage; `below_q05`/`above_q95`: one-sided rates (nominal 0.05).",
        "- Rows of one seed are spatially correlated: the scores are averages, not independent tests.",
        "",
        "## All heights",
        "",
        res.to_markdown(index=False, floatfmt=".4f"),
        "",
        "CRPS ratio (two-head / pooled; < 1 favours the two-head):",
        "",
        wide.to_markdown(floatfmt=".4f"),
        "",
        "## By height",
        "",
        by_h.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--metric", action="append", choices=METRICS)
    args = p.parse_args()
    run(args.metric or list(METRICS))


if __name__ == "__main__":
    main()
