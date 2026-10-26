"""Leave-cell-out validation of the two hierarchical NGBoost models.

Seed holdout keeps every design cell in training, so a cell-mean lookup table
already reaches the ceiling. The tree model earns its place only if it
generalises to unseen factor combinations. Here the 243 cells are split into
5 folds; each fold is predicted by a model fit on the other 4 (early stopping
on 20% of the training cells).

Models (same targets and learner as the seed-holdout fits):

- seed mean: target \\(\\mu_{\\mathrm{seeds},j}\\); heads \\(\\mu\\) (loc) and
  \\(\\log\\sigma_{\\mathrm{between}}\\) (log scale).
- within-seed spread: target \\(\\log\\sigma_{\\mathrm{within},j}\\); heads \\(m\\) (loc)
  and \\(\\log v\\) (log scale). f0 skipped.

Scores on the held-out cells (pooled over folds):

- cell-level \\(R^2\\) of each head against its empirical cell value
  (cell mean of the target; log SD of the target, ddof=0);
- additive main-effects OLS on one-hot factor levels, fit on the training
  cells' empirical values, as the no-interaction baseline;
- row-level CRPS, PIT KS, PI90 coverage and one-sided tail rates;
- seed-holdout contrast: cell-level \\(R^2\\) of the seed-holdout model and of
  the training-seed lookup table against the held-out-seed cell means.

Writes ``figure_dir("chi_ngboost", "leave_cell_out")``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_crps_pit import crps_normal  # noqa: E402
from common import (  # noqa: E402
    FACTORS,
    HIER_MAX_ESTIMATORS,
    METRICS,
    NGB_FEATURES,
    VAL_FRAC,
    VAL_SEED,
    r2_score,
)
from config import figure_dir  # noqa: E402
from hierarchy import (  # noqa: E402
    SPREAD_WITHIN_METRICS_EXCLUDED,
    load_model,
    load_seed_table,
    seed_split,
)
from tail_rates import tail_rates  # noqa: E402
from train_ngboost import fit_one, pi_coverage, predict_params  # noqa: E402

warnings.filterwarnings("ignore")

N_FOLDS = 5
FOLD_SEED = 0
MODELS = {
    "seed_mean": {"target": "mu_j", "loc_head": "mu", "scale_head": "log_sigma_mu"},
    "spread_within": {"target": "Z_W", "loc_head": "log_sigma_W", "scale_head": "log_v"},
}


def cell_folds(cells: np.ndarray) -> dict[int, int]:
    rng = np.random.default_rng(FOLD_SEED)
    perm = rng.permutation(np.sort(np.unique(cells)))
    return {int(c): int(i % N_FOLDS) for i, c in enumerate(perm)}


def empirical_cells(df: pd.DataFrame, ycol: str) -> pd.DataFrame:
    g = df.groupby("cell")[ycol]
    out = pd.DataFrame({"loc_emp": g.mean(), "logscale_emp": np.log(g.std(ddof=0))})
    first = df.drop_duplicates("cell").set_index("cell")
    return out.join(first[list(FACTORS) + list(NGB_FEATURES)])


def additive_ols(train: pd.DataFrame, test: pd.DataFrame, col: str) -> np.ndarray:
    Xtr = pd.get_dummies(train[list(FACTORS)].astype(str), drop_first=True)
    Xte = pd.get_dummies(test[list(FACTORS)].astype(str), drop_first=True).reindex(
        columns=Xtr.columns, fill_value=0
    )
    ok = np.isfinite(train[col].to_numpy())
    reg = LinearRegression().fit(Xtr.to_numpy(float)[ok], train[col].to_numpy()[ok])
    return reg.predict(Xte.to_numpy(float))


def _fit_fold(model_name: str, metric: str, fold: int) -> dict:
    spec = MODELS[model_name]
    df = load_seed_table(metric)
    ycol = spec["target"]
    folds = cell_folds(df["cell"].to_numpy())
    fold_of = df["cell"].map(folds).to_numpy()
    tr = np.flatnonzero(fold_of != fold)
    te = np.flatnonzero(fold_of == fold)
    cells_tr = df["cell"].to_numpy()[tr]
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=VAL_SEED)
    fit_rel, val_rel = next(gss.split(tr, groups=cells_tr))
    X = df[NGB_FEATURES].to_numpy(float)
    y = df[ycol].to_numpy(float)
    model, n_trees = fit_one(
        X[tr[fit_rel]],
        y[tr[fit_rel]],
        X[tr[val_rel]],
        y[tr[val_rel]],
        n_estimators=HIER_MAX_ESTIMATORS,
    )
    mu, sigma = predict_params(model, X[te])
    rows = df.iloc[te][["cell", *FACTORS, "seed"]].copy()
    rows["fold"], rows["y"], rows["mu"], rows["sigma"] = fold, y[te], mu, sigma
    rows["metric"], rows["model"], rows["n_trees"] = metric, model_name, n_trees
    return {"rows": rows}


def _r2(obs: np.ndarray, pred: np.ndarray) -> float:
    ok = np.isfinite(obs) & np.isfinite(pred)
    return r2_score(obs[ok], pred[ok])


def seed_holdout_contrast(model_name: str, metric: str) -> dict:
    """Cell-level R² against held-out-seed cell means: seed-holdout model vs lookup table."""
    spec = MODELS[model_name]
    df = load_seed_table(metric)
    tr, te = seed_split(df)
    ycol = spec["target"]
    model = load_model(model_name, metric)
    test_cells = df.iloc[te].groupby("cell")[ycol].mean()
    train_cells = df.iloc[tr].groupby("cell")[ycol].mean()
    first = df.drop_duplicates("cell").set_index("cell").loc[test_cells.index]
    mu, _ = predict_params(model, first[NGB_FEATURES].to_numpy(float))
    obs = test_cells.to_numpy()
    return {
        "seedholdout_loc_r2_cell_ngb": _r2(obs, mu),
        "seedholdout_loc_r2_cell_lookup": _r2(obs, train_cells.loc[test_cells.index].to_numpy()),
    }


def summarise(rows: pd.DataFrame, model_name: str, metric: str) -> dict:
    spec = MODELS[model_name]
    df = load_seed_table(metric)
    emp = empirical_cells(df, spec["target"])
    folds = cell_folds(df["cell"].to_numpy())
    emp["fold"] = emp.index.map(folds)

    pred_cell = rows.groupby("cell").agg(loc_pred=("mu", "first"), sigma_pred=("sigma", "first"))
    emp = emp.join(pred_cell)
    emp["logscale_pred"] = np.log(emp["sigma_pred"])
    for col in ("loc_emp", "logscale_emp"):
        emp[f"{col}_ols"] = np.nan
        for f in range(N_FOLDS):
            m_te = emp["fold"] == f
            emp.loc[m_te, f"{col}_ols"] = additive_ols(emp.loc[~m_te], emp.loc[m_te], col)

    y, mu, sigma = rows["y"].to_numpy(), rows["mu"].to_numpy(), rows["sigma"].to_numpy()
    pit = stats.norm.cdf((y - mu) / np.maximum(sigma, 1e-12))
    out = {
        "model": model_name,
        "metric": metric,
        "loc_head": spec["loc_head"],
        "scale_head": spec["scale_head"],
        "n_trees_median": float(rows.groupby("fold")["n_trees"].first().median()),
        "loc_r2_cell_ngb": _r2(emp["loc_emp"].to_numpy(), emp["loc_pred"].to_numpy()),
        "loc_r2_cell_ols": _r2(emp["loc_emp"].to_numpy(), emp["loc_emp_ols"].to_numpy()),
        "logscale_r2_cell_ngb": _r2(
            emp["logscale_emp"].to_numpy(), emp["logscale_pred"].to_numpy()
        ),
        "logscale_r2_cell_ols": _r2(
            emp["logscale_emp"].to_numpy(), emp["logscale_emp_ols"].to_numpy()
        ),
        "row_r2": r2_score(y, mu),
        "crps": float(np.mean(crps_normal(y, mu, sigma))),
        "pit_ks": float(stats.kstest(pit, "uniform").statistic),
        "pi90_coverage": pi_coverage(y, mu, sigma, alpha=0.10),
        **tail_rates(y, mu, sigma),
    }
    out.update(seed_holdout_contrast(model_name, metric))
    return out


def jobs() -> list[tuple[str, str, int]]:
    out = []
    for metric in METRICS:
        for model_name in MODELS:
            if model_name == "spread_within" and metric in SPREAD_WITHIN_METRICS_EXCLUDED:
                continue
            out.extend((model_name, metric, f) for f in range(N_FOLDS))
    return out


def main() -> None:
    out_dir = figure_dir("chi_ngboost", "leave_cell_out")
    job_list = jobs()
    print(f"{len(job_list)} fold fits")
    res = Parallel(n_jobs=8, verbose=5)(delayed(_fit_fold)(*j) for j in job_list)
    rows = pd.concat([r["rows"] for r in res], ignore_index=True)
    rows.to_csv(out_dir / "lco_predictions.csv", index=False)

    summary = []
    for (model_name, metric), g in rows.groupby(["model", "metric"], sort=False):
        summary.append(summarise(g, model_name, metric))
    tab = pd.DataFrame(summary)
    tab.to_csv(out_dir / "leave_cell_out.csv", index=False)

    show = tab[
        [
            "model",
            "metric",
            "loc_r2_cell_ngb",
            "loc_r2_cell_ols",
            "logscale_r2_cell_ngb",
            "logscale_r2_cell_ols",
            "seedholdout_loc_r2_cell_ngb",
            "seedholdout_loc_r2_cell_lookup",
            "pi90_coverage",
            "frac_below_q05",
            "frac_above_q95",
            "pit_ks",
        ]
    ]
    lines = [
        "# Leave-cell-out validation",
        "",
        "## Definitions",
        "",
        f"- {N_FOLDS} folds of design cells (random, seed {FOLD_SEED}); each fold predicted "
        "by NGBoost fit on the other cells, early stopping on 20% of the training cells.",
        r"- `loc_r2_cell_*`: \(R^2\) of the predicted location against the empirical cell "
        r"mean of the target over all 100 seeds (seed mean: \(\mu\) head; spread: "
        r"\(m\) head, the mean of \(\log\sigma_{\mathrm{within},j}\)).",
        r"- `logscale_r2_cell_*`: \(R^2\) of the predicted log scale against the log empirical "
        r"SD of the target (seed mean: \(\log\sigma_{\mathrm{between}}\) head; spread: \(\log v\)).",
        "- `*_ols`: additive main-effects OLS on one-hot factor levels, fit on the training "
        "cells' empirical values (no interactions).",
        "- `seedholdout_*`: the seed-holdout model and the training-seed lookup table, scored "
        "against held-out-seed cell means. The lookup table needs every cell in training; "
        "it has no leave-cell-out counterpart.",
        "- Row-level PI90 coverage and one-sided tail rates pool all held-out cells and seeds.",
        "",
        "## Results",
        "",
        show.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(show.to_string())
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
