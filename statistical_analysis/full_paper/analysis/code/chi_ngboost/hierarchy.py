"""Hierarchical NGBoost: log χ_ij = μ(θ) + δB_j + δW_ij for one 200 m footprint.

Two Normal NGBoost models on the five design factors θ, both fitted on one row
per (cell, seed):

- ``seed_mean``     — target μ_seeds,j = mean of log χ over the N_nodes nodes of
  seed j. Location head μ(θ); scale head σ_between(θ).
- ``spread_within`` — target log σ_within,j (SD of log χ over the nodes of seed j,
  ddof = 0). Location head m(θ) = E[log σ_within,j]; scale head v(θ).

Three attribution heads, all on the scale of log χ (every results figure has
these three panels):

- ``mu``            — location head of the seed-mean model
- ``sigma_between`` — scale head of the seed-mean model
- ``sigma_within``  — RMS within-seed SD, sqrt(E[σ²_within,j]) = exp(m + v²)

The two dispersions are standard deviations, so they enter
σ² = σ²_within + σ²_between directly. exp(m) alone drops the scale head v and
underestimates σ_within.

f0 is picked on a 1000-point log grid (0.1–10 Hz, Δ log f = 0.0046), so the
bin-picked σ_within,j is exactly zero when all nodes pick the same bin. The f0
within-seed target uses the parabolic sub-bin peak instead
(``chi_variables/f0_interpolate.py``, ``f0_within_target.py``); μ_seeds,j stays
the published bin value. At H = 50 and 100 m that spread is below one bin and
method-dependent, and log σ_within,j is bimodal, so the f0 within model gives the
location head and the ceiling only; the f0 σ_within head is the observed per-cell
RMS (``WITHIN_HEAD_EMPIRICAL``).
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_CODE = Path(__file__).resolve().parent.parent
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

from _shared import (  # noqa: E402
    FACTORS,
    NGB_FEATURES,
    SPREAD_ZERO_TOL,
    add_design_columns,
    load_or_make_split,
    load_within_per_seed,
)
from config import figure_dir  # noqa: E402

HEADS = ("mu", "sigma_between", "sigma_within")
HEAD_LABELS = {
    "mu": r"$\mu$ (site average)",
    "sigma_between": r"$\sigma_{\mathrm{between}}$ (between seeds)",
    "sigma_within": r"$\sigma_{\mathrm{within}}$ (within seed)",
}
HEAD_SHORT = {
    "mu": r"$\mu$",
    "sigma_between": r"$\sigma_{\mathrm{between}}$",
    "sigma_within": r"$\sigma_{\mathrm{within}}$",
}
HEAD_SOURCE = {
    "mu": ("seed_mean", "loc"),
    "sigma_between": ("seed_mean", "scale"),
    "sigma_within": ("spread_within", "rms"),
}
SPREAD_WITHIN_METRICS_EXCLUDED: tuple[str, ...] = ()
# Within model fitted (location head, ceiling), but log σ_within,j is bimodal at
# H = 50 and 100 m (sub-bin seeds vs. seeds with a peak switch), so the Normal's
# exp(2m + 2v²) overstates E[σ²_within] up to ~80×. The σ_within head and the
# composition use the observed per-cell RMS instead (design cells only; SHAP,
# ALE and Friedman H evaluate only factor-level combinations of the full grid).
WITHIN_HEAD_EMPIRICAL: tuple[str, ...] = ("f_ratio",)
CELL_SUMMARY_PATH = figure_dir("chi_variables", "central_variability") / "cell_summary.csv"
F0_LOG_STEP = float(np.log(100.0) / 999.0)


def seed_mean_dir(*parts: str) -> Path:
    return figure_dir("chi_ngboost", "seed_mean", *parts)


def seed_mean_model_path(metric: str) -> Path:
    return seed_mean_dir("models") / f"ngboost_{metric}.pkl"


def spread_within_model_path(metric: str) -> Path:
    return figure_dir("chi_ngboost", "spread", "within", "models") / f"spread_{metric}.pkl"


def head_available(head: str, metric: str) -> bool:
    return not (head == "sigma_within" and metric in SPREAD_WITHIN_METRICS_EXCLUDED)


@lru_cache(maxsize=None)
def _observed_rms_lookup(metric: str) -> dict[tuple[float, ...], float]:
    grid = cell_grid(load_seed_table(metric))
    cs = pd.read_csv(CELL_SUMMARY_PATH)
    cs = cs[cs["metric"] == metric][[*FACTORS, "s_W_bar"]]
    grid = grid.merge(cs, on=list(FACTORS), how="left", validate="one_to_one")
    return {
        tuple(np.round(r, 9)): float(s)
        for r, s in zip(grid[NGB_FEATURES].to_numpy(float), grid["s_W_bar"])
    }


def observed_rms_within(metric: str, X: np.ndarray) -> np.ndarray:
    """Observed σ_within = sqrt(E[σ²_within,j]) of the cell at each design point of *X*.

    From ``cell_summary.csv`` (``s_W_bar`` over all seeds), i.e. the published
    log χ, so σ² = σ²_within + σ²_between holds exactly. Only defined at design cells.
    """
    key = _observed_rms_lookup(metric)
    try:
        return np.array([key[tuple(np.round(r, 9))] for r in np.asarray(X, dtype=float)])
    except KeyError as exc:
        raise ValueError(f"{metric}: observed σ_within is only defined at the design cells") from exc


def observed_s2_within(metric: str, X: np.ndarray) -> np.ndarray:
    return observed_rms_within(metric, X) ** 2


def load_seed_table(metric: str) -> pd.DataFrame:
    """One row per (cell, seed): μ_j, s_W, ln s_W, zero flag, design columns, holdout group."""
    raw = load_within_per_seed(metric)
    df = add_design_columns(raw, include_node_z=False)
    s = df["s_W"].to_numpy(dtype=float)
    df["zero"] = s < SPREAD_ZERO_TOL
    with np.errstate(divide="ignore", invalid="ignore"):
        df["Z_W"] = np.where(df["zero"], np.nan, np.log(s))
    df["group"] = df["seed"].to_numpy()
    return df


def seed_split(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Held-out seeds shared with every other model."""
    return load_or_make_split(df)


def cell_grid(df: pd.DataFrame) -> pd.DataFrame:
    """One row per design cell (243), z-scored as in training."""
    return (
        df.drop_duplicates("cell")[["cell", *FACTORS, *NGB_FEATURES]]
        .sort_values("cell")
        .reset_index(drop=True)
    )


def load_model(source: str, metric: str):
    path = (
        seed_mean_model_path(metric) if source == "seed_mean" else spread_within_model_path(metric)
    )
    if not path.is_file():
        script = "train_seed_mean.py" if source == "seed_mean" else "train_spread.py"
        raise FileNotFoundError(f"Missing model {path}. Run chi_ngboost/{script} first.")
    return joblib.load(path)


def predict_loc_scale(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dist = model.pred_dist(np.asarray(X, dtype=float))
    loc = np.asarray(dist.loc, dtype=float).ravel()
    scale = np.maximum(np.asarray(dist.scale, dtype=float).ravel(), 1e-12)
    return loc, scale


def head_predictor(head: str, metric: str):
    """X → head values (μ, σ_between, or σ_within), all on the scale of log χ."""
    if head == "sigma_within" and metric in WITHIN_HEAD_EMPIRICAL:
        return lambda X: observed_rms_within(metric, X)
    source, part = HEAD_SOURCE[head]
    model = load_model(source, metric)

    def predict(X):
        loc, scale = predict_loc_scale(model, X)
        if part == "scale":
            return scale
        if part == "rms":
            return np.exp(loc + scale**2)
        return loc

    return predict


def implied_variances(metric: str, X: np.ndarray) -> dict[str, np.ndarray]:
    """σ²_between, σ²_within = exp(2m + 2v²) and their sum σ² implied by the two models.

    For WITHIN_HEAD_EMPIRICAL metrics σ²_within is the observed cell value.
    """
    _, sig_mu = predict_loc_scale(load_model("seed_mean", metric), X)
    out = {"sigma2_mu": sig_mu**2}
    if metric in WITHIN_HEAD_EMPIRICAL:
        out["s2_W_bar"] = observed_s2_within(metric, X)
    elif metric in SPREAD_WITHIN_METRICS_EXCLUDED:
        out["s2_W_bar"] = np.full(len(X), np.nan)
    else:
        m, v = predict_loc_scale(load_model("spread_within", metric), X)
        out["s2_W_bar"] = np.exp(2.0 * m + 2.0 * v**2)
    out["sigma2_total"] = out["sigma2_mu"] + out["s2_W_bar"]
    return out
