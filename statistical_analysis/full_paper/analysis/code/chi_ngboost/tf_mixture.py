r"""Skewed predictives for one \(\log\chi_{ij}\) of an unseen seed, per design cell.

The Normal predictives of the hierarchy miss one-sidedly for \(|TF|\) (held-out
rate above \(q_{0.95}\) about 0.086, below \(q_{0.05}\) about 0.022), and the
held-out residuals of \(\mu_{\mathrm{seeds},j}\) and \(\log\sigma_{\mathrm{within},j}\)
correlate (\(\rho\approx0.28\)). That correlation does not change the variance
(law of total variance) but skews the predictive. This script asks whether a
skewed per-cell predictive scores better, and whether a "rough seed" regime
explains \(\rho\).

All fits are per design cell on the training seeds of the shared split; every
node of the held-out seeds is scored. Per-cell fits isolate shape: they share
the location information of ``normal_cell``.

- ``normal_cell``      — \(\mathcal N(\bar y,\ \sigma^2_{\mathrm{between}}+\overline{\sigma^2_{\mathrm{within},j}})\).
- ``mixture_regime``   — 2-component diagonal Gaussian mixture on the seed summaries
  \((\mu_{\mathrm{seeds},j},\log\sigma_{\mathrm{within},j})\); "rough" = larger mean
  \(\log\sigma_{\mathrm{within}}\). Node predictive
  \(\sum_k\pi_k\mathcal N(m_{\mu,k},\ v_{\mu,k}+\mathrm{E}_k[\sigma^2_{\mathrm{within}}])\) with the
  responsibility-weighted observed \(\sigma^2_{\mathrm{within},j}\).
- ``mixture_marginal`` — 1-D 2-component Gaussian mixture on the pooled training nodes.
- ``skewnorm``         — skew-normal MLE on the pooled training nodes.
- References: ``ngb_two_head`` and ``ngb_pooled`` (``pooled_benchmark.py``).

CRPS: closed form for Normal mixtures (Grimit et al. 2006); quadrature for the
skew-normal. Coverage and tail rates come from the PIT. Rows of one seed are
spatially correlated, so scores are averages, not independent tests.
``seed_tails.csv`` scores the held-out seeds against the training seeds' own
empirical quantiles (seed bootstrap and a null from splits inside the training
seeds); ``skew_transfer.csv`` checks whether training-seed skew carries over.

Writes ``figure_dir("chi_ngboost", "tf_mixture")`` (``--metric`` other than
``abs_TF_ratio`` writes to a ``<metric>`` subfolder). For ``f_ratio`` the node
target is the sub-bin interpolated peak (``chi_variables/f0_interp``); the
NGBoost references keep their bin-trained seed-mean head (mean shift
\(\le0.04\,\sigma_{\mathrm{between}}\)).
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    FACTORS,
    METRICS,
    N_NODES,
    N_SEEDS,
    NGB_FEATURES,
    add_design_columns,
    load_or_make_split,
    load_ratios,
    log_response,
)

# isort: split
from _shared import F0_WITHIN_INTERP_PATH  # noqa: E402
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
from hierarchy import cell_grid, load_seed_table, predict_loc_scale  # noqa: E402
from pooled_benchmark import two_head_cells  # noqa: E402

warnings.filterwarnings("ignore")
apply_full_paper_style(auto_format=True, frame="open", grid=False)

PER_CELL = ("normal_cell", "mixture_regime", "mixture_marginal", "skewnorm")
REFERENCES = ("ngb_two_head", "ngb_pooled")
N_INIT = 5
CRPS_RATIO_ADOPT = 0.98
N_GRID = 4000
PIT_BINS = 20
N_RESAMPLE = 1000
N_BOOT = 4000
RHO_HIGH = 0.3
EDGE_LOG = 0.005
P_NULL = 0.05
N_SKEW_NULL = 200
KS_GRID = 4000
SEED_RESAMPLE = 0


# --- scoring ------------------------------------------------------------------


def _A(m: np.ndarray, s2: np.ndarray) -> np.ndarray:
    s = np.sqrt(s2)
    z = m / s
    return 2.0 * s * stats.norm.pdf(z) + m * (2.0 * stats.norm.cdf(z) - 1.0)


def crps_mixture(y: np.ndarray, w: np.ndarray, m: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """CRPS of sum_k w_k N(m_k, s2_k) at each y (components shared by all y)."""
    t1 = sum(w[k] * _A(y - m[k], s2[k]) for k in range(len(w)))
    t2 = 0.5 * sum(
        w[k] * w[j] * _A(np.array(m[k] - m[j]), np.array(s2[k] + s2[j]))
        for k in range(len(w))
        for j in range(len(w))
    )
    return t1 - t2


def cdf_mixture(y: np.ndarray, w: np.ndarray, m: np.ndarray, s2: np.ndarray) -> np.ndarray:
    return sum(w[k] * stats.norm.cdf((y - m[k]) / np.sqrt(s2[k])) for k in range(len(w)))


def crps_quadrature(y: np.ndarray, cdf, lo: float, hi: float) -> np.ndarray:
    """CRPS = ∫_{-∞}^{y} F² + ∫_{y}^{∞} (1−F)², trapezoid on a fixed grid."""
    lo, hi = min(lo, float(y.min())), max(hi, float(y.max()))
    x = np.linspace(lo, hi, N_GRID)
    F = cdf(x)
    dx = np.diff(x)
    c_low = np.concatenate([[0.0], np.cumsum(0.5 * (F[1:] ** 2 + F[:-1] ** 2) * dx)])
    G = (1.0 - F) ** 2
    c_up = np.concatenate([[0.0], np.cumsum(0.5 * (G[1:] + G[:-1]) * dx)])
    return np.interp(y, x, c_low) + (c_up[-1] - np.interp(y, x, c_up))


def _summary(crps: np.ndarray, pit: np.ndarray) -> dict[str, float]:
    return {
        "n": int(crps.size),
        "crps": float(np.mean(crps)),
        "cov50": float(np.mean((pit >= 0.25) & (pit <= 0.75))),
        "cov90": float(np.mean((pit >= 0.05) & (pit <= 0.95))),
        "below_q05": float(np.mean(pit < 0.05)),
        "above_q95": float(np.mean(pit > 0.95)),
        "pit_ks": float(stats.kstest(pit, "uniform").statistic),
    }


# --- data ---------------------------------------------------------------------


def _f0_interp_cube(cells: pd.DataFrame, y_bin: np.ndarray) -> np.ndarray:
    """Replace bin-picked \\(\\log f_0^N\\) by the sub-bin interpolated peak, height by height.

    The bin target puts every node of 18% (H = 50 m) and 37% (H = 100 m) of seeds
    in one bin (\\(\\sigma_{\\mathrm{within},j}=0\\)); the interpolated peak is the
    within-seed target of the hierarchy and has no ties.
    """
    out = y_bin.copy()
    f0_dir = F0_WITHIN_INTERP_PATH.parent
    for h in np.unique(cells["Height"]):
        idx = np.flatnonzero(cells["Height"].to_numpy() == h)
        with np.load(f0_dir / f"f0_interp_h{h:.0f}.npz") as z:
            shape = (len(idx), N_SEEDS, N_NODES)
            f_bin, f_hat = z["f_ratio_bin"].reshape(shape), z["f_ratio"].reshape(shape)
        if not np.allclose(np.log(f_bin), y_bin[idx], rtol=0.0, atol=1e-9):
            raise ValueError(f"f0 interp rows at H={h:g} do not align with the published bin target")
        out[idx] = np.log(f_hat)
    return out


def load_cube(metric: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Cells (factor rows), y[cell, seed, node], and the training-seed mask."""
    df = add_design_columns(load_ratios(), include_node_z=False)
    tr, _ = load_or_make_split(df)
    train_seeds = np.unique(df["seed"].to_numpy()[tr])
    df["y"] = log_response(df, metric)
    df = df.sort_values([*FACTORS, "seed", "node"]).reset_index(drop=True)
    cells = df[list(FACTORS)].drop_duplicates().reset_index(drop=True)
    n_cells = len(cells)
    if len(df) != n_cells * N_SEEDS * N_NODES:
        raise ValueError(f"expected {n_cells}×{N_SEEDS}×{N_NODES} rows, got {len(df)}")
    y = df["y"].to_numpy(dtype=float).reshape(n_cells, N_SEEDS, N_NODES)
    if metric == "f_ratio":
        y = _f0_interp_cube(cells, y)
    if not np.isfinite(y).all():
        raise ValueError(f"{metric}: non-finite log values")
    seeds = df["seed"].to_numpy().reshape(n_cells, N_SEEDS, N_NODES)[0, :, 0]
    return cells, y, np.isin(seeds, train_seeds)


# --- per-cell fits ------------------------------------------------------------


def fit_cell(yt: np.ndarray) -> dict:
    """All per-cell predictives from training seeds yt (seeds × nodes)."""
    mu_j = yt.mean(axis=1)
    s2_j = yt.var(axis=1)
    ls_j = 0.5 * np.log(s2_j)
    out: dict = {}

    out["normal_cell"] = (np.array([1.0]), np.array([mu_j.mean()]), np.array([mu_j.var() + s2_j.mean()]))

    Z = np.column_stack([mu_j, ls_j])
    g1 = GaussianMixture(1, covariance_type="diag", random_state=0).fit(Z)
    g2 = GaussianMixture(2, covariance_type="diag", n_init=N_INIT, random_state=0).fit(Z)
    rough = int(np.argmax(g2.means_[:, 1]))
    smooth = 1 - rough
    r = g2.predict_proba(Z)
    e_s2 = (r * s2_j[:, None]).sum(axis=0) / r.sum(axis=0)
    out["mixture_regime"] = (g2.weights_, g2.means_[:, 0], g2.covariances_[:, 0] + e_s2)

    pi = g2.weights_
    mbar = pi @ g2.means_
    dev = g2.means_ - mbar
    cov = (pi[:, None, None] * (dev[:, :, None] * dev[:, None, :])).sum(axis=0) + np.diag(
        pi @ g2.covariances_
    )
    out["regime"] = {
        "pi_rough": float(pi[rough]),
        "sep_mu": float(g2.means_[rough, 0] - g2.means_[smooth, 0]),
        "sep_log_s": float(g2.means_[rough, 1] - g2.means_[smooth, 1]),
        "bic_1": float(g1.bic(Z)),
        "bic_2": float(g2.bic(Z)),
        "rho_implied": float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])),
        "rho_observed": float(np.corrcoef(mu_j, ls_j)[0, 1]),
        "s_within_rough": float(np.sqrt(e_s2[rough])),
        "s_within_smooth": float(np.sqrt(e_s2[smooth])),
    }

    flat = yt.ravel()[:, None]
    gm = GaussianMixture(2, covariance_type="full", n_init=3, random_state=0).fit(flat)
    out["mixture_marginal"] = (gm.weights_, gm.means_[:, 0], gm.covariances_[:, 0, 0])

    a0, loc0, sc0 = stats.skewnorm.fit(flat[:, 0])
    out["skewnorm"] = (a0, loc0, sc0)
    return out


def score_cell(fit: dict, ye: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    y = ye.ravel()
    res = {}
    for name in ("normal_cell", "mixture_regime", "mixture_marginal"):
        w, m, s2 = fit[name]
        res[name] = (crps_mixture(y, w, m, s2), cdf_mixture(y, w, m, s2))
    a, loc, sc = fit["skewnorm"]
    dist = stats.skewnorm(a, loc, sc)
    lo, hi = dist.ppf([1e-7, 1.0 - 1e-7])
    res["skewnorm"] = (crps_quadrature(y, dist.cdf, float(lo), float(hi)), dist.cdf(y))
    return res


def ngb_references(metric: str, cells: pd.DataFrame) -> pd.DataFrame:
    """Per-cell (mu, sd) of the NGBoost two-head and pooled Normals."""
    th = two_head_cells(metric)
    sd_col = "sd_2h_obs" if "sd_2h_obs" in th else "sd_2h"
    th = th[[*FACTORS, "mu_2h", sd_col]].rename(columns={sd_col: "sd_2h_used"})
    grid = cell_grid(load_seed_table(metric))
    pooled = joblib.load(figure_dir("chi_ngboost", "pooled_benchmark", "models") / f"pooled_{metric}.pkl")
    mu_p, sd_p = predict_loc_scale(pooled, grid[NGB_FEATURES].to_numpy(dtype=float))
    pool = grid[list(FACTORS)].assign(mu_pool=mu_p, sd_pool=sd_p)
    return cells.merge(th, on=list(FACTORS), how="left").merge(pool, on=list(FACTORS), how="left")


# --- main ---------------------------------------------------------------------


def run(metric: str) -> None:
    out = figure_dir("chi_ngboost", "tf_mixture") if metric == "abs_TF_ratio" else figure_dir(
        "chi_ngboost", "tf_mixture", metric
    )
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cells, y, train = load_cube(metric)
    refs = ngb_references(metric, cells)
    print(f"{metric}: {len(cells)} cells, {train.sum()} train / {(~train).sum()} test seeds "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    names = (*PER_CELL, *REFERENCES)
    crps = {n: [] for n in names}
    pit = {n: [] for n in names}
    height = []
    comp_rows = []
    for c in range(len(cells)):
        yt, ye = y[c, train], y[c, ~train]
        fit = fit_cell(yt)
        sc = score_cell(fit, ye)
        for n in PER_CELL:
            crps[n].append(sc[n][0])
            pit[n].append(sc[n][1])
        yv = ye.ravel()
        r = refs.iloc[c]
        for n, mu, sd in (("ngb_two_head", r["mu_2h"], r["sd_2h_used"]), ("ngb_pooled", r["mu_pool"], r["sd_pool"])):
            w, m, s2 = np.array([1.0]), np.array([mu]), np.array([sd**2])
            crps[n].append(crps_mixture(yv, w, m, s2))
            pit[n].append(cdf_mixture(yv, w, m, s2))
        height.append(np.full(yv.size, cells.iloc[c]["Height"]))
        w_m, m_m, s2_m = fit["mixture_marginal"]
        comp_rows.append(
            {
                **cells.iloc[c].to_dict(),
                **fit["regime"],
                "skew_a": float(fit["skewnorm"][0]),
                "marginal_w_minor": float(np.min(w_m)),
                "crps_normal_cell": float(np.mean(sc["normal_cell"][0])),
                "crps_mixture_regime": float(np.mean(sc["mixture_regime"][0])),
                "crps_mixture_marginal": float(np.mean(sc["mixture_marginal"][0])),
                "crps_skewnorm": float(np.mean(sc["skewnorm"][0])),
            }
        )
        if (c + 1) % 27 == 0:
            print(f"  {c + 1}/{len(cells)} cells ({time.perf_counter() - t0:.0f}s)", flush=True)

    crps = {n: np.concatenate(v) for n, v in crps.items()}
    pit = {n: np.concatenate(v) for n, v in pit.items()}
    height = np.concatenate(height)

    scores = pd.DataFrame([{"model": n, **_summary(crps[n], pit[n])} for n in names])
    scores["crps_ratio_vs_normal_cell"] = scores["crps"] / float(
        scores.loc[scores["model"] == "normal_cell", "crps"].iloc[0]
    )
    by_h = pd.DataFrame(
        [
            {"Height": h, "model": n, **_summary(crps[n][height == h], pit[n][height == h])}
            for h in np.unique(height)
            for n in names
        ]
    )
    comp = pd.DataFrame(comp_rows)
    comp = attach_rho(metric, comp)
    scores.to_csv(out / "scores.csv", index=False)
    by_h.to_csv(out / "scores_by_height.csv", index=False)
    comp.to_csv(out / "cell_components.csv", index=False)
    np.savez_compressed(out / "pit.npz", **{n: pit[n].astype(np.float32) for n in names}, height=height)

    tails = seed_tails(cells, y, train)
    tails.to_csv(out / "seed_tails.csv", index=False)
    skew = skew_transfer(cells, y, train, pit)
    skew.to_csv(out / "skew_transfer.csv", index=False)
    ks = ks_table(pit, len(cells), int((~train).sum()))
    ks.to_csv(out / "ks_bootstrap.csv", index=False)
    regime = regime_tables(comp)
    plot(metric, pit, comp, out)
    write_summary(metric, scores, by_h, comp, regime, tails, skew, ks, out)
    print(scores.round(4).to_string(index=False))
    print(f"wrote {out} ({time.perf_counter() - t0:.0f}s)", flush=True)


def seed_tails(cells: pd.DataFrame, y: np.ndarray, train: np.ndarray, n_draws: int = N_RESAMPLE) -> pd.DataFrame:
    """Held-out exceedance of the training seeds' own empirical quantiles, by height.

    No per-cell shape can beat the empirical training quantiles. The held-out
    seeds are shared by every cell, so seeds (not nodes or cells) are the
    resampling unit: ``boot_*`` is a seed bootstrap of the held-out rate, and the
    null repeats the split inside the training seeds (blocks of the held-out
    size); ``p_null`` = P(null rate ≥ observed).
    """
    rng = np.random.default_rng(SEED_RESAMPLE)
    tr = np.flatnonzero(train)
    n_te = int((~train).sum())
    height = cells["Height"].to_numpy()
    rows = []
    for h in np.unique(height):
        yc = y[height == h]
        flat = lambda s: yc[:, s].reshape(len(yc), -1)  # noqa: E731
        te = yc[:, ~train]
        q05, q95 = (np.quantile(flat(train), q, axis=1) for q in (0.05, 0.95))
        ex = {"above": (te > q95[:, None, None]).mean(axis=2), "below": (te < q05[:, None, None]).mean(axis=2)}
        null = {"above": [], "below": []}
        for _ in range(n_draws):
            sub = rng.choice(tr, n_te, replace=False)
            rest = np.setdiff1d(tr, sub)
            lo_q, hi_q = (np.quantile(flat(rest), q, axis=1) for q in (0.05, 0.95))
            null["above"].append(float((yc[:, sub] > hi_q[:, None, None]).mean()))
            null["below"].append(float((yc[:, sub] < lo_q[:, None, None]).mean()))
        row = {"Height": h}
        for side in ("above", "below"):
            e, nl = ex[side], np.asarray(null[side])
            boot = np.array([e[:, rng.integers(0, n_te, n_te)].mean() for _ in range(N_BOOT)])
            per_seed = np.sort(e.mean(axis=0))[::-1]
            by_cell = np.sort(e.mean(axis=1))[::-1]
            row |= {
                f"{side}_rate": float(e.mean()),
                f"{side}_boot_lo": float(np.quantile(boot, 0.025)),
                f"{side}_boot_hi": float(np.quantile(boot, 0.975)),
                f"{side}_null_mean": float(nl.mean()),
                f"{side}_null_q95": float(np.quantile(nl, 0.95)),
                f"{side}_p_null": float(np.mean(nl >= e.mean())),
                f"{side}_top3_seed_share": float(per_seed[:3].sum() / per_seed.sum()) if per_seed.sum() > 0 else np.nan,
                f"{side}_top10_cell_share": float(by_cell[:10].sum() / by_cell.sum()) if by_cell.sum() > 0 else np.nan,
            }
        rows.append(row)
    return pd.DataFrame(rows)


def ks_bootstrap(pit: dict, n_cells: int, n_te: int, base: str = "normal_cell") -> pd.DataFrame:
    """Paired seed bootstrap of the PIT KS statistic, all models resampled on the same seeds.

    PIT counts are binned per held-out seed on a ``KS_GRID`` grid (KS error
    ≤ 1/``KS_GRID``); a draw reweights seeds, so every model sees the same draw.
    ``d_*`` is KS(model) − KS(``base``); ``p_better`` is the share of draws in
    which the model's KS is lower than the base's.
    """
    rng = np.random.default_rng(SEED_RESAMPLE)
    edges = np.linspace(0.0, 1.0, KS_GRID + 1)
    names = list(pit)
    counts = np.stack(
        [
            np.stack([np.histogram(p[:, s].ravel(), edges)[0] for s in range(n_te)])
            for p in (pit[n].reshape(n_cells, n_te, -1) for n in names)
        ]
    ).astype(float)

    def ks(c: np.ndarray) -> np.ndarray:
        cdf = np.cumsum(c, axis=-1) / c.sum(axis=-1, keepdims=True)
        prev = np.concatenate([np.zeros(cdf.shape[:-1] + (1,)), cdf[..., :-1]], axis=-1)
        return np.maximum(np.abs(cdf - edges[1:]), np.abs(prev - edges[:-1])).max(axis=-1)

    obs = ks(counts.sum(axis=1))
    draws = np.array(
        [ks(np.einsum("s,msb->mb", np.bincount(rng.integers(0, n_te, n_te), minlength=n_te), counts))
         for _ in range(N_BOOT)]
    )
    i = names.index(base)
    diff = draws - draws[:, [i]]
    return pd.DataFrame(
        {
            "model": names,
            "base": base,
            "pit_ks": obs,
            "ks_lo": np.quantile(draws, 0.025, axis=0),
            "ks_hi": np.quantile(draws, 0.975, axis=0),
            "d_vs_base": obs - obs[i],
            "d_lo": np.quantile(diff, 0.025, axis=0),
            "d_hi": np.quantile(diff, 0.975, axis=0),
            "p_better": (diff < 0).mean(axis=0),
        }
    )


def ks_table(pit: dict, n_cells: int, n_te: int) -> pd.DataFrame:
    """Every model against ``normal_cell``, plus the two NGBoost Normals against each other."""
    pair = ks_bootstrap({n: pit[n] for n in REFERENCES}, n_cells, n_te, base=REFERENCES[0])
    return pd.concat(
        [ks_bootstrap(pit, n_cells, n_te), pair[pair["model"] != REFERENCES[0]]], ignore_index=True
    )


def tail_verdict(tails: pd.DataFrame, n_draws: int = N_RESAMPLE) -> str:
    """Excess / borderline / within seed-sampling variability, per height and tail.

    Borderline when P(null ≥ observed) is within two Monte Carlo SEs of ``P_NULL``.
    """
    se = 2.0 * np.sqrt(P_NULL * (1.0 - P_NULL) / n_draws)
    parts = {"excess": [], "borderline": []}
    for _, r in tails.iterrows():
        for side, q in (("above", "q_{0.95}"), ("below", "q_{0.05}")):
            p = r[f"{side}_p_null"]
            tag = f"{r['Height']:g} m {side} \\({q}\\) (p = {p:.3f})"
            if p < P_NULL - se:
                parts["excess"].append(tag)
            elif p < P_NULL + se:
                parts["borderline"].append(tag)
    if not parts["excess"] and not parts["borderline"]:
        return (
            f"Every height and tail has P(null ≥ observed) ≥ {P_NULL + se:.3f}: the remaining one-sided misses "
            "are within seed-sampling variability of a held-out set of this size."
        )
    out = []
    if parts["excess"]:
        out.append("Excess beyond seed-sampling variability: " + "; ".join(parts["excess"]) + ".")
    if parts["borderline"]:
        out.append(
            f"Borderline (within ±{se:.3f} Monte Carlo error of p = {P_NULL}; not claimed as an effect): "
            + "; ".join(parts["borderline"])
            + "."
        )
    out.append("All other heights and tails are within seed-sampling variability.")
    n_tests = 2 * len(tails)
    out.append(
        f"These are {n_tests} tests per metric; the Bonferroni threshold is {P_NULL / n_tests:.4f}, which "
        + (
            "no tail passes."
            if (tails[["above_p_null", "below_p_null"]] >= P_NULL / n_tests).all().all()
            else "some tails pass."
        )
    )
    return " ".join(out)


def skew_transfer(cells: pd.DataFrame, y: np.ndarray, train: np.ndarray, pit: dict) -> pd.DataFrame:
    """Does the per-cell skewness of the training seeds carry over to the held-out seeds?

    Also splits the lower-tail rate into PIT < 0.01 and the share of nodes at the
    cell's pooled minimum (a pile-up there would be a sharp mode, not skew).
    """
    height = cells["Height"].to_numpy()
    n_te = int((~train).sum())
    tr = np.flatnonzero(train)
    rng = np.random.default_rng(SEED_RESAMPLE)
    rows = []
    for h in np.unique(height):
        idx = np.flatnonzero(height == h)
        sk_tr = np.array([stats.skew(y[c, train].ravel()) for c in idx])
        sk_te = np.array([stats.skew(y[c, ~train].ravel()) for c in idx])
        yb = y[idx][:, tr]
        null = [
            float(np.median(stats.skew(yb[:, rng.choice(len(tr), n_te, replace=False)].reshape(len(idx), -1), axis=1)))
            for _ in range(N_SKEW_NULL)
        ]
        row = {
            "Height": h,
            "skew_train_median": float(np.median(sk_tr)),
            "skew_heldout_median": float(np.median(sk_te)),
            "skew_block_null_lo": float(np.quantile(null, 0.05)),
            "skew_block_null_hi": float(np.quantile(null, 0.95)),
            "skew_spearman": float(stats.spearmanr(sk_tr, sk_te).statistic),
            "skew_sign_agree": float(np.mean(np.sign(sk_tr) == np.sign(sk_te))),
            "share_at_cell_min": float(np.mean([np.mean(y[c] <= y[c].min() + EDGE_LOG) for c in idx])),
        }
        for n in ("normal_cell", "skewnorm"):
            p = pit[n].reshape(len(cells), n_te, -1)[idx]
            lo = (p < 0.05).mean(axis=(1, 2))
            row[f"{n}_pit_below_001"] = float(np.mean(p < 0.01))
            row[f"{n}_below_q05_skew_pos"] = float(lo[sk_tr > 0].mean()) if (sk_tr > 0).any() else np.nan
            row[f"{n}_below_q05_skew_neg"] = float(lo[sk_tr < 0].mean()) if (sk_tr < 0).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def attach_rho(metric: str, comp: pd.DataFrame) -> pd.DataFrame:
    """Held-out residual ρ per cell from ``residual_independence/per_cell.csv``."""
    path = figure_dir("chi_ngboost", "residual_independence") / "per_cell.csv"
    pc = pd.read_csv(path)
    pc = pc[pc["metric"] == metric][["cell", "rho"]]
    grid = cell_grid(load_seed_table(metric))[["cell", *FACTORS]]
    pc = pc.merge(grid, on="cell").drop(columns="cell").rename(columns={"rho": "rho_heldout"})
    return comp.merge(pc, on=list(FACTORS), how="left")


def regime_tables(comp: pd.DataFrame) -> dict:
    comp = comp.assign(
        two_regimes=comp["bic_2"] < comp["bic_1"],
        regime_strength=comp["pi_rough"] * (1 - comp["pi_rough"]) * comp["sep_mu"] * comp["sep_log_s"],
    )
    by_factor = []
    for f in FACTORS:
        g = comp.groupby(f)
        by_factor.append(
            pd.DataFrame(
                {
                    "factor": f,
                    "level": g.size().index,
                    "share_two_regimes": g["two_regimes"].mean().to_numpy(),
                    "pi_rough": g["pi_rough"].median().to_numpy(),
                    "sep_log_s": g["sep_log_s"].median().to_numpy(),
                    "rho_implied": g["rho_implied"].median().to_numpy(),
                    "rho_observed": g["rho_observed"].median().to_numpy(),
                    "rho_heldout": g["rho_heldout"].median().to_numpy(),
                }
            )
        )
    sp = lambda a, b: float(stats.spearmanr(comp[a], comp[b]).statistic)  # noqa: E731
    hi = comp[comp["rho_heldout"] > RHO_HIGH]
    return {
        "high_rho": {
            "n": len(hi),
            "share_rough_higher_mean": float((hi["sep_mu"] > 0).mean()) if len(hi) else np.nan,
            "median_pi_rough": float(hi["pi_rough"].median()) if len(hi) else np.nan,
        },
        "share_two_regimes": float(comp["two_regimes"].mean()),
        "by_factor": pd.concat(by_factor, ignore_index=True),
        "spearman": {
            "pi_rough vs rho_heldout": sp("pi_rough", "rho_heldout"),
            "pi(1-pi)*sep_mu*sep_log_s vs rho_heldout": sp("regime_strength", "rho_heldout"),
            "rho_implied vs rho_observed": sp("rho_implied", "rho_observed"),
            "rho_implied vs rho_heldout": sp("rho_implied", "rho_heldout"),
        },
        "median_rho_implied": float(comp["rho_implied"].median()),
        "median_rho_observed": float(comp["rho_observed"].median()),
        "vs1_h_pi": comp.pivot_table(index="Height", columns="Vs1", values="pi_rough", aggfunc="median"),
        "vs1_h_rho": comp.pivot_table(index="Height", columns="Vs1", values="rho_heldout", aggfunc="median"),
        "vs1_h_rho_implied": comp.pivot_table(
            index="Height", columns="Vs1", values="rho_implied", aggfunc="median"
        ),
    }


def decide(scores: pd.DataFrame) -> tuple[str, str]:
    base = scores.set_index("model").loc["normal_cell"]
    best = None
    for n in ("mixture_regime", "mixture_marginal", "skewnorm"):
        r = scores.set_index("model").loc[n]
        crps_ok = r["crps_ratio_vs_normal_cell"] <= CRPS_RATIO_ADOPT
        tails_ok = abs(r["above_q95"] - 0.05) < abs(base["above_q95"] - 0.05) and abs(
            r["below_q05"] - 0.05
        ) < abs(base["below_q05"] - 0.05)
        if crps_ok and tails_ok and (best is None or r["crps"] < scores.set_index("model").loc[best, "crps"]):
            best = n
    if best is None:
        return "keep_normal", (
            "No skewed predictive lowers CRPS by 2% or more against the per-cell Normal while moving "
            "both one-sided rates toward 0.05. Keep the Normal and report the one-sided misses as a "
            "skewed-predictive limitation (no covariance correction)."
        )
    return best, f"`{best}` meets both criteria and is adopted as the skewed predictive."


def plot(metric: str, pit: dict, comp: pd.DataFrame, out: Path) -> None:
    fig = plt.figure(figsize=figsize(height=4.8))
    outer = fig.add_gridspec(2, 1, hspace=0.45, left=0.08, right=0.97, top=0.9, bottom=0.1)
    top = outer[0].subgridspec(1, 4, wspace=0.35)
    bottom = outer[1].subgridspec(1, 4, wspace=0.6)
    edges = np.linspace(0.0, 1.0, PIT_BINS + 1)
    titles = {
        "normal_cell": "Normal (per cell)",
        "mixture_regime": "Seed-regime mixture",
        "mixture_marginal": "Marginal mixture",
        "skewnorm": "Skew-normal",
    }
    for i, n in enumerate(PER_CELL):
        ax = fig.add_subplot(top[0, i])
        ax.hist(pit[n], bins=edges, density=True, color="0.55", edgecolor="white", linewidth=0.3)
        ax.axhline(1.0, color="k", lw=0.6, ls=":")
        ax.set_ylim(0.0, 2.0)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(titles[n], fontsize=LABEL_FONTSIZE, pad=3)
        ax.set_xlabel("PIT", fontsize=LABEL_FONTSIZE)
        if i == 0:
            ax.set_ylabel("Density", fontsize=LABEL_FONTSIZE)
        ax.tick_params(labelsize=TICK_LABELSIZE)
        add_panel_label(ax, i)
    grids = (
        ("pi_rough", r"$\pi_{\mathrm{rough}}$", "viridis", (0, 1)),
        ("rho_implied", r"$\rho$ implied", "RdBu_r", (-0.6, 0.6)),
        ("rho_heldout", r"$\rho$ held-out", "RdBu_r", (-0.6, 0.6)),
    )
    for i, (col, lab, cmap, lim) in enumerate(grids):
        ax = fig.add_subplot(bottom[0, i])
        pv = comp.pivot_table(index="Height", columns="Vs1", values=col, aggfunc="median")
        ax.imshow(pv.to_numpy(), cmap=cmap, vmin=lim[0], vmax=lim[1], origin="lower", aspect="auto")
        for (a, b), v in np.ndenumerate(pv.to_numpy()):
            t = (v - lim[0]) / (lim[1] - lim[0])
            dark = t < 0.45 if cmap == "viridis" else abs(t - 0.5) > 0.38
            ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=TICK_LABELSIZE - 0.5,
                    color="white" if dark else "black")
        ax.set_xticks(range(pv.shape[1]), [f"{v:g}" for v in pv.columns])
        ax.set_yticks(range(pv.shape[0]), [f"{v:g}" for v in pv.index])
        ax.set_xlabel(r"$V_{s1}$ (m/s)", fontsize=LABEL_FONTSIZE)
        if i == 0:
            ax.set_ylabel(r"$H$ (m)", fontsize=LABEL_FONTSIZE)
        ax.tick_params(labelsize=TICK_LABELSIZE)
        ax.set_title(lab, fontsize=LABEL_FONTSIZE, pad=3, loc="left")
        add_panel_label(ax, 4 + i, y=1.16)
    ax = fig.add_subplot(bottom[0, 3])
    ax.scatter(comp["rho_implied"], comp["rho_heldout"], s=4, color="0.35", linewidths=0)
    ax.plot([-0.6, 0.8], [-0.6, 0.8], color="k", lw=0.6, ls=":")
    ax.set_xlabel(r"$\rho$ implied", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(r"$\rho$ held-out", fontsize=LABEL_FONTSIZE)
    ax.tick_params(labelsize=TICK_LABELSIZE)
    add_panel_label(ax, 7, y=1.16)
    fig.suptitle(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE, y=0.985)
    save_figure(fig, "tf_mixture", out_dir=out)
    plt.close(fig)


def write_summary(metric, scores, by_h, comp, regime, tails, skew, ks, out: Path) -> None:
    verdict, text = decide(scores)
    sp = "\n".join(f"- {k}: {v:+.3f}" for k, v in regime["spearman"].items())
    tail_text = tail_verdict(tails)
    ranked = scores.sort_values("pit_ks")
    separated = ks[(ks["model"] != ks["base"]) & ((ks["d_hi"] < 0) | (ks["d_lo"] > 0))]
    calib_text = (
        f"Lowest PIT KS: `{ranked.iloc[0]['model']}` ({ranked.iloc[0]['pit_ks']:.3f}); `normal_cell` "
        f"{scores.set_index('model').loc['normal_cell', 'pit_ks']:.3f}. "
        + (
            "No KS difference is separated from seed-sampling variability (every paired seed-bootstrap "
            "95% interval includes 0), so the predictives are comparably calibrated."
            if separated.empty
            else "KS differences separated from seed-sampling variability: "
            + "; ".join(f"`{r.model}` vs `{r.base}` {r.d_vs_base:+.3f}" for r in separated.itertuples())
            + "."
        )
        + " The verdict compares the per-cell Normal with the skewed alternatives only."
    )
    lines = [
        f"# Skewed per-cell predictives for {metric}",
        "",
        "## Definitions",
        "",
        r"- Target: \(\log\chi_{ij}\) at every node of the shared held-out seeds; fits per cell on training seeds.",
        r"- `normal_cell`: \(\mathcal N(\bar y,\ \sigma^2_{\mathrm{between}}+\overline{\sigma^2_{\mathrm{within},j}})\).",
        r"- `mixture_regime`: 2-component diagonal GMM on \((\mu_{\mathrm{seeds},j},\log\sigma_{\mathrm{within},j})\); "
        r"node predictive \(\sum_k\pi_k\mathcal N(m_{\mu,k},v_{\mu,k}+\mathrm{E}_k[\sigma^2_{\mathrm{within}}])\) "
        "with the responsibility-weighted observed within variance.",
        "- `mixture_marginal`: 1-D 2-component GMM on the pooled training nodes; `skewnorm`: skew-normal MLE.",
        "- `ngb_two_head` / `ngb_pooled`: the NGBoost Normals of `pooled_benchmark.py` (references).",
        "- `cov50`/`cov90`, `below_q05`/`above_q95` from the PIT; rows of one seed are correlated.",
        rf"- Decision rule: adopt a skewed predictive only if CRPS / `normal_cell` ≤ {CRPS_RATIO_ADOPT} "
        "and both one-sided rates move toward 0.05.",
        "",
        "## Scores (all heights)",
        "",
        scores.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"**Verdict:** {text}",
        "",
        calib_text,
        "",
        f"Paired seed bootstrap of PIT KS ({N_BOOT} draws; `d_*` = KS(model) − KS(base); `p_better` = share "
        "of draws with lower KS than the base). KS is a maximum, so its bootstrap distribution sits above "
        "the observed value; read the intervals for width, not centre.",
        "",
        ks.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Scores by height",
        "",
        by_h.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Held-out seeds against the training seeds' own quantiles",
        "",
        "Exceedance of each cell's empirical training-node \\(q_{0.05}\\)/\\(q_{0.95}\\) by the held-out nodes "
        "(no per-cell predictive can do better). The held-out seeds are shared by all cells, so the seed is "
        f"the resampling unit. `boot_*`: 95% seed-bootstrap interval ({N_BOOT} draws); `null_*`: the same rate "
        f"over {N_RESAMPLE} random held-out-size blocks of training seeds; `p_null` = P(null ≥ observed); "
        "`top3_seed_share`: share carried by the 3 worst held-out seeds; `top10_cell_share`: by the 10 worst cells.",
        "",
        tails.set_index("Height").T.to_markdown(floatfmt=".3f"),
        "",
        tail_text,
        "",
        "## Skew transfer from training to held-out seeds",
        "",
        "Per-cell sample skewness of the pooled nodes (median over cells); `skew_block_null_*`: 5–95% band of "
        f"that median for random held-out-size blocks of training seeds ({N_SKEW_NULL} draws); "
        "`share_at_cell_min`: nodes within "
        f"{EDGE_LOG} (log) of the cell minimum (a pile-up would be a sharp mode, not skew); "
        "`*_pit_below_001`: PIT < 0.01; `*_below_q05_skew_pos/neg`: lower-tail rate in cells whose training "
        "skew is positive / negative.",
        "",
        skew.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Regime check",
        "",
        f"- Cells where BIC prefers two regimes on the seed summaries: {regime['share_two_regimes']:.2f}.",
        f"- Median ρ implied by the regimes {regime['median_rho_implied']:+.3f}; observed (training seeds) "
        f"{regime['median_rho_observed']:+.3f}.",
        "- Spearman over cells:",
        sp,
        "",
        "Reading: the rough-regime weight alone "
        + ("tracks" if regime["spearman"]["pi_rough vs rho_heldout"] > 0.3 else "does not track")
        + " the held-out ρ; the regime strength \\(\\pi(1-\\pi)\\,\\Delta\\mu\\,\\Delta\\log\\sigma\\) "
        + ("does" if regime["spearman"]["pi(1-pi)*sep_mu*sep_log_s vs rho_heldout"] > 0.3 else "does not")
        + f". In the {regime['high_rho']['n']} cells with held-out ρ > {RHO_HIGH}, the rough regime has the "
        f"higher mean in {regime['high_rho']['share_rough_higher_mean']:.0%} of cells, with median weight "
        f"{regime['high_rho']['median_pi_rough']:.2f}.",
        "",
        r"By factor level (medians over cells; `rho_heldout` from `residual_independence`):",
        "",
        regime["by_factor"].to_markdown(index=False, floatfmt=".3f"),
        "",
        r"\(\pi_{\mathrm{rough}}\), median over cells (rows H, columns Vs1):",
        "",
        regime["vs1_h_pi"].to_markdown(floatfmt=".2f"),
        "",
        r"Held-out \(\rho\), median (rows H, columns Vs1):",
        "",
        regime["vs1_h_rho"].to_markdown(floatfmt=".2f"),
        "",
        r"Regime-implied \(\rho\), median (rows H, columns Vs1):",
        "",
        regime["vs1_h_rho_implied"].to_markdown(floatfmt=".2f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "verdict.txt").write_text(f"{verdict}\n{text}\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--metric", choices=METRICS, default="abs_TF_ratio")
    args = p.parse_args()
    run(args.metric)


if __name__ == "__main__":
    main()
