"""Spatial estimators for log χ and for surface-motion coherency.

Within-seed autocorrelation, one seed
    Demean the node series, then the biased autocorrelation

        ρ(k) = Σ_i y_i y_{i+k} / Σ_i y_i²

    The divisor is the full sum of squares, not the sum over the N−k overlapping
    pairs, so the factor N/(N−k) is not applied. A cell estimate is the
    equal-weight mean of those per-seed curves. Seeds with fewer than eight
    finite nodes are skipped.

Between-seed correlation
    For Y of shape (nodes, seeds), let Z be Y minus its seed mean at each node.
    C = Z Zᵀ / N_seeds and ρ_ik = C_ik / (s_i s_k), with s_i = sqrt(C_ii).
    ρ̄(h) is the mean of ρ_ik over pairs separated by h.

Differential amplification
    D = Y_i − Y_{i+h} over pairs and seeds. Report the sample standard
    deviation of D and ½ mean(D²). The standard deviation is not a semivariogram:
    a nonzero spatial mean makes E[D] nonzero, and the semivariogram is ½ E[D²]
    only after that mean is removed.

Ensemble coherency
    Average the cross-spectrum over seeds, Hamming-smooth, then |γ|. The caller
    supplies every seed it has. This module does not cap the seed count and
    does not index a factorial archive.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal.windows import hamming

_MIN_FINITE = 8


def biased_acf(y: np.ndarray, n_lags: int) -> np.ndarray | None:
    """Biased ACF of one demeaned series, lags 1..n_lags.

    Returns None when fewer than eight nodes are finite or the series has no
    variance. Pairwise products skip a lag step when either node is missing.
    The divisor stays the sum of squares of the finite, demeaned nodes.
    """
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(y)
    if int(finite.sum()) < _MIN_FINITE:
        return None
    demeaned = np.where(finite, y - np.nanmean(y), 0.0)
    sum_sq = float(np.dot(demeaned, demeaned))
    if sum_sq <= 0.0:
        return None
    rho = np.full(n_lags, np.nan)
    for k in range(1, n_lags + 1):
        both = finite[:-k] & finite[k:]
        if not np.any(both):
            continue
        rho[k - 1] = float(np.dot(demeaned[:-k][both], demeaned[k:][both]) / sum_sq)
    return rho


def mean_biased_acf(Y: np.ndarray, n_lags: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Equal-weight mean of per-seed biased ACFs.

    Parameters
    ----------
    Y : (n_nodes, n_seeds)
    n_lags : number of lags, in node steps

    Returns
    -------
    rho : (n_lags,) mean across seeds that produced a curve
    n_pairs : (n_lags,) overlapping finite pairs, summed across used seeds
    n_seeds_used : how many seeds entered the mean
    """
    Y = np.asarray(Y, dtype=float)
    curves: list[np.ndarray] = []
    n_pairs = np.zeros(n_lags, dtype=float)
    for j in range(Y.shape[1]):
        y = Y[:, j]
        rho = biased_acf(y, n_lags)
        if rho is None:
            continue
        curves.append(rho)
        finite = np.isfinite(y)
        for k in range(1, n_lags + 1):
            n_pairs[k - 1] += float(np.count_nonzero(finite[:-k] & finite[k:]))
    if not curves:
        return np.full(n_lags, np.nan), n_pairs, 0
    stacked = np.vstack(curves)
    with np.errstate(all="ignore"):
        rho_mean = np.nanmean(stacked, axis=0)
    return rho_mean, n_pairs, len(curves)


def between_seed_correlation(
    Y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return C, ρ, node means, and s = sqrt(diag C) for one cell.

    Y is (n_nodes, n_seeds). When every entry is finite, C = Z Zᵀ / N_seeds.
    Otherwise each pair uses the seeds that are finite at both nodes, and the
    divisor is that pair's count (still ddof 0).
    """
    Y = np.asarray(Y, dtype=float)
    n_nodes, n_seeds = Y.shape
    nu = np.nanmean(Y, axis=1)
    Z = Y - nu[:, np.newaxis]
    if np.all(np.isfinite(Y)):
        C = (Z @ Z.T) / float(n_seeds)
    else:
        C = np.full((n_nodes, n_nodes), np.nan)
        for i in range(n_nodes):
            mi = np.isfinite(Z[i])
            for k in range(i, n_nodes):
                both = mi & np.isfinite(Z[k])
                n_ok = int(both.sum())
                if n_ok < 2:
                    continue
                c = float(np.mean(Z[i, both] * Z[k, both]))
                C[i, k] = c
                C[k, i] = c
    s = np.sqrt(np.clip(np.diag(C), 0.0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        den = np.outer(s, s)
        rho = np.where(den > 0, C / den, np.nan)
    np.fill_diagonal(rho, 1.0)
    return C, rho, nu, s


def lag_mean_rho_cells(Y: np.ndarray, w: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Between-seed ρ̄ at node lags, for every cell.

    Y is (n_cells, n_nodes, n_seeds). w is a seed weight of length n_seeds
    (ones for the point estimate, bootstrap counts otherwise). Returns
    (n_cells, n_lags). The mean at lag L is the mean of the L-th diagonal of ρ.
    """
    Y = np.asarray(Y, dtype=float)
    w = np.asarray(w, dtype=float)
    lags = np.asarray(lags, dtype=int)
    n_cells, n_nodes, _ = Y.shape
    n = float(w.sum())
    if n <= 0:
        raise ValueError("seed weights must sum to a positive number")
    mean = (Y * w).sum(axis=2, keepdims=True) / n
    D = Y - mean
    C = np.einsum("kis,kjs,s->kij", D, D, w, optimize=True) / n
    s = np.sqrt(np.clip(np.einsum("kii->ki", C), 1e-30, None))
    R = C / (s[:, :, None] * s[:, None, :])
    out = np.empty((n_cells, len(lags)), dtype=float)
    for j, lag in enumerate(lags):
        step = int(lag)
        if step <= 0 or step >= n_nodes:
            out[:, j] = np.nan
            continue
        out[:, j] = np.einsum("kii->k", R[:, :-step, step:]) / float(n_nodes - step)
    return out


def differential_pairs(Y: np.ndarray, lag_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample SD of D and ½ mean(D²) at one node lag.

    Y is (n_cells, n_nodes, n_seeds). Both reductions pool pairs and seeds
    inside each cell. Returns two arrays of length n_cells.
    """
    if lag_nodes <= 0 or lag_nodes >= Y.shape[1]:
        raise ValueError("lag_nodes must be a positive step shorter than the array")
    D = Y[:, :-lag_nodes, :] - Y[:, lag_nodes:, :]
    flat = D.reshape(D.shape[0], -1)
    sd = flat.std(axis=1, ddof=1)
    half_ms = 0.5 * np.mean(flat**2, axis=1)
    return sd, half_ms


def h95_crossing(
    rho_of_h,
    search_max_m: float,
    level: float = 0.05,
    fit_max_m: float = 100.0,
) -> tuple[float, bool]:
    """First h where rho_of_h(h) drops to ``level``, and whether it exceeds the fit window.

    For an oscillating kernel, pass the envelope without the cosine, not ρ
    itself. The first negative lobe is then not reported as a decay length.
    """
    hs = np.linspace(0.0, search_max_m, 4001)
    try:
        rh = np.asarray(rho_of_h(hs), dtype=float)
    except Exception:
        return np.nan, True
    below = np.flatnonzero(np.isfinite(rh) & (rh <= level))
    if below.size == 0:
        return float(search_max_m), True
    h = float(hs[int(below[0])])
    return h, bool(h > fit_max_m)


def ensemble_coherency(
    Xs: np.ndarray,
    lags: np.ndarray,
    smooth: int = 11,
) -> np.ndarray:
    """Seed-mean cross-spectrum, then Hamming smooth, then |γ|.

    Xs is (n_seeds, n_freq, n_nodes) complex. Returns atanh|γ| averaged over
    pairs at each lag, shape (n_lags, n_freq). Every seed in Xs is used.
    """
    Xs = np.asarray(Xs)
    lags = np.asarray(lags, dtype=int)
    window = hamming(int(smooth))
    window = window / window.sum()

    def _smooth(x: np.ndarray) -> np.ndarray:
        return convolve1d(x, window, axis=0, mode="nearest")

    S = _smooth((np.abs(Xs) ** 2).mean(axis=0))
    z = np.empty((len(lags), Xs.shape[1]), dtype=float)
    for li, lag in enumerate(lags):
        step = int(lag)
        C = (Xs[:, :, :-step] * np.conj(Xs[:, :, step:])).mean(axis=0)
        Cs = _smooth(np.real(C)) + 1j * _smooth(np.imag(C))
        denom = np.sqrt(np.clip(S[:, :-step] * S[:, step:], 1e-300, None))
        g = np.abs(Cs) / denom
        z[li] = np.arctanh(np.clip(g, 0.0, 0.999)).mean(axis=1)
    return z
