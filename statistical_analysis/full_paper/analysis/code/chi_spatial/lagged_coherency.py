"""Coherency of surface acceleration from the raw time histories (Paper 2).

Per run (``h=<H>/results/run_<index>.h5``; channels 101–201 = surface row of
101 nodes at 2 m, channels 0–100 = row 2 m above the model base) the Fourier
transform of the tapered surface record gives, for each node pair at
separation \\(\\xi\\),

\\[ \\gamma_{ik}(f) = \\frac{\\bar S_{ik}(f)}{\\sqrt{\\bar S_{ii}(f)\\,\\bar S_{kk}(f)}} \\]

with spectra smoothed by an ``M_SMOOTH``-point Hamming window. Two estimators:

- **per-record lagged coherency**: \\(\\bar S\\) smoothed over frequency within one
  record; for a deterministic transient through a linear model it is ≈ 1 by
  construction and is reported only for comparison with recorded-motion practice;
- **ensemble coherency** (main result): \\(\\bar S\\) averaged over the seeds and
  smoothed, i.e. the coherency of the random wave field.

\\(|\\gamma|\\) is averaged over pairs in \\(\\tanh^{-1}\\) space and back-transformed.
The zero-coherence floor of each estimator (independent white noise, same
length, smoothing and number of seeds) is reported.

The input is a vertically incident plane wave identical in every run, so there
is no wave-passage, source, or path incoherence: the loss of coherency here is
caused only by the heterogeneous soil (scattering), and is an upper bound on
the coherency of recorded motions with the same soil. Results are restricted to
the band where the base-row amplitude spectrum is at least ``BAND_FRAC`` of its
peak.

Cells: the 3 × 3 Vs1 × Height grid at CoV = 0.2, rH = 30 m, aHV = 10, plus
CoV ∈ {0.1, 0.3} and rH ∈ {10, 50} m at the centre cell; seeds 1..``N_SEEDS``.

Writes ``figure_dir("chi_spatial", "lagged_coherency")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import convolve1d
from scipy.signal.windows import hamming, tukey

_FULL = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_FULL))

from config import (  # noqa: E402
    BOX_ROOT,
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    figure_dir,
    save_figure,
)

apply_full_paper_style(auto_format=False, frame="open", grid=False)

RAW_ROOT = BOX_ROOT.parent
VS1 = [100.0, 230.0, 360.0]
COV = [0.1, 0.2, 0.3]
RH = [10.0, 30.0, 50.0]
AHV = [1.0, 10.0, 50.0]
CENTER = {"Vs1": 230.0, "Height": 50.0, "CoV": 0.2, "rH": 30.0, "aHV": 10.0}
N_SEEDS = 40
N_NODES = 101
DX_M = 2.0
LAGS = np.array([5, 10, 25, 50])
M_SMOOTH = 11
TAPER = 0.05
BAND_FRAC = 0.05
N_JOBS = 8


def cells() -> list[dict]:
    out = [{**CENTER, "Vs1": v, "Height": h} for h in (15.0, 50.0, 100.0) for v in VS1]
    out += [{**CENTER, "CoV": c} for c in (0.1, 0.3)]
    out += [{**CENTER, "rH": r} for r in (10.0, 50.0)]
    return out


def run_index(cell: dict, seed: int) -> int:
    i = VS1.index(cell["Vs1"])
    i = i * 3 + COV.index(cell["CoV"])
    i = i * 3 + RH.index(cell["rH"])
    i = i * 3 + AHV.index(cell["aHV"])
    return i * 100 + seed - 1


def run_path(cell: dict, seed: int) -> Path:
    return RAW_ROOT / f"h={cell['Height']:.0f}" / "results" / f"run_{run_index(cell, seed)}.h5"


def _smooth(x: np.ndarray) -> np.ndarray:
    w = hamming(M_SMOOTH)
    return convolve1d(x, w / w.sum(), axis=0, mode="nearest")


def spectra(acc: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    n_t = acc.shape[0]
    n_fft = int(2 ** np.ceil(np.log2(n_t)))
    X = np.fft.rfft(acc * tukey(n_t, TAPER)[:, None], n=n_fft, axis=0)
    return np.fft.rfftfreq(n_fft, dt), X


def ensemble_coherency(Xs: np.ndarray) -> np.ndarray:
    """atanh|γ| averaged over pairs per lag, with spectra averaged over seeds: (n_lags, n_f).

    Xs: (n_seeds, n_f, n_nodes) complex. The seed average replaces the frequency
    average, so a deterministic transient no longer gives |γ| ≡ 1.
    """
    S = _smooth((np.abs(Xs) ** 2).mean(axis=0))
    z = np.empty((len(LAGS), Xs.shape[1]))
    for li, L in enumerate(LAGS):
        C = (Xs[:, :, :-L] * np.conj(Xs[:, :, L:])).mean(axis=0)
        Cs = _smooth(C.real) + 1j * _smooth(C.imag)
        g = np.abs(Cs) / np.sqrt(np.clip(S[:, :-L] * S[:, L:], 1e-300, None))
        z[li] = np.arctanh(np.clip(g, 0.0, 0.999)).mean(axis=1)
    return z


def coherency(acc: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frequencies, mean atanh|γ| per lag (n_lags, n_f), mean Re γ per lag."""
    f, X = spectra(acc, dt)
    S = _smooth(np.abs(X) ** 2)
    z = np.empty((len(LAGS), len(f)))
    re = np.empty_like(z)
    for li, L in enumerate(LAGS):
        C = X[:, :-L] * np.conj(X[:, L:])
        Cs = _smooth(C.real) + 1j * _smooth(C.imag)
        g = Cs / np.sqrt(np.clip(S[:, :-L] * S[:, L:], 1e-300, None))
        z[li] = np.arctanh(np.clip(np.abs(g), 0.0, 0.999)).mean(axis=1)
        re[li] = g.real.mean(axis=1)
    return f, z, re


def one_run(cell: dict, seed: int):
    import hdf5plugin  # noqa: F401  (workers need the blosc2 filter registered)

    with h5py.File(run_path(cell, seed), "r") as fh:
        p = fh["params"].attrs
        if not (
            np.isclose(p["Vs1"], cell["Vs1"])
            and np.isclose(p["CoV"], cell["CoV"])
            and np.isclose(p["rH"], cell["rH"])
            and int(p["seed"]) == seed
        ):
            raise ValueError(f"index mapping mismatch for {cell}, seed {seed}")
        data = fh["recorders/accel/data"][:].astype(float)
        dt = float(fh["grid"].attrs["dt"])
    f, z, re = coherency(data[:, N_NODES:], dt)
    X = spectra(data[:, N_NODES:], dt)[1].astype(np.complex64)
    base = np.abs(
        np.fft.rfft(data[:, :N_NODES].mean(axis=1), n=int(2 ** np.ceil(np.log2(len(data)))))
    )
    return f, z, re, base, dt, len(data), X


def noise_floor(n_t: int, dt: float, n_rep: int = 20) -> tuple[float, float]:
    """|γ| of independent white noise: per-record (lagged) and N_SEEDS-ensemble estimators."""
    rng = np.random.default_rng(0)
    zs = [coherency(rng.standard_normal((n_t, N_NODES)), dt)[1].mean(axis=0) for _ in range(n_rep)]
    Xs = np.stack([spectra(rng.standard_normal((n_t, N_NODES)), dt)[1] for _ in range(N_SEEDS)])
    return float(np.tanh(np.mean(zs))), float(np.tanh(ensemble_coherency(Xs).mean()))


def main() -> None:
    out = figure_dir("chi_spatial", "lagged_coherency")
    rows, band_rows = [], []
    floors = {}
    for cell in cells():
        tag = ", ".join(f"{k}={v:g}" for k, v in cell.items())
        print(f"coherency {tag} …", flush=True)
        res = Parallel(n_jobs=N_JOBS)(delayed(one_run)(cell, s) for s in range(1, N_SEEDS + 1))
        f = res[0][0]
        z = np.mean([r[1] for r in res], axis=0)
        re = np.mean([r[2] for r in res], axis=0)
        base = np.mean([r[3] for r in res], axis=0)
        n_t, dt = res[0][5], res[0][4]
        z_ens = ensemble_coherency(np.stack([r[6] for r in res]).astype(np.complex128))
        if (n_t, dt) not in floors:
            floors[(n_t, dt)] = noise_floor(n_t, dt)
        floor_lag, floor_ens = floors[(n_t, dt)]
        band = (base >= BAND_FRAC * base.max()) & (f > 0)
        fb = f[band]
        for li, L in enumerate(LAGS):
            gam = np.tanh(z[li, band])
            gam_e = np.tanh(z_ens[li, band])
            for fi, fv in enumerate(fb):
                rows.append(
                    {
                        **cell,
                        "xi_m": L * DX_M,
                        "f_hz": float(fv),
                        "lagged_coherency": float(gam[fi]),
                        "ensemble_coherency": float(gam_e[fi]),
                        "real_coherency": float(re[li, band][fi]),
                    }
                )
            below = fb[gam_e < 0.5]
            band_rows.append(
                {
                    **cell,
                    "xi_m": L * DX_M,
                    "f_lo_hz": float(fb.min()),
                    "f_hi_hz": float(fb.max()),
                    "band_mean_lagged": float(np.tanh(z[li, band].mean())),
                    "band_mean_ensemble": float(np.tanh(z_ens[li, band].mean())),
                    "min_ensemble": float(gam_e.min()),
                    "f_at_min_ensemble_hz": float(fb[gam_e.argmin()]),
                    "f_half_ensemble_hz": float(below.min()) if below.size else np.nan,
                    "floor_lagged": floor_lag,
                    "floor_ensemble": floor_ens,
                    "n_seeds": N_SEEDS,
                }
            )
    curves = pd.DataFrame(rows)
    summ = pd.DataFrame(band_rows)
    curves.to_csv(out / "lagged_coherency_curves.csv", index=False)
    summ.to_csv(out / "lagged_coherency_summary.csv", index=False)
    plot(curves, summ, out)
    lines = [
        "# Lagged coherency of surface acceleration (raw time histories)",
        "",
        f"Seeds 1–{N_SEEDS}; {M_SMOOTH}-point Hamming smoothing; Tukey taper {TAPER}; band where the "
        f"base-row spectrum ≥ {BAND_FRAC:.0%} of its peak. Vertically incident plane wave, identical "
        "input in all runs: coherency loss is from soil heterogeneity only.",
        "",
        "- `band_mean_lagged`: per-record lagged coherency (frequency smoothing only), tanh of the "
        "band-averaged atanh|γ|. For a deterministic transient through a linear model this is ≈ 1 "
        "by construction (|γ| only drops where the inter-station phase changes within the smoothing "
        "window), so it does not measure scattering incoherence here.",
        f"- `band_mean_ensemble`, `min_ensemble`: ensemble coherency (cross-spectra averaged over the "
        f"{N_SEEDS} seeds and smoothed); the incoherence caused by the random soil. "
        "`f_half_ensemble_hz`: lowest in-band frequency with ensemble |γ| < 0.5.",
        "- `floor_*`: |γ| of independent white noise with the same estimator (zero-coherence level).",
        "",
        summ.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(summ.round(3).to_string())
    print(f"Wrote {out}")


def plot(curves: pd.DataFrame, summ: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=figsize(height=1.9), sharey=True)
    floor = float(summ["floor_ensemble"].iloc[0])
    is_c = np.logical_and.reduce([np.isclose(curves[k], v) for k, v in CENTER.items()])
    c = curves[is_c]
    cmap = plt.get_cmap("viridis")
    for i, xi in enumerate(sorted(c["xi_m"].unique())):
        g = c[c["xi_m"] == xi]
        axes[0].plot(
            g["f_hz"], g["ensemble_coherency"], color=cmap(i / 3.5), lw=0.9, label=f"{xi:.0f} m"
        )
    g = c[np.isclose(c["xi_m"], 100.0)]
    axes[0].plot(
        g["f_hz"], g["lagged_coherency"], color="0.4", lw=0.6, ls="--", label="per-record, 100 m"
    )
    axes[0].set_title("centre cell", fontsize=LABEL_FONTSIZE)
    axes[0].legend(
        fontsize=TICK_LABELSIZE, frameon=False, title=r"$\xi$", title_fontsize=TICK_LABELSIZE
    )
    vs_col = {100.0: "#4C72B0", 230.0: "#DD8452", 360.0: "#55A868"}
    for k, H in enumerate((15.0, 50.0, 100.0)):
        ax = axes[k + 1]
        for v, col in vs_col.items():
            g = curves[
                (curves["Height"] == H)
                & (curves["Vs1"] == v)
                & np.isclose(curves["CoV"], 0.2)
                & np.isclose(curves["rH"], 30.0)
                & np.isclose(curves["xi_m"], 50.0)
            ]
            ax.plot(
                g["f_hz"], g["ensemble_coherency"], color=col, lw=0.9, label=f"$V_{{s1}}$={v:.0f}"
            )
        ax.set_title(rf"$H$ = {H:.0f} m, $\xi$ = 50 m", fontsize=LABEL_FONTSIZE)
    axes[-1].legend(fontsize=TICK_LABELSIZE, frameon=False)
    for i, ax in enumerate(axes):
        ax.axhline(floor, color="0.5", lw=0.6, ls=":")
        ax.set_xlabel("$f$ (Hz)", fontsize=LABEL_FONTSIZE)
        ax.set_ylim(0, 1.02)
        ax.tick_params(labelsize=TICK_LABELSIZE)
        add_panel_label(ax, i)
    axes[0].set_ylabel(r"ensemble coherency $|\gamma|$", fontsize=LABEL_FONTSIZE)
    fig.tight_layout(pad=0.35)
    save_figure(fig, "lagged_coherency", out_dir=out)
    plt.close(fig)


if __name__ == "__main__":
    main()
