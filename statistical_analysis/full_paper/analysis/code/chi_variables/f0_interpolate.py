"""Sub-bin location of f0 from the stored transfer-function spectra.

The published f0^N is the argmax of |TF| on a 1000-point log-frequency grid,
inside ±40% of Vs1/(4H), divided by the homogeneous 1D peak on the same grid.
That ratio sits on the grid, so σ_within,j is often exactly zero.

Reads one height folder at a time and, inside it, one design cell (100 seeds)
at a time. The three ``tf_per_sample.npy`` files are about 3 GB each on the
Box drive; opening them together drops the mount.

Writes ``f0_interp_h<H>.npz`` and ``summary.md`` under
``figure_dir("chi_variables", "f0_interp")``.

The default run reads 100 spectra (one seed, first 100 nodes) and fits the
peaks on thread workers. ``--full`` is the whole height, still one cell at a time.

Usage::

    python f0_interpolate.py --height 15
    python f0_interpolate.py --height 15 --n-tf 100 --workers 8
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_FULL = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_FULL))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _shared import load_ratios  # noqa: E402
from config import BOX_ROOT, figure_dir  # noqa: E402

BOX = BOX_ROOT.parent
HEIGHTS = (15.0, 50.0, 100.0)
VS1_LIST = (100.0, 230.0, 360.0)
N_SEEDS = 100
N_NODES = 101
N_FREQ = 1000
N_CELLS = 81  # 3^4; height is the folder
SEARCH_RADIUS = 0.4  # fractional window around Vs1/(4H), matches f_ratio
REQUIRED = ("tf_per_sample.npy",)
# Identical bins leave ~1e-17 of float residue in the SD; same tolerance as SPREAD_ZERO_TOL.
ZERO_TOL = 1e-10


def tf_dir(h: float) -> Path:
    return BOX / f"h={h:.0f}" / "transfer_function_results"


def load_freq(h: float) -> np.ndarray:
    d = tf_dir(h)
    freq_npz = d / "freq.npz"
    if freq_npz.exists():
        freq = np.asarray(np.load(freq_npz)["freq"], dtype=np.float64)
    else:
        freq = np.asarray(np.load(d / "tf_geomean.npz")["freq"], dtype=np.float64)
    if freq.shape != (N_FREQ,):
        raise ValueError(f"{d}: frequency axis has shape {freq.shape}, expected {(N_FREQ,)}")
    return freq


def baseline_peak(h: float, vs1: float) -> float:
    path = BOX / f"h={h:.0f}" / "base_cases" / f"base_case_tf_Vs1{vs1:.0f}.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    base = np.load(path)
    freq = np.asarray(base["freq"], dtype=np.float64)
    amp = np.asarray(base["tf_magnitude"], dtype=np.float64)
    return float(freq[int(np.argmax(amp))])


def check_height(h: float) -> list[str]:
    """Return notes. Raise if the spectra or a 1D baseline are missing."""
    d = tf_dir(h)
    notes = []
    if not d.is_dir():
        raise FileNotFoundError(f"missing height folder {d}")
    for name in REQUIRED:
        path = d / name
        if not path.exists():
            raise FileNotFoundError(path)
    arr = np.load(d / "tf_per_sample.npy", mmap_mode="r")
    if arr.shape != (N_CELLS * N_SEEDS, N_NODES, N_FREQ) or arr.dtype != np.float32:
        raise ValueError(f"{d}/tf_per_sample.npy is {arr.shape} {arr.dtype}")
    if not (d / "freq.npz").exists():
        notes.append(f"h={h:.0f}: freq.npz absent; frequency axis taken from tf_geomean.npz")
    if not (d / "tf_geomean.npz").exists():
        raise FileNotFoundError(d / "tf_geomean.npz")
    if not (d / "peak_extraction.npz").exists():
        notes.append(f"h={h:.0f}: peak_extraction.npz absent; peak is taken from tf_per_sample.npy")
    load_freq(h)
    for vs1 in VS1_LIST:
        baseline_peak(h, vs1)
    return notes


def _at(amp: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.take_along_axis(amp, k[..., None], axis=-1)[..., 0]


def parabola(amp: np.ndarray, freq: np.ndarray, k: np.ndarray, dlog: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return bin frequency, interpolated frequency, and offset in bins."""
    n = amp.shape[-1]
    k = k.astype(np.int64, copy=False)
    y0 = _at(amp, k)
    ym = _at(amp, np.clip(k - 1, 0, n - 1))
    yp = _at(amp, np.clip(k + 1, 0, n - 1))
    denom = ym - 2.0 * y0 + yp
    scale = np.maximum(np.abs(y0), 1e-12)
    ok = (
        (k > 0)
        & (k < n - 1)
        & (y0 >= ym)
        & (y0 >= yp)
        & np.isfinite(denom)
        & (np.abs(denom) > 1e-12 * scale)
    )
    delta = np.zeros(k.shape, dtype=np.float64)
    delta[ok] = 0.5 * (ym[ok] - yp[ok]) / denom[ok]
    np.clip(delta, -0.5, 0.5, out=delta)
    delta[~ok] = 0.0
    f_bin = freq[k]
    f_hat = np.exp(np.log(f_bin) + delta * dlog)
    return f_bin, f_hat, delta


def _windows(freq: np.ndarray, h: float) -> dict[float, np.ndarray]:
    """Frequency-bin index of the ±40% window around Vs1/(4H), one per Vs1."""
    windows = {}
    for vs1 in VS1_LIST:
        f0 = vs1 / (4.0 * h)
        mask = (freq >= f0 * (1.0 - SEARCH_RADIUS)) & (freq <= f0 * (1.0 + SEARCH_RADIUS))
        ii = np.flatnonzero(mask)
        if ii.size < 3:
            raise RuntimeError(f"h={h:g} Vs1={vs1:g}: search window has {ii.size} bins")
        windows[vs1] = ii
    return windows


def process_height(h: float) -> dict[str, np.ndarray | float]:
    """One cell (100 seeds) at a time so only ~80 MB is copied off the memmap."""
    freq = load_freq(h)
    dlog = float(np.median(np.diff(np.log(freq))))
    windows = _windows(freq, h)
    baselines = {vs1: baseline_peak(h, vs1) for vs1 in VS1_LIST}
    tf = np.load(tf_dir(h) / "tf_per_sample.npy", mmap_mode="r")
    n = N_CELLS * N_SEEDS
    f_hz = np.empty((n, N_NODES), dtype=np.float64)
    f_bin = np.empty_like(f_hz)
    delta = np.empty_like(f_hz)
    f_ratio = np.empty_like(f_hz)
    f_ratio_bin = np.empty_like(f_hz)
    cells_per_vs = N_CELLS // len(VS1_LIST)
    for cell in range(N_CELLS):
        sl = slice(cell * N_SEEDS, (cell + 1) * N_SEEDS)
        vs1 = VS1_LIST[cell // cells_per_vs]
        t0 = time.perf_counter()
        block = np.array(tf[sl], dtype=np.float32, copy=True)
        ii = windows[vs1]
        sub = np.where(np.isfinite(block[:, :, ii]), block[:, :, ii], -np.inf)
        k_local = np.argmax(sub, axis=-1)
        k = ii[k_local]
        bad = _at(sub, k_local) == -np.inf
        fb, fh, dlt = parabola(block, freq, k, dlog)
        f1 = baselines[vs1]
        f_bin[sl] = np.where(bad, np.nan, fb)
        f_hz[sl] = np.where(bad, np.nan, fh)
        delta[sl] = np.where(bad, np.nan, dlt)
        f_ratio_bin[sl] = f_bin[sl] / f1
        f_ratio[sl] = f_hz[sl] / f1
        print(
            f"  h={h:.0f} cell {cell + 1}/{N_CELLS} Vs1={vs1:g} "
            f"{block.nbytes / 1e6:.0f} MB in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return {
        "Height": h,
        "f_hz": f_hz,
        "f_hz_bin": f_bin,
        "delta_bins": delta,
        "f_ratio": f_ratio,
        "f_ratio_bin": f_ratio_bin,
        "dlog": dlog,
    }


def published_ratio(h: float) -> np.ndarray:
    """Published f0^N for height *h* as an (8100, 101) array in npz row order."""
    df = load_ratios()
    sub = df[df["Height"] == h].sort_values(["Vs1", "CoV", "rH", "aHV", "seed", "node"])
    return sub["f_ratio"].to_numpy(dtype=np.float64).reshape(N_CELLS * N_SEEDS, N_NODES)


def anchor_height(h: float, out_dir: Path) -> dict[str, float]:
    """Re-centre the parabola on the published peak bin where it differs from the window argmax.

    The published pick is sometimes a lower local maximum nearer the 1D peak; the
    interpolation refines that pick rather than choosing a new peak. Only the
    affected rows are read, one cell at a time.
    """
    path = out_dir / f"f0_interp_h{h:.0f}.npz"
    with np.load(path) as z:
        out = {k: z[k].copy() for k in z.files}
    pub = published_ratio(h)
    diff = ~np.isclose(pub, out["f_ratio_bin"], rtol=1e-9, atol=0.0)
    freq = load_freq(h)
    lf = np.log(freq)
    dlog = float(np.median(np.diff(lf)))
    baselines = {vs1: baseline_peak(h, vs1) for vs1 in VS1_LIST}
    cells_per_vs = N_CELLS // len(VS1_LIST)
    tf = np.load(tf_dir(h) / "tf_per_sample.npy", mmap_mode="r")
    rows = np.flatnonzero(diff.any(axis=1))
    max_grid_err = 0.0
    for cell in np.unique(rows // N_SEEDS):
        r = rows[rows // N_SEEDS == cell]
        vs1 = VS1_LIST[cell // cells_per_vs]
        f1 = baselines[vs1]
        block = np.array(tf[r], dtype=np.float32, copy=True)
        m = diff[r]
        f_pub = pub[r] * f1
        k = np.abs(lf[None, None, :] - np.log(f_pub)[..., None]).argmin(axis=-1)
        max_grid_err = max(max_grid_err, float(np.max(np.abs(lf[k][m] - np.log(f_pub[m])))))
        fb, fh, dlt = parabola(block, freq, k, dlog)
        for key, val in (("f_hz_bin", fb), ("f_hz", fh), ("delta_bins", dlt)):
            cur = out[key][r]
            cur[m] = val[m]
            out[key][r] = cur
        out["f_ratio_bin"][r] = out["f_hz_bin"][r] / f1
        out["f_ratio"][r] = out["f_hz"][r] / f1
    if max_grid_err > 1e-6:
        raise ValueError(f"h={h:.0f}: published f0 is off the frequency grid by {max_grid_err:.2e}")
    still = ~np.isclose(pub, out["f_ratio_bin"], rtol=1e-9, atol=0.0)
    if still.any():
        raise ValueError(f"h={h:.0f}: {int(still.sum())} nodes still differ from the published bin")
    out["anchored"] = diff
    np.savez(path, **out)
    return {
        "Height": h,
        "frac_nodes_anchored": float(diff.mean()),
        "frac_seeds_anchored": float(diff.any(axis=1).mean()),
    }


def _seed_sd(ratio: np.ndarray) -> np.ndarray:
    """Population SD of log(ratio) across nodes. NaN if fewer than 2 finite nodes."""
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(np.isfinite(ratio) & (ratio > 0), np.log(ratio), np.nan)
    n = np.isfinite(y).sum(axis=1)
    mu = np.nanmean(y, axis=1)
    var = np.nanmean((y - mu[:, None]) ** 2, axis=1)
    sd = np.sqrt(var)
    sd[n < 2] = np.nan
    return sd


def _summarize(h: float, out: dict) -> dict[str, float]:
    sd_bin = _seed_sd(out["f_ratio_bin"])
    sd_hat = _seed_sd(out["f_ratio"])
    delta = out["delta_bins"]
    finite = np.isfinite(delta)
    return {
        "Height": h,
        "n_seeds": float(np.isfinite(sd_bin).sum()),
        "frac_zero_bin": float(np.mean(sd_bin[np.isfinite(sd_bin)] < ZERO_TOL)),
        "frac_zero_interp": float(np.mean(sd_hat[np.isfinite(sd_hat)] < ZERO_TOL)),
        "median_s_within_bin": float(np.nanmedian(sd_bin)),
        "median_s_within_interp": float(np.nanmedian(sd_hat)),
        "median_abs_delta_bins": float(np.median(np.abs(delta[finite]))),
        "max_abs_delta_bins": float(np.max(np.abs(delta[finite]))),
        "nan_frac_nodes": float(np.mean(~np.isfinite(out["f_hz"]))),
    }


def _write_summary(out_dir: Path, notes: list[str], rows: list[dict[str, float]]) -> None:
    lines = [
        "# Interpolated f0",
        "",
        "Parabola in log-frequency through the argmax bin of |TF| and its two neighbors.",
        f"Search window: ±{SEARCH_RADIUS:g} of Vs1/(4H). Ratio denominator: homogeneous 1D peak.",
        "One height folder at a time; inside it, one design cell (100 seeds) at a time.",
        "",
        "Completeness:",
        "",
    ]
    lines += [f"- {note}" for note in notes] or [
        "- requested height folders have the spectrum array and the 1D baselines"
    ]
    lines += [
        "",
        "| H (m) | seeds | P(σ_within=0) bin | P(σ_within=0) interp | median σ_within bin | median σ_within interp | median \\|δ\\| (bins) | max \\|δ\\| |",
        "|------:|------:|------------------:|---------------------:|--------------------:|-----------------------:|---------------------:|--------:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['Height']:.0f} | {r['n_seeds']:.0f} | {r['frac_zero_bin']:.4f} | "
            f"{r['frac_zero_interp']:.4f} | {r['median_s_within_bin']:.5f} | "
            f"{r['median_s_within_interp']:.5f} | {r['median_abs_delta_bins']:.4f} | "
            f"{r['max_abs_delta_bins']:.4f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def interp_curve(
    amp: np.ndarray, freq: np.ndarray, ii: np.ndarray, dlog: float, f1: float
) -> tuple[float, float, float, float]:
    """Bin frequency, interpolated frequency, bin offset, and f_ratio for one spectrum."""
    sub = amp[ii]
    finite = np.isfinite(sub)
    if not finite.any():
        return (np.nan, np.nan, np.nan, np.nan)
    k = int(ii[int(np.argmax(np.where(finite, sub, -np.inf)))])
    y0 = float(amp[k])
    delta = 0.0
    if 0 < k < len(freq) - 1:
        ym = float(amp[k - 1])
        yp = float(amp[k + 1])
        denom = ym - 2.0 * y0 + yp
        if (
            y0 >= ym
            and y0 >= yp
            and np.isfinite(denom)
            and abs(denom) > 1e-12 * max(abs(y0), 1e-12)
        ):
            delta = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
    f_bin = float(freq[k])
    f_hat = float(np.exp(np.log(f_bin) + delta * dlog))
    return f_bin, f_hat, delta, f_hat / f1


def subsample(h: float, n_tf: int, workers: int) -> dict[str, np.ndarray | float]:
    """First seed, first ``n_tf`` nodes. One contiguous read, then threaded peak fits.

    Does not allocate the 8100 × 101 result arrays.
    """
    n_tf = min(n_tf, N_NODES)
    vs1 = VS1_LIST[0]
    freq = load_freq(h)
    dlog = float(np.median(np.diff(np.log(freq))))
    ii = _windows(freq, h)[vs1]
    f1 = baseline_peak(h, vs1)
    path = tf_dir(h) / "tf_per_sample.npy"
    tf = np.load(path, mmap_mode="r")
    print(f"reading {n_tf} spectra from {path.name} (seed 0, nodes 0..{n_tf - 1})", flush=True)
    t0 = time.perf_counter()
    block = np.array(tf[0, :n_tf, :], dtype=np.float32, copy=True)
    t_read = time.perf_counter() - t0
    print(f"read {block.nbytes / 1e6:.2f} MB in {t_read:.2f}s", flush=True)

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fitted = list(
            pool.map(
                lambda amp: interp_curve(amp, freq, ii, dlog, f1),
                (block[i] for i in range(n_tf)),
            )
        )
    t_fit = time.perf_counter() - t1
    arr = np.asarray(fitted, dtype=np.float64)
    print(f"fit {n_tf} peaks on {workers} threads in {t_fit:.2f}s", flush=True)
    return {
        "Height": h,
        "node": np.arange(n_tf),
        "f_hz_bin": arr[:, 0],
        "f_hz": arr[:, 1],
        "delta_bins": arr[:, 2],
        "f_ratio": arr[:, 3],
        "f_ratio_bin": arr[:, 0] / f1,
        "t_read": t_read,
        "t_fit": t_fit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Interpolate f0 from stored |TF| spectra.")
    parser.add_argument(
        "--height",
        type=float,
        action="append",
        choices=HEIGHTS,
        help="Height folder (repeatable). Default: 15 only.",
    )
    parser.add_argument(
        "--n-tf",
        type=int,
        default=100,
        help="Number of spectra to read (one seed, first nodes). Default 100. Ignored with --full.",
    )
    parser.add_argument("--workers", type=int, default=8, help="Threads for the peak fits.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Whole height, one design cell at a time. Do not use until the 100-spectrum run is fine.",
    )
    parser.add_argument(
        "--anchor",
        action="store_true",
        help="After --full: re-centre on the published peak bin where it differs from the window argmax.",
    )
    args = parser.parse_args()
    heights = tuple(args.height) if args.height else (HEIGHTS[0],)

    if args.anchor:
        out_dir = figure_dir("chi_variables", "f0_interp")
        for h in heights:
            res = anchor_height(h, out_dir)
            print(
                f"h={h:.0f}: anchored {res['frac_nodes_anchored']:.4f} of nodes "
                f"({res['frac_seeds_anchored']:.4f} of seeds)",
                flush=True,
            )
        return

    notes: list[str] = []
    for h in heights:
        notes.extend(check_height(h))
    for note in notes:
        print("note:", note, flush=True)

    out_dir = figure_dir("chi_variables", "f0_interp")
    if not args.full:
        for h in heights:
            out = subsample(h, args.n_tf, args.workers)
            sd_bin = float(np.std(np.log(out["f_ratio_bin"][np.isfinite(out["f_ratio_bin"])]), ddof=0))
            sd_hat = float(np.std(np.log(out["f_ratio"][np.isfinite(out["f_ratio"])]), ddof=0))
            delta = out["delta_bins"]
            finite = np.isfinite(delta)
            print(
                f"h={h:.0f}: {args.n_tf} spectra, σ_within bin {sd_bin:.5f}, "
                f"interp {sd_hat:.5f}, median |δ|={np.median(np.abs(delta[finite])):.3f} bin",
                flush=True,
            )
            np.savez(
                out_dir / f"f0_interp_subsample_h{h:.0f}.npz",
                node=out["node"],
                f_hz=out["f_hz"],
                f_hz_bin=out["f_hz_bin"],
                delta_bins=out["delta_bins"],
                f_ratio=out["f_ratio"],
                f_ratio_bin=out["f_ratio_bin"],
            )
        print(f"wrote {out_dir}", flush=True)
        return

    rows = []
    for h_done in HEIGHTS:
        if h_done in heights:
            continue
        saved = out_dir / f"f0_interp_h{h_done:.0f}.npz"
        if not saved.exists():
            continue
        with np.load(saved) as z:
            rows.append(_summarize(h_done, {k: z[k] for k in z.files}))
    for h in heights:
        print(f"reading h={h:.0f} one cell at a time …", flush=True)
        out = process_height(h)
        np.savez(
            out_dir / f"f0_interp_h{h:.0f}.npz",
            f_hz=out["f_hz"],
            f_hz_bin=out["f_hz_bin"],
            delta_bins=out["delta_bins"],
            f_ratio=out["f_ratio"],
            f_ratio_bin=out["f_ratio_bin"],
        )
        rows.append(_summarize(h, out))
        _write_summary(out_dir, notes, rows)
        print(
            f"h={h:.0f}: zero-bin seeds {rows[-1]['frac_zero_bin']:.3f} → "
            f"interpolated {rows[-1]['frac_zero_interp']:.3f}, "
            f"median |δ|={rows[-1]['median_abs_delta_bins']:.3f} bin",
            flush=True,
        )
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
