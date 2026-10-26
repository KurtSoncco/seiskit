"""Supplemental figure for the midpoint-window peak picker (Appendix 2).

Panel (a) is one design point at the center node: every seed drawn with a low
alpha, the homogeneous 1D baseline, and the three geometric-midpoint windows.
Filled markers are the stored picks (the maximum of |TF| in each window).
Open markers are the other local peaks those windows test and do not take.

Panel (b) is where that window maximum sits inside its window, on a
log-frequency scale from the left edge (0) to the right edge (1), for every
node and seed of the same design point.

Window rule from the campaign manifest (``window_policy=midpoint``,
``midpoint_edge_rule=geometric_midpoint_extrap_upper_clip``): interior edges
are the geometric means of neighbouring 1D modal frequencies
:math:`f_n=(2n+1)V_{s1}/(4H)`. The outer edges reflect the first and last
interval in log frequency, and the upper edge is clipped to the frequency grid.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (  # noqa: E402
    BOX_ROOT,
    TICK_LABELSIZE,
    TOL_BRIGHT,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    figure_dir,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)

# Mid-grid cell whose three windows sit inside the 0.1–10 Hz grid.
H = 50.0
VS1 = 230.0
COV = 0.2
RH = 30.0
AHV = 10.0
CENTER_NODE = 50
# Translucency of the center-node seed curves. Low enough that a stack of
# 100 traces still shows where the crests pile up.
SEED_ALPHA = 0.12
N_SEEDS = 100
N_NODES = 101
N_MODES = 3

VS1_LIST = (100.0, 230.0, 360.0)
COV_LIST = (0.1, 0.2, 0.3)
RH_LIST = (10.0, 30.0, 50.0)
AHV_LIST = (1.0, 10.0, 50.0)

MODE_COLORS = (TOL_BRIGHT["blue"], TOL_BRIGHT["red"], TOL_BRIGHT["green"])
CURVE_COLOR = "#332288"
COLOR_1D = "#000000"

BOX = BOX_ROOT.parent
OUT = figure_dir("appendix_im")


def cell_start(vs1: float, cov: float, rh: float, ahv: float) -> int:
    """First sample of a factorial cell (order Vs1, CoV, rH, aHV, seed)."""
    i = VS1_LIST.index(vs1)
    j = COV_LIST.index(cov)
    k = RH_LIST.index(rh)
    m = AHV_LIST.index(ahv)
    return (((i * len(COV_LIST) + j) * len(RH_LIST) + k) * len(AHV_LIST) + m) * N_SEEDS


def modal_frequencies(vs1: float, height: float, n_modes: int = N_MODES) -> np.ndarray:
    """1D quarter-wave frequencies of a uniform layer, modes 0..n_modes-1."""
    f0 = vs1 / (4.0 * height)
    return f0 * (2.0 * np.arange(n_modes) + 1.0)


def midpoint_edges(fn: np.ndarray, f_max: float) -> np.ndarray:
    """Window edges, length ``n_modes + 1``, for the midpoint policy."""
    mids = np.sqrt(fn[:-1] * fn[1:])
    lo = fn[0] ** 2 / mids[0]
    hi = min(float(fn[-1] ** 2 / mids[-1]), float(f_max))
    return np.concatenate([[lo], mids, [hi]])


def window_masks(freq: np.ndarray, edges: np.ndarray) -> list[np.ndarray]:
    """Half-open windows; the last window includes its upper edge."""
    masks = []
    for mode in range(len(edges) - 1):
        if mode < len(edges) - 2:
            masks.append((freq >= edges[mode]) & (freq < edges[mode + 1]))
        else:
            masks.append((freq >= edges[mode]) & (freq <= edges[mode + 1]))
    return masks


def local_peak_index(amp: np.ndarray, prominence: float) -> np.ndarray:
    idx, _ = find_peaks(amp, prominence=prominence)
    return idx


def count_peaks_by_mode(
    spectra: np.ndarray,
    freq: np.ndarray,
    edges: np.ndarray,
    prominence: float,
) -> np.ndarray:
    """``spectra`` is (n, n_freq). Returns (n, n_modes) local-peak counts."""
    masks = window_masks(freq, edges)
    counts = np.zeros((spectra.shape[0], len(masks)), dtype=np.int16)
    for i, amp in enumerate(spectra):
        idx = local_peak_index(amp, prominence)
        if idx.size == 0:
            continue
        for mode, mask in enumerate(masks):
            counts[i, mode] = np.count_nonzero(mask[idx])
    return counts


def _load_example() -> dict:
    peak_path = BOX_ROOT / "peak_analysis" / "heights" / f"h={H:.0f}" / "peak_extraction.npz"
    with np.load(peak_path, allow_pickle=True) as z:
        freq = np.asarray(z["freq"], dtype=np.float64)
        prominence = float(z["min_prominence"])
        fn_table = np.asarray(z["fn"], dtype=np.float64)
        f_picked = np.asarray(z["f_n_r"], dtype=np.float64)
        vs1 = np.asarray(z["vs1"])
        cov = np.asarray(z["cov"])
        rh = np.asarray(z["rh"])
        ahv = np.asarray(z["ahv"])
        seed = np.asarray(z["seed"])

    fn = modal_frequencies(VS1, H)
    edges = midpoint_edges(fn, freq[-1])
    i0 = cell_start(VS1, COV, RH, AHV)
    cell_rows = np.arange(i0, i0 + N_SEEDS)
    same_cell = (
        np.allclose(vs1[cell_rows], VS1)
        and np.allclose(cov[cell_rows], COV)
        and np.allclose(rh[cell_rows], RH)
        and np.allclose(ahv[cell_rows], AHV)
    )
    if not same_cell or not np.array_equal(seed[cell_rows], np.arange(1, N_SEEDS + 1)):
        raise RuntimeError("Extraction rows in the cell are not seeds 1..100 in order")
    if not np.allclose(fn_table[cell_rows], fn):
        raise RuntimeError("1D frequencies disagree with the extraction table")

    tf_path = BOX / f"h={H:.0f}" / "transfer_function_results" / "tf_per_sample.npy"
    tf_all = np.load(tf_path, mmap_mode="r")
    cell = np.asarray(tf_all[i0 : i0 + N_SEEDS], dtype=np.float64)
    center_seeds = cell[:, CENTER_NODE, :]

    base = np.load(BOX / f"h={H:.0f}" / "base_cases" / f"base_case_tf_Vs1{VS1:.0f}.npz")
    freq_1d = np.asarray(base["freq"], dtype=np.float64)
    tf_1d = np.asarray(base["tf_magnitude"], dtype=np.float64)

    f_catalog = f_picked[i0 : i0 + N_SEEDS, CENTER_NODE, :]
    # Drawn picks are the window maxima. A few catalog rows differ where the
    # raw maximum sits on a shoulder rather than on the local peak that was stored.
    f_hat = np.empty((N_SEEDS, N_MODES), dtype=np.float64)
    a_hat = np.empty((N_SEEDS, N_MODES), dtype=np.float64)
    n_differ = np.zeros(N_MODES, dtype=int)
    for mode, mask in enumerate(window_masks(freq, edges)):
        sl = center_seeds[:, mask]
        j = np.argmax(sl, axis=1)
        f_hat[:, mode] = freq[mask][j]
        a_hat[:, mode] = sl[np.arange(N_SEEDS), j]
        n_differ[mode] = int(np.count_nonzero(~np.isclose(f_hat[:, mode], f_catalog[:, mode])))

    flat = cell.reshape(-1, freq.size)
    counts = count_peaks_by_mode(flat, freq, edges, prominence)
    return {
        "freq": freq,
        "center_seeds": center_seeds,
        "flat": flat,
        "freq_1d": freq_1d,
        "tf_1d": tf_1d,
        "fn": fn,
        "edges": edges,
        "prominence": prominence,
        "f_hat": f_hat,
        "a_hat": a_hat,
        "n_differ": n_differ,
        "counts": counts,
    }


def _window_position(picked: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Log-frequency place of each pick between the window edges. 0 is the left edge."""
    position = np.empty_like(picked)
    for mode in range(picked.shape[1]):
        lo, hi = edges[mode], edges[mode + 1]
        position[:, mode] = np.log(picked[:, mode] / lo) / np.log(hi / lo)
    return position


def _style_boxplot(ax, picked: np.ndarray, edges: np.ndarray, fn: np.ndarray) -> None:
    position = _window_position(picked, edges)
    series = [position[:, mode] for mode in range(N_MODES)]
    boxes = ax.boxplot(
        series,
        positions=np.arange(N_MODES),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={"color": "black", "linewidth": 1.0},
        whiskerprops={"color": "0.15", "linewidth": 0.8},
        capprops={"color": "0.15", "linewidth": 0.8},
        boxprops={"linewidth": 0.6},
    )
    for patch, color in zip(boxes["boxes"], MODE_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("0.15")
    one_d = _window_position(fn.reshape(1, -1), edges).ravel()
    ax.scatter(
        np.arange(N_MODES),
        one_d,
        marker="D",
        s=14,
        c="black",
        zorder=6,
    )
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xticks(np.arange(N_MODES))
    ax.set_xticklabels([str(m) for m in range(N_MODES)])
    ax.set_xlabel("Mode")
    ax.set_ylabel("Position in window")
    ax.text(
        0.03,
        0.97,
        "0 = left edge,  1 = right edge\ndiamond = 1D frequency",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=TICK_LABELSIZE,
    )


def _window_argmax(spectra: np.ndarray, freq: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Frequency of the maximum of each spectrum inside each window. Shape (n, n_modes)."""
    out = np.empty((spectra.shape[0], len(edges) - 1), dtype=np.float64)
    for mode, mask in enumerate(window_masks(freq, edges)):
        sl = spectra[:, mask]
        out[:, mode] = freq[mask][np.argmax(sl, axis=1)]
    return out


def _fractional_bounds(fn: np.ndarray, frac: float) -> np.ndarray:
    """Inclusive ``[f_n(1-frac), f_n(1+frac)]`` bounds, shape (n_modes, 2)."""
    return np.column_stack([fn * (1.0 - frac), fn * (1.0 + frac)])


def report_stability(data: dict) -> None:
    """Print how often the pick moves if the limits change.

    The midpoint edges partition the odd harmonics. A single fractional
    half-width cannot: modes 1 and 2 overlap once the half-width exceeds
    1/4, while modes 0 and 1 still have a gap until the half-width reaches
    1/2. The numbers below are for every node and seed of this design point.
    """
    freq = data["freq"]
    edges = data["edges"]
    fn = data["fn"]
    base = _window_argmax(data["flat"], freq, edges)
    n = base.shape[0]
    print(f"Stability, n={n} traces (all nodes × seeds)")

    for index, factor in ((1, 0.9), (1, 1.1), (2, 0.9), (2, 1.1), (1, 0.8), (2, 1.2)):
        shifted = edges.copy()
        shifted[index] = edges[index] * factor
        if np.any(np.diff(shifted) <= 0):
            print(f"  edge {index} ×{factor:.2f}: not ordered, skipped")
            continue
        moved = ~np.isclose(_window_argmax(data["flat"], freq, shifted), base)
        rate = moved.mean(axis=0)
        print(
            f"  edge {index} ×{factor:.2f}: "
            + ", ".join(f"mode {m} {100 * rate[m]:.2f}%" for m in range(N_MODES))
            + f", any mode {100 * moved.any(axis=1).mean():.2f}%"
        )

    # Log-frequency margin from each pick to the nearer edge, as a fraction of
    # the window's log width. Near 0 means the pick sits on a limit.
    print("  margin to nearer edge / log-width (p5, p50):")
    for mode in range(N_MODES):
        lo, hi = edges[mode], edges[mode + 1]
        width = np.log(hi / lo)
        margin = np.minimum(np.log(base[:, mode] / lo), np.log(hi / base[:, mode])) / width
        print(f"    mode {mode}: p5 {np.percentile(margin, 5):.3f}, p50 {np.median(margin):.3f}")

    print("  fractional windows [f_n(1-w), f_n(1+w)] versus the midpoint pick:")
    for frac in (0.25, 0.40, 0.50):
        bounds = _fractional_bounds(fn, frac)
        outside = np.zeros(n, dtype=bool)
        shared = np.zeros(n, dtype=bool)
        picks = np.empty((n, N_MODES))
        for mode in range(N_MODES):
            lo, hi = bounds[mode]
            sl_mask = (freq >= lo) & (freq <= hi)
            picks[:, mode] = freq[sl_mask][np.argmax(data["flat"][:, sl_mask], axis=1)]
            outside |= (base[:, mode] < lo) | (base[:, mode] > hi)
        for left, right in ((0, 1), (1, 2)):
            shared |= np.abs(np.log(picks[:, left] / picks[:, right])) < np.log(1.02)
        # Geometric overlap of consecutive fractional intervals, in Hz.
        overlaps = []
        for left in range(N_MODES - 1):
            lo = max(bounds[left, 0], bounds[left + 1, 0])
            hi = min(bounds[left, 1], bounds[left + 1, 1])
            overlaps.append(max(0.0, hi - lo))
        print(
            f"    w={frac:.2f}: overlap Hz {overlaps[0]:.2f}, {overlaps[1]:.2f}; "
            f"midpoint pick outside {100 * outside.mean():.2f}%; "
            f"two modes within 2% {100 * shared.mean():.2f}%"
        )


def plot_window_approach(data: dict) -> None:
    freq = data["freq"]
    edges = data["edges"]
    center_seeds = data["center_seeds"]
    prominence = data["prominence"]
    masks = window_masks(freq, edges)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=figsize(aspect=0.46),
        gridspec_kw={"width_ratios": (1.55, 1.0)},
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.078, right=0.99, bottom=0.14, top=0.875, wspace=0.28)
    ax, bx = axes

    for mode, mask in enumerate(masks):
        ax.axvspan(
            edges[mode],
            edges[mode + 1],
            color=MODE_COLORS[mode],
            alpha=0.16,
            lw=0,
            zorder=0,
        )
    ax.plot(data["freq_1d"], data["tf_1d"], color=COLOR_1D, lw=1.0, zorder=3)
    ax.plot(
        freq,
        center_seeds.T,
        color=CURVE_COLOR,
        lw=0.6,
        alpha=SEED_ALPHA,
        zorder=2,
    )

    other_f: list[list[float]] = [[] for _ in range(N_MODES)]
    other_a: list[list[float]] = [[] for _ in range(N_MODES)]
    for i, amp in enumerate(center_seeds):
        peak_idx = local_peak_index(amp, prominence)
        for mode, mask in enumerate(masks):
            for j in peak_idx[mask[peak_idx]]:
                if np.isclose(freq[j], data["f_hat"][i, mode]):
                    continue
                other_f[mode].append(float(freq[j]))
                other_a[mode].append(float(amp[j]))
    n_other = sum(len(v) for v in other_f)
    for mode in range(N_MODES):
        if other_f[mode]:
            ax.scatter(
                other_f[mode],
                other_a[mode],
                s=10,
                facecolors="white",
                edgecolors=MODE_COLORS[mode],
                linewidths=0.6,
                alpha=0.55,
                zorder=4,
            )
        ax.scatter(
            data["f_hat"][:, mode],
            data["a_hat"][:, mode],
            s=12,
            c=MODE_COLORS[mode],
            edgecolors="black",
            linewidths=0.25,
            alpha=0.55,
            zorder=5,
        )

    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for mode in range(N_MODES):
        x = np.sqrt(edges[mode] * edges[mode + 1])
        ax.text(
            x,
            0.97,
            f"mode {mode}",
            transform=trans,
            ha="center",
            va="top",
            fontsize=TICK_LABELSIZE,
            color=MODE_COLORS[mode],
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.3, 10.0)
    ax.set_ylim(0.4, 400.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"$|TF|$")
    ax.text(
        0.0,
        1.07,
        rf"$H = {H:.0f}$ m,  $V_{{s1}} = {VS1:.0f}$ m/s,  center node",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=TICK_LABELSIZE,
        clip_on=False,
    )
    ax.text(
        0.0,
        1.005,
        rf"CoV $= {COV:g}$,  $r_h = {RH:.0f}$ m,  $a_{{hv}} = {AHV:.0f}$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=TICK_LABELSIZE,
        clip_on=False,
    )
    handles = [
        Line2D([0], [0], color=COLOR_1D, lw=1.0, label="1D"),
        Line2D([0], [0], color=CURVE_COLOR, lw=1.0, alpha=0.7, label=f"{N_SEEDS} seeds"),
        Line2D(
            [0],
            [0],
            marker="o",
            ms=4.5,
            mfc="0.35",
            mec="black",
            mew=0.4,
            ls="none",
            label="Window maximum",
        ),
    ]
    if n_other:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                ms=4.0,
                mfc="white",
                mec="0.35",
                mew=0.8,
                ls="none",
                label="Other local peak",
            )
        )
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        fontsize=TICK_LABELSIZE,
        ncol=1,
        borderaxespad=0.15,
        handlelength=1.15,
        handletextpad=0.35,
        labelspacing=0.15,
    )
    add_panel_label(ax, 0, x=0.98, y=0.72)

    _style_boxplot(
        bx,
        _window_argmax(data["flat"], data["freq"], data["edges"]),
        data["edges"],
        data["fn"],
    )
    add_panel_label(bx, 1)

    save_figure(fig, OUT / "window_approach")
    plt.close(fig)


def main() -> None:
    data = _load_example()
    counts = data["counts"]
    print(
        f"Example H={H:.0f}, Vs1={VS1:.0f}, CoV={COV:g}, rh={RH:.0f}, ahv={AHV:.0f}, "
        f"center node, {N_SEEDS} seeds, prominence={data['prominence']}, "
        f"catalog differs on {data['n_differ'].tolist()} center-node traces"
    )
    print(f"Windows (Hz): {np.array2string(data['edges'], precision=3)}")
    for mode in range(N_MODES):
        col = counts[:, mode]
        print(
            f"  mode {mode}: median {np.median(col):.0f}, "
            f"p5 {np.percentile(col, 5):.0f}, p95 {np.percentile(col, 95):.0f}, "
            f"max {col.max()}"
        )
    report_stability(data)
    plot_window_approach(data)
    print(f"Wrote {OUT / 'window_approach.pdf'}")


if __name__ == "__main__":
    main()
