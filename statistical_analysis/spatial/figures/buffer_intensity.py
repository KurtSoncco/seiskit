"""Intensity measures on the 200 m and 500 m buffer records.

Same gate column as buffer_comparison.py: Sobol point 23, seed 23, surface
stations every 2 m. The input is the Ricker acceleration the gate injected
(3 Hz, shift 0.5 s). |TF| is the Konno–Ohmachi transfer of each station
against that wavelet. Fundamental f0 is the |TF| peak inside 0.6–1.4 times
the nominal quarter-wave frequency, the same window as the training pick.

Sa(T) uses 5% damping. Spectra run from 0.05 s to 5 s. The along-station
panel is the Ricker period. The ratio panel also shows T0 and 2 T0, with
T0 = 4H/Vs1 on the 1 m mesh.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
GATE = REPO / "data_generation" / "thick_column_gate"
sys.path.insert(0, str(GATE))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_wings import DX_RECORD  # noqa: E402
from config import (  # noqa: E402
    TOL_BRIGHT,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    figure_dir,
    publish,
    save_figure,
)
from spatial.analysis.code.geometry import (  # noqa: E402
    APERTURE_M,
    MEASURE_X0_M,
    MEASURE_X1_M,
    N_LAGS,
    RHO_LEVEL,
)
from spatial.estimators import biased_acf  # noqa: E402

from seiskit.intensity_measures import arias_intensity  # noqa: E402
from seiskit.ttf.TTF import TTF_batch_fast  # noqa: E402

apply_full_paper_style(auto_format=False, frame="open", grid=False)

BC500 = GATE / "results" / "stampede" / "bc500" / "row_y105.00_dof1_accel.txt"
BC200 = GATE / "results" / "stampede" / "bc200" / "row_y105.00_dof1_accel.txt"
TABLE = Path(__file__).resolve().parents[1] / "analysis" / "tables" / "buffer_intensity.csv"
ACF_TABLE = Path(__file__).resolve().parents[1] / "analysis" / "tables" / "buffer_acf.csv"
RANGE_TABLE = Path(__file__).resolve().parents[1] / "analysis" / "tables" / "buffer_acf_range.csv"

# Point 23 on the 1 m mesh: layer_1 = int(95.15) = 95.
VS1 = 164.11181541402712
H_MESH = 95.0
F0_NOMINAL = VS1 / (4.0 * H_MESH)
T0 = 1.0 / F0_NOMINAL
MOTION_FREQ = 3.0
MOTION_SHIFT = 0.5
G = 9.81
T_RICKER = 1.0 / MOTION_FREQ
SA_PERIODS = (T_RICKER, T0, 2.0 * T0)


def _load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1:]


def _ricker(time: np.ndarray) -> np.ndarray:
    arg = (np.pi * MOTION_FREQ * (time - MOTION_SHIFT)) ** 2
    return (1.0 - 2.0 * arg) * np.exp(-arg)


def _arias(accel: np.ndarray, dt: float) -> np.ndarray:
    return (np.pi / (2.0 * G)) * np.trapezoid(accel**2, dx=dt, axis=0)


def _sa_profile(accel: np.ndarray, dt: float, period: float, damping: float = 0.05) -> np.ndarray:
    """Sa(T) at every station. accel is (n_time, n_stations)."""
    n = accel.shape[0]
    nfft = int(2 ** np.ceil(np.log2(n)))
    omega = 2.0 * np.pi * np.fft.rfftfreq(nfft, dt)
    # rfft/irfft already form an inverse pair. Dividing by nfft here
    # would shrink Sa by the transform length.
    spec = np.fft.rfft(accel, n=nfft, axis=0)
    wn = 2.0 * np.pi / period
    denom = wn**2 - omega**2 + 2.0j * damping * wn * omega
    denom[0] = wn**2
    disp = np.fft.irfft(-spec / denom[:, None], n=nfft, axis=0)[:n]
    return wn**2 * np.max(np.abs(disp), axis=0)


def _pick(freq: np.ndarray, mag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mag is (n_stations, n_freq). Peak inside 0.6–1.4 times nominal f0."""
    window = (freq >= F0_NOMINAL * 0.6) & (freq <= F0_NOMINAL * 1.4)
    local = np.flatnonzero(window) if np.any(window) else np.arange(freq.size)
    slot = local[np.argmax(mag[:, local], axis=1)]
    return freq[slot], mag[np.arange(mag.shape[0]), slot]


def _rel(ref: np.ndarray, other: np.ndarray, mask: np.ndarray) -> float:
    scale = float(np.sqrt(np.mean(ref[mask] ** 2)))
    if scale == 0.0:
        return float("inf")
    return float(np.sqrt(np.mean((ref[mask] - other[mask]) ** 2)) / scale)


def _shade(ax: plt.Axes, x_end: float) -> None:
    """Mark the 100 m insets that are outside the 100–1900 m measurement window."""
    ax.axvspan(0.0, MEASURE_X0_M, color=TOL_BRIGHT["yellow"], alpha=0.35, linewidth=0)
    ax.axvspan(MEASURE_X1_M, x_end, color=TOL_BRIGHT["yellow"], alpha=0.35, linewidth=0)


def _acf(series: np.ndarray) -> np.ndarray:
    rho = biased_acf(np.log(series), N_LAGS)
    if rho is None:
        raise RuntimeError("autocorrelation was undefined")
    return rho


def _range(rho: np.ndarray) -> tuple[float, bool, float]:
    """First lag where ρ ≤ 0.05, whether that lag is past 900 m, and ρ(900 m)."""
    h = np.arange(1, rho.size + 1) * DX_RECORD
    at_aperture = float(rho[int(np.argmin(np.abs(h - APERTURE_M)))])
    below = np.flatnonzero(np.isfinite(rho) & (rho <= RHO_LEVEL) & (h <= APERTURE_M))
    if below.size == 0:
        return APERTURE_M, True, at_aperture
    return float(h[int(below[0])]), False, at_aperture


def _write_acf(curves: dict[str, dict[str, np.ndarray]]) -> None:
    """curves[measure][buffer] is ρ at lags 1..N_LAGS on the 100–1900 m window."""
    h = np.arange(1, N_LAGS + 1) * DX_RECORD
    lines = ["measure,buffer_m,lag_m,rho"]
    range_lines = ["measure,buffer_m,h95_m,censored_at_900m,rho_at_900m"]
    for measure, by_buffer in curves.items():
        for buffer_m, rho in by_buffer.items():
            for lag, value in zip(h, rho):
                lines.append(f"{measure},{buffer_m},{lag:.0f},{value}")
            h95, censored, rho_900 = _range(rho)
            range_lines.append(f"{measure},{buffer_m},{h95:.0f},{str(censored).lower()},{rho_900}")
            print(f"{measure} {buffer_m} m: h95={h95:.0f} m, censored={censored}, ρ(900 m)={rho_900:.3f}")
    ACF_TABLE.write_text("\n".join(lines) + "\n")
    RANGE_TABLE.write_text("\n".join(range_lines) + "\n")
    print(f"wrote {ACF_TABLE}")
    print(f"wrote {RANGE_TABLE}")


def _plot_acf(curves: dict[str, dict[str, np.ndarray]]) -> None:
    h = np.arange(1, N_LAGS + 1) * DX_RECORD
    names = list(curves)
    fig, axes = plt.subplots(2, 4, figsize=figsize(4.8), sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), names):
        ax.plot(h, curves[name]["500"], color=TOL_BRIGHT["blue"], linewidth=1.0, label="500 m buffer")
        ax.plot(h, curves[name]["200"], color=TOL_BRIGHT["red"], linewidth=1.0, label="200 m buffer")
        ax.axhline(0.0, color=TOL_BRIGHT["gray"], linewidth=0.6)
        ax.axhline(RHO_LEVEL, color=TOL_BRIGHT["gray"], linewidth=0.6, linestyle="--")
        ax.set_title(name, fontsize=8)
        add_panel_label(ax, names.index(name))
    for ax in axes[1, :]:
        ax.set_xlabel("Lag (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\rho$ of $\log$")
    axes[1, 3].axis("off")
    handles = [
        plt.Line2D([0], [0], color=TOL_BRIGHT["blue"], label="500 m buffer"),
        plt.Line2D([0], [0], color=TOL_BRIGHT["red"], label="200 m buffer"),
        plt.Line2D([0], [0], color=TOL_BRIGHT["gray"], linestyle="--", label=r"$\rho = 0.05$"),
    ]
    axes[1, 3].legend(handles=handles, loc="center", frameon=False)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.94, wspace=0.18, hspace=0.28)
    written = save_figure(fig, "buffer_acf", out_dir=figure_dir("buffer_comparison"))
    publish(written)
    plt.close(fig)


def _pair(ax: plt.Axes, x: np.ndarray, ref: np.ndarray, other: np.ndarray) -> None:
    ax.plot(x, ref, color=TOL_BRIGHT["blue"], label="500 m buffer")
    ax.plot(x, other, color=TOL_BRIGHT["red"], label="200 m buffer")


def main() -> None:
    time, ref = _load(BC500)
    _, other = _load(BC200)
    n = min(ref.shape[1], other.shape[1])
    ref, other = ref[:, :n], other[:, :n]
    dt = float(time[1] - time[0])
    x = np.arange(n) * DX_RECORD
    measured = (x >= MEASURE_X0_M) & (x <= MEASURE_X1_M)
    inset = ~measured
    center = int(np.argmin(np.abs(x - 1000.0)))
    edge_i = int(np.argmin(np.abs(x - 40.0)))

    one = arias_intensity(ref[:, center], dt)
    if not np.isclose(one, _arias(ref[:, center : center + 1], dt)[0], rtol=1e-6):
        raise RuntimeError("station Ia does not match arias_intensity")

    ia_500, ia_200 = _arias(ref, dt), _arias(other, dt)
    wavelet = _ricker(time)
    base = np.broadcast_to(wavelet, (n, time.size))
    freq, tf_500 = TTF_batch_fast(base, ref.T, dt=dt, n_points=500)
    _, tf_200 = TTF_batch_fast(base, other.T, dt=dt, n_points=500)
    f0_500, amp_500 = _pick(freq, tf_500)
    f0_200, amp_200 = _pick(freq, tf_200)

    sa_500 = {period: _sa_profile(ref, dt, period) for period in SA_PERIODS}
    sa_200 = {period: _sa_profile(other, dt, period) for period in SA_PERIODS}
    spectrum = np.geomspace(0.05, 5.0, 48)
    for mark in (T_RICKER, T0):
        if not np.any(np.isclose(spectrum, mark)):
            spectrum = np.sort(np.append(spectrum, mark))
    station_acc = np.column_stack(
        (ref[:, center], other[:, center], ref[:, edge_i], other[:, edge_i])
    )
    station_sa = np.column_stack([_sa_profile(station_acc, dt, period) for period in spectrum])
    spec = {
        "centre 500": station_sa[0],
        "centre 200": station_sa[1],
        "edge 500": station_sa[2],
        "edge 200": station_sa[3],
    }

    rows = ["quantity,measurement_rel_rms,inset_rel_rms"]
    named = {
        "Ia": (ia_500, ia_200),
        "f0": (f0_500, f0_200),
        "abs_TF": (amp_500, amp_200),
    }
    for period in SA_PERIODS:
        named[f"Sa_{period:.4g}s"] = (sa_500[period], sa_200[period])
    for name, (a, b) in named.items():
        rows.append(f"{name},{_rel(a, b, measured)},{_rel(a, b, inset)}")
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(rows) + "\n")
    print(f"wrote {TABLE}")
    print(f"nominal f0 {F0_NOMINAL:.4f} Hz, T0 {T0:.3f} s")

    out = figure_dir("buffer_comparison")
    fig, axes = plt.subplots(2, 2, figsize=figsize(5.6))
    panels = (
        (axes[0, 0], ia_500, ia_200, r"$I_a$ (m/s)", 0),
        (axes[0, 1], f0_500, f0_200, r"Fundamental $f_0$ (Hz)", 1),
        (axes[1, 0], amp_500, amp_200, r"$|TF|$ at $f_0$", 2),
    )
    for ax, a, b, label, letter in panels:
        _shade(ax, x[-1])
        _pair(ax, x, a, b)
        ax.set_xlabel("x (m)")
        ax.set_ylabel(label)
        add_panel_label(ax, letter)
    axes[0, 1].axhline(F0_NOMINAL, color=TOL_BRIGHT["gray"], linewidth=0.8, linestyle="--")
    axes[0, 0].legend(frameon=False)
    ax = axes[1, 1]
    ax.plot(freq, tf_500[center], color=TOL_BRIGHT["blue"], label="500 m, centre")
    ax.plot(freq, tf_200[center], color=TOL_BRIGHT["red"], label="200 m, centre")
    ax.axvline(F0_NOMINAL, color=TOL_BRIGHT["gray"], linewidth=0.8, linestyle="--")
    ax.set_xlim(0.1, 10.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"$|TF|$")
    ax.legend(frameon=False)
    add_panel_label(ax, 3)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.10, top=0.96, wspace=0.32, hspace=0.32)
    written = save_figure(fig, "buffer_ia_f0_tf", out_dir=out)
    publish(written)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=figsize(5.6))
    ax = axes[0, 0]
    ax.plot(spectrum, spec["centre 500"], color=TOL_BRIGHT["blue"], label="500 m")
    ax.plot(spectrum, spec["centre 200"], color=TOL_BRIGHT["red"], label="200 m")
    ax.axvline(T0, color=TOL_BRIGHT["gray"], linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Period (s)")
    ax.set_ylabel(r"SA (m/s$^2$)")
    ax.text(0.04, 0.95, "Centre, x = 1000 m", transform=ax.transAxes, va="top", fontsize=8)
    ax.legend(frameon=False)
    add_panel_label(ax, 0)
    ax = axes[0, 1]
    ax.plot(spectrum, spec["edge 500"], color=TOL_BRIGHT["blue"], label="500 m")
    ax.plot(spectrum, spec["edge 200"], color=TOL_BRIGHT["red"], label="200 m")
    ax.axvline(T0, color=TOL_BRIGHT["gray"], linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Period (s)")
    ax.set_ylabel(r"SA (m/s$^2$)")
    ax.text(0.04, 0.95, "Edge, x = 40 m", transform=ax.transAxes, va="top", fontsize=8)
    add_panel_label(ax, 1)

    ax = axes[1, 0]
    _shade(ax, x[-1])
    _pair(ax, x, sa_500[T_RICKER], sa_200[T_RICKER])
    ax.set_xlabel("x (m)")
    ax.set_ylabel(r"SA (m/s$^2$)")
    ax.text(0.04, 0.95, f"$T$ = {T_RICKER:.2f} s", transform=ax.transAxes, va="top", fontsize=8)
    add_panel_label(ax, 2)

    ax = axes[1, 1]
    _shade(ax, x[-1])
    ratio_styles = (
        (T_RICKER, TOL_BRIGHT["purple"], "-", f"{T_RICKER:.2f} s"),
        (T0, TOL_BRIGHT["green"], "--", f"$T_0$ = {T0:.2f} s"),
        (2.0 * T0, TOL_BRIGHT["cyan"], ":", f"$2T_0$ = {2.0 * T0:.2f} s"),
    )
    for period, color, style, label in ratio_styles:
        ratio = sa_200[period] / np.maximum(sa_500[period], 1e-12)
        ax.plot(x, ratio, color=color, linestyle=style, label=label)
    ax.axhline(1.0, color=TOL_BRIGHT["gray"], linewidth=0.6)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("SA 200 m / SA 500 m")
    ax.legend(frameon=False)
    add_panel_label(ax, 3)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.10, top=0.96, wspace=0.32, hspace=0.32)
    written = save_figure(fig, "buffer_sa", out_dir=out)
    publish(written)
    plt.close(fig)

    pga_500 = np.max(np.abs(ref), axis=0)
    pga_200 = np.max(np.abs(other), axis=0)
    fields = {
        "PGA": (pga_500, pga_200),
        r"$I_a$": (ia_500, ia_200),
        r"$f_0$": (f0_500, f0_200),
        r"$|TF|$": (amp_500, amp_200),
        "SA 0.33 s": (sa_500[T_RICKER], sa_200[T_RICKER]),
        r"SA $T_0$": (sa_500[T0], sa_200[T0]),
        r"SA $2T_0$": (sa_500[2.0 * T0], sa_200[2.0 * T0]),
    }
    curves: dict[str, dict[str, np.ndarray]] = {}
    for name, (a500, a200) in fields.items():
        curves[name] = {
            "500": _acf(a500[measured]),
            "200": _acf(a200[measured]),
        }
        gap = np.max(np.abs(curves[name]["500"] - curves[name]["200"]))
        print(f"{name}: max |ρ_500 − ρ_200| on 100–1900 m = {gap:.4f}")
    _write_acf(curves)
    _plot_acf(curves)


if __name__ == "__main__":
    main()
