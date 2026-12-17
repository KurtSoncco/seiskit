"""Surface comparison of the 200 m buffer against the 500 m buffer.

Both records are the gate solves for Sobol point 23, seed 23: the same soil,
surface stations every 2 m on the 2000 m variable zone. The interior window
and the 0.05 relative-RMS rule are the ones in compare_wings.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

GATE = Path(__file__).resolve().parents[3] / "data_generation" / "thick_column_gate"
sys.path.insert(0, str(GATE))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_wings import DX_RECORD, MATCH_REL, classify  # noqa: E402
from config import (  # noqa: E402
    TOL_BRIGHT,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    figure_dir,
    publish,
    save_figure,
)
from spatial.analysis.code.geometry import MEASURE_X0_M, MEASURE_X1_M  # noqa: E402

apply_full_paper_style(auto_format=False, frame="open", grid=False)

BC500 = GATE / "results" / "stampede" / "bc500" / "row_y105.00_dof1_accel.txt"
BC200 = GATE / "results" / "stampede" / "bc200" / "row_y105.00_dof1_accel.txt"
TIMING = {
    500: GATE / "results" / "stampede" / "bc500" / "timing.json",
    200: GATE / "results" / "stampede" / "bc200" / "timing.json",
}
TABLE = Path(__file__).resolve().parents[1] / "analysis" / "tables" / "buffer_200_vs_500.csv"


def _load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1:]


def _station_rel(ref: np.ndarray, other: np.ndarray) -> np.ndarray:
    scale = np.sqrt(np.mean(ref**2, axis=0))
    scale = np.where(scale == 0.0, np.nan, scale)
    return np.sqrt(np.mean((ref - other) ** 2, axis=0)) / scale


def _pga(accel: np.ndarray) -> np.ndarray:
    return np.max(np.abs(accel), axis=0)


def main() -> None:
    time, ref = _load(BC500)
    _, other = _load(BC200)
    n = min(ref.shape[1], other.shape[1])
    ref, other = ref[:, :n], other[:, :n]
    x = np.arange(n) * DX_RECORD
    report = classify(ref, other)
    rel = _station_rel(ref, other)
    pga_500 = _pga(ref)
    pga_200 = _pga(other)
    hours = {pad: json.loads(path.read_text())["total_hours"] for pad, path in TIMING.items()}

    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(
        "quantity,value\n"
        f"interior_rel_rms,{report['interior_rel_rms']}\n"
        f"edge_rel_rms,{report['edge_rel_rms']}\n"
        f"match_tolerance,{MATCH_REL}\n"
        f"verdict,{report['verdict']}\n"
        f"hours_bc500,{hours[500]}\n"
        f"hours_bc200,{hours[200]}\n"
    )
    print(f"wrote {TABLE}")

    fig, axes = plt.subplots(2, 2, figsize=figsize(5.6))
    ax = axes[0, 0]
    ax.plot(x, pga_500, color=TOL_BRIGHT["blue"], label="500 m buffer")
    ax.plot(x, pga_200, color=TOL_BRIGHT["red"], label="200 m buffer")
    ax.axvspan(0.0, MEASURE_X0_M, color=TOL_BRIGHT["yellow"], alpha=0.35, linewidth=0)
    ax.axvspan(MEASURE_X1_M, x[-1], color=TOL_BRIGHT["yellow"], alpha=0.35, linewidth=0)
    ax.set_ylabel(r"PGA (m/s$^2$)")
    ax.set_xlabel("x (m)")
    ax.legend(frameon=False)
    add_panel_label(ax, 0)

    ax = axes[0, 1]
    ax.plot(x, rel, color=TOL_BRIGHT["purple"])
    ax.axhline(MATCH_REL, color=TOL_BRIGHT["gray"], linewidth=0.8, linestyle="--")
    ax.axvspan(0.0, MEASURE_X0_M, color=TOL_BRIGHT["yellow"], alpha=0.35, linewidth=0)
    ax.axvspan(MEASURE_X1_M, x[-1], color=TOL_BRIGHT["yellow"], alpha=0.35, linewidth=0)
    ax.set_ylabel("Station relative RMS")
    ax.set_xlabel("x (m)")
    measured = (x >= MEASURE_X0_M) & (x <= MEASURE_X1_M)
    scale = float(np.sqrt(np.mean(ref[:, measured] ** 2)))
    meas_rel = float(np.sqrt(np.mean((ref[:, measured] - other[:, measured]) ** 2)) / scale)
    ax.text(
        0.04,
        0.95,
        f"100–1900 m  {meas_rel:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )
    add_panel_label(ax, 1)

    center = int(np.argmin(np.abs(x - 1000.0)))
    edge = int(np.argmin(np.abs(x - 40.0)))
    step = 2
    for ax, index, letter, place in (
        (axes[1, 0], center, 2, "Centre, x = 1000 m"),
        (axes[1, 1], edge, 3, "Edge, x = 40 m"),
    ):
        delta = other[::step, index] - ref[::step, index]
        ax.plot(time[::step], delta, color=TOL_BRIGHT["purple"])
        ax.axhline(0.0, color=TOL_BRIGHT["gray"], linewidth=0.6)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(r"200 m $-$ 500 m (m/s$^2$)")
        ax.text(0.04, 0.95, place, transform=ax.transAxes, va="top", fontsize=8)
        add_panel_label(ax, letter)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.10, top=0.96, wspace=0.32, hspace=0.32)
    written = save_figure(fig, "buffer_200_vs_500", out_dir=figure_dir("buffer_comparison"))
    publish(written)
    plt.close(fig)


if __name__ == "__main__":
    main()
