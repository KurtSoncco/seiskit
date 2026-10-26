r"""Representative-seed |TF| 3×3 figures for one (H, Vs1).

One seed index is used in all 27 cells (3 CoV × 3 r_h × 3 a_hv) of a figure.
Within each cell c, seeds are scored by the level of their across-node geomean
curve,

    S_cj = mean_f mean_nodes log|TF|_cj(f),   f in FREQ_LIM,

and converted to a percentile rank (0 = lowest, 100 = highest in that cell);
ranks are used so cells with different curve levels (e.g. CoV) weigh equally.
For each target percentile q the plotted seed minimizes its worst-cell
distance max_c |rank_cj - q| (ties: smallest mean distance), so it sits near
q in every panel rather than only on average.

Outputs (under ``figures/qualitative/one_seed_all_nodes/seed_percentiles/``)
-----------------------------------------------------------------------------
``tf_raw_3x3_h{H}_vs1_{Vs1}_p{q}.pdf``  one figure per percentile
``seed_ranks_h{H}_vs1_{Vs1}.csv``       mean / min / max cell rank per seed
``seed_selection_h{H}_vs1_{Vs1}.csv``   chosen seed per percentile, by cell

Usage
-----
python one_seed_percentiles.py [--h 50] [--vs1 230]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    AHV_LIST,
    COV_LIST,
    FREQ_LIM,
    N_NODES,
    N_SEEDS,
    RH_LIST,
    cell_start,
    load_data,
    plot_3x3_figure,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import FIG_DPI, figure_dir  # noqa: E402

MODE = "one_seed_all_nodes"
PERCENTILES = (0, 25, 50, 75, 100)
CELLS = [(cov, rh, ahv) for cov in COV_LIST for rh in RH_LIST for ahv in AHV_LIST]


def seed_levels(tf_all: np.ndarray, freq: np.ndarray, i0: int) -> np.ndarray:
    """``S_j`` for the ``N_SEEDS`` seeds of the cell starting at *i0*."""
    band = (freq >= FREQ_LIM[0]) & (freq <= FREQ_LIM[1])
    block = np.asarray(tf_all[i0 : i0 + N_SEEDS, :, :][:, :, band], dtype=np.float64)
    return np.log(np.clip(block, 1e-12, None)).mean(axis=(1, 2))


def cell_scores(tf_all: np.ndarray, freq: np.ndarray, vs1: float) -> tuple[np.ndarray, np.ndarray]:
    """``(S, rank)``, both ``(n_cells, N_SEEDS)``; rank in [0, 100] within each cell."""
    S = np.stack([seed_levels(tf_all, freq, cell_start(vs1, *c)) for c in CELLS])
    rank = 100.0 * S.argsort(axis=1).argsort(axis=1) / (N_SEEDS - 1)
    return S, rank


def select_seeds(rank: np.ndarray) -> dict[int, tuple[int, float]]:
    """Percentile → (seed index, worst-cell |rank − q|).

    Minimax over cells, ties broken by the mean |rank − q| (then lowest index).
    """
    picks = {}
    for q in PERCENTILES:
        dev = np.abs(rank - q)
        worst, mean = dev.max(axis=0), dev.mean(axis=0)
        j = int(np.lexsort((np.arange(rank.shape[1]), mean, worst))[0])
        picks[q] = (j, float(worst[j]))
    return picks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--h", type=float, default=50.0)
    p.add_argument("--vs1", type=float, default=230.0)
    args = p.parse_args()
    h, vs1 = args.h, args.vs1

    out_dir = figure_dir("qualitative", MODE, "seed_percentiles")
    stem = f"h{h:.0f}_vs1_{vs1:.0f}"

    freq, tf_all, freq_1d, tf_1d = load_data(h, vs1)
    S, rank = cell_scores(tf_all, freq, vs1)
    picks = select_seeds(rank)

    for q, (j, worst) in picks.items():
        r = rank[:, j]
        print(
            f"P{q}: seed {j + 1} (index {j}), rank in cells {r.min():.0f}-{r.max():.0f} "
            f"(mean {r.mean():.0f}, worst |rank - {q}| = {worst:.0f})"
        )
        subtitle = (
            rf"($H = {h:.0f}$ m, $V_{{s1}} = {vs1:.0f}$ m/s; seed {j + 1}, all {N_NODES} nodes; "
            rf"$\log\left| TF \right|$ level rank {r.min():.0f}–{r.max():.0f} across cells, "
            rf"target P{q})"
        )
        fig = plot_3x3_figure(
            freq,
            tf_all,
            freq_1d,
            tf_1d,
            h=h,
            vs1=vs1,
            mode=MODE,
            seed_idx=j,
            subtitle=subtitle,
        )
        path = out_dir / f"tf_raw_3x3_{stem}_p{q}.pdf"
        fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
        print(f"Wrote {path}")

    ranks = pd.DataFrame(
        {
            "seed": np.arange(N_SEEDS) + 1,
            "seed_idx": np.arange(N_SEEDS),
            "mean_rank": rank.mean(axis=0),
            "min_rank": rank.min(axis=0),
            "max_rank": rank.max(axis=0),
        }
    ).sort_values("mean_rank")
    ranks.to_csv(out_dir / f"seed_ranks_{stem}.csv", index=False)

    rows = [
        {
            "percentile": q,
            "seed": j + 1,
            "seed_idx": j,
            "worst_dev": worst,
            "mean_rank": float(rank[:, j].mean()),
            "CoV": cov,
            "rH": rh,
            "aHV": ahv,
            "rank_in_cell": float(rank[c, j]),
            "S_j": float(S[c, j]),
        }
        for q, (j, worst) in picks.items()
        for c, (cov, rh, ahv) in enumerate(CELLS)
    ]
    csv_path = out_dir / f"seed_selection_{stem}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
