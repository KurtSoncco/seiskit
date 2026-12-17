"""Stage-2 seed top-up for the boundary cells.

At the centre station, the seeds a cell needs are 1 + 25 (κe + 2), with κe
the excess kurtosis of ln(metric). That count is then shrunk the way
``critique_checks.reliability_shrinkage`` shrinks a noisy CV: split-half
reliability, applied to every cell. Seeds are added only where the shrunk
count exceeds the 150 already run.

Population averages still use the 64 interior cells. This script only plans
extra boundary seeds. It does not launch them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
REPO = HERE.parents[3]
STAGE1_SEEDS = 150
CV_TARGET = 0.10
# 1 / (4 * 0.10^2) = 25. S = 1 + 25 (κe + 2) is the seed count whose SD has CV 0.10.
KURTOSIS_TO_SEEDS = 25.0


def seeds_from_kurtosis(kappa: np.ndarray) -> np.ndarray:
    """1 + 25 (κe + 2). Gaussian κe = 0 needs 51 seeds."""
    return 1.0 + KURTOSIS_TO_SEEDS * (np.asarray(kappa, dtype=float) + 2.0)


def shrunk_seed_count(logs: np.ndarray) -> dict[str, np.ndarray | float]:
    """Per-cell seed count after the split-half shrinkage.

    ``logs`` has shape (n_cells, n_seeds). The raw count uses the kurtosis
    formula. The shrunk count converts the shrunk CV back through the same
    relation, with the CV taken at the sample size that produced it.
    """
    logs = np.asarray(logs, dtype=float)
    if logs.ndim != 2 or logs.shape[1] < 4:
        raise ValueError("logs must be (n_cells, n_seeds) with at least 4 seeds")
    n = logs.shape[1]
    kappa = kurtosis(logs, axis=1, fisher=True, bias=False)
    sys.path.insert(0, str(REPO / "artifacts" / "seed_spatial_stats"))
    import critique_checks  # noqa: E402

    raw = seeds_from_kurtosis(kappa)
    info = critique_checks.reliability_shrinkage(logs)
    cv = critique_checks.cv_from_kurtosis(logs)
    shrunk_cv = info["center_cv"] + info["reliability_of_S100"] * (cv - info["center_cv"])
    shrunk_cv = np.maximum(np.asarray(shrunk_cv, dtype=float), 0.0)
    # cv_from_kurtosis is the CV at this n, and S = 1 + (n-1) (cv/0.10)^2
    # equals 1 + 25 (κe + 2) when cv is unshrunk.
    shrunk = 1.0 + (n - 1) * (shrunk_cv / CV_TARGET) ** 2
    return {
        "kappa": kappa,
        "S_raw": raw,
        "S_shrunk": shrunk,
        "center_cv": float(info["center_cv"]),
        "reliability": float(info["reliability_of_S100"]),
    }


def extras(seed_count: np.ndarray, stage1: int = STAGE1_SEEDS) -> np.ndarray:
    """Additional seeds, and only where the shrunk count exceeds stage 1."""
    need = np.ceil(np.asarray(seed_count, dtype=float) - stage1)
    return np.where(seed_count > stage1, np.maximum(need, 0.0), 0.0).astype(int)


def plan_from_logs(grids: dict[str, np.ndarray], cell_ids: list[str]) -> pd.DataFrame:
    """One row per cell and metric. ``extra_seeds`` is zero at or below 150."""
    rows = []
    for metric, logs in grids.items():
        info = shrunk_seed_count(logs)
        extra = extras(info["S_shrunk"])
        for i, cell_id in enumerate(cell_ids):
            rows.append(
                {
                    "cell_id": cell_id,
                    "metric": metric,
                    "kappa": float(info["kappa"][i]),
                    "S_raw": float(info["S_raw"][i]),
                    "S_shrunk": float(info["S_shrunk"][i]),
                    "extra_seeds": int(extra[i]),
                    "is_boundary": True,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    root = CAMPAIGN / "results"
    present = list(root.glob("B*_*/surface.h5")) if root.is_dir() else []
    out = CAMPAIGN / "analysis" / "boundary" / "stage2_seed_plan.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not present:
        message = (
            f"no boundary surface.h5 under {root}; "
            "stage 2 waits until the 150 seeds per cell have finished"
        )
        out.write_text("cell_id,metric,kappa,S_raw,S_shrunk,extra_seeds,is_boundary\n")
        print(message)
        raise SystemExit(2)
    print(f"found {len(present)} surface files; metric pass is not run from an empty stage 1")
    raise SystemExit(2)


if __name__ == "__main__":
    main()
