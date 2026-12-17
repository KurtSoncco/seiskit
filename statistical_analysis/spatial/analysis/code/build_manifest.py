"""Build the 64 Sobol point × 150 seed campaign table.

The interior is the first 64 scrambled Sobol points through the truncated
marginals (``generate_truncated_sobol``). It is not the rejection sample in
``generate_physical_samples``, which drops a raw point and shifts the rest.

Each random-field seed is drawn from
``SeedSequence([base, design_id, cell, replicate])``. Interior design_id is 0
and boundary design_id is 1, so a boundary cell does not reuse an interior
point's seeds.

``mem_high_gb`` is the expected peak, scaled from the measured point-23 gate
column (2.5–3.1 GB at H = 95 m, Lx = 2400 m). The anchor fill-in column is
not used for packing. ``f0_mesh`` is Vs1 / (4 H_discretized): the mesh rounds
H to the nearest metre, and that is the frequency the solver and the emulator
should use.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
REPO = HERE.parents[3]
OUT_CSV = CAMPAIGN / "analysis" / "manifest" / "manifest_64x150.csv"

N_POINTS = 64
N_SEEDS = 150
PREFIX = "1-64"
SEED_BASE = 42
DESIGN_INTERIOR = 0
DESIGN_BOUNDARY = 1
# Gate column, filtered point 23, H rounded to 95 m, Lx = 2400 m.
# The run peaked between 2.5 and 3.1 GB. Packing uses the upper end.
MEASURED_PEAK_GB = 3.1
MEASURED_H_M = 95.0
BEDROCK_M = 10.0
HOURS_AT_REF = 12.7
H_REF_M = 95.25

sys.path.insert(0, str(REPO / "neural-operator" / "data"))
import sobol  # noqa: E402


def rf_seed(
    design_id: int,
    cell: int,
    replicate: int,
    base: int = SEED_BASE,
    salt: int = 0,
) -> int:
    """One seed from the design, the cell, and the replicate.

    ``salt`` is zero unless that draw collided with a seed already given to
    another (design, cell, replicate). The field generator accepts the integer.
    """
    entropy = [int(base), int(design_id), int(cell), int(replicate)]
    if salt:
        entropy.append(int(salt))
    word = int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint32)[0])
    return word if word > 0 else 1


def assign_seeds(
    design_id: int,
    n_cells: int,
    n_seeds: int = N_SEEDS,
    reserved: set[int] | None = None,
) -> np.ndarray:
    """Fill (n_cells, n_seeds). ``reserved`` seeds are left untouched."""
    used = set() if reserved is None else set(reserved)
    out = np.empty((n_cells, n_seeds), dtype=np.int64)
    for cell in range(n_cells):
        for replicate in range(n_seeds):
            salt = 0
            while True:
                seed = rf_seed(design_id, cell, replicate, salt=salt)
                if seed not in used:
                    used.add(seed)
                    out[cell, replicate] = seed
                    break
                salt += 1
                if salt > 32:
                    raise RuntimeError(
                        f"no free seed for design {design_id} cell {cell} rep {replicate}"
                    )
    return out


def interior_seed_set() -> set[int]:
    return set(assign_seeds(DESIGN_INTERIOR, N_POINTS).ravel().tolist())


def solve_hours(height_m: float) -> float:
    return HOURS_AT_REF * float(height_m) / H_REF_M


def expected_peak_gb(h_discretized: float) -> float:
    """Scale the measured 3.1 GB peak with depth. Campaign Lx matches the gate."""
    depth = float(h_discretized) + BEDROCK_M
    depth_ref = MEASURED_H_M + BEDROCK_M
    return MEASURED_PEAK_GB * (depth / depth_ref) ** 2


def build() -> pd.DataFrame:
    physical = sobol.generate_truncated_sobol(
        N_POINTS,
        sampler_seed=sobol.DEFAULT_SAMPLER_SEED,
    )
    if len(physical) != N_POINTS:
        raise RuntimeError(f"truncated Sobol returned {len(physical)} rows, expected {N_POINTS}")
    rows = []
    seeds = assign_seeds(DESIGN_INTERIOR, N_POINTS)
    for point_index, sample in enumerate(physical):
        vs1, height, cov, rh, ahv, vs2 = (float(v) for v in sample)
        execution = sobol.derive_execution_parameters(Vs1=vs1, H=height)
        h_disc = float(execution.H_discretized)
        mem = expected_peak_gb(h_disc)
        for replicate in range(N_SEEDS):
            rows.append(
                {
                    "point_index": point_index,
                    "replicate_id": replicate,
                    "rf_seed": int(seeds[point_index, replicate]),
                    "prefix": PREFIX,
                    "Vs1": vs1,
                    "H": height,
                    "H_discretized": h_disc,
                    "f0_mesh": vs1 / (4.0 * h_disc),
                    "CoV": cov,
                    "rH": rh,
                    "aHV": ahv,
                    "Vs2": vs2,
                    "mem_high_gb": mem,
                }
            )
    out = pd.DataFrame(rows)
    if len(out) != N_POINTS * N_SEEDS:
        raise RuntimeError(f"manifest has {len(out)} rows, expected {N_POINTS * N_SEEDS}")
    if out["rf_seed"].nunique() != len(out):
        raise RuntimeError("interior seeds are not unique")
    return out


def main() -> None:
    df = build()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV} ({len(df)} rows)")


if __name__ == "__main__":
    main()
