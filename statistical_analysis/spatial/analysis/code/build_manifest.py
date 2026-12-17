"""Build the 64 Sobol point × 150 seed campaign table.

The source table is artifacts/seed_spatial_stats/sobol_points_256.csv. This
manifest keeps prefix 1-64 (points 0–63) and drops 65-128 and 129-256.
The first 30 random-field seeds of each point are the matching rows of
generate_rf_seed_matrix from neural-operator/data/sobol.py. Seeds 31–150
continue from a second stream so those first 30 are not redrawn.

Memory class uses the mem_high_gb column already stored on that point table.
A point is thick when H > 80 m or mem_high > 48 GB.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
REPO = HERE.parents[3]
POINTS_CSV = REPO / "artifacts" / "seed_spatial_stats" / "sobol_points_256.csv"
OUT_CSV = CAMPAIGN / "analysis" / "manifest" / "manifest_64x150.csv"

N_POINTS = 64
PREFIX = "1-64"
N_SEEDS = 150
N_EXISTING = 30
THICK_H_M = 80.0
THICK_MEM_GB = 48.0

sys.path.insert(0, str(REPO / "neural-operator" / "data"))
import sobol  # noqa: E402


def campaign_rf_seeds(n_points: int = N_POINTS) -> np.ndarray:
    """Return (n_points, 150) integer seeds. Column 0..29 match the 30-seed generator.

    The default is the 64-point campaign. The boundary manifest calls the same
    generator with 43 cells.
    """
    first = sobol.generate_rf_seed_matrix(
        n_points,
        N_EXISTING,
        seed=sobol.DEFAULT_RF_SEED_GENERATOR,
    )
    rng = np.random.default_rng([sobol.DEFAULT_RF_SEED_GENERATOR, N_SEEDS])
    extra = np.empty((n_points, N_SEEDS - N_EXISTING), dtype=np.int64)
    for i in range(n_points):
        used = {int(s) for s in first[i]}
        drawn: list[int] = []
        while len(drawn) < N_SEEDS - N_EXISTING:
            batch = rng.integers(
                sobol.RF_SEED_MIN,
                sobol.RF_SEED_MAX + 1,
                size=512,
                endpoint=False,
            )
            for value in batch:
                seed = int(value)
                if seed in used:
                    continue
                used.add(seed)
                drawn.append(seed)
                if len(drawn) == N_SEEDS - N_EXISTING:
                    break
        extra[i] = drawn
    return np.concatenate([first, extra], axis=1)


def build() -> pd.DataFrame:
    points = pd.read_csv(POINTS_CSV)
    points = points.loc[points["prefix"] == PREFIX].sort_values("point_index")
    if len(points) != N_POINTS:
        raise RuntimeError(f"{POINTS_CSV} prefix {PREFIX} has {len(points)} rows, expected {N_POINTS}")
    if not np.array_equal(points["point_index"].to_numpy(), np.arange(N_POINTS)):
        raise RuntimeError(f"prefix {PREFIX} is not points 0–{N_POINTS - 1}")
    physical = sobol.generate_physical_samples(
        N_POINTS,
        sampler_seed=sobol.DEFAULT_SAMPLER_SEED,
    )
    for col, idx in (("Vs1", 0), ("H", 1), ("CoV", 2), ("rH", 3), ("aHV", 4), ("Vs2", 5)):
        if not np.allclose(points[col].to_numpy(dtype=float), physical[:, idx], rtol=1e-6, atol=0.0):
            raise RuntimeError(f"Sobol column {col} does not match {POINTS_CSV.name}")
    seeds = campaign_rf_seeds()
    rows = []
    for i, point in points.iterrows():
        mem = float(point["mem_high_gb"])
        thick = float(point["H"]) > THICK_H_M or mem > THICK_MEM_GB
        for replicate, rf_seed in enumerate(seeds[int(point["point_index"])]):
            rows.append(
                {
                    "point_index": int(point["point_index"]),
                    "replicate_id": int(replicate),
                    "rf_seed": int(rf_seed),
                    "prefix": point["prefix"],
                    "Vs1": float(point["Vs1"]),
                    "H": float(point["H"]),
                    "H_discretized": float(point["H_discretized"]),
                    "CoV": float(point["CoV"]),
                    "rH": float(point["rH"]),
                    "aHV": float(point["aHV"]),
                    "Vs2": float(point["Vs2"]),
                    "mem_high_gb": mem,
                    "mem_class": "thick" if thick else "thin",
                }
            )
        del i
    out = pd.DataFrame(rows)
    if len(out) != N_POINTS * N_SEEDS:
        raise RuntimeError(f"manifest has {len(out)} rows, expected {N_POINTS * N_SEEDS}")
    return out


def main() -> None:
    df = build()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV} ({len(df)} rows)")


if __name__ == "__main__":
    main()
