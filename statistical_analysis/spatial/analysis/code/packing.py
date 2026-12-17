"""Pack the 150-seed campaign onto Stampede spr nodes.

Each OpenSees solve asks for 2 MUMPS processes (see run_one.py). A point is
thick when the manifest says so (H > 80 m or mem_high > 48 GB): one solve on
the node, at least 60 GB, 48 h. Thin points share a node. The old 12-wide,
48 GB pack was a Savio cgroup; here the cap is the spr node (112 cores, 240 GB
usable) and two cores per solve.

This module writes task tables. It does not call sbatch.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
MANIFEST = CAMPAIGN / "analysis" / "manifest" / "manifest_64x150.csv"
TASK_DIR = CAMPAIGN / "analysis" / "tasks"

CPUS_PER_SOLVE = 2
HEADROOM = 1.3
NODE_MEM_GB = 240.0
NODE_CORES = 112
FALLBACK_THICK_MEM_GB = 60.0
THICK_WALL = "48:00:00"
THIN_WALL = "12:00:00"
N_SEEDS = 150
# Stage 1 is this one point, the column the 200 m buffer was checked on.
FIRST_POINT = 23
CPU_BINS = (2, 8, 16, 32, 56, 112)
MEM_BINS = (60, 80, 120, 160, 200, 240)


def n_parallel(mem_high_gb: float, mem_class: str) -> int:
    if mem_class == "thick":
        return 1
    by_mem = math.floor(NODE_MEM_GB / (mem_high_gb * HEADROOM))
    by_core = NODE_CORES // CPUS_PER_SOLVE
    return max(1, min(by_mem, by_core))


def mem_request_gb(mem_high_gb: float, mem_class: str, parallel: int) -> int:
    if mem_class == "thick":
        return int(math.ceil(max(FALLBACK_THICK_MEM_GB, mem_high_gb * HEADROOM)))
    return int(math.ceil(parallel * mem_high_gb * HEADROOM))


def _snap(value: int, bins: tuple[int, ...]) -> int:
    for edge in bins:
        if value <= edge:
            return edge
    return bins[-1]


def tasks_for(points: pd.DataFrame) -> pd.DataFrame:
    """One row per node assignment: a chunk of replicates of one point."""
    rows = []
    for point in points.itertuples(index=False):
        parallel = n_parallel(float(point.mem_high_gb), point.mem_class)
        mem = mem_request_gb(float(point.mem_high_gb), point.mem_class, parallel)
        wall = THICK_WALL if point.mem_class == "thick" else THIN_WALL
        for start in range(0, N_SEEDS, parallel):
            count = min(parallel, N_SEEDS - start)
            cpus = int(count * CPUS_PER_SOLVE)
            rows.append(
                {
                    "point_index": int(point.point_index),
                    "replicate_start": int(start),
                    "n_replicates": int(count),
                    "mem_class": point.mem_class,
                    "mem_gb": _snap(mem, MEM_BINS),
                    "cpus": _snap(cpus, CPU_BINS),
                    "wall": wall,
                }
            )
    return pd.DataFrame(rows)


def point_table(manifest: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """Inclusive point_index range. first=last=23 is the one-point experiment.
    first=0, last=63 is the 64-point stage that follows it."""
    pts = (
        manifest.loc[
            (manifest["point_index"] >= first) & (manifest["point_index"] <= last),
            ["point_index", "mem_high_gb", "mem_class"],
        ]
        .drop_duplicates("point_index")
        .sort_values("point_index")
    )
    return pts


def write_class_tables(manifest: pd.DataFrame, tag: str, first: int, last: int) -> list[Path]:
    """One task file per memory class and per identical Slurm request.

    An array shares one --mem and one --cpus-per-task, so tasks that need
    different allocations are not placed in the same file.
    """
    pts = point_table(manifest, first, last)
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for mem_class, group in pts.groupby("mem_class", sort=True):
        table = tasks_for(group)
        for (mem_gb, cpus, wall), chunk in table.groupby(["mem_gb", "cpus", "wall"], sort=True):
            path = TASK_DIR / f"tasks_{tag}_{mem_class}_{int(mem_gb)}_{int(cpus)}.tsv"
            chunk.to_csv(path, sep="\t", index=False)
            written.append(path)
            del wall
    return written


def main() -> None:
    p = argparse.ArgumentParser(description="Write Stampede task tables. Does not call sbatch.")
    p.add_argument("--tag", required=True, choices=("one", "pilot", "rest"))
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    args = p.parse_args()
    manifest = pd.read_csv(args.manifest)
    # The manifest is points 0–63. "rest" used to be 64–255; that block is not in the table.
    ranges = {"one": (FIRST_POINT, FIRST_POINT), "pilot": (0, 63), "rest": (64, 63)}
    first, last = ranges[args.tag]
    paths = write_class_tables(manifest, args.tag, first, last)
    for path in paths:
        frame = pd.read_csv(path, sep="\t")
        row = frame.iloc[0]
        print(
            f"{row.mem_class}\t{len(frame)}\t{path}\t{int(row.mem_gb)}\t{int(row.cpus)}\t{row.wall}"
        )


if __name__ == "__main__":
    main()
