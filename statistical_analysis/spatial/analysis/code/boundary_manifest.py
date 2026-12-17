"""Manifest, dry-run job list, and Stampede3 packing for the 43 boundary cells.

Same seeding scheme as the interior (30 seeds from the shared generator, then
120 more that do not redraw those). Output ids are B01–B43. This module does
not call sbatch and does not run OpenSees.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
REPO = HERE.parents[3]
BOUNDARY_DIR = CAMPAIGN / "analysis" / "boundary"
MANIFEST_CSV = CAMPAIGN / "analysis" / "manifest" / "manifest_boundary_43x150.csv"
JOBS_TSV = CAMPAIGN / "analysis" / "tasks" / "boundary_jobs.tsv"
TASK_DIR = CAMPAIGN / "analysis" / "tasks" / "boundary"
DRY_RUN_JSON = BOUNDARY_DIR / "boundary_dry_run.json"
SMOKE_LOG = BOUNDARY_DIR / "smoke_log.txt"
SMOKE_MEMORY = BOUNDARY_DIR / "smoke_memory.json"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "neural-operator" / "data"))
import sobol  # noqa: E402
from boundary_design import N_CELLS, design  # noqa: E402
from build_manifest import N_SEEDS, campaign_rf_seeds  # noqa: E402

BC_WIDTH_M = 200.0
LX_VARIABILITY_M = 2000.0
# Stampede3 skx: 48 cores, 192 GB. Two cores per solve, so 24 solves fill a node.
SKX_CORES = 48
SKX_MEM_GB = 192.0
CPUS_PER_SOLVE = 2
MAX_SOLVES = SKX_CORES // CPUS_PER_SOLVE
HEADROOM = 1.3
ACCOUNT = "TG-CIV260015"
PARTITION = "skx"
# Wall time per solve, from the interior timing fit.
HOURS_AT_REF = 12.7
H_REF_M = 95.25
# Anchor fill-in model (em8100 phase 1): 1.61 GB at Lx=1500 m, Lz=25 m.
ANCHOR_MEM_GB = 1.61
ANCHOR_NX = 1503
ANCHOR_NZ = 27


def solve_hours(height_m: float) -> float:
    return HOURS_AT_REF * float(height_m) / H_REF_M


def mem_high_gb(h_discretized: float, bc_width: float = BC_WIDTH_M) -> float:
    """Per-solve memory from the anchor fill-in model, on the campaign mesh."""
    lx = LX_VARIABILITY_M + 2.0 * bc_width
    lz = float(h_discretized) + 10.0
    nx = int(lx / 1.0) + 3  # ndivx = int(Lx/hx)+2, nodes = ndivx+1
    nz = int(lz / 1.0) + 2  # ndivy = int(Lz/hy)+1, nodes = ndivy+1
    return ANCHOR_MEM_GB * (nx / ANCHOR_NX) * (nz / ANCHOR_NZ) ** 2


def solves_per_node(mem_gb: float, measured_gb: float | None = None) -> int:
    """Pack from measured H=100 m peak memory when it exists, else the model."""
    footprint = measured_gb if measured_gb is not None else mem_gb
    by_mem = math.floor(SKX_MEM_GB / (footprint * HEADROOM))
    return max(1, min(MAX_SOLVES, by_mem))


def _measured_peak() -> dict | None:
    if not SMOKE_MEMORY.is_file():
        return None
    payload = json.loads(SMOKE_MEMORY.read_text())
    if payload.get("measured") and payload.get("peak_gb"):
        return payload
    return None


def build_manifest(method: str = "legacy") -> pd.DataFrame:
    cells = design(method).reset_index(drop=True)
    if len(cells) != N_CELLS:
        raise RuntimeError(f"{len(cells)} cells, expected {N_CELLS}")
    seeds = campaign_rf_seeds(N_CELLS)
    rows = []
    for i, cell in cells.iterrows():
        execution = sobol.derive_execution_parameters(Vs1=float(cell["Vs1"]), H=float(cell["H"]))
        mem = mem_high_gb(execution.H_discretized)
        for replicate, rf_seed in enumerate(seeds[int(i)]):
            row = {
                "cell_id": cell["cell_id"],
                "point_index": int(i),
                "replicate_id": int(replicate),
                "rf_seed": int(rf_seed),
                "role": cell["role"],
                "varied": cell["varied"],
                "is_boundary": True,
                "Vs1": float(cell["Vs1"]),
                "H": float(cell["H"]),
                "H_discretized": float(execution.H_discretized),
                "CoV": float(cell["CoV"]),
                "rH": float(cell["rH"]),
                "aHV": float(cell["aHV"]),
                "Vs2": float(cell["Vs2"]),
                "mem_high_gb": mem,
                "solve_hours": solve_hours(float(cell["H"])),
            }
            rows.append(row)
        del i
    out = pd.DataFrame(rows)
    if len(out) != N_CELLS * N_SEEDS:
        raise RuntimeError(f"manifest has {len(out)} rows, expected {N_CELLS * N_SEEDS}")
    return out


def write_manifest(method: str = "legacy", path: Path = MANIFEST_CSV) -> pd.DataFrame:
    frame = build_manifest(method)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"wrote {path} ({len(frame)} rows)")
    return frame


def write_job_list(manifest: pd.DataFrame, path: Path = JOBS_TSV) -> dict:
    """One row per solve, in cell order. Hours use 12.7 h × H / 95.25 m."""
    jobs = manifest[
        [
            "cell_id",
            "point_index",
            "replicate_id",
            "rf_seed",
            "role",
            "is_boundary",
            "H",
            "H_discretized",
            "solve_hours",
            "mem_high_gb",
        ]
    ].copy()
    jobs = jobs.rename(columns={"H": "H_m"})
    path.parent.mkdir(parents=True, exist_ok=True)
    jobs.to_csv(path, sep="\t", index=False)
    total_hours = float(jobs["solve_hours"].sum())
    summary = {
        "n_jobs": int(len(jobs)),
        "n_cells": int(jobs["cell_id"].nunique()),
        "seeds_per_cell": N_SEEDS,
        "solve_hours": total_hours,
        "service_units_at_24_per_node": total_hours / MAX_SOLVES,
        "hours_model": f"{HOURS_AT_REF} h * H / {H_REF_M} m",
        "bc_width_m": BC_WIDTH_M,
        "jobs": str(path),
    }
    DRY_RUN_JSON.parent.mkdir(parents=True, exist_ok=True)
    DRY_RUN_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"dry run: {summary['n_jobs']} jobs, "
        f"{summary['solve_hours']:.0f} solve-hours, "
        f"about {summary['service_units_at_24_per_node']:.0f} SU at 24 solves/node"
    )
    print(f"wrote {path}")
    print(f"wrote {DRY_RUN_JSON}")
    return summary


def slurm_time(hours: float) -> str:
    seconds = max(60, int(math.ceil(hours * 3600.0)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def write_task_tables(manifest: pd.DataFrame) -> list[dict]:
    """One task file per cell and per identical allocation. Longest H first.

    Packing uses smoke_memory.json when that file records a measured peak.
    Otherwise it uses the anchor fill-in model and caps at 24 solves per node.
    """
    measured = _measured_peak()
    measured_gb = None
    measured_h = None
    if measured is not None:
        measured_gb = float(measured["peak_gb"])
        measured_h = float(measured.get("H_discretized", 100.0))
    cells = (
        manifest.drop_duplicates("cell_id")
        .sort_values(["H", "cell_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    plans = []
    for cell in cells.itertuples(index=False):
        mem = float(cell.mem_high_gb)
        footprint = mem
        if measured_gb is not None and measured_h:
            # Scale the measured H=100 m peak with the same nz^2 fill-in.
            footprint = measured_gb * (mem / mem_high_gb(measured_h))
        parallel = solves_per_node(footprint)
        wall = slurm_time(float(cell.solve_hours))
        chunks = []
        for start in range(0, N_SEEDS, parallel):
            count = min(parallel, N_SEEDS - start)
            chunks.append((start, count))
        # Split the partial last chunk only when its width differs, matching
        # the interior packer: an array shares one --cpus-per-task.
        by_width: dict[int, list[tuple[int, int]]] = {}
        for start, count in chunks:
            by_width.setdefault(count if count == parallel else count, []).append((start, count))
        for count, group in by_width.items():
            cpus = count * CPUS_PER_SOLVE
            mem_request = int(math.ceil(min(SKX_MEM_GB, count * footprint * HEADROOM)))
            table = pd.DataFrame(
                [
                    {
                        "point_index": int(cell.point_index),
                        "replicate_start": int(start),
                        "n_replicates": int(n),
                        "cell_id": cell.cell_id,
                    }
                    for start, n in group
                ]
            )
            path = TASK_DIR / f"tasks_{cell.cell_id}_{mem_request}_{cpus}.tsv"
            table.to_csv(path, sep="\t", index=False)
            plans.append(
                {
                    "cell_id": cell.cell_id,
                    "H_m": float(cell.H),
                    "n_tasks": len(table),
                    "mem_gb": mem_request,
                    "cpus": cpus,
                    "wall": wall,
                    "path": path,
                    "solves_per_node": count,
                }
            )
    return plans


def sbatch_lines(plans: list[dict], script: Path) -> list[str]:
    lines = []
    for plan in plans:
        table = plan["path"].name
        n = plan["n_tasks"]
        line = (
            f"sbatch --job-name=bdy_{plan['cell_id']} --account={ACCOUNT} "
            f"--partition={PARTITION} --nodes=1 --ntasks=1 "
            f"--cpus-per-task={plan['cpus']} --mem={plan['mem_gb']}G --time={plan['wall']} "
            f"--array=0-{n - 1} "
            f"--export=ALL,BC_WIDTH={BC_WIDTH_M:.0f},TASK_TABLE={table} "
            f"{script} run"
        )
        lines.append(line)
    return lines


def smoke_cells(manifest: pd.DataFrame) -> pd.DataFrame:
    """B01 and one H = 100 m cell, two seeds each."""
    centre = manifest[manifest["cell_id"] == "B01"].nsmallest(2, "replicate_id")
    thick = manifest[np.isclose(manifest["H"], 100.0)]
    if thick.empty:
        raise RuntimeError("no H = 100 m boundary cell")
    cell_id = thick["cell_id"].iloc[0]
    tall = thick[thick["cell_id"] == cell_id].nsmallest(2, "replicate_id")
    return pd.concat([centre, tall], ignore_index=True)


def write_smoke_log(manifest: pd.DataFrame) -> Path:
    """Dry-run the four smoke jobs. Record that the solves were not started.

    This machine has about 15 GB of RAM. The fill-in model puts one H = 100 m
    solve well above that, so the OpenSees smoke test stays on Stampede.
    """
    from run_one import run_row

    rows = smoke_cells(manifest)
    chunks = []
    for row in rows.itertuples(index=False):
        series = manifest[
            (manifest["cell_id"] == row.cell_id) & (manifest["replicate_id"] == row.replicate_id)
        ].iloc[0]
        chunks.append(f"# {series['cell_id']} replicate {int(series['replicate_id'])}")
        # run_row prints the mesh JSON. Capture it by calling and reading nothing
        # extra: print goes to stdout, so run under a redirect in the shell.
        spec_hours = solve_hours(float(series["H"]))
        chunks.append(
            json.dumps(
                {
                    "cell_id": series["cell_id"],
                    "role": series["role"],
                    "replicate_id": int(series["replicate_id"]),
                    "rf_seed": int(series["rf_seed"]),
                    "H_m": float(series["H"]),
                    "H_discretized_m": float(series["H_discretized"]),
                    "mem_high_gb_model": float(series["mem_high_gb"]),
                    "solve_hours_model": spec_hours,
                    "is_boundary": True,
                }
            )
        )
        del series
    note = (
        "OpenSees smoke solves were not started. Estimated peak memory for an "
        "H=100 m cell is the mem_high_gb_model above, and this host has 15 GB. "
        "No measured wall time or peak memory is available until the four jobs "
        "run on Stampede (B01 and one H=100 m cell, two seeds each)."
    )
    text = "\n".join(chunks + ["", note])
    mesh_lines = [text, "", "# run_one dry-run (1 m mesh, 200 m buffer, no OpenSees)", ""]
    for row in rows.itertuples(index=False):
        series = manifest[
            (manifest["cell_id"] == row.cell_id) & (manifest["replicate_id"] == row.replicate_id)
        ].iloc[0]
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            run_row(series, BC_WIDTH_M, dry_run=True)
        mesh_lines.append(buffer.getvalue().rstrip())
        mesh_lines.append("")
    body = "\n".join(mesh_lines)
    SMOKE_LOG.write_text(body)
    print(body)
    print(f"wrote {SMOKE_LOG}")
    return SMOKE_LOG


def main() -> None:
    parser = argparse.ArgumentParser(description="Boundary manifest and dry run. Does not call sbatch.")
    parser.add_argument("--method", choices=("legacy", "sobol"), default="legacy")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Print sbatch lines, longest cells first.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--script", type=Path, default=CAMPAIGN / "stampede_boundary.sh")
    args = parser.parse_args()
    manifest = write_manifest(args.method)
    if args.manifest_only:
        return
    summary = write_job_list(manifest)
    if args.plan:
        plans = write_task_tables(manifest)
        summary["n_sbatch_arrays"] = len(plans)
        summary["packed_from"] = "anchor fill-in model" if _measured_peak() is None else "measured H=100 m peak"
        summary["solves_per_node_cap"] = MAX_SOLVES
        thick = max(plans, key=lambda item: item["H_m"])
        summary["longest_cell"] = thick["cell_id"]
        summary["longest_H_m"] = thick["H_m"]
        summary["longest_solves_per_node"] = thick["solves_per_node"]
        DRY_RUN_JSON.write_text(json.dumps(summary, indent=2) + "\n")
        for line in sbatch_lines(plans, args.script):
            print(line)
    if args.smoke:
        write_smoke_log(manifest)


if __name__ == "__main__":
    main()
