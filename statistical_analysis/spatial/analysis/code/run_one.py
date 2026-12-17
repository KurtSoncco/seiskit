"""One Sobol-campaign solve: one manifest row, surface recorders only.

Geometry matches the thick-column gate: 2000 m variable zone, 1 m mesh,
surface stations every 2 m across that zone, absorbing wings from --bc-width.
OpenSees uses 2 MUMPS processes. Output is $SCRATCH/sobol_spatial/<point>_<seed>/
when SCRATCH is set, otherwise ./results under this directory.

Writes surface.h5 (time downsampled by 2) and timing.json, then deletes the
raw recorder text. Does not call sbatch.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
REPO = HERE.parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from seiskit.analysis import run_opensees_analysis  # noqa: E402
from seiskit.builder import build_model_data  # noqa: E402
from seiskit.config import AnalysisConfig  # noqa: E402
from seiskit.gaussian_field import _extend_profile, _generate_vs_variability_field  # noqa: E402

DX = 1.0
BEDROCK_M = 10.0
MOTION_FREQ = 3.0
LX_VARIABILITY = 2000.0
HALF_SPAN_NODES = 500
NODE_SPACING = 2.0
BATCH_TIMEOUT_SEC = 8 * 3600.0
MUMPS_PROCS = 2


def mesh(lx_variability: float, bc_width: float, thickness: float, vs1: float) -> dict:
    layer_1 = max(1, int(round(thickness / DX)))
    layer_2 = int(BEDROCK_M / DX)
    lz = (layer_1 + layer_2) * DX
    lx = lx_variability + 2.0 * bc_width
    f0 = vs1 / (4.0 * layer_1 * DX)
    duration = 50.0 if f0 < 1.0 else 30.0
    return {
        "layer_1": layer_1,
        "layer_2": layer_2,
        "Lz": lz,
        "Lx": lx,
        "Lx_variability": lx_variability,
        "BC_width": bc_width,
        "f0": f0,
        "duration": duration,
    }


def outdir(point_index: int, rf_seed: int, cell_id: str | None = None) -> Path:
    """Interior folders stay ``<point>_<seed>``. A boundary row passes its ``Bxx`` id."""
    label = cell_id if cell_id else int(point_index)
    scratch = os.environ.get("SCRATCH")
    if scratch:
        return Path(scratch) / "sobol_spatial" / f"{label}_{rf_seed}"
    return CAMPAIGN / "results" / f"{label}_{rf_seed}"


def _cell_id(row: pd.Series) -> str | None:
    if "cell_id" not in row.index:
        return None
    value = row["cell_id"]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    return text or None


def _surface_h5(record_dir: Path, dest: Path, dt: float) -> None:
    texts = sorted(record_dir.glob("row_y*_dof*.txt"))
    if not texts:
        raise FileNotFoundError(f"no surface recorder text in {record_dir}")
    # The gate records one surface row. Take the first file if several dofs appear.
    arr = np.loadtxt(texts[0])
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise RuntimeError(f"unexpected recorder shape {arr.shape} in {texts[0]}")
    time_col = arr[::2, 0]
    accel = arr[::2, 1:]
    with h5py.File(dest, "w") as h5:
        h5.create_dataset("time", data=time_col)
        h5.create_dataset("accel", data=accel, compression="gzip", compression_opts=4)
        h5.attrs["dt"] = float(dt) * 2.0
        h5.attrs["downsample"] = 2
        h5.attrs["source"] = texts[0].name
    for path in texts:
        path.unlink()


def run_row(row: pd.Series, bc_width: float, dry_run: bool) -> str:
    point = int(row["point_index"])
    rf_seed = int(row["rf_seed"])
    cell_id = _cell_id(row)
    h_disc = float(row["H_discretized"])
    vs1 = float(row["Vs1"])
    spec = mesh(LX_VARIABILITY, bc_width, h_disc, vs1)
    out = outdir(point, rf_seed, cell_id)
    if dry_run:
        payload = {"point_index": point, "rf_seed": rf_seed, "out": str(out), **spec}
        if cell_id is not None:
            payload["cell_id"] = cell_id
            payload["is_boundary"] = bool(row["is_boundary"])
            payload["role"] = str(row["role"])
        print(json.dumps(payload, indent=2))
        return "dry-run"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mesh.json").write_text(json.dumps(spec, indent=2))
    layer_1 = spec["layer_1"]
    vs_1d = np.array([vs1] * layer_1 + [float(row["Vs2"])] * spec["layer_2"])
    f0 = spec["f0"]
    duration = spec["duration"]
    lx, lz = spec["Lx"], spec["Lz"]
    t0 = time.time()
    vs_real, _, _, _, _ = _generate_vs_variability_field(
        vs_1d,
        LX_VARIABILITY,
        lz,
        DX,
        DX,
        float(row["rH"]),
        float(row["aHV"]),
        float(row["CoV"]),
        seed=rf_seed,
        dz_1D=DX,
        interlayer_seed=14,
        interlayer_amplitude=0.0,
    )
    vs_ext, _ = _extend_profile(vs_real, Lx=lx, dx=DX)
    config = AnalysisConfig(
        Ly=lz,
        Lx=lx,
        hx=DX,
        dt=0.01,
        duration=duration,
        motion_freq=MOTION_FREQ,
        motion_t_shift=0.5,
        damping_freqs=(min(f0, MOTION_FREQ), 10.0),
        damping_zeta=0.025,
        damping_method="global_avg",
        boundary_condition_type="2D",
        record_center_nodes=False,
        center_node_y_positions=[lz],
        record_lateral_span_at_center_depths=(HALF_SPAN_NODES, NODE_SPACING),
        record_all_surface_nodes=False,
        element_type="4node",
        solver_type="MumpsParallel",
        mumps_parallel_procs=MUMPS_PROCS,
        max_time_per_batch=BATCH_TIMEOUT_SEC,
    )
    model = build_model_data(
        config, vs_ext, np.full_like(vs_ext, 2000.0), np.full_like(vs_ext, 0.3)
    )
    task_id = f"sobol_{cell_id or point}_{rf_seed}"
    status = run_opensees_analysis(config, model, task_id, str(out))
    total_sec = time.time() - t0
    timing = {
        "point_index": point,
        "replicate_id": int(row["replicate_id"]),
        "rf_seed": rf_seed,
        "bc_width_m": bc_width,
        "status": status,
        "total_sec": total_sec,
        "total_hours": total_sec / 3600.0,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "mesh": spec,
    }
    if cell_id is not None:
        timing["cell_id"] = cell_id
        timing["is_boundary"] = bool(row["is_boundary"])
        timing["role"] = str(row["role"])
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    record_dir = out / task_id if (out / task_id).is_dir() else out
    _surface_h5(record_dir, out / "surface.h5", dt=0.01)
    # Zeta grids are full-domain arrays. The spatial paper keeps the surface trace.
    for leftover in out.glob("zeta_grid.npy"):
        leftover.unlink()
    shutil.rmtree(out / task_id, ignore_errors=True)
    return str(status)


def main() -> None:
    p = argparse.ArgumentParser(description="One campaign solve. Does not submit itself.")
    p.add_argument("--manifest", type=Path, default=CAMPAIGN / "analysis" / "manifest" / "manifest_64x150.csv")
    p.add_argument("--point-index", type=int, required=True)
    p.add_argument("--replicate-id", type=int, required=True)
    p.add_argument("--bc-width", type=float, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    df = pd.read_csv(args.manifest)
    hit = df[(df["point_index"] == args.point_index) & (df["replicate_id"] == args.replicate_id)]
    if len(hit) != 1:
        raise SystemExit(f"manifest row not found for point {args.point_index} replicate {args.replicate_id}")
    status = run_row(hit.iloc[0], args.bc_width, args.dry_run)
    if not args.dry_run and not str(status).lower().startswith("finished"):
        print(f"refusing success exit for status: {status}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
