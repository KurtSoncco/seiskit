"""Wide-domain ensemble: does the negative correlation lobe survive a larger aperture?

The 243-cell dataset (``emulator_first/second/third``) simulates a 500 m
variable zone but records only 101 surface nodes at 2 m (centre ±100 m). A
finite demeaned array produces a negative lobe on its own, so the hole effect
is tested here on a 4× wider recorded aperture with the same physics.

Changes vs the main dataset (everything else identical):

- Lx_variability = 1000 m (BC_width = 500 m each side, Lx = 2000 m).
- Recording: 401 nodes per row at 2 m (centre ±400 m) at the same two depths.

Cells (27): Vs1 = 230 m/s, aHV = 10, Height ∈ {15, 50, 100} m,
CoV ∈ {0.1, 0.2, 0.3}, rH ∈ {10, 30, 50} m — the factors that set the
correlation structure, including the centre cell of Table 4 (H = 50,
CoV = 0.2, rH = 30). Seeds 1–100, as in the main dataset (fields differ from
the main dataset because the generated domain is wider).

Total: 3 × 3 × 3 × 100 = 2,700 runs. Index order: Height → CoV → rH → seed.
Output: one H5 per index with the same layout as ``emulator_first`` (env
``WIDE_DOMAIN_H5_DIR``; default ``results/h5``). The χ ratios then go through
the same peak/TF extraction used for ``peak_analysis/join_master.h5``.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

from seiskit.analysis import run_opensees_analysis
from seiskit.builder import build_model_data
from seiskit.config import AnalysisConfig
from seiskit.gaussian_field import _extend_profile, _generate_vs_variability_field
from seiskit.plot_results import get_damping_zeta_grid

_EM = Path(__file__).resolve().parents[1] / "emulator_first" / "run_experiment.py"
_spec = importlib.util.spec_from_file_location("emulator_first_run", _EM)
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)

VS1 = 230.0
AHV = 10.0
HEIGHT_LIST = [15.0, 50.0, 100.0]
COV_LIST = [0.1, 0.2, 0.3]
RH_LIST = [10.0, 30.0, 50.0]
SEED_VALUES = list(range(1, 101))
TOTAL_COMBINATIONS = len(HEIGHT_LIST) * len(COV_LIST) * len(RH_LIST) * len(SEED_VALUES)

LX_VARIABILITY = 1000.0
BC_WIDTH = 500.0
HALF_SPAN_NODES = 200
NODE_SPACING = 2.0


def index_to_params(index: int) -> tuple[float, float, float, int]:
    if index < 0 or index >= TOTAL_COMBINATIONS:
        raise IndexError(f"index {index} outside 0..{TOTAL_COMBINATIONS - 1}")
    n_seed, n_rh, n_cov = len(SEED_VALUES), len(RH_LIST), len(COV_LIST)
    h_idx, r = divmod(index, n_cov * n_rh * n_seed)
    c_idx, r = divmod(r, n_rh * n_seed)
    rh_idx, s_idx = divmod(r, n_seed)
    return HEIGHT_LIST[h_idx], COV_LIST[c_idx], RH_LIST[rh_idx], SEED_VALUES[s_idx]


def h5_path(index: int) -> Path:
    base = os.getenv("WIDE_DOMAIN_H5_DIR")
    return (Path(base) if base else Path("results") / "h5") / f"run_{index}.h5"


def output_dir(index: int) -> Path:
    H, cov, rh, seed = index_to_params(index)
    name = f"H_{H:.0f}_CV_{cov:.2f}_rH_{rh:.0f}_s{seed}"
    base = os.getenv("WIDE_DOMAIN_OUTDIR")
    return Path(base) / f"run_{index}" / name if base else Path("results") / name


def run_case(index: int) -> str:
    t0 = time.time()
    H, cov, rh, seed = index_to_params(index)
    Vs2, dz_1D, dx, dz = 1500.0, 1.0, 1.0, 1.0
    Lx = LX_VARIABILITY + 2 * BC_WIDTH
    motion_freq = 3.0
    layer_1 = int(H / dz_1D)
    Vs_profile_1D = np.array([VS1] * layer_1 + [Vs2] * 10)
    Lz = layer_1 * dz_1D + 10 * dz_1D
    f0 = VS1 / (4 * H)
    duration = 50.0 if f0 < 1.0 else 30.0
    damping_freqs = (min(f0, motion_freq), 10.0)

    out = output_dir(index)
    out.mkdir(parents=True, exist_ok=True)
    task_id = f"wide_H{H:.0f}_CV{cov:.2f}_rH{rh:.0f}_s{seed}"
    print(
        f"[wide] {task_id} (index={index}) Lx={Lx} m, recorded ±{HALF_SPAN_NODES * NODE_SPACING:.0f} m"
    )

    np.random.seed(seed)
    Vs_real, _, _, _, bedrock_var = _generate_vs_variability_field(
        Vs_profile_1D,
        LX_VARIABILITY,
        Lz,
        dx,
        dz,
        rh,
        AHV,
        cov,
        seed=seed,
        dz_1D=dz_1D,
        interlayer_seed=14,
        interlayer_amplitude=0.0,
    )
    Vs_ext, _ = _extend_profile(Vs_real, Lx=Lx, dx=dx)
    bedrock_ext, _ = _extend_profile(bedrock_var.astype(float), Lx=Lx, dx=dx)
    bedrock_ext = bedrock_ext.astype(bool)

    config = AnalysisConfig(
        Ly=Lz,
        Lx=Lx,
        hx=dx,
        dt=0.01,
        duration=duration,
        motion_freq=motion_freq,
        motion_t_shift=0.5,
        damping_freqs=damping_freqs,
        damping_zeta=0.025,
        damping_method="global_avg",
        boundary_condition_type="2D",
        record_center_nodes=False,
        center_node_y_positions=[2.0, Lz],
        record_lateral_span_at_center_depths=(HALF_SPAN_NODES, NODE_SPACING),
        record_all_surface_nodes=False,
        element_type="4node",
        solver_type="Mumps",
    )
    zeta = get_damping_zeta_grid(
        Vs_ext, "global_avg", Lx, Lz, dx, dz, bedrock_mask=bedrock_ext, config=config
    )
    model = build_model_data(
        config, Vs_ext, np.full_like(Vs_ext, 2000.0), np.full_like(Vs_ext, 0.3)
    )
    result = run_opensees_analysis(config, model, task_id, str(out))

    recorder_dir = out / task_id
    if recorder_dir.exists():
        em._write_h5(
            h5_path(index),
            index=index,
            Vs1=VS1,
            CoV=cov,
            rh=rh,
            aHV=AHV,
            seed=seed,
            Vs_profile_1D=Vs_profile_1D,
            Vs_extended=Vs_ext,
            zeta_grid=zeta,
            recorder_dir=recorder_dir,
            Lx=Lx,
            Lz=Lz,
            dx=dx,
            dz=dz,
            dt=config.dt,
            task_id=task_id,
        )
        import h5py

        with h5py.File(h5_path(index), "a") as f:
            f["params"].attrs["Height"] = H
            f["params"].attrs["half_span_nodes"] = HALF_SPAN_NODES
            f["params"].attrs["node_spacing_m"] = NODE_SPACING
            f["params"].attrs["Lx_variability"] = LX_VARIABILITY
    run_dir = out.parent if os.getenv("WIDE_DOMAIN_OUTDIR") else None
    if run_dir is not None and run_dir.exists():
        em._archive_run_dir(run_dir, Path(os.environ["WIDE_DOMAIN_OUTDIR"]) / "archives", index)
    print(f"[wide] done: {result} | {em._fmt_hms(time.time() - t0)}")
    return result


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--index", type=int, default=None)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    em._configure_slurm_environment()
    em._install_sigterm_handler()
    args = _parse_args()
    idx = args.index
    if idx is None:
        env = os.getenv("SLURM_ARRAY_TASK_ID") or os.getenv("PARALLEL_SEQ")
        idx = int(env) - (1 if os.getenv("PARALLEL_SEQ") else 0) if env else None
    if idx is None:
        print(f"provide --index 0..{TOTAL_COMBINATIONS - 1}", file=sys.stderr)
        sys.exit(1)
    if not args.force and h5_path(idx).exists():
        print(f"[idempotent] index {idx} already has H5; skipping.")
        sys.exit(0)
    run_case(idx)
    sys.exit(0)
