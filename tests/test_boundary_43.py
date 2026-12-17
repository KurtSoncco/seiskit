"""The 43 boundary cells: legacy list, Sobol list, composition, rank, criterion."""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "statistical_analysis"))
sys.path.insert(0, str(REPO / "neural-operator" / "data"))

from spatial.analysis.code.boundary_design import (  # noqa: E402
    BOUNDARY_DIR,
    BOUNDS_HI,
    BOUNDS_LO,
    INPUTS,
    N_TERMS,
    RV_MIN,
    _gains,
    basis,
    candidate_pool,
    design,
    feasible_grid,
    fixed_cells,
    fraction_beaten,
    full_grid,
    information,
    interior_points,
    legacy_weight,
    model_x,
    prediction_variance,
    sobol_weight,
    vertical_correlation,
)
from spatial.analysis.code.boundary_manifest import (  # noqa: E402
    N_SEEDS,
    build_manifest,
    solve_hours,
)
from spatial.analysis.code.boundary_stage2 import (  # noqa: E402
    extras,
    seeds_from_kurtosis,
)
from spatial.analysis.code.run_one import outdir, run_row  # noqa: E402

INPUT_COLS = list(INPUTS)
ADOPTED = BOUNDARY_DIR / "boundary_43_adopted.csv"
SOBOL_CSV = BOUNDARY_DIR / "boundary_43_sobol.csv"


def _keys(frame: pd.DataFrame) -> set[tuple]:
    return set(map(tuple, np.round(frame[INPUT_COLS].to_numpy(dtype=float), 6)))


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def test_legacy_matches_adopted_list():
    if not ADOPTED.is_file():
        pytest.skip("adopted boundary list is not in the repo")
    got = design("legacy")
    ref = _read(ADOPTED)
    assert list(got["cell_id"]) == list(ref["cell_id"])
    np.testing.assert_allclose(
        got[INPUT_COLS].to_numpy(dtype=float),
        ref[INPUT_COLS].to_numpy(dtype=float),
        atol=1e-3,
        rtol=0.0,
    )


def test_sobol_matches_file_and_is_stable_from_2_to_the_23():
    if not SOBOL_CSV.is_file():
        pytest.skip("sobol boundary list is not in the repo")
    at_23 = design("sobol", n_sobol=2**23)
    at_25 = design("sobol", n_sobol=2**25)
    ref = _read(SOBOL_CSV)
    assert _keys(at_23) == _keys(at_25)
    assert list(at_25["cell_id"]) == list(ref["cell_id"])
    np.testing.assert_allclose(
        at_25[INPUT_COLS].to_numpy(dtype=float),
        ref[INPUT_COLS].to_numpy(dtype=float),
        atol=1e-3,
        rtol=0.0,
    )


def test_composition_bounds_rule_and_rank():
    frame = design("legacy")
    assert (frame["role"] == "centre").sum() == 1
    assert (frame["role"] == "one_factor").sum() == 11
    assert (frame["role"] == "i_optimal").sum() == 31
    centre = frame.loc[frame["role"] == "centre", INPUT_COLS].to_numpy(dtype=float)[0]
    ends = frame.loc[frame["role"] == "one_factor", INPUT_COLS].to_numpy(dtype=float)
    for row in ends:
        assert int(np.sum(np.abs(row - centre) > 1e-8)) == 1
    phys = frame[INPUT_COLS].to_numpy(dtype=float)
    assert len(np.unique(np.round(phys, 6), axis=0)) == 43
    assert np.all(phys >= BOUNDS_LO - 1e-9)
    assert np.all(phys <= BOUNDS_HI + 1e-9)
    assert np.all(frame["rV"].to_numpy(dtype=float) >= RV_MIN - 0.001)
    # B08 is the replaced low-rH end: 44.7 / 22.36 = 1.9991 m.
    b08 = frame.loc[frame["cell_id"] == "B08"].iloc[0]
    assert b08["rH"] == 44.7
    assert abs(b08["rH"] / b08["aHV"] - 1.9991) < 5e-5
    interior = interior_points()
    for row in phys:
        assert not np.any(np.all(np.abs(interior - row) <= 1e-3, axis=1))
    rank = np.linalg.matrix_rank(basis(model_x(phys)), tol=1e-8)
    assert rank == N_TERMS


def test_greedy_beats_random_corners_and_gain_matches_the_drop():
    weight = legacy_weight()
    frame = design("legacy", weight=weight)
    fixed, _ = fixed_cells()
    pool = candidate_pool(fixed=fixed)
    interior = interior_points()
    chosen = frame.loc[frame["role"] == "i_optimal", INPUT_COLS].to_numpy(dtype=float)
    beaten = fraction_beaten(chosen, pool, interior, fixed, weight, n_draws=200, seed=123)
    assert beaten >= 0.95

    base = basis(model_x(np.vstack([interior, fixed])))
    inverse = np.linalg.inv(information(base))
    row = basis(model_x(pool[:1]))
    gain = float(_gains(row, inverse, weight)[0])
    drop = prediction_variance(base, weight) - prediction_variance(np.vstack([base, row]), weight)
    np.testing.assert_allclose(gain, drop, rtol=1e-9, atol=0.0)


def test_grid_filter_count():
    assert len(full_grid()) == 729
    assert len(feasible_grid()) == 405
    assert np.all(vertical_correlation(feasible_grid()) >= RV_MIN)


def test_manifest_is_6450_boundary_jobs_with_interior_seeds():
    manifest = build_manifest("legacy")
    assert len(manifest) == 43 * N_SEEDS
    assert manifest["is_boundary"].all()
    assert set(manifest["cell_id"]) == {f"B{i:02d}" for i in range(1, 44)}
    assert manifest.groupby("cell_id").size().eq(N_SEEDS).all()
    assert not manifest.duplicated(["cell_id", "rf_seed"]).any()
    hours = manifest.drop_duplicates("cell_id")["H"].map(solve_hours).sum() * N_SEEDS
    np.testing.assert_allclose(hours, manifest["solve_hours"].sum())


def test_boundary_output_names_do_not_collide_with_interior():
    assert outdir(23, 5).name == "23_5"
    assert outdir(0, 5, "B01").name == "B01_5"
    manifest = build_manifest("legacy")
    row = manifest[(manifest["cell_id"] == "B01") & (manifest["replicate_id"] == 0)].iloc[0]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        status = run_row(row, 200.0, dry_run=True)
    assert status == "dry-run"
    payload = buffer.getvalue()
    assert '"BC_width": 200.0' in payload
    assert '"Lx": 2400.0' in payload
    assert "B01_" in payload
    assert '"is_boundary": true' in payload


def test_seed_formula_is_one_plus_25_times_kurtosis_plus_two():
    kappa = np.array([0.0, 2.0, 6.0])
    got = seeds_from_kurtosis(kappa)
    np.testing.assert_allclose(got, [51.0, 101.0, 201.0])
    assert int(extras(np.array([51.0, 150.0, 150.1, 201.0]))[0]) == 0
    assert int(extras(np.array([51.0, 150.0, 150.1, 201.0]))[1]) == 0
    assert int(extras(np.array([51.0, 150.0, 150.1, 201.0]))[3]) == 51


def test_sobol_weight_has_no_seed_argument():
    import inspect

    assert "seed" not in inspect.signature(sobol_weight).parameters
