"""Biased ACF, 150-seed coherence, and the Sobol manifest."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "statistical_analysis"))
sys.path.insert(0, str(REPO / "neural-operator" / "data"))

from spatial.analysis.code.boundary_manifest import build_manifest as build_boundary  # noqa: E402
from spatial.analysis.code.packing import n_parallel  # noqa: E402
from spatial.build_manifest import (  # noqa: E402
    DESIGN_BOUNDARY,
    DESIGN_INTERIOR,
    N_POINTS,
    N_SEEDS,
    OUT_CSV,
    build,
    expected_peak_gb,
    rf_seed,
)
from spatial.estimators import (  # noqa: E402
    between_seed_correlation,
    biased_acf,
    lag_mean_rho_cells,
    mean_biased_acf,
)


def test_biased_acf_has_no_length_correction():
    y = np.arange(1.0, 9.0)
    demeaned = y - y.mean()
    rho = biased_acf(demeaned + 0.0, n_lags=2)  # already zero-mean; demean again is a no-op
    sum_sq = float(np.dot(demeaned, demeaned))
    expected = np.array(
        [
            np.dot(demeaned[:-1], demeaned[1:]) / sum_sq,
            np.dot(demeaned[:-2], demeaned[2:]) / sum_sq,
        ]
    )
    n = y.size
    inflated = expected * np.array([n / (n - 1), n / (n - 2)])
    assert rho is not None
    np.testing.assert_allclose(rho, expected)
    assert not np.allclose(rho, inflated)


def test_mean_acf_weights_seeds_equally():
    quiet = np.zeros(8)
    quiet[0] = 1.0
    loud = quiet * 10.0
    Y = np.column_stack([quiet, loud])
    rho, _, n_used = mean_biased_acf(Y, n_lags=1)
    one = biased_acf(quiet, 1)
    assert n_used == 2
    assert one is not None
    np.testing.assert_allclose(rho, one)


def test_coherence_accepts_150_seeds():
    rng = np.random.default_rng(0)
    n_nodes, n_seeds, n_cells = 12, 150, 3
    Y = rng.normal(size=(n_cells, n_nodes, n_seeds))
    rho_bar = lag_mean_rho_cells(Y, np.ones(n_seeds), np.array([1, 2]))
    assert rho_bar.shape == (n_cells, 2)
    assert np.isfinite(rho_bar).all()
    _, rho, _, _ = between_seed_correlation(Y[0])
    assert rho.shape == (n_nodes, n_nodes)
    np.testing.assert_allclose(np.diag(rho), 1.0)


def test_interior_is_the_truncated_sobol_net():
    import sobol

    df = build()
    assert len(df) == N_POINTS * N_SEEDS
    got = df.drop_duplicates("point_index").sort_values("point_index")
    truncated = sobol.generate_truncated_sobol(N_POINTS, sampler_seed=sobol.DEFAULT_SAMPLER_SEED)
    np.testing.assert_allclose(
        got[["Vs1", "H", "CoV", "rH", "aHV", "Vs2"]].to_numpy(dtype=float),
        truncated,
    )
    filtered = sobol.generate_physical_samples(N_POINTS, sampler_seed=sobol.DEFAULT_SAMPLER_SEED)
    assert not np.allclose(got["H"].to_numpy(dtype=float), filtered[:, 1])
    mesh_f0 = got["Vs1"].to_numpy(dtype=float) / (4.0 * got["H_discretized"].to_numpy(dtype=float))
    np.testing.assert_allclose(got["f0_mesh"].to_numpy(dtype=float), mesh_f0)


def test_seeds_are_unique_across_interior_and_boundary():
    interior = build()
    boundary = build_boundary("legacy")
    seeds = np.concatenate([interior["rf_seed"].to_numpy(), boundary["rf_seed"].to_numpy()])
    assert len(seeds) == (64 + 43) * N_SEEDS
    assert len(np.unique(seeds)) == len(seeds)
    interior_0 = interior.loc[interior["point_index"] == 0, "rf_seed"].to_numpy()
    boundary_0 = boundary.loc[boundary["cell_id"] == "B01", "rf_seed"].to_numpy()
    assert not np.array_equal(interior_0, boundary_0)
    assert rf_seed(DESIGN_INTERIOR, 0, 0) != rf_seed(DESIGN_BOUNDARY, 0, 0)


def test_memory_follows_the_measured_gate_peak():
    assert expected_peak_gb(95.0) == pytest.approx(3.1)
    df = build()
    points = df.drop_duplicates("point_index")
    scaled = points["H_discretized"].map(expected_peak_gb)
    np.testing.assert_allclose(
        points["mem_high_gb"].to_numpy(dtype=float), scaled.to_numpy(dtype=float)
    )
    assert points["mem_high_gb"].max() < 10.0
    assert n_parallel(3.1) > 20


def test_manifest_has_one_row_per_point_and_seed():
    df = build()
    assert len(df) == N_POINTS * N_SEEDS
    assert "f0_mesh" in df.columns
    if not OUT_CSV.is_file():
        return
    on_disk = pd.read_csv(OUT_CSV)
    assert len(on_disk) == N_POINTS * N_SEEDS
    assert "f0_mesh" in on_disk.columns
