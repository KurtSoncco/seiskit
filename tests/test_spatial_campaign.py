"""Biased ACF, 150-seed coherence, and the Sobol manifest."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "statistical_analysis"))
sys.path.insert(0, str(REPO / "neural-operator" / "data"))

from spatial.build_manifest import N_POINTS, N_SEEDS, OUT_CSV, build  # noqa: E402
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


def test_manifest_matches_sobol_table_and_extends_30_seeds():
    import sobol

    df = build()
    assert len(df) == N_POINTS * N_SEEDS
    points = pd.read_csv(REPO / "artifacts" / "seed_spatial_stats" / "sobol_points_256.csv")
    points = points.loc[points["prefix"] == "1-64"].sort_values("point_index")
    got = df.drop_duplicates("point_index").sort_values("point_index")
    for col in ("Vs1", "H", "CoV", "rH", "aHV", "Vs2"):
        np.testing.assert_allclose(got[col].to_numpy(), points[col].to_numpy(), rtol=1e-6, atol=0.0)
    first30 = sobol.generate_rf_seed_matrix(N_POINTS, 30, seed=sobol.DEFAULT_RF_SEED_GENERATOR)
    head = (
        df[df["replicate_id"] < 30]
        .sort_values(["point_index", "replicate_id"])["rf_seed"]
        .to_numpy()
        .reshape(N_POINTS, 30)
    )
    np.testing.assert_array_equal(head, first30)
    assert df["mem_class"].isin(["thin", "thick"]).all()
    assert (df.groupby("point_index").size() == N_SEEDS).all()


def test_manifest_file_written():
    if not OUT_CSV.is_file():
        df = build()
        df.to_csv(OUT_CSV, index=False)
    df = pd.read_csv(OUT_CSV)
    assert len(df) == N_POINTS * N_SEEDS


def test_paper1_modules_import_after_deletions():
    root = REPO / "statistical_analysis" / "full_paper"
    code = root / "analysis" / "code"
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(code))
    import chi_ngboost.train_seed_mean  # noqa: F401
    import chi_ngboost.train_spread  # noqa: F401
    import chi_spatial.literature_coherence  # noqa: F401
    import chi_spatial.spatial_acf  # noqa: F401
    import chi_spatial.spatial_coherence  # noqa: F401
    assert not (code / "chi_sr").exists()
    assert not (code / "chi_qbm").exists()
    assert not (code / "chi_joint").exists()
    assert (REPO / "statistical_analysis" / "conference_paper").is_dir()
