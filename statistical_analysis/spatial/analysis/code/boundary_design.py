"""43 boundary soils for the spatial pilot.

The interior is the first 64 scrambled Sobol points (seed 42) through the
truncated marginals. It fills probability, so the edges are thin. These 43
cells anchor a full quadratic in the six scaled coordinates. They are not a
population sample and do not enter averages across soils.

``W_METHOD`` selects how the prediction-variance weight ``W`` is estimated.

- ``legacy``: 20,000 uniform draws in the coordinate box, rejection-sampled
  onto the soils that can exist, ``LEGACY_SEED``. This is the adopted list.
- ``sobol``: unscrambled Sobol points in that box (no seed). The picks are
  the same from 2**23 points onward; the stored list uses 2**25.

The reference ``make_boundary_43.py`` is not in this repository. The seeds
and the candidate order below are the ones this generator uses.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
REPO = HERE.parents[3]
BOUNDARY_DIR = CAMPAIGN / "analysis" / "boundary"

sys.path.insert(0, str(REPO / "neural-operator" / "data"))
import sobol  # noqa: E402

INPUTS = ("Vs1", "H", "CoV", "rH", "aHV", "Vs2")
BOUNDS_LO = np.array([100.0, 15.0, 0.10, 10.0, 10.0, 760.0])
CENTRE = np.array([190.0, 57.5, 0.20, 55.0, 22.36, 1068.0])
BOUNDS_HI = np.array([360.0, 100.0, 0.30, 100.0, 50.0, 1500.0])
# Low rH at the centre aHV gives rV = 10/22.36 < 2. 44.7 m puts rV at 2 m
# within the 0.001 m tolerance (44.7/22.36 = 1.9991).
RH_LOW_REPLACEMENT = 44.7
RV_MIN = 2.0
# High aHV at the centre rH gives rV = 55/50 = 1.1 m, so that end is dropped.
N_FIXED = 12
N_ADD = 31
N_CELLS = N_FIXED + N_ADD
N_TERMS = 28
RIDGE = 1e-6
LEGACY_SEED = 42
LEGACY_DRAWS = 20_000
SOBOL_POINTS = 2**25
W_METHOD = "legacy"

# Analytic bounds of the six coordinates, then scaled to [0, 1] and mapped to [-1, 1].
COORD_LO = np.array(
    [
        np.log(15.0),
        np.log(0.25),
        np.log(760.0 / 360.0),
        0.10,
        np.log(0.1),
        np.log(0.2),
    ]
)
COORD_HI = np.array(
    [
        np.log(100.0),
        np.log(6.0),
        np.log(15.0),
        0.30,
        np.log(100.0 / 15.0),
        np.log(10.0),
    ]
)

COLUMNS = ("cell_id", "role", "varied", *INPUTS, "rV", "f0")


def physical_from_u(u: np.ndarray) -> np.ndarray:
    """Invert a point in the scaled coordinate box to the six inputs."""
    coords = COORD_LO + np.asarray(u, dtype=float) * (COORD_HI - COORD_LO)
    height = np.exp(coords[..., 0])
    f0 = np.exp(coords[..., 1])
    vs1 = 4.0 * height * f0
    vs2 = vs1 * np.exp(coords[..., 2])
    cov = coords[..., 3]
    rh = height * np.exp(coords[..., 4])
    rv = np.exp(coords[..., 5])
    ahv = rh / rv
    return np.stack([vs1, height, cov, rh, ahv, vs2], axis=-1)


def inside_bounds(phys: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Soils that can exist: every input inside its design range."""
    phys = np.asarray(phys, dtype=float)
    return np.all((phys >= BOUNDS_LO - tol) & (phys <= BOUNDS_HI + tol), axis=-1)


def model_x(phys: np.ndarray) -> np.ndarray:
    """Six coordinates scaled to [-1, 1]. Raises if a soil leaves the analytic box."""
    phys = np.atleast_2d(np.asarray(phys, dtype=float))
    vs1 = phys[:, 0]
    height = phys[:, 1]
    f0 = vs1 / (4.0 * height)
    rh = phys[:, 3]
    rv = rh / phys[:, 4]
    coords = np.column_stack(
        [
            np.log(height),
            np.log(f0),
            np.log(phys[:, 5] / vs1),
            phys[:, 2],
            np.log(rh / height),
            np.log(rv),
        ]
    )
    u = (coords - COORD_LO) / (COORD_HI - COORD_LO)
    if np.any(u < -1e-8) or np.any(u > 1.0 + 1e-8):
        raise RuntimeError(
            f"coordinate outside the analytic box: min {u.min():.3e}, max {u.max():.3e}"
        )
    return 2.0 * np.clip(u, 0.0, 1.0) - 1.0


def basis(x: np.ndarray) -> np.ndarray:
    """Full quadratic: intercept, 6 linear, 6 squares, 15 interactions."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    n, d = x.shape
    if d != 6:
        raise ValueError(f"expected 6 coordinates, got {d}")
    parts = [np.ones((n, 1)), x, x**2]
    inter = [(x[:, i] * x[:, j])[:, None] for i in range(d) for j in range(i + 1, d)]
    out = np.hstack(parts + inter)
    if out.shape[1] != N_TERMS:
        raise RuntimeError(f"basis has {out.shape[1]} columns, expected {N_TERMS}")
    return out


def vertical_correlation(phys: np.ndarray) -> np.ndarray:
    phys = np.atleast_2d(np.asarray(phys, dtype=float))
    return phys[:, 3] / phys[:, 4]


def full_grid() -> np.ndarray:
    """3^6 soils: each input at its low bound, its centre, and its high bound."""
    axes = [np.array([BOUNDS_LO[i], CENTRE[i], BOUNDS_HI[i]]) for i in range(6)]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack([axis.ravel() for axis in mesh], axis=1)


def feasible_grid() -> np.ndarray:
    """Drop soils with rV < 2 m. The 1 m mesh needs two elements in the vertical.

    405 of the 729 grid soils remain. The low-rH end is not on the grid
    (rH = 44.7 m); with that replacement the admissible set has 406 soils.
    """
    grid = full_grid()
    keep = vertical_correlation(grid) >= RV_MIN
    return grid[keep]


def fixed_cells() -> tuple[np.ndarray, list[str]]:
    """Centre, then each input at its low end and its high end.

    The low-rH end is moved to 44.7 m. The high-aHV end is omitted.
    Returns 12 rows and the input that moves (empty at the centre).
    """
    rows = [CENTRE.copy()]
    varied = [""]
    for i, name in enumerate(INPUTS):
        for tag, level in (("low", BOUNDS_LO), ("high", BOUNDS_HI)):
            if name == "aHV" and tag == "high":
                continue
            row = CENTRE.copy()
            if name == "rH" and tag == "low":
                row[i] = RH_LOW_REPLACEMENT
            else:
                row[i] = level[i]
            rows.append(row)
            varied.append(name)
    out = np.vstack(rows)
    if len(out) != N_FIXED:
        raise RuntimeError(f"{len(out)} fixed cells, expected {N_FIXED}")
    return out, varied


def interior_points() -> np.ndarray:
    """First 64 scrambled Sobol points, seed 42, truncated marginals."""
    return sobol.generate_truncated_sobol(64, sampler_seed=sobol.DEFAULT_SAMPLER_SEED)


def _on_rows(phys: np.ndarray, rows: np.ndarray, atol: float = 1e-8) -> np.ndarray:
    """True where a soil matches one of ``rows``."""
    phys = np.atleast_2d(np.asarray(phys, dtype=float))
    hit = np.zeros(len(phys), dtype=bool)
    for row in rows:
        hit |= np.all(np.abs(phys - row) <= atol, axis=1)
    return hit


def candidate_pool(grid: np.ndarray | None = None, fixed: np.ndarray | None = None) -> np.ndarray:
    """Feasible grid soils that are not already one of the 12 fixed cells."""
    grid = feasible_grid() if grid is None else grid
    fixed = fixed_cells()[0] if fixed is None else fixed
    return grid[~_on_rows(grid, fixed)]


def information(features: np.ndarray) -> np.ndarray:
    return features.T @ features + RIDGE * np.eye(features.shape[1])


def prediction_variance(features: np.ndarray, weight: np.ndarray) -> float:
    """trace(W M^{-1}), M = FᵀF + 10^{-6} I."""
    solved = np.linalg.solve(information(features), weight)
    return float(np.trace(solved))


def _gains(features: np.ndarray, inverse: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Sherman–Morrison drop in trace(W M^{-1}) from adding each row."""
    sandwich = inverse @ weight @ inverse
    numer = np.einsum("ij,ij->i", features @ sandwich, features)
    denom = 1.0 + np.einsum("ij,ij->i", features @ inverse, features)
    return numer / denom


def greedy_indices(
    pool_x: np.ndarray,
    base_x: np.ndarray,
    weight: np.ndarray,
    n_add: int = N_ADD,
) -> list[int]:
    """Add the candidate with the largest variance drop, never repeating a cell."""
    chosen: list[int] = []
    remaining = np.ones(len(pool_x), dtype=bool)
    base = basis(base_x)
    pool_basis = basis(pool_x)
    blocks = [base]
    for _ in range(n_add):
        current = np.vstack(blocks)
        inverse = np.linalg.inv(information(current))
        live = np.flatnonzero(remaining)
        scores = _gains(pool_basis[live], inverse, weight)
        # np.argmax keeps the lowest index when scores tie.
        pick = int(live[int(np.argmax(scores))])
        remaining[pick] = False
        chosen.append(pick)
        blocks.append(pool_basis[pick : pick + 1])
    return chosen


def legacy_weight(n_draws: int = LEGACY_DRAWS, seed: int = LEGACY_SEED) -> np.ndarray:
    """W from ``n_draws`` uniform feasible coordinate-box draws."""
    rng = np.random.default_rng(seed)
    kept: list[np.ndarray] = []
    total = 0
    while total < n_draws:
        draw = rng.random((max(n_draws, 65_536), 6))
        mask = inside_bounds(physical_from_u(draw))
        if not np.any(mask):
            continue
        take = draw[mask]
        kept.append(take)
        total += len(take)
    u = np.vstack(kept)[:n_draws]
    features = basis(2.0 * u - 1.0)
    return (features.T @ features) / len(u)


def sobol_weight(n_points: int = SOBOL_POINTS) -> np.ndarray:
    """W from the first ``n_points`` unscrambled Sobol points, feasible ones kept.

    No seed. ``n_points`` has to be a power of two so each batch is balanced.
    """
    if n_points <= 0 or n_points & (n_points - 1):
        raise ValueError("n_points must be a positive power of two")
    engine = qmc.Sobol(d=6, scramble=False)
    acc = np.zeros((N_TERMS, N_TERMS))
    n_kept = 0
    batch = 2**18
    seen = 0
    while seen < n_points:
        draw = engine.random(batch)
        seen += batch
        mask = inside_bounds(physical_from_u(draw))
        if not np.any(mask):
            continue
        features = basis(2.0 * draw[mask] - 1.0)
        acc += features.T @ features
        n_kept += len(features)
    if n_kept == 0:
        raise RuntimeError("no feasible Sobol points")
    return acc / n_kept


def weight_matrix(method: str = W_METHOD, n_sobol: int = SOBOL_POINTS) -> np.ndarray:
    if method == "legacy":
        return legacy_weight()
    if method == "sobol":
        return sobol_weight(n_sobol)
    raise ValueError("method must be 'legacy' or 'sobol'")


def design(
    method: str = W_METHOD,
    n_sobol: int = SOBOL_POINTS,
    weight: np.ndarray | None = None,
) -> pd.DataFrame:
    """43 cells: 1 centre, 11 one-factor ends, 31 I-optimal complements."""
    fixed, varied = fixed_cells()
    pool = candidate_pool(fixed=fixed)
    interior = interior_points()
    weight = weight_matrix(method, n_sobol) if weight is None else weight
    base = np.vstack([interior, fixed])
    picks = greedy_indices(model_x(pool), model_x(base), weight, N_ADD)
    added = pool[np.array(picks)]
    soils = np.vstack([fixed, added])
    roles = ["centre"] + ["one_factor"] * (N_FIXED - 1) + ["i_optimal"] * N_ADD
    varied = varied + [""] * N_ADD
    frame = pd.DataFrame(soils, columns=list(INPUTS))
    frame.insert(0, "varied", varied)
    frame.insert(0, "role", roles)
    frame.insert(0, "cell_id", [f"B{i:02d}" for i in range(1, N_CELLS + 1)])
    frame["rV"] = frame["rH"] / frame["aHV"]
    frame["f0"] = frame["Vs1"] / (4.0 * frame["H"])
    return frame[list(COLUMNS)]


def fraction_beaten(
    chosen: np.ndarray,
    pool: np.ndarray,
    interior: np.ndarray,
    fixed: np.ndarray,
    weight: np.ndarray,
    n_draws: int = 200,
    seed: int = 123,
) -> float:
    """Share of random 31-cell draws whose prediction variance is worse."""
    base_x = model_x(np.vstack([interior, fixed]))
    base = basis(base_x)
    star = prediction_variance(np.vstack([base, basis(model_x(chosen))]), weight)
    rng = np.random.default_rng(seed)
    pool_basis = basis(model_x(pool))
    wins = 0
    for _ in range(n_draws):
        take = rng.choice(len(pool), size=N_ADD, replace=False)
        value = prediction_variance(np.vstack([base, pool_basis[take]]), weight)
        if value > star:
            wins += 1
    return wins / n_draws


def write_design(method: str, path: Path, n_sobol: int = SOBOL_POINTS) -> pd.DataFrame:
    frame = design(method, n_sobol=n_sobol)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"wrote {path} ({len(frame)} rows, {method})")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the 43 boundary cells.")
    parser.add_argument("--method", choices=("legacy", "sobol"), default=W_METHOD)
    parser.add_argument("--sobol-points", type=int, default=SOBOL_POINTS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.out is None:
        name = "boundary_43_adopted.csv" if args.method == "legacy" else "boundary_43_sobol.csv"
        args.out = BOUNDARY_DIR / name
    write_design(args.method, args.out, n_sobol=args.sobol_points)


if __name__ == "__main__":
    main()
