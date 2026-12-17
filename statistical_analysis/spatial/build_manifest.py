"""Public import path. The builder lives in ``analysis/code/build_manifest.py``."""

from spatial.analysis.code.build_manifest import (
    DESIGN_BOUNDARY,
    DESIGN_INTERIOR,
    N_POINTS,
    N_SEEDS,
    OUT_CSV,
    build,
    expected_peak_gb,
    main,
    rf_seed,
    solve_hours,
)

__all__ = [
    "DESIGN_BOUNDARY",
    "DESIGN_INTERIOR",
    "N_POINTS",
    "N_SEEDS",
    "OUT_CSV",
    "build",
    "expected_peak_gb",
    "main",
    "rf_seed",
    "solve_hours",
]

if __name__ == "__main__":
    main()
