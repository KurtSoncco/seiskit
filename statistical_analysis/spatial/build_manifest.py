"""Public import path. The builder lives in ``analysis/code/build_manifest.py``."""

from spatial.analysis.code.build_manifest import N_POINTS, N_SEEDS, OUT_CSV, POINTS_CSV, build, main

__all__ = ["N_POINTS", "N_SEEDS", "OUT_CSV", "POINTS_CSV", "build", "main"]

if __name__ == "__main__":
    main()
