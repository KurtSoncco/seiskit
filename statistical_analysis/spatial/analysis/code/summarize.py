"""Per-point spatial summaries once surface.h5 files exist.

Looks under $SCRATCH/sobol_spatial (or SOBOL_SURFACE_ROOT) for
<point>_<rf_seed>/surface.h5. A file that contains log_chi (nodes, ) is the
χ field. Otherwise log PGA is taken from the accel dataset and the tables are
labeled log_pga, not χ.

When no surface file is present, writes the missing-row count and the first
missing manifest keys, then exits 2.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
sys.path.insert(0, str(CAMPAIGN.parent))

from spatial.estimators import (  # noqa: E402
    between_seed_correlation,
    differential_pairs,
    mean_biased_acf,
)

MANIFEST = CAMPAIGN / "analysis" / "manifest" / "manifest_256x150.csv"
N_LAGS = 100
DX_M = 2.0
DIFF_LAGS = (1, 5, 10, 25, 50)


def surface_root() -> Path:
    override = os.environ.get("SOBOL_SURFACE_ROOT")
    if override:
        return Path(override)
    scratch = os.environ.get("SCRATCH")
    if scratch:
        return Path(scratch) / "sobol_spatial"
    return CAMPAIGN / "results"


def _log_field(path: Path) -> tuple[np.ndarray, str]:
    with h5py.File(path, "r") as h5:
        if "log_chi" in h5:
            return np.asarray(h5["log_chi"], dtype=float), "log_chi"
        accel = np.asarray(h5["accel"], dtype=float)
    pga = np.max(np.abs(accel), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_pga = np.where(pga > 0, np.log(pga), np.nan)
    return log_pga, "log_pga"


def main() -> None:
    manifest = pd.read_csv(MANIFEST)
    root = surface_root()
    found: dict[int, list[tuple[int, np.ndarray, str]]] = {}
    missing = []
    for row in manifest.itertuples(index=False):
        path = root / f"{int(row.point_index)}_{int(row.rf_seed)}" / "surface.h5"
        if not path.is_file():
            missing.append((int(row.point_index), int(row.replicate_id), int(row.rf_seed)))
            continue
        values, kind = _log_field(path)
        found.setdefault(int(row.point_index), []).append((int(row.replicate_id), values, kind))

    out_dir = Path(os.environ.get("SOBOL_TABLE_DIR", CAMPAIGN / "analysis" / "tables"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if not found:
        preview = missing[:20]
        lines = [
            f"missing surface files: {len(missing)} of {len(manifest)}",
            f"looked in {root}",
            "first missing rows (point_index, replicate_id, rf_seed):",
        ]
        lines.extend(f"{a}\t{b}\t{c}" for a, b, c in preview)
        text = "\n".join(lines) + "\n"
        (out_dir / "missing_surfaces.txt").write_text(text)
        print(text, end="")
        sys.exit(2)

    geomean_rows = []
    acf_rows = []
    coh_rows = []
    diff_rows = []
    for point, series in sorted(found.items()):
        series.sort(key=lambda item: item[0])
        kind = series[0][2]
        Y = np.column_stack([values for _, values, _ in series])
        center = Y[Y.shape[0] // 2]
        finite = center[np.isfinite(center)]
        geomean_rows.append(
            {
                "point_index": point,
                "field": kind,
                "n_seeds": int(Y.shape[1]),
                "center_geomean": float(np.exp(np.mean(finite))) if finite.size else np.nan,
                "center_log_std": float(np.std(finite, ddof=1)) if finite.size > 1 else np.nan,
            }
        )
        rho, n_pairs, n_used = mean_biased_acf(Y, min(N_LAGS, Y.shape[0] - 1))
        for k, value in enumerate(rho, start=1):
            acf_rows.append(
                {
                    "point_index": point,
                    "field": kind,
                    "h_m": k * DX_M,
                    "rho": float(value) if np.isfinite(value) else np.nan,
                    "n_pairs": float(n_pairs[k - 1]),
                    "n_seeds_used": n_used,
                }
            )
        _, corr, _, _ = between_seed_correlation(Y)
        for step in (5, 10, 25, 50):
            if step >= corr.shape[0]:
                continue
            diag = np.diag(corr, k=step)
            coh_rows.append(
                {
                    "point_index": point,
                    "field": kind,
                    "h_m": step * DX_M,
                    "rho_bar": float(np.nanmean(diag)),
                }
            )
        for step in DIFF_LAGS:
            if step >= Y.shape[0]:
                continue
            # differential_pairs expects (cells, nodes, seeds).
            sd, half = differential_pairs(Y[None, :, :], step)
            diff_rows.append(
                {
                    "point_index": point,
                    "field": kind,
                    "h_m": step * DX_M,
                    "sd_D": float(sd[0]),
                    "half_mean_square": float(half[0]),
                }
            )
    pd.DataFrame(geomean_rows).to_csv(out_dir / "geomean_logstd.csv", index=False)
    pd.DataFrame(acf_rows).to_csv(out_dir / "acf.csv", index=False)
    pd.DataFrame(coh_rows).to_csv(out_dir / "coherence.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(out_dir / "differential.csv", index=False)
    if missing:
        (out_dir / "missing_surfaces.txt").write_text(
            f"partial: {len(missing)} manifest rows have no surface.h5\n"
        )
        print(f"wrote tables for {len(found)} points; {len(missing)} rows still missing")
        sys.exit(2)
    print(f"wrote tables for {len(found)} points to {out_dir}")


if __name__ == "__main__":
    main()
