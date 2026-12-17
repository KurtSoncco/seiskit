#!/bin/bash
# Sobol spatial campaign driver.
# Writes the 64 × 150 manifest, copies it to Box Statistical Analysis/Spatial,
# then summarizes surface files. Exits 2 when those files are not on disk yet.
# Does not call sbatch.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${HERE}/../../.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="python"
fi
BOX="/mnt/box/GIG Lab - UC Berkeley/Projects/Statistical Analysis/Spatial"

"${PY}" "${HERE}/analysis/code/build_manifest.py"

if mkdir -p "${BOX}/analysis/manifest" "${BOX}/analysis/tables" "${BOX}/figures"; then
  cp -a "${HERE}/analysis/manifest/manifest_64x150.csv" "${BOX}/analysis/manifest/manifest_64x150.csv"
  cat > "${BOX}/README.md" <<'EOF'
# Spatial

Output home for the 64 Sobol point × 150 seed campaign (prefix 1-64).

- `analysis/manifest/` — `manifest_64x150.csv`
- `analysis/tables/` — summaries once surface files exist
- `figures/` — Sobol distribution, domain sections, buffer comparison

The driver is `statistical_analysis/spatial/run_all.sh` in the seiskit repo.
`complete/` still holds the factorial Paper 2 figures (`full_paper/figures/chi_spatial/`)
and the earlier semivariogram tables (`stats_IM/spatial_semivar/`, `spatial_correlation/`).
This folder does not replace those.

The first Stampede experiment is `statistical_analysis/spatial/stampede_campaign.sh`:
point 23 × 150 seeds. It prints the `sbatch` line and does not submit.
Points 0–63 come next, and only if that experiment looks good. Boundary points
are the stage after that.
EOF
  echo "published manifest to ${BOX}"
else
  echo "Box folder ${BOX} was not writable; the manifest remains in ${HERE}" >&2
fi

export SOBOL_TABLE_DIR="${BOX}/analysis/tables"
if [[ ! -d "${BOX}/analysis/tables" ]]; then
  export SOBOL_TABLE_DIR="${HERE}/analysis/tables"
fi
"${PY}" "${HERE}/analysis/code/summarize.py"
