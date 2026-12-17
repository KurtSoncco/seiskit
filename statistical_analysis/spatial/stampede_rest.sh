#!/bin/bash
# Not a stage of the current plan. The manifest is points 0-63 only
# (prefix 1-64), so there is no 65-128 remainder to pack. The sequence is
# point 23 × 150, then points 0-63 × 150, then boundary points.
# Does not call sbatch. Do not run it for the boundary stage.
#SBATCH --job-name=sobol_rest
#SBATCH --account=TG-CIV260015
#SBATCH --partition=spr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --time=48:00:00
#SBATCH --output=sobol_rest_%A_%a.out
#SBATCH --error=sobol_rest_%A_%a.err

set -euo pipefail

# sbatch runs a spool copy of this file, so BASH_SOURCE is not the repo path.
if [[ -n "${SPATIAL_DIR:-}" ]]; then
  HERE="${SPATIAL_DIR}"
else
  HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
# shellcheck disable=SC1091
source "${HERE}/stampede_common.sh"
stampede_main rest "$@"
