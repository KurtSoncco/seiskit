#!/bin/bash
# First experiment: Sobol point 23 × 150 seeds on Stampede3 spr.
# The 64-point stage and the boundary points stay unqueued.
# Does not call sbatch. On a login node this writes the task table and
# prints the sbatch line. Inside a job it runs one array task.
#
#   bash statistical_analysis/spatial/stampede_campaign.sh
#SBATCH --job-name=sobol_one
#SBATCH --account=TG-CIV260015
#SBATCH --partition=spr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --output=sobol_one_%A_%a.out
#SBATCH --error=sobol_one_%A_%a.err

set -euo pipefail

# sbatch runs a spool copy of this file, so BASH_SOURCE is not the repo path.
# SPATIAL_DIR is set on the sbatch line printed by stampede_campaign.sh.
if [[ -n "${SPATIAL_DIR:-}" ]]; then
  HERE="${SPATIAL_DIR}"
else
  HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
# shellcheck disable=SC1091
source "${HERE}/stampede_common.sh"
stampede_main one "$@"
