#!/bin/bash
# First experiment on Stampede3 spr: one Sobol point × 150 seeds.
# Point 23 of the truncated 64. The 200 m buffer gate was a different soil,
# the old filtered point 23. 200 m buffer.
# Prints the sbatch line and does not call sbatch.
#
# Later, only if this experiment looks good:
#   bash statistical_analysis/spatial/stampede_pilot.sh
#     points 0-63 × 150 seeds
# Boundary points are the stage after that. They are not queued here.
#
#   bash statistical_analysis/spatial/stampede_campaign.sh

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export BC_WIDTH=200
# shellcheck disable=SC1091
source "${HERE}/stampede_common.sh"

echo "=== first experiment: point 23 × 150 seeds, bc_width=200 m. The 64-point stage and the boundary points are not queued. ==="
stampede_plan one
