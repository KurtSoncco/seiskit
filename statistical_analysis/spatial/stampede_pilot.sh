#!/bin/bash
# Second stage: Sobol points 0-63 × 150 seeds on Stampede3 spr.
# Run this only after the one-point experiment (point 23 × 150) looks good.
# Does not call sbatch. On a login node this writes the task tables and
# prints the sbatch lines. Inside a job it runs one array task.
#
# OpenSees uses 2 MUMPS processes per solve. Thin points share a node;
# thick points (H>80 m or mem_high>48 GB) get one solve per node.
#SBATCH --job-name=sobol_pilot
#SBATCH --account=TG-CIV260015
#SBATCH --partition=spr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --time=48:00:00
#SBATCH --output=sobol_pilot_%A_%a.out
#SBATCH --error=sobol_pilot_%A_%a.err

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${HERE}/stampede_common.sh"
stampede_main pilot "$@"
