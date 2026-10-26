#!/bin/bash
# Ensure logs/ exists before Slurm opens -o/-e, then submit.
# Validation first:  ./submit_phase1.sh --array=0-1
# Full run:          ./submit_phase1.sh
cd "$(dirname "$0")"
mkdir -p logs
exec sbatch "$@" phase1_savio2.sh
