#!/bin/bash
# Boundary stage: B01–B43 × 150 seeds on Stampede3 skx, 24 solves per node
# when the memory model (or a measured H=100 m peak) allows it.
# Run only after the interior pilot has finished.
# Does not call sbatch. On a login node this writes the task tables and
# prints the sbatch lines, longest cells first. Inside a job it runs one
# array task.
#
#   bash statistical_analysis/spatial/stampede_boundary.sh
#   bash statistical_analysis/spatial/stampede_boundary.sh smoke
#SBATCH --job-name=sobol_boundary
#SBATCH --account=TG-CIV260015
#SBATCH --partition=skx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH --output=sobol_boundary_%A_%a.out
#SBATCH --error=sobol_boundary_%A_%a.err

set -euo pipefail

# sbatch runs a spool copy of this file, so BASH_SOURCE is not the repo path.
if [[ -n "${SPATIAL_DIR:-}" ]]; then
  HERE="${SPATIAL_DIR}"
else
  HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
PY="${HERE}/../../.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="python"
fi
export BC_WIDTH="${BC_WIDTH:-200}"

stampede_boundary_run() {
  local path="${HERE}/analysis/tasks/boundary/${TASK_TABLE:?TASK_TABLE is required inside a job}"
  local index="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
  local line
  line="$(awk -F'\t' -v n="$((index + 2))" 'NR==n {print; exit}' "${path}")"
  local point start count
  point="$(printf '%s' "${line}" | awk -F'\t' '{print $1}')"
  start="$(printf '%s' "${line}" | awk -F'\t' '{print $2}')"
  count="$(printf '%s' "${line}" | awk -F'\t' '{print $3}')"
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  local manifest="${HERE}/analysis/manifest/manifest_boundary_43x150.csv"
  local i
  for ((i = 0; i < count; i++)); do
    "${PY}" "${HERE}/analysis/code/run_one.py" \
      --manifest "${manifest}" \
      --point-index "${point}" \
      --replicate-id "$((start + i))" \
      --bc-width "${BC_WIDTH}" &
  done
  wait
}

if [[ "${1:-}" == "run" || -n "${SLURM_JOB_ID:-}" ]]; then
  stampede_boundary_run
  exit 0
fi

if [[ "${1:-}" == "smoke" ]]; then
  "${PY}" "${HERE}/analysis/code/boundary_manifest.py" --smoke
  exit 0
fi

"${PY}" "${HERE}/analysis/code/boundary_manifest.py" --plan --script "${HERE}/stampede_boundary.sh"
