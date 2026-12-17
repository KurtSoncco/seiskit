#!/bin/bash
# Shared body for the pilot and remainder wrappers. Not submitted on its own.

stampede_bc_width() {
  if [[ -n "${BC_WIDTH:-}" ]]; then
    printf '%s' "${BC_WIDTH}"
    return
  fi
  local decision="${HERE}/../../data_generation/thick_column_gate/gate_decision.json"
  local adopted=""
  adopted="$(python - "${decision}" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file():
    sys.exit(2)
adopted = json.loads(path.read_text()).get("adopted_bc_m")
if adopted is None:
    sys.exit(2)
print(adopted)
PY
)" || true
  if [[ -n "${adopted}" ]]; then
    printf '%s' "${adopted}"
    return
  fi
  # The 200 m wing left the 100–1900 m measurement window unchanged.
  printf '%s' "200"
}

stampede_plan() {
  local tag="$1"
  local py="${HERE}/../../.venv/bin/python"
  if [[ ! -x "${py}" ]]; then
    py="python"
  fi
  local bc
  bc="$(stampede_bc_width)"
  echo "bc_width_m=${bc}. 150 seeds per point. Task tables only; this script does not call sbatch."
  local class_name n path mem cpus wall
  while IFS=$'\t' read -r class_name n path mem cpus wall; do
    [[ -n "${class_name}" ]] || continue
    local script="stampede_pilot.sh"
    if [[ "${tag}" == "one" ]]; then
      script="stampede_one.sh"
    elif [[ "${tag}" == "rest" ]]; then
      script="stampede_rest.sh"
    fi
    local table
    table="$(basename "${path}")"
    echo "sbatch --job-name=sobol_${tag}_${class_name} --account=TG-CIV260015 --partition=spr --nodes=1 --ntasks=1 --cpus-per-task=${cpus} --mem=${mem}G --time=${wall} --array=0-$((n - 1)) --export=ALL,BC_WIDTH=${bc},TASK_TABLE=${table},SPATIAL_DIR=${HERE} ${HERE}/${script} run"
  done < <("${py}" "${HERE}/analysis/code/packing.py" --tag "${tag}")
}

stampede_run_task() {
  local tag="$1"
  local bc="${BC_WIDTH:?BC_WIDTH is required inside a job}"
  local path="${HERE}/analysis/tasks/${TASK_TABLE:?TASK_TABLE is required inside a job}"
  local index="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
  local line
  line="$(awk -F'\t' -v n="$((index + 2))" 'NR==n {print; exit}' "${path}")"
  local point start count
  point="$(printf '%s' "${line}" | awk -F'\t' '{print $1}')"
  start="$(printf '%s' "${line}" | awk -F'\t' '{print $2}')"
  count="$(printf '%s' "${line}" | awk -F'\t' '{print $3}')"
  local py="${HERE}/../../.venv/bin/python"
  if [[ ! -x "${py}" ]]; then
    py="python"
  fi
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  local i
  for ((i = 0; i < count; i++)); do
    "${py}" "${HERE}/analysis/code/run_one.py" \
      --point-index "${point}" \
      --replicate-id "$((start + i))" \
      --bc-width "${bc}" &
  done
  wait
}

stampede_main() {
  local tag="$1"
  shift || true
  if [[ "${1:-}" == "run" || -n "${SLURM_JOB_ID:-}" ]]; then
    stampede_run_task "${tag}"
    return
  fi
  stampede_plan "${tag}"
}
