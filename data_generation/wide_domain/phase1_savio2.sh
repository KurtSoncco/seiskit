#!/bin/bash
# Wide-domain ensemble (2,700 sims, indices 0-2699): 24 sims per array element via GNU Parallel.
# 113 array elements × 24 = 2712 ≥ 2700 (last chunk clamped).
# Submit from this directory: ./submit_phase1.sh   (validation first: ./submit_phase1.sh --array=0-1)
#SBATCH --job-name=wide_domain
#SBATCH --account=fc_tfsurrogate
#SBATCH --partition=savio2
#SBATCH --qos=savio_normal
#SBATCH --constraint=savio2_c24
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=60G
#SBATCH --time=14:00:00
#SBATCH --array=0-112%40
#SBATCH --output=logs/array_job_%A_task_%a.out
#SBATCH --error=logs/array_job_%A_task_%a.err
#SBATCH --exclude=n0087.savio2,n0141.savio2,n0149.savio2,n0029.savio2

FORCE_RERUN=${FORCE_RERUN:-0}
CONCURRENCY="${CONCURRENCY:-${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK:-24}}}"
mkdir -p logs
set -euo pipefail

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
RESULTS_BASE="logs/per_idx/job_${SLURM_JOB_ID:-0}/task_${TASK_ID}"
mkdir -p "$RESULTS_BASE"
JOBLOG="$RESULTS_BASE/joblog.tsv"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "$(date -Is) | START | Job=${SLURM_JOB_ID:-<local>} Task=${TASK_ID} Host=$(hostname)" >&2
if [ -n "${SLURM_JOB_ID:-}" ]; then
    module purge
    module load parallel
    module load gcc/13.2.0 openblas/0.3.24
fi
source /global/home/users/kurtwal98/seiskit/.venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
if [ -n "${SLURM_JOB_ID:-}" ]; then
    export LD_LIBRARY_PATH=/global/home/users/kurtwal98/seiskit/.venv/lib/python3.11/site-packages/openseespylinux/lib:${LD_LIBRARY_PATH:-}
fi
cd "${SLURM_SUBMIT_DIR:-$PWD}"

PYTHON_BIN="/global/home/users/kurtwal98/seiskit/.venv/bin/python"
RUNNER_PY="${SLURM_SUBMIT_DIR:-$PWD}/run_experiment.py"
command -v "${PYTHON_BIN}" >/dev/null || { echo "ERROR: Python not found at ${PYTHON_BIN}" >&2; exit 2; }
test -r "${RUNNER_PY}" || { echo "ERROR: runner not readable at ${RUNNER_PY}" >&2; exit 2; }
timeout 30s "${PYTHON_BIN}" -c "import openseespy.opensees" || { echo "ERROR: OpenSees import failed" >&2; exit 3; }

CHUNK=24
TOTAL=2700
START=$((TASK_ID * CHUNK))
END=$((START + CHUNK))
[ "${END}" -gt "${TOTAL}" ] && END=${TOTAL}
if [ "$START" -ge "$END" ]; then
  echo "$(date -Is) | SUMMARY | nothing to do" >&2
  exit 0
fi
EXTRA_ARGS=""
[ "${FORCE_RERUN}" = "1" ] && EXTRA_ARGS="--force"
export PYTHON_BIN RUNNER_PY EXTRA_ARGS

export PARALLEL_HOME=/global/scratch/users/$USER/.parallel
export TMPDIR=/global/scratch/users/$USER/tmp/wide_${SLURM_JOB_ID:-0}_${TASK_ID}
export WIDE_DOMAIN_OUTDIR=/global/scratch/users/$USER/opensees_runs/wide_${SLURM_JOB_ID:-0}_${TASK_ID}
export WIDE_DOMAIN_H5_DIR=/global/scratch/users/$USER/wide_domain_h5
export EMULATOR_8100_H5_LOSSY=1
export EMULATOR_8100_H5_DOWNSAMPLE=2
mkdir -p "$PARALLEL_HOME" "$TMPDIR" "$WIDE_DOMAIN_OUTDIR/archives" "$WIDE_DOMAIN_H5_DIR"

SIM_TIMEOUT=50000
export SIM_TIMEOUT
echo "$(date -Is) | RUN | indices ${START}..$((END-1)) -j ${CONCURRENCY}" >&2

set +e
seq "${START}" $((END - 1)) | parallel -j "${CONCURRENCY}" \
  --line-buffer --retries 1 --joblog "${JOBLOG}" \
  --results "${RESULTS_BASE}/{}" \
  --tagstring "idx={} slot={#}" \
  'slot={#}; idx={};
   idx_tmp="${TMPDIR}/idx_$idx"; mkdir -p "$idx_tmp"; export TMPDIR="$idx_tmp";
   trap "rm -rf \"$idx_tmp\"" EXIT;
   if command -v taskset >/dev/null 2>&1; then
     exec taskset -c $((slot-1)) timeout "$SIM_TIMEOUT" "$PYTHON_BIN" -u "$RUNNER_PY" --index "$idx" $EXTRA_ARGS;
   else
     exec timeout "$SIM_TIMEOUT" "$PYTHON_BIN" -u "$RUNNER_PY" --index "$idx" $EXTRA_ARGS;
   fi'
PARALLEL_RC=$?
set -e

if [ -r "${JOBLOG}" ]; then
  OK=$(awk 'NR>1 && $7==0 {c++} END {print c+0}' "${JOBLOG}")
  FAILED=$(awk 'NR>1 && $7!=0 {c++} END {print c+0}' "${JOBLOG}")
  echo "$(date -Is) | SUMMARY | OK=${OK} failed=${FAILED} parallel_rc=${PARALLEL_RC}" >&2
  if [ "${FAILED}" -gt 0 ]; then
    echo "Failed indices:" >&2
    awk -v start="${START}" 'NR>1 && $7!=0 {print start+$1-1}' "${JOBLOG}" | sort -n | tr '\n' ' ' >&2
    echo "" >&2
  fi
fi
exit $PARALLEL_RC
