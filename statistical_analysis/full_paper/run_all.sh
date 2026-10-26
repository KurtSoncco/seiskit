#!/usr/bin/env bash
# Full-paper pipeline: Paper 1 (hierarchical NGBoost) and Paper 2 (spatial structure).
#
# Env knobs:
#   FULL_PAPER_N_JOBS=4          # joblib workers (default: all cores)
#   RUN_ALL_SEEDS=1              # include qualitative all_seeds_all_nodes (heavy)
#   FORCE_RETRAIN=1              # re-fit the hierarchical NGBoost models even if pickles exist
#   RUN_SR=1                     # legacy pooled NGBoost + Sobol + symbolic regression (not in either paper)
#
# Log: statistical_analysis/full_paper/pipeline_run.log
set -uo pipefail

ROOT="/home/kurt-/seiskit/statistical_analysis/full_paper"
PY="/home/kurt-/seiskit/.venv/bin/python"
LOG="$ROOT/pipeline_run.log"
CODE="$ROOT/analysis/code"
BOX_FIG="/mnt/box/GIG Lab - UC Berkeley/Projects/Statistical Analysis/complete/full_paper/figures"
FAILED=0

: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

run() {
  local label="$1"
  shift
  echo ""
  echo "======== $(date -Is) | START: $label ========"
  echo "+ $*"
  if (cd "$ROOT" && "$@"); then
    echo "======== $(date -Is) | DONE:  $label ========"
  else
    local rc=$?
    echo "======== $(date -Is) | FAIL($rc): $label ========"
    FAILED=$((FAILED + 1))
  fi
}

skip() {
  echo ""
  echo "======== $(date -Is) | SKIP: $1 ($2) ========"
}

have_models() {
  local dir="$1"
  local n_min="$2"
  local n
  n=$(find "$dir" -maxdepth 1 -name '*.pkl' 2>/dev/null | wc -l)
  [[ "$n" -ge "$n_min" ]]
}

echo "Pipeline start $(date -Is)"
echo "Log: $LOG"
echo "N_JOBS=${FULL_PAPER_N_JOBS:--1}  RUN_ALL_SEEDS=${RUN_ALL_SEEDS:-0}  FORCE_RETRAIN=${FORCE_RETRAIN:-0}  RUN_SR=${RUN_SR:-0}"

# 1. Qualitative TF figures (Paper 1 Fig4–5)
run "qualitative_center" "$PY" analysis/qualitative/run_tf.py --mode center_node_all_seeds
run "qualitative_one_seed" "$PY" analysis/qualitative/run_tf.py --mode one_seed_all_nodes
if [[ "${RUN_ALL_SEEDS:-0}" == "1" ]]; then
  run "qualitative_all_seeds" "$PY" analysis/qualitative/run_tf.py --mode all_seeds_all_nodes
else
  skip "qualitative_all_seeds" "set RUN_ALL_SEEDS=1 to enable"
fi

# 2. Descriptive χ variables (cell_summary feeds the ceilings and the footprint table)
run "central_variability" "$PY" "$CODE/chi_variables/central_variability.py"
run "mean_variance_adequacy" "$PY" "$CODE/chi_variables/mean_variance_adequacy.py"
run "metric_heteroscedasticity" "$PY" "$CODE/chi_variables/metric_heteroscedasticity.py"
run "node_seed_iid" "$PY" "$CODE/chi_variables/node_seed_iid.py"
run "node_ratio_normality" "$PY" "$CODE/chi_variables/node_ratio_normality.py"
run "distribution_histograms" "$PY" "$CODE/chi_variables/distribution_histograms.py"
run "factor_violins" "$PY" "$CODE/chi_variables/factor_violins.py"
run "central_f0_samples" "$PY" "$CODE/chi_variables/central_f0_samples.py"
run "variance_factor_effects" "$PY" "$CODE/chi_variables/variance_factor_effects.py"
run "factor_effect_shares" "$PY" "$CODE/chi_variables/factor_effect_shares.py"
run "f0_resolution" "$PY" "$CODE/chi_variables/f0_resolution.py"

# 3. OLS references (spatial_in_ols writes neff_by_cell used by the footprint / n_eff check)
run "stage1_mean_ols" "$PY" "$CODE/chi_ols/stage1_mean_ols.py"
run "naive_vs_hetero" "$PY" "$CODE/chi_ols/naive_vs_hetero.py"
run "spatial_in_ols" "$PY" "$CODE/chi_ols/spatial_in_ols.py"

# 4. Paper 1 — hierarchical NGBoost (μ, log σ_μ on seed means; m, v on ln s_W; s_B appendix)
if [[ "${FORCE_RETRAIN:-0}" == "1" ]] || ! have_models "$BOX_FIG/chi_ngboost/seed_mean/models" 5; then
  run "train_seed_mean" "$PY" "$CODE/chi_ngboost/train_seed_mean.py"
else
  skip "train_seed_mean" "models on Box; FORCE_RETRAIN=1 to redo"
fi
if [[ "${FORCE_RETRAIN:-0}" == "1" ]] \
  || ! have_models "$BOX_FIG/chi_ngboost/spread/within/models" 4 \
  || ! have_models "$BOX_FIG/chi_ngboost/spread/between/models" 5; then
  run "train_spread" "$PY" "$CODE/chi_ngboost/train_spread.py"
else
  skip "train_spread" "models on Box; FORCE_RETRAIN=1 to redo"
fi
run "calibration_crps_pit" "$PY" "$CODE/chi_ngboost/calibration_crps_pit.py"
run "tail_rates" "$PY" "$CODE/chi_ngboost/tail_rates.py"
run "leave_cell_out" "$PY" "$CODE/chi_ngboost/leave_cell_out.py"
run "ceiling_heldout" "$PY" "$CODE/chi_ols/ceiling_heldout.py"
run "variance_reconcile" "$PY" "$CODE/chi_ngboost/variance_reconcile.py"

# 5. Paper 1 — SHAP / ALE on the three heads (no interaction / 2D ALE figures)
run "shap_ngboost" "$PY" "$CODE/chi_shap/shap_ngboost.py"
run "shap_beeswarm" "$PY" "$CODE/chi_shap/shap_beeswarm.py"
run "ale_effects" "$PY" "$CODE/chi_shap/ale_effects.py"
run "ale_central" "$PY" "$CODE/chi_shap/ale_central.py"
run "ale_dispersion" "$PY" "$CODE/chi_shap/ale_dispersion.py"
run "ale_variability" "$PY" "$CODE/chi_shap/ale_variability.py"
run "spread_effects" "$PY" "$CODE/chi_shap/spread_effects.py"

# 6. Paper 2 — spatial structure
run "spatial_acf" "$PY" "$CODE/chi_spatial/spatial_acf.py"
run "plot_spatial_acf" "$PY" "$CODE/chi_spatial/plot_spatial_acf.py"
run "spatial_coherence" "$PY" "$CODE/chi_spatial/spatial_coherence.py"
run "hole_sign_check" "$PY" "$CODE/chi_spatial/hole_sign_check.py"
run "kernel_collapse" "$PY" "$CODE/chi_spatial/kernel_collapse.py"
run "lagged_coherency" "$PY" "$CODE/chi_spatial/lagged_coherency.py"
run "differential_amplification" "$PY" "$CODE/chi_spatial/differential_amplification.py"
run "wide_domain_hole" "$PY" "$CODE/chi_spatial/wide_domain_hole.py"

# 7. Legacy pooled NGBoost, Sobol and symbolic regression (not in either paper)
if [[ "${RUN_SR:-0}" == "1" ]]; then
  if [[ "${FORCE_RETRAIN:-0}" == "1" ]] || ! have_models "$BOX_FIG/chi_ngboost/models" 5; then
    run "train_ngboost_pooled" "$PY" "$CODE/chi_ngboost/train_ngboost.py" --partition pooled
  fi
  run "export_surfaces" "$PY" "$CODE/chi_ngboost/export_surfaces.py"
  run "sobol_analysis" "$PY" "$CODE/chi_ngboost/sobol_analysis.py"
  run "shap_qbm" "$PY" "$CODE/chi_shap/shap_qbm.py"
  run "shap_compare" "$PY" "$CODE/chi_shap/shap_compare.py"
  run "train_sr" "$PY" "$CODE/chi_sr/train_sr.py"
  run "evaluate_sr" "$PY" "$CODE/chi_sr/evaluate_sr.py"
else
  skip "legacy_pooled_sr" "set RUN_SR=1 to enable"
fi

# 8. Manuscript figures
run "model_scheme" "$PY" figures/model_scheme.py
run "vs_rh_realizations" "$PY" figures/vs_rh_realizations.py
run "ricker_wave" "$PY" figures/descriptions/ricker_wave.py

# 9. Manuscript tables (Paper 1 + Paper 2) and ARTIFACT_MAP.md, all from the outputs above
run "export_tables" "$PY" manuscript/export_tables.py

echo ""
if [[ "$FAILED" -eq 0 ]]; then
  echo "Pipeline finished OK $(date -Is)"
else
  echo "Pipeline finished with $FAILED failure(s) $(date -Is)"
  exit 1
fi
