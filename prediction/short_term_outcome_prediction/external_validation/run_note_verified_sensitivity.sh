#!/usr/bin/env bash
# Sensitivity analyses of the MIMIC external validation with note-verified END labels.
#   A: unconfirmed END patients relabeled as no END
#   B: unconfirmed END patients excluded
# Each: relabel -> validate XGB + LR -> paired comparison; then tables for original, A, B.
# Run from the repo root. PYTHON needs the opsum env; TABLE_PYTHON needs pandas + python-docx.
set -euo pipefail

PYTHON=${PYTHON:-python}
TABLE_PYTHON=${TABLE_PYTHON:-$PYTHON}

OUTPUT_DIR=/mnt/data1/klug/output/opsum/short_term_outcomes/end_with_imaging
EXTERNAL_DIR=$OUTPUT_DIR/external_validation
REVIEW_LOG=$OUTPUT_DIR/end_note_verification/deterioration_log_final.csv
XGB_MODEL_DIR=$OUTPUT_DIR/best_xgb_final_model/
XGB_THRESHOLDS=$XGB_MODEL_DIR/threshold_tuning_results_20260215_164303.json
LR_MODEL_DIR=$OUTPUT_DIR/logistic_regression_baseline/final_model/
N_BOOTSTRAP=1000
N_BOOTSTRAP_COMPARISON=10000

SCRIPTS=prediction/short_term_outcome_prediction/external_validation

# analysis name -> unconfirmed handling (see relabel_mimic_end.py)
declare -A ANALYSES=(
    [note_verified]=relabel_negative
    [note_verified_excluded]=exclude
)

for name in "${!ANALYSES[@]}"; do
    out=$EXTERNAL_DIR/sensitivity_$name
    data=$out/mimic_test_data_$name.pth

    $PYTHON $SCRIPTS/relabel_mimic_end.py -d $EXTERNAL_DIR/mimic_test_data.pth -r $REVIEW_LOG \
        -u "${ANALYSES[$name]}" -o $data

    $PYTHON $SCRIPTS/validate_xgb.py -d $data -m $XGB_MODEL_DIR -t $XGB_THRESHOLDS -o $out/xgb -n $N_BOOTSTRAP
    $PYTHON $SCRIPTS/validate_lr.py -d $data -m $LR_MODEL_DIR -o $out/lr -n $N_BOOTSTRAP
    $PYTHON $SCRIPTS/compare_models.py -a $out/xgb/test_predictions.pkl -b $out/lr/test_predictions.pkl \
        -o $out/comparison -n $N_BOOTSTRAP_COMPARISON
done

$TABLE_PYTHON $SCRIPTS/build_end_sensitivity_tables.py
