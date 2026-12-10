#!/usr/bin/env bash
# run_synthetic.sh - the whole project end to end on SYNTHETIC CFD data (no OpenFOAM dataset needed).
#
# Uses configs/smoke.yaml: tiny networks, few iterations, CPU. About 3-5 minutes on a laptop CPU.
# The numbers it prints are meaningless (fake flow fields): it checks that every stage runs.
#
#   bash scripts/run_synthetic.sh                       # laptop
#   srun --time=00:20:00 --cpus-per-task=4 --mem=8G bash scripts/run_synthetic.sh   # TIGRIS: a short job
#                                                       # usually starts at once (backfill), no GPU needed
# Environment (optional):
#   CLEAN=1   delete earlier smoke data, logs and outputs first (default 1)
set -euo pipefail
cd "$(dirname "$0")/.."

CFG=configs/smoke.yaml
LOGS=logs/smoke
OUT=outputs/smoke
# the smoke config's network is small; the conditioned override would make it 10 x 256, so shrink it back
SMALL=(--set training.iterations=40 --set training.lbfgs_iterations=5
       --set model.hidden_layers=3 --set model.hidden_width=32 --set training.batch_cases=4)

latest() { ls -td "$LOGS"/*_"$1"* 2>/dev/null | head -1 | xargs -r basename; }
step() { printf '\n========== %s  (%s) ==========\n' "$1" "$(date +%H:%M:%S)"; }
START=$(date +%s)

if [ "${CLEAN:-1}" = 1 ]; then
    rm -rf data/smoke "$LOGS" "$OUT"
fi
python -c "import src.cfd" || { echo "ERROR: cannot import src.cfd - is datagen/ in place and requirements installed?"; exit 1; }

step "1/10  Synthetic CFD output (stands in for OpenFOAM)"
python -m src.synthetic --config "$CFG"

step "2/10  Per-Re folders, sensors, splits"
python -m src.data_prepare --config "$CFG"

step "3/10  Baseline single-case PINN"
python -m src.train --config "$CFG" --tag baseline
BASE=$(latest pinn_baseline)

step "4/10  Failure curve (error vs Re) and failure analysis of $BASE"
python -m src.failure_analysis --config "$CFG" --failure_curve --seeds 1
python -m src.failure_analysis --config "$CFG" --run_id "$BASE"

step "5/10  Pilot: control vs NTK weighting vs Fourier features"
python -m src.pilot --config "$CFG" --baseline_run_id "$BASE" --candidates ntk_weighting fourier_features
CHOSEN="$OUT/$BASE/pilot/chosen_override.yaml"

step "6/10  Conditioned baseline (FiLM, no fix)"
python -m src.train --config "$CFG" --override configs/conditioned.yaml "${SMALL[@]}" \
    --tag cond-baseline --parent_run_id "$BASE"
CBASE=$(latest pinn_cond-baseline)

step "7/10  Conditioned final (FiLM + the pilot's choice)"
if [ -f "$CHOSEN" ]; then
    echo "pilot chose: $(tr '\n' ' ' < "$CHOSEN")"
    FIX=(--override "$CHOSEN")
else
    echo "pilot kept the baseline (no fix passed): final = conditioned baseline settings"
    FIX=()
fi
python -m src.train --config "$CFG" --override configs/conditioned.yaml "${FIX[@]}" "${SMALL[@]}" \
    --tag cond-final --parent_run_id "$BASE"
FINAL=$(latest pinn_cond-final)

step "8/10  Failure analysis of the conditioned baseline, then of the final model compared with it"
python -m src.failure_analysis --config "$CFG" --run_id "$CBASE"
python -m src.failure_analysis --config "$CFG" --run_id "$FINAL" --compare_to "$CBASE"

step "9/10  Reynolds-number estimator (inverse mode) on validation cases"
python -m src.estimate_re inverse --config "$CFG" --run_id "$FINAL" --split val --max_cases 2 --re_step 100

step "10/10  One-time test evaluation: final vs conditioned baseline"
python -m src.evaluate --config "$CFG" --run_id "$FINAL" --baseline_run_id "$CBASE" --force

step "Done in $(( $(date +%s) - START )) s"
cat <<EOF
  every run's log:   $LOGS/<run_id>/run.log
  baseline:          $OUT/$BASE/plots/  failure_analysis/failure_report.md  pilot/decision.md
  conditioned:       $OUT/$CBASE/  and  $OUT/$FINAL/
  Re estimator:      $OUT/$FINAL/re_estimation/
  test results:      $OUT/$FINAL/results/test/
EOF