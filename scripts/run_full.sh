#!/usr/bin/env bash
#SBATCH --job-name=pinn-full
#SBATCH --partition=tigris
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#
# run_full.sh - the whole project on the REAL OpenFOAM dataset, from data preparation to the one-time test.
#
#   sbatch scripts/run_full.sh                     # TIGRIS, one GH200 (submit from the repository root)
#   bash   scripts/run_full.sh                     # any machine with the dataset (AWS GPU, workstation)
#   START_AT=6 bash scripts/run_full.sh            # resume from a step; run IDs are kept in logs/launcher/full_run_ids.env
#   BUDGET=0.01 bash scripts/run_full.sh           # quick dry run at 1 % of every training budget
#
# Needs the generator's output (made with datagen/generate_dataset.py) in data/raw/cfd, or CFD_DIR=<path>.
# Steps: 1 check data | 2 prepare | 3 baseline PINN | 4 failure curve + analysis | 5 pilot |
#        6 conditioned baseline | 7 conditioned final | 8 failure analysis | 9 Re estimator | 10 test (once)
#
# Environment (all optional):
#   CONFIG=configs/default.yaml    base config
#   CFD_DIR=                       generator output folder (default: data.cfd_dir in CONFIG)
#   AIRFOIL=  AOA=4  RE=400        baseline single case (AIRFOIL empty = first training airfoil)
#   SEEDS="1 2 3"                  seeds for the failure curve and the pilot
#   START_AT=1                     first step to run
#   PREPARE=auto                   auto: skip step 2 if data/processed already exists; 1: always run it
#   BUDGET=                        fraction of every training budget (e.g. 0.01 for a dry run)
#   TRAIN_EXTRA=""                 extra arguments for the conditioned train.py runs, e.g. "--set training.batch_cases=16"
#   FORCE_EVAL=0                   1 = re-run the test evaluation although it was done (the test set is used once)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs/slurm logs/launcher

CONFIG=${CONFIG:-configs/default.yaml}
AOA=${AOA:-4}
RE=${RE:-400}
SEEDS=${SEEDS:-"1 2 3"}
START_AT=${START_AT:-1}
PREPARE=${PREPARE:-auto}
STATE=logs/launcher/full_run_ids.env

C=(--config "$CONFIG")
[ -n "${CFD_DIR:-}" ] && C+=(--set "data.cfd_dir=$CFD_DIR")
B=(); [ -n "${BUDGET:-}" ] && B=(--budget_fraction "$BUDGET")
read -r -a XTRA <<< "${TRAIN_EXTRA:-}"

cfg_get() {  # value of a dotted key in the merged config
    python - "$CONFIG" "$1" "${CFD_DIR:-}" <<'PY'
import sys
from src.config import load_config, get_by_path
cfg = load_config(sys.argv[1])
if sys.argv[3]:
    cfg["data"]["cfd_dir"] = sys.argv[3]
print(get_by_path(cfg, sys.argv[2]))
PY
}
LOGS=$(cfg_get paths.logs_dir)
OUT=$(cfg_get paths.outputs_dir)
latest() { ls -td "$LOGS"/*_"$1"* 2>/dev/null | head -1 | xargs -r basename; }
save() { echo "$1=$2" >> "$STATE"; }
step() { [ "$1" -ge "$START_AT" ]; }
hdr() { printf '\n========== %s  (%s) ==========\n' "$1" "$(date '+%F %T')"; }
[ "$START_AT" -gt 1 ] && [ -f "$STATE" ] && source "$STATE"
[ "$START_AT" -eq 1 ] && : > "$STATE"
STAMP=$(date +%m%d-%H%M)

echo "host $(hostname) | config $CONFIG | start at step $START_AT | $(date)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no NVIDIA GPU visible: training will be slow"

# ---------------------------------------------------------------- 1 check the dataset
if step 1; then
    hdr "1/10  Check the OpenFOAM dataset"
    CFD=$(cfg_get data.cfd_dir)
    [ -f "$CFD/index.csv" ] || [ -f "$CFD/airfoils.json" ] || {
        echo "ERROR: no generator output in $CFD (index.csv / airfoils.json)."
        echo "       Run datagen/generate_dataset.py first, set CFD_DIR, or use scripts/run_synthetic.sh."; exit 1; }
    echo "dataset: $CFD"
    python -c "import src.cfd" && echo "datagen import OK"
fi

# ---------------------------------------------------------------- 2 per-Re case files
if step 2; then
    hdr "2/10  Prepare per-Re folders, sensors, splits"
    PROC=$(cfg_get data.processed_dir)
    if [ "$PREPARE" = auto ] && [ -f "$PROC/cases.csv" ]; then
        echo "found $PROC/cases.csv: skipping (PREPARE=1 to redo)"
    else
        python -m src.data_prepare "${C[@]}"
    fi
fi

# ---------------------------------------------------------------- 3 baseline single-case PINN
if step 3; then
    hdr "3/10  Baseline single-case PINN"
    SC=(--set "training.single_case.aoa=$AOA" --set "training.single_case.re=$RE")
    [ -n "${AIRFOIL:-}" ] && SC+=(--set "training.single_case.airfoil=$AIRFOIL")
    python -m src.train "${C[@]}" "${SC[@]}" "${B[@]}" --tag "baseline-$STAMP"
    BASE=$(latest "pinn_baseline-$STAMP"); save BASE "$BASE"
fi

# ---------------------------------------------------------------- 4 failure curve + analysis
if step 4; then
    hdr "4/10  Failure curve (error vs Re) and failure analysis of $BASE"
    FC=(); [ -n "${BUDGET:-}" ] && FC=(--iterations "$(python -c "print(max(20, int($(cfg_get failure_analysis.curve_iterations) * $BUDGET)))")")
    python -m src.failure_analysis "${C[@]}" --failure_curve --seeds $SEEDS "${FC[@]}"
    python -m src.failure_analysis "${C[@]}" --run_id "$BASE"
fi

# ---------------------------------------------------------------- 5 pilot of the two fixes
if step 5; then
    hdr "5/10  Pilot: control vs NTK weighting vs Fourier features (seeds $SEEDS)"
    python -m src.pilot "${C[@]}" --baseline_run_id "$BASE" --candidates ntk_weighting fourier_features --seeds $SEEDS \
        ${BUDGET:+--budget_fraction "$BUDGET"}
fi

# ---------------------------------------------------------------- 6 conditioned baseline
if step 6; then
    hdr "6/10  Conditioned baseline (FiLM, no fix)"
    python -m src.train "${C[@]}" --override configs/conditioned.yaml "${B[@]}" "${XTRA[@]}" \
        --tag "cond-baseline-$STAMP" --parent_run_id "$BASE"
    CBASE=$(latest "pinn_cond-baseline-$STAMP"); save CBASE "$CBASE"
fi

# ---------------------------------------------------------------- 7 conditioned final
if step 7; then
    hdr "7/10  Conditioned final (FiLM + the pilot's choice)"
    CHOSEN="$OUT/$BASE/pilot/chosen_override.yaml"
    if [ -f "$CHOSEN" ]; then
        echo "pilot chose: $(tr '\n' ' ' < "$CHOSEN")"; FIX=(--override "$CHOSEN")
    else
        echo "pilot kept the baseline (no fix passed): final uses no fix"; FIX=()
    fi
    python -m src.train "${C[@]}" --override configs/conditioned.yaml "${FIX[@]}" "${B[@]}" "${XTRA[@]}" \
        --tag "cond-final-$STAMP" --parent_run_id "$BASE"
    FINAL=$(latest "pinn_cond-final-$STAMP"); save FINAL "$FINAL"
fi

# ---------------------------------------------------------------- 8 failure analysis of both conditioned models
if step 8; then
    hdr "8/10  Failure analysis: conditioned baseline, then final compared with it"
    python -m src.failure_analysis "${C[@]}" --run_id "$CBASE"
    python -m src.failure_analysis "${C[@]}" --run_id "$FINAL" --compare_to "$CBASE"
fi

# ---------------------------------------------------------------- 9 Re estimator
if step 9; then
    hdr "9/10  Reynolds-number estimator (inverse mode) on validation cases"
    python -m src.estimate_re inverse "${C[@]}" --run_id "$FINAL" --split val
fi

# ---------------------------------------------------------------- 10 one-time test evaluation
if step 10; then
    hdr "10/10  One-time test evaluation: final vs conditioned baseline"
    EV=(); [ "${FORCE_EVAL:-0}" = 1 ] && EV=(--force)
    python -m src.evaluate "${C[@]}" --run_id "$FINAL" --baseline_run_id "$CBASE" "${EV[@]}"
fi

hdr "Done"
cat <<EOF
  run IDs:        $STATE
  every run log:  $LOGS/<run_id>/run.log
  baseline:       $OUT/${BASE:-?}/  (plots, failure_analysis/, pilot/decision.md)
  conditioned:    $OUT/${CBASE:-?}/  and  $OUT/${FINAL:-?}/
  test results:   $OUT/${FINAL:-?}/results/test/
EOF