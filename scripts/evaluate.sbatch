#!/bin/bash -l
#SBATCH --job-name=pinn_evaluate
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/evaluate_%j.out
#
# Test-set evaluation (run once). The NTK run is the final model; the Fourier run is evaluated on the same cases.
#
#   mkdir -p logs/slurm
#   sbatch scripts/evaluate.sbatch
#   sbatch --export=ALL,MODES=zero_shot scripts/evaluate.sbatch                      # skip fine-tuning (fast)
#   sbatch --export=ALL,BASELINE=20261206-200014_pinn_abl-baseline_s1 scripts/evaluate.sbatch   # also the baseline
#
# Settings (--export=ALL,NAME=value):
#   FINAL     run evaluated as the final model                [NTK run]
#   EXTRAS    other runs on the same test cases (space-separated) [Fourier run]
#   BASELINE  baseline run for the comparison plots            [none]
#   MODES     zero_shot and/or finetuned                       [both]
#   PY_ENV    venv folder or conda env                         [pinns]
#
# Results: outputs/$FINAL/results/test/ (test_report.md, per_case_test.csv, tables) and outputs/$FINAL/plots/

set -eo pipefail
trap 'echo "ERROR: line $LINENO failed (exit $?): $BASH_COMMAND"' ERR
cd "${SLURM_SUBMIT_DIR:-$PWD}"

FINAL=${FINAL:-20261206-200157_pinn_abl-ntk_s1}
EXTRAS=${EXTRAS:-20261206-201457_pinn_abl-fourier_s1}
BASELINE=${BASELINE:-}
MODES=${MODES:-zero_shot finetuned}
echo "test evaluation: final $FINAL | extras $EXTRAS | baseline ${BASELINE:-none} | modes $MODES"
echo "on $(hostname), $(date)"

# ---- Python (same as ablation.sbatch) ----
PY_ENV=${PY_ENV:-pinns}
if [ -f "$PY_ENV/bin/activate" ]; then source "$PY_ENV/bin/activate"
elif [ -f "$HOME/$PY_ENV/bin/activate" ]; then source "$HOME/$PY_ENV/bin/activate"
else
    CONDA=$(command -v conda || ls "$HOME"/miniconda3/bin/conda "$HOME"/anaconda3/bin/conda 2>/dev/null | head -1 || true)
    [ -n "$CONDA" ] || { echo "ERROR: cannot activate '$PY_ENV' (no venv folder, no conda)"; exit 1; }
    eval "$("$CONDA" shell.bash hook)"
    conda activate "$PY_ENV"
fi
python -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

# ---- checks before touching the test set ----
[ -f data/processed/cases.csv ] || { echo "ERROR: data/processed/cases.csv missing"; exit 1; }
for R in $FINAL $EXTRAS $BASELINE; do
    [ -f "outputs/$R/checkpoints/best.pt" ] || { echo "ERROR: no checkpoint outputs/$R/checkpoints/best.pt"; exit 1; }
done
if [ -f "outputs/$FINAL/results/TEST_EVALUATED.json" ]; then
    echo "ERROR: test set already evaluated for $FINAL (outputs/$FINAL/results/TEST_EVALUATED.json)"; exit 1
fi

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
ARGS=(--run_id "$FINAL" --modes $MODES)
[ -n "$EXTRAS" ]   && ARGS+=(--extra_run_ids $EXTRAS)
[ -n "$BASELINE" ] && ARGS+=(--baseline_run_id "$BASELINE")

python -u -m src.evaluate "${ARGS[@]}"
echo "finished $(date)"
echo "report: outputs/$FINAL/results/test/test_report.md"