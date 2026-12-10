#!/bin/bash -l
#SBATCH --job-name=pinn_eval_cpu
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --constraint=gg                  # CPU nodes (same as the preprocessing job)
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/evaluate_cpu_%j.out
#
# Test-set evaluation on a CPU node, zero-shot only (fine-tuning is too slow on CPU).
#
#   mkdir -p logs/slurm
#   sbatch scripts/evaluate_cpu.sbatch
#
# Settings (--export=ALL,NAME=value): FINAL, EXTRAS, BASELINE, PY_ENV as in evaluate.sbatch.

set -eo pipefail
trap 'echo "ERROR: line $LINENO failed (exit $?): $BASH_COMMAND"' ERR
cd "${SLURM_SUBMIT_DIR:-$PWD}"

FINAL=${FINAL:-20261206-200157_pinn_abl-ntk_s1}
EXTRAS=${EXTRAS:-20261206-201457_pinn_abl-fourier_s1}
BASELINE=${BASELINE:-}
echo "CPU test evaluation (zero-shot): final $FINAL | extras $EXTRAS | baseline ${BASELINE:-none}"
echo "on $(hostname), $(date)"

# ---- Python ----
PY_ENV=${PY_ENV:-pinns}
if [ -f "$PY_ENV/bin/activate" ]; then source "$PY_ENV/bin/activate"
elif [ -f "$HOME/$PY_ENV/bin/activate" ]; then source "$HOME/$PY_ENV/bin/activate"
else
    CONDA=$(command -v conda || ls "$HOME"/miniconda3/bin/conda "$HOME"/anaconda3/bin/conda 2>/dev/null | head -1 || true)
    [ -n "$CONDA" ] || { echo "ERROR: cannot activate '$PY_ENV' (no venv folder, no conda)"; exit 1; }
    eval "$("$CONDA" shell.bash hook)"
    conda activate "$PY_ENV"
fi
python -c "import torch; print('torch', torch.__version__, '| threads', torch.get_num_threads())"

# ---- checks before touching the test set ----
[ -f data/processed/cases.csv ] || { echo "ERROR: data/processed/cases.csv missing"; exit 1; }
for R in $FINAL $EXTRAS $BASELINE; do
    [ -f "outputs/$R/checkpoints/best.pt" ] || { echo "ERROR: no checkpoint outputs/$R/checkpoints/best.pt"; exit 1; }
done
if [ -f "outputs/$FINAL/results/TEST_EVALUATED.json" ]; then
    echo "ERROR: test set already evaluated for $FINAL"; exit 1
fi

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
ARGS=(--run_id "$FINAL" --modes zero_shot)
[ -n "$EXTRAS" ]   && ARGS+=(--extra_run_ids $EXTRAS)
[ -n "$BASELINE" ] && ARGS+=(--baseline_run_id "$BASELINE")

python -u -m src.evaluate "${ARGS[@]}"
echo "finished $(date)"
echo "report: outputs/$FINAL/results/test/test_report.md"