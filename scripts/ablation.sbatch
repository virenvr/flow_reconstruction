#!/bin/bash -l
#SBATCH --job-name=pinn_ablation
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --array=0-3                      # 0 baseline, 1 ntk, 2 fourier, 3 ntk_fourier - all in parallel
#SBATCH --gres=gpu:1                     # one GPU per variant
##SBATCH --constraint=<gpu-feature>     # if TIGRIS needs a feature to land on GPU nodes (check: sinfo -o "%N %G %f")
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g                        # the NTK spectrum diagnostics build ~3-6 GB matrices in RAM
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/ablation_%A_%a.out
#
# Ablation of the conditioned PINN: baseline vs NTK weighting vs Fourier features vs both.
# Run from the repo root after `python -m src.data_prepare` has filled data/processed:
#
#   mkdir -p logs/slurm
#   sbatch --array=1 --export=ALL,BUDGET=0.003 scripts/ablation.sbatch   # ~300-iteration timing test (ntk)
#   sbatch scripts/ablation.sbatch                                       # the four full runs
#   sbatch --array=1,3 scripts/ablation.sbatch                           # only some variants
#   sbatch --export=ALL,SEED=2 scripts/ablation.sbatch                   # another seed
#
# Settings (--export=ALL,NAME=value):
#   SEED    training seed                                   [1]
#   BATCH   cases per step (16 if the GPU runs out of memory) [32]
#   BUDGET  fraction of training.iterations                  [full]
#   PY_ENV  venv folder or conda env with torch (CUDA), numpy, scipy, pandas, matplotlib, pyyaml, tabulate [pinns]
#   EXTRA   more train.py arguments, e.g. "--set training.iterations=50000"
#
# Each run writes logs/<run_id>/ and outputs/<run_id>/ as usual; the Slurm log is logs/slurm/.

set -eo pipefail
trap 'echo "ERROR: line $LINENO failed (exit $?): $BASH_COMMAND"' ERR
cd "${SLURM_SUBMIT_DIR:-$PWD}"
VARIANTS=(baseline ntk fourier ntk_fourier)
V=${VARIANTS[${SLURM_ARRAY_TASK_ID:-0}]}
echo "ablation variant $V (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname), $(date)"

# ---- Python (same rules as src/datagen/generate_dataset.sbatch) ------------------------------------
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
[ -f data/processed/cases.csv ] || { echo "ERROR: data/processed/cases.csv missing - run src.data_prepare first"; exit 1; }

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
# shellcheck disable=SC2086
bash scripts/run_ablation.sh "$V" -- --set training.device=cuda ${EXTRA:-}
echo "finished $(date)"