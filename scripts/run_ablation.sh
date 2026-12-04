#!/usr/bin/env bash
# run_ablation.sh - run one or more ablation variants of the conditioned PINN on THIS instance, in order.
#
#   bash scripts/run_ablation.sh baseline                 # one variant
#   bash scripts/run_ablation.sh baseline ntk_fourier     # two variants back to back
#   bash scripts/run_ablation.sh ntk -- --set training.iterations=50000   # extra train.py args after --
#
# Variants: baseline | ntk | fourier | ntk_fourier
# Environment (all optional):
#   SEED=1          training seed
#   CONFIG=configs/default.yaml
#   BATCH=32        training.batch_cases (lower to 16 on a CUDA out-of-memory error)
#   BUDGET=         fraction of training.iterations, e.g. 0.003 for a ~300-iteration timing test
#   S3=s3://bucket/capstone   pull data/processed before, push logs/ and outputs/ after each variant
set -euo pipefail
cd "$(dirname "$0")/.."

VARIANTS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do VARIANTS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")
[ ${#VARIANTS[@]} -gt 0 ] || { echo "usage: $0 baseline|ntk|fourier|ntk_fourier [...] [-- train args]"; exit 1; }

SEED=${SEED:-1}
CONFIG=${CONFIG:-configs/default.yaml}
BATCH=${BATCH:-32}
NTK=configs/mitigations/ntk_weighting.yaml
FF=configs/mitigations/fourier_features.yaml

echo "host $(hostname) | variants ${VARIANTS[*]} | seed $SEED | batch $BATCH | $(date)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no NVIDIA GPU visible"

if [ -n "${S3:-}" ]; then
    echo "pulling data/processed from $S3"
    aws s3 sync "$S3/data/processed" data/processed --only-show-errors
fi
[ -f data/processed/cases.csv ] || [ "$CONFIG" != configs/default.yaml ] || {
    echo "ERROR: data/processed/cases.csv missing - run python -m src.data_prepare or set S3"; exit 1; }
mkdir -p logs/launcher

for V in "${VARIANTS[@]}"; do
    case "$V" in
        baseline)    OV=() ;;
        ntk)         OV=(--override "$NTK") ;;
        fourier)     OV=(--override "$FF") ;;
        ntk_fourier) OV=(--override "$NTK" --override "$FF") ;;
        *) echo "unknown variant '$V'"; exit 1 ;;
    esac
    TAG="abl-${V//_/-}"
    OUT="logs/launcher/${TAG}_s${SEED}_$(date +%Y%m%d-%H%M%S).out"
    echo "=== $V -> $OUT  ($(date))"
    python -u -m src.train --config "$CONFIG" --override configs/conditioned.yaml "${OV[@]}" \
        --tag "$TAG" --seed "$SEED" --set training.batch_cases="$BATCH" \
        ${BUDGET:+--budget_fraction "$BUDGET"} "${EXTRA[@]}" 2>&1 | tee "$OUT"
    if [ -n "${S3:-}" ]; then
        aws s3 sync logs "$S3/logs" --only-show-errors
        aws s3 sync outputs "$S3/outputs" --only-show-errors
        echo "pushed logs/ and outputs/ to $S3"
    fi
done
echo "all done $(date)"
