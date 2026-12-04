#!/usr/bin/env bash
# launch_ablation.sh - start the ablation on three instances over ssh, detached (survives logout).
#
#   S3=s3://bucket/capstone bash scripts/launch_ablation.sh ubuntu@host-a ubuntu@host-b ubuntu@host-c
#
# Instance A: baseline, then ntk_fourier (baseline is the shortest run, so A takes the 4th variant)
# Instance B: ntk
# Instance C: fourier
# Each instance needs the repo at $REPO (default ~/capstone) with a working Python env, and either
# data/processed already in place or S3 set. PY_ACTIVATE=~/venv/bin/activate activates a venv first.
# Follow progress with:
#   ssh <host> 'tail -f ~/capstone/logs/launcher/*.out'
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: $0 HOST_A HOST_B HOST_C"; exit 1; }
REPO=${REPO:-'~/capstone'}
ENV="SEED=${SEED:-1} BATCH=${BATCH:-32}${S3:+ S3=$S3}${PY_ACTIVATE:+ PY_ACTIVATE=$PY_ACTIVATE}"
HOSTS=("$@")
JOBS=("baseline ntk_fourier" "ntk" "fourier")
for i in 0 1 2; do
    HOST=${HOSTS[$i]}
    echo "$HOST: ${JOBS[$i]}"
    ssh "$HOST" "cd $REPO && ${PY_ACTIVATE:+source $PY_ACTIVATE && } $ENV nohup bash scripts/run_ablation.sh ${JOBS[$i]} \
        > ablation_nohup.out 2>&1 < /dev/null & echo started pid \$!"
done
echo "launched. Check: ssh <host> 'tail -n 5 $REPO/logs/launcher/*.out'"
