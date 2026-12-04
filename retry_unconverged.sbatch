#!/bin/bash -l
#SBATCH --job-name=retry_conv
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --constraint=gg
#SBATCH --array=0-14
#SBATCH --cpus-per-task=15
#SBATCH --mem=48g
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/retry_conv_%A_%a.out
#
# Re-run what went wrong in the dataset (generate_dataset.py), batch by batch, split over 15 parallel jobs.
# For every started airfoil of the chosen batches, only the bad runs are redone - runs that crashed
# (failed), never converged (dropped), are missing (time limit), or whose airfoil job failed (e.g. mesh) -
# while the usable runs are kept and seed the continuation. Each round raises the SIMPLE iteration limit;
# airfoils drop out of the next round as soon as they are fixed.
#
#   bash retry_unconverged.sbatch list            # 1. freeze the list of airfoils to retry (+ status table)
#   sbatch retry_unconverged.sbatch               # 2. 15 parallel jobs share that list
#   bash retry_unconverged.sbatch status          # 3. any time: where every airfoil stands
#
#   BATCH="0 2" bash retry_unconverged.sbatch list   # only batches 0 and 2 (default: every batch on disk)
#   sbatch --export=ALL,BATCH=1 retry_unconverged.sbatch   # same BATCH as for the list (it is only a label here)
#
# Settings (environment, or sbatch --export=ALL,NAME=value):
#   BATCH      batches to retry, e.g. "1" or "0 2 3"        [every batch with results]
#   RETRY      run statuses to redo: failed dropped settled  [failed dropped]
#              (missing runs and failed airfoil jobs are always redone; add "settled" to also push runs
#               whose residuals stalled above 1e-6 down to the full criterion)
#   SCALES     SIMPLE iteration multipliers, one round each  ["1 3 10"]
#              (round 1 at x1 redoes crashes and time-outs as they were; 10 x 10,000 iterations of a
#               ~65k-cell case is ~4 h per run, so keep the list short before going higher)
#   EXTRA      more generate_dataset.py options, e.g. "--mesh-scale 1.5" (must match the original run)
#   LIST       the frozen airfoil list                       [retry_airfoils.txt, or retry_airfoils_b<BATCH>.txt]
#   DATA_DIR   dataset folder                                [data]
#   PY_ENV     venv folder or conda env (CFD_ENV also works) [cfd]
#   FOAM_PREFIX / APPTAINER / SQUASHFUSE_BIN   as in generate_dataset.sbatch
#
# Tracking (written by generate_dataset.py, kept across retries):
#   $DATA_DIR/status_summary.txt   counts per batch: converged / not_converged / pipeline_failed / incomplete
#   $DATA_DIR/status.csv           one row per airfoil: outcome, run counts, failed stage, error, attempts
#   $DATA_DIR/logs/<afl>/events.log   every start, mesh, run result and failure, with host and Slurm job
#   $DATA_DIR/status/<afl>.json    the last attempt + history; cases/<afl>.json keeps each run's attempt count

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
DATA_DIR=${DATA_DIR:-data}
RETRY=${RETRY:-"failed dropped"}
SCALES=${SCALES:-"1 3 10"}
BATCH_ARGS=()
[ -n "${BATCH:-}" ] && BATCH_ARGS=(--batch $BATCH)                     # word-split on purpose: "0 2" -> two batches
LIST=${LIST:-retry_airfoils${BATCH:+_b${BATCH// /_}}.txt}
N=${SLURM_ARRAY_TASK_COUNT:-15}
K=${SLURM_ARRAY_TASK_ID:-0}
G=(python -u generate_dataset.py --data-dir "$DATA_DIR")

# ---- Python -------------------------------------------------------------------------------------
PY_ENV=${PY_ENV:-${CFD_ENV:-cfd}}
if [ -f "$PY_ENV/bin/activate" ]; then source "$PY_ENV/bin/activate"
elif [ -f "$HOME/$PY_ENV/bin/activate" ]; then source "$HOME/$PY_ENV/bin/activate"
else
    CONDA=$(command -v conda || ls "$HOME"/miniconda3/bin/conda "$HOME"/anaconda3/bin/conda 2>/dev/null | head -1 || true)
    [ -n "$CONDA" ] || { echo "ERROR: cannot activate '$PY_ENV' (no venv folder, no conda)"; exit 1; }
    eval "$("$CONDA" shell.bash hook)"
    conda activate "$PY_ENV"
fi

# ---- step 1 / 3: freeze the list, or just report -----------------------------------------------
if [ "${1:-}" = status ]; then
    "${G[@]}" status "${BATCH_ARGS[@]}" ${EXTRA:-}
    exit 0
fi
if [ "${1:-}" = list ]; then
    "${G[@]}" retrylist "${BATCH_ARGS[@]}" --retry $RETRY ${EXTRA:-} > "$LIST"
    "${G[@]}" status "${BATCH_ARGS[@]}" ${EXTRA:-}
    echo "$(grep -c . "$LIST" || true) airfoils to retry -> $LIST   (redo: $RETRY + missing runs + failed jobs)"
    exit 0
fi
[ -f "$LIST" ] || { echo "no $LIST - run first: ${BATCH:+BATCH=\"$BATCH\" }bash retry_unconverged.sbatch list"; exit 1; }

# ---- OpenFOAM (same rules as generate_dataset.sbatch) ---------------------------------------------
if [ -z "${FOAM_PREFIX+set}" ]; then
    if command -v blockMesh >/dev/null; then
        FOAM_PREFIX=""
    else
        A=${APPTAINER:-$(command -v apptainer 2>/dev/null || true)}
        if [ -z "$A" ] && command -v spack >/dev/null; then A="$(spack location -i apptainer 2>/dev/null || true)/bin/apptainer"; fi
        [ -x "$A" ] || { echo "ERROR: apptainer not found ('$A') - set APPTAINER=/full/path/bin/apptainer"; exit 1; }
        FX=$PWD/foamexec.sh
        [ -f "$HOME/foamexec.sh" ] && FX=$HOME/foamexec.sh
        FOAM_PREFIX="$A exec $HOME/openfoam.sif bash $FX"
    fi
fi
export FOAM_PREFIX OMP_NUM_THREADS=1
# Apptainer from spack mounts the .sif with squashfuse, which must be on PATH ("squashfuse not found"
# otherwise). Load it from spack, or take the squashfuse install next to apptainer's; SQUASHFUSE_BIN overrides.
need_squashfuse() {
    case "$FOAM_PREFIX" in *apptainer*exec*.sif*) ;; *) return 0 ;; esac
    [ -n "${SQUASHFUSE_BIN:-}" ] && export PATH="$SQUASHFUSE_BIN:$PATH"
    command -v squashfuse >/dev/null && return 0
    if command -v spack >/dev/null; then
        eval "$(spack load --sh squashfuse 2>/dev/null)" || eval "$(spack load --sh apptainer 2>/dev/null)" || true
    fi
    command -v squashfuse >/dev/null && return 0
    local A_BIN=${FOAM_PREFIX%% *} SQ
    SQ=$(ls -d "${A_BIN%/bin/apptainer}"/../squashfuse-*/bin 2>/dev/null | head -1)
    [ -n "$SQ" ] && export PATH="$SQ:$PATH"
    command -v squashfuse >/dev/null || echo "WARNING: squashfuse still not on PATH - set SQUASHFUSE_BIN=/path/to/squashfuse/bin"
}
need_squashfuse
echo "squashfuse: $(command -v squashfuse || echo none)"
WORK=${TMPDIR:-/tmp}/retry_conv_${SLURM_JOB_ID:-$$}_$K
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT

# ---- step 2: this task's share of the frozen list (every N-th airfoil, starting at K) -------------
MINE=$(awk -v k="$K" -v n="$N" 'NF && (NR-1) % n == k' "$LIST" | tr '\n' ' ')
echo "retry task $K/$N on $(hostname), $(date): $(echo $MINE | wc -w) airfoils: $MINE"
echo "redo: $RETRY + missing runs + failed jobs; rounds: iterations x ${SCALES// / x}"
[ -z "${MINE// /}" ] && { echo "nothing to do"; exit 0; }

for s in $SCALES; do
    MINE=$("${G[@]}" retrylist --only $MINE --retry $RETRY ${EXTRA:-} 2>/dev/null | tr '\n' ' ')
    [ -z "${MINE// /}" ] && break
    echo "=== round: iterations x$s for $(echo $MINE | wc -w) airfoils  $(date)"
    "${G[@]}" all --only $MINE --retry $RETRY --iter-scale "$s" --work-dir "$WORK" \
        --jobs "${SLURM_CPUS_PER_TASK:-1}" ${EXTRA:-} || true
done

if [ -n "${MINE// /}" ]; then
    MINE=$("${G[@]}" retrylist --only $MINE --retry $RETRY ${EXTRA:-} 2>/dev/null | tr '\n' ' ')
fi
if [ -n "${MINE// /}" ]; then
    echo "still not fixed after the last round: $MINE"
    "${G[@]}" status --only $MINE ${EXTRA:-} | sed -n '/^pipeline_failed\|^not_converged\|^incomplete/,$p'
else
    echo "every airfoil of this task is fixed"
fi
echo "full table: $DATA_DIR/status_summary.txt (bash retry_unconverged.sbatch status to refresh)"
echo "finished $(date)"
