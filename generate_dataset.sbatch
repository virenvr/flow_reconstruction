#!/bin/bash -l
#SBATCH --job-name=airfoil_cfd
#SBATCH --account=navier-stokes
#SBATCH --partition=tigris
#SBATCH --constraint=gg                  # CPU-only nodes
#SBATCH --array=0-2                      # 3 tasks x ~34 airfoils = one batch of 100 (one airfoil per core)
#SBATCH --cpus-per-task=36
#SBATCH --mem=96g
#SBATCH --time=24:00:00                 # ~1.5-3 h per airfoil (45-54 runs + any transient reruns)
#SBATCH --output=logs/airfoil_cfd_%A_%a.out   # the first line of each log names the batch
#SBATCH --mail-type=FAIL,TIME_LIMIT_80,ARRAY_TASKS   # email when a task fails or reaches 80 % of its time
#SBATCH --mail-user=vr8762@rit.edu
#
# OpenFOAM ground truth and 25-sensor data for ONE batch of 100 airfoils (4,860 steady runs: 60 train at
# Re 100-800, 20 val + 20 test at Re 150-1000, 9 angles each). The pool has 4 batches (400 airfoils);
# run batch 0, then submit batch 1, 2, 3 only if more data is needed. See generate_dataset.py.
#
#   mkdir -p logs
#   sbatch --array=0 --export=ALL,ONLY=afl_000,EXTRA=--quick generate_dataset.sbatch   # pipeline test
#   sbatch --array=0 --export=ALL,STEP=meshstudy generate_dataset.sbatch               # mesh convergence (batch 0)
#   sbatch --export=ALL,BATCH=0 generate_dataset.sbatch                                # first 100 airfoils
#   sbatch --export=ALL,BATCH=1 generate_dataset.sbatch                                # 100 more, if needed
#   sbatch --export=ALL,BATCH=2,RANDOM_RE=1 generate_dataset.sbatch                    # 100 more, random Re, no split
#   python generate_dataset.py check                                                   # afterwards
#
# Re-submitting after a timeout or failure continues run by run: finished runs are skipped.
# Each array task takes every N-th airfoil of the batch (N = array size); keep airfoils per task
# <= cpus-per-task (100 / 3 = 34 <= 36).
#
# Settings (--export=ALL,NAME=value):
#   BATCH        batch of 100 airfoils to simulate, 0-3 (batch b = afl_b00-afl_b99)   [0]
#   RANDOM_RE    1 = random-Re mode for batches 1-3: no 60/20/20 split, N_RANDOM_RE random Re in
#                [100, 1000] per airfoil (saved per batch in batch_modes.json)       [off]
#   N_RE         random-Re mode: Reynolds numbers per airfoil                         [5]
#   ONLY         only these airfoils, e.g. "afl_000 afl_050" (overrides BATCH)
#   STEP         all | simulate | sensors | meshstudy                 [all]
#   EXTRA        more generate_dataset.py arguments, e.g. "--quick", "--overwrite", "--mesh-scale 1.5"
#   DATA_DIR     output folder                                       [data]
#   PY_ENV       venv folder or conda env with numpy/scipy/matplotlib [cfd]
#   FOAM_PREFIX  how to start OpenFOAM: "" = on PATH; default = Apptainer image $HOME/openfoam.sif
#   APPTAINER    apptainer binary [PATH, then spack]
#   SQUASHFUSE_BIN  folder holding squashfuse, if spack cannot find it
#   NOTIFY_EMAIL    where the end-of-task status table is mailed ("" = off)  [vr8762@rit.edu]
# Output: $DATA_DIR/{mesh,fields,cases,sensors,logs}/, index.csv, manifest.json, mesh_study.json

set -eo pipefail
trap 'echo "ERROR: line $LINENO failed (exit $?): $BASH_COMMAND"' ERR   # never fail silently
cd "${SLURM_SUBMIT_DIR:-$PWD}"
TASK=${SLURM_ARRAY_TASK_ID:-0}
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
DATA_DIR=${DATA_DIR:-data}
BATCH=${BATCH:-0}
MODE=()
[ "${RANDOM_RE:-0}" = 1 ] && MODE=(--random-re --n-re "${N_RE:-5}")
echo "airfoil CFD: batch $BATCH${MODE:+ (random Re)}, task $TASK of $N_TASKS on $(hostname), $(date)"

# ---- email: Slurm mails job events (#SBATCH --mail-*); notify() also mails the status table --------
NOTIFY_EMAIL=${NOTIFY_EMAIL:-vr8762@rit.edu}
notify() {   # $1 = subject; body = the dataset status table (all batches on disk)
    [ -n "$NOTIFY_EMAIL" ] || return 0
    command -v mail >/dev/null || { echo "(no 'mail' command on $(hostname): status email skipped)"; return 0; }
    python generate_dataset.py status --data-dir "$DATA_DIR" ${EXTRA:-} 2>&1 | mail -s "$1" "$NOTIFY_EMAIL" || true
}

# ---- Python -------------------------------------------------------------------------------------
PY_ENV=${PY_ENV:-cfd}
if [ -f "$PY_ENV/bin/activate" ]; then source "$PY_ENV/bin/activate"
elif [ -f "$HOME/$PY_ENV/bin/activate" ]; then source "$HOME/$PY_ENV/bin/activate"
else
    CONDA=$(command -v conda || ls "$HOME"/miniconda3/bin/conda "$HOME"/anaconda3/bin/conda 2>/dev/null | head -1 || true)
    [ -n "$CONDA" ] || { echo "ERROR: cannot activate '$PY_ENV' (no venv folder, no conda)"; exit 1; }
    eval "$("$CONDA" shell.bash hook)"
    conda activate "$PY_ENV"
fi
python -c "import numpy, scipy, matplotlib" || { echo "ERROR: $(command -v python) lacks numpy/scipy/matplotlib"; exit 1; }

# ---- OpenFOAM: native if blockMesh is on PATH, else the Apptainer image ---------------------------
if [ -z "${FOAM_PREFIX+set}" ]; then
    if command -v blockMesh >/dev/null; then
        FOAM_PREFIX=""
    else
        A=${APPTAINER:-$(command -v apptainer 2>/dev/null || true)}
        if [ -z "$A" ] && command -v spack >/dev/null; then A="$(spack location -i apptainer 2>/dev/null || true)/bin/apptainer"; fi
        [ -x "$A" ] || { echo "ERROR: apptainer not found (PATH or spack: '$A') - set APPTAINER=/full/path/bin/apptainer"; exit 1; }
        [ -f "$HOME/openfoam.sif" ] || { echo "ERROR: $HOME/openfoam.sif not found"; exit 1; }
        FX=$PWD/foamexec.sh
        [ -f "$HOME/foamexec.sh" ] && FX=$HOME/foamexec.sh
        FOAM_PREFIX="$A exec $HOME/openfoam.sif bash $FX"
    fi
fi
export FOAM_PREFIX
echo "OpenFOAM via: ${FOAM_PREFIX:-native}"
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
$FOAM_PREFIX sh -c 'echo "  $WM_PROJECT $WM_PROJECT_VERSION"; command -v blockMesh' \
    || { echo "ERROR: OpenFOAM does not start through: $FOAM_PREFIX"; exit 1; }

# ---- run: cases on node-local scratch, results to $DATA_DIR ----------------------------------------
WORK=${TMPDIR:-/tmp}/airfoil_cfd_${SLURM_JOB_ID:-$$}_$TASK
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
export OMP_NUM_THREADS=1
if [ "${STEP:-all}" = meshstudy ]; then
    python -u generate_dataset.py meshstudy --batch "$BATCH" --data-dir "$DATA_DIR" --work-dir "$WORK" \
        --jobs "${SLURM_CPUS_PER_TASK:-36}" ${EXTRA:-}
else
    SEL=(--data-dir "$DATA_DIR" --shard "$TASK/$N_TASKS" --batch "$BATCH" ${ONLY:+--only $ONLY} "${MODE[@]}")
    python generate_dataset.py list "${SEL[@]}" ${EXTRA:-} | tail -1
    python -u generate_dataset.py "${STEP:-all}" "${SEL[@]}" --work-dir "$WORK" \
        --jobs "${SLURM_CPUS_PER_TASK:-36}" ${EXTRA:-}
        python generate_dataset.py check "${SEL[@]}" ${EXTRA:-} || true
    # this task's airfoils: exit non-zero if any failed, did not converge or is incomplete, so Slurm marks
    # the task FAILED (and mails you) instead of COMPLETED; the status table goes by email either way
    if python generate_dataset.py status "${SEL[@]}" ${EXTRA:-} --strict; then
        notify "[airfoil_cfd] batch $BATCH task $TASK done - all airfoils OK"
    else
        notify "[airfoil_cfd] batch $BATCH task $TASK done - PROBLEMS (retry_unconverged.sbatch)"
        echo "finished with problems $(date)"
        exit 3
    fi
fi
echo "finished $(date)"