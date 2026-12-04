# Capstone — dataset generation

OpenFOAM ground truth and sparse-sensor data for the PINN flow-reconstruction study: a pool of **400 NACA
4-digit airfoils** simulated in **batches of 100**, 9 angles of attack, steady laminar flow at Re 100–1000,
**25 velocity sensors** per airfoil.

| file | what it does |
|---|---|
| `config.py` | every fixed number of the study (seeds, counts, Re sets, domain, mesh, solver, sensors, noise) |
| `airfoils.py` | the 400 airfoils (sliced Latin hypercube, 4 batches of 100), shape codes, per-batch 60/20/20 splits, geometry helpers |
| `openfoam.py` | mesh (once per airfoil), case files per run, steady/transient runs, wall forces and C_p |
| `sensors.py` | equal-area power-diagram layouts (25 sensors, 5 seeds), readings, noise, `load_sensors()` |
| `generate_dataset.py` | the driver: list → meshstudy → simulate → sensors → index / check |
| `generate_dataset.sbatch` | TIGRIS Slurm array: one batch of 100 airfoils, 3 tasks × 36 cores |
| `retry_unconverged.sbatch` | TIGRIS Slurm array: re-runs the failed / non-converged / missing runs of chosen batches, 15 tasks |
| `foamexec.sh` | loads OpenFOAM's environment (natively or inside the Apptainer image) |

## The dataset

**Batches.** Batch 0 = `afl_000–099`, batch 1 = `afl_100–199`, batch 2, batch 3. Run batch 0 first and add
batches only if more data is needed. Each batch is a Latin hypercube on its own, and all 400 together are
one too, so every added batch fills the gaps between the airfoils already simulated. The pool is fixed:
adding batches never changes earlier airfoils.

Per batch:

| split | airfoils | Re | angles | runs |
|---|---|---|---|---|
| train | 60 | 100, 200, 400, 600, 800 | −4° … 12°, step 2° | 2,700 |
| val | 20 | 150, 350, 500, 700, 900, 1000 | same | 1,080 |
| test | 20 | 150, 350, 500, 700, 900, 1000 | same | 1,080 |

All 4 batches: 240 / 80 / 80 airfoils, 19,440 runs.

**Random-Re mode (batches 1–3, optional).** `--random-re` (Slurm: `RANDOM_RE=1`) runs a batch without the
60/20/20 split: every airfoil gets 5 random Reynolds numbers in [100, 1000] (`--n-re` to change), one per
equal-width band, at all 9 angles — 4,500 runs per batch. The values are fixed per airfoil (seeded), the
mode is saved per batch in `data/batch_modes.json`, and switching a batch that already has results needs
`--overwrite`. Batch 0 always keeps the fixed-Re split. Preview: `python generate_dataset.py list --batch 2 --random-re`.

**Airfoils.** m 0–6 %, p 0.2–0.6, t 6–18 %, sliced Latin hypercube (fixed seed), 200-point cosine-spaced
outline, chord 1, leading edge at the origin. The normalized (m, p, t) is the network's shape input. Splits
are made inside each batch, stratified on 3 × 3 thickness × camber bins.

**Flow.** Domain x −5…11, y −5…5 (5c upstream, 10c downstream, 5c above and below). The airfoil is fixed
and the free stream turns with α. The far field (inlet, top, bottom) uses freestreamVelocity /
freestreamPressure, the outlet uses inletOutlet / p = 0, and the airfoil is no-slip. One mesh per airfoil
serves all its runs. Each run is steady SIMPLE to residuals < 1e-6 and starts from the previous Re (same
angle). A run that keeps oscillating is rerun with pimpleFoam and time-averaged over t = 30–60.

**Sensors.** 25 equal-area regions (random power diagram, every region within 1 % and connected), one
sensor per region, ≥ 1c apart, ≥ 0.5c from the outer boundary, ≥ 0.1c from the airfoil. u and v only,
interpolated from the cell centres. Noise is 0, 1 (default) or 5 % of each signal's std. Layout 0 is the
default and layouts 1–4 are for the sensitivity study. One layout per airfoil is reused for all its runs.

```python
from sensors import load_sensors
s = load_sensors("data/sensors/afl_000.npz", alpha=8, Re=400, layout=0, noise=0.01)
s["positions"], s["u"], s["v"], s["u_clean"], s["v_clean"]
```

Full fields: `data/mesh/<afl>.npz` (cell centres `xy`, `sdf`, outline, wall points) +
`data/fields/<afl>/a+08_Re0400.npz` (`u v p` on those cells, `cp` on the wall, `cl`, `cd`).
`data/index.csv` lists every run with its batch, split, status, residuals, C_l and C_d.

## Running

```
python generate_dataset.py list                               # all 400 (or --batch 0)
python generate_dataset.py all --only afl_000 --quick          # pipeline test (~1 min)
python generate_dataset.py meshstudy --jobs 30                 # 10 batch-0 airfoils, 12°, Re 1000, 3 mesh levels

# TIGRIS
mkdir -p logs
sbatch --array=0 --export=ALL,ONLY=afl_000,EXTRA=--quick generate_dataset.sbatch
sbatch --array=0 --export=ALL,STEP=meshstudy generate_dataset.sbatch
sbatch --export=ALL,BATCH=0 generate_dataset.sbatch            # first 100 (add EXTRA="--mesh-scale 1.5" if the study says so)
sbatch --export=ALL,BATCH=1 generate_dataset.sbatch            # 100 more, only if needed (then 2, 3)
sbatch --export=ALL,BATCH=2,RANDOM_RE=1 generate_dataset.sbatch # 100 more at random Re, no split
python generate_dataset.py index ; python generate_dataset.py check   # every batch on disk
```

Re-submitting continues run by run.

## Tracking and retries

Every airfoil gets an outcome, refreshed after every job (`python generate_dataset.py status` to print it):

| outcome | meaning |
|---|---|
| `converged` | every planned run usable (converged, settled, or time-averaged) |
| `not_converged` | no failures, but some runs never converged (`dropped`) |
| `pipeline_failed` | the airfoil's last job failed (mesh, sensors, …) or a run crashed (`failed`) |
| `incomplete` | started, but runs are missing (e.g. the job hit its time limit) |
| `not_started` | nothing yet |

`data/status_summary.txt` has the counts per batch and every problem airfoil with its reason, and
`data/status.csv` has one row per airfoil with its outcome, run counts, failed stage, error, attempts and
last Slurm job. `data/logs/<afl>/events.log` is each airfoil's timeline (start, mesh, every run result,
failures, with host and job), and `data/status/<afl>.json` keeps its attempt history.

```
bash retry_unconverged.sbatch list                 # freeze the airfoils to retry (every batch on disk)
sbatch retry_unconverged.sbatch                    # 15 tasks; rounds at 1x, 3x, 10x SIMPLE iterations
BATCH=2 bash retry_unconverged.sbatch list ; sbatch --export=ALL,BATCH=2 retry_unconverged.sbatch   # one batch
bash retry_unconverged.sbatch status               # where every airfoil stands
```
Only the bad runs are redone (`RETRY="failed dropped"` by default, plus missing runs and failed airfoil jobs;
add `settled` to push stalled residuals to 1e-6). Usable runs are kept, and each retried run records its
attempt number and previous status. By hand: `python generate_dataset.py all --only afl_007 --retry failed
dropped --iter-scale 3`. Lift and drag are computed in Python from the wall cells, because
OpenFOAM function objects (forceCoeffs, probes) crash with a "sha1" stream error on the v1912 build.
