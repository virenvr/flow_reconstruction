# Sparse-sensor PINN flow reconstruction around airfoils

Python pipeline for the capstone, built from `PINN_Airfoil_Implementation_Guide.md` and `PROJECT_FLOW.md`.
Where the two differ, the implementation guide (the newer document) wins: 25 velocity sensors, an SDF hard wall,
validation/test Re = 150, 350, 500, 700, 900, 1000, and FiLM conditioning on (m, p, t, α, Re).

```bash
pip install -r requirements.txt
python -m pytest tests            # Kovasznay residual test + geometry checks
```

## Layout

```
src/datagen/                    the dataset generator, used exactly as written (do not edit):
                                airfoils.py, config.py, sensors.py, openfoam.py, generate_dataset.py, foamexec.sh,
                                generate_dataset.sbatch, retry_unconverged.sbatch, README.md, requirements.txt
src/                            PINN pipeline (below)
configs/default.yaml            PINN-side settings only; the study's fixed numbers come from src/datagen/config.py
configs/conditioned.yaml        Stage 6 override (FiLM, 10 x 256)    configs/conditioned_concat.yaml (E5)
configs/mitigations/*.yaml      the two fixes: ntk_weighting.yaml, fourier_features.yaml (+ _s1 / _s10 sigma sweep)
configs/smoke.yaml              tiny settings + synthetic generator output, to test everything on a laptop
data/raw/cfd/                   the generator's output (its --data-dir / DATA_DIR)
data/processed/Re_<re>/         one folder per Reynolds number; airfoils/, cases.csv, splits.json, stats.json
logs/<run_id>/                  run.log, config.yaml, metrics.csv, lineage.json, env.txt
outputs/<run_id>/               checkpoints/, plots/, results/, diagnostics/, failure_analysis/, pilot/
```

| script | role |
|---|---|
| `cfd.py` | bridge to `src/datagen`: puts it on `sys.path` and exposes its config (Re sets, angles, domain, sensors, noise), airfoil pool, `load_sensors` and run naming; locates the generator output |
| `data_prepare.py` | generator output → per-Re case files (fields, wall C_p, sensors for every layout × noise level via `load_sensors`), cases.csv, splits.json, stats.json — **entry point** |
| `geometry.py` | wraps the generator's NACA outline, inside test and distance; adds the differentiable torch distance, wall function φ(d), surface panels, representative-airfoil choice |
| `dataset.py` | case objects (generator names such as `afl_012`), training set (+ optional random-Re batches), samplers; raises on test access outside `evaluate.py` |
| `collocation.py` | uniform + wall-refined + wake interior points, boundaries, RAR and RAD |
| `models.py`, `physics.py`, `losses.py`, `metrics.py` | network, NS residuals with the SDF hard wall, loss terms and weighting, metrics and diagnostics |
| `train.py` | training (single case or conditioned) — **entry point** |
| `failure_analysis.py` | per-run diagnostics and failure modes; `--failure_curve` — **entry point** |
| `mitigations.py`, `pilot.py` | candidate fixes and the pilot review — **entry point** |
| `evaluate.py` | one-time test evaluation — **entry point** |
| `plotting.py`, `utils.py`, `config.py`, `logger.py` | graphs, paths/run IDs/devices, YAML configs, per-run logging |
| `synthetic.py` | fake generator output (made with the generator's own functions) for smoke tests |

## Workflow

```bash
# 1. CFD + sensors with the generator (on TIGRIS), writing straight into data/raw/cfd
cd src/datagen
python generate_dataset.py list --data-dir ../../data/raw/cfd
sbatch --export=ALL,BATCH=0,DATA_DIR=../../data/raw/cfd generate_dataset.sbatch
python generate_dataset.py index --data-dir ../../data/raw/cfd     # after the jobs (also check / status)
cd ../..
#    (or copy the generator's data/ folder to data/raw/cfd, or set data.cfd_dir to wherever it is)

# 2. Per-Re case files
python -m src.data_prepare --config configs/default.yaml            # --batch 0 1 to limit batches
# 3. Baseline single-case PINN (any train / val / random-Re case, never test)
python -m src.train --tag baseline --set training.single_case.airfoil=afl_012 \
    --set training.single_case.aoa=4 --set training.single_case.re=400
# 4. Failure diagnosis
python -m src.failure_analysis --failure_curve --seeds 1 2 3       # train airfoils: Re 100-800; val: 150-1000
python -m src.failure_analysis --run_id <baseline_run_id>
# 5. Fixes (NTK weighting and Fourier features)
python -m src.pilot --baseline_run_id <baseline_run_id> --candidates ntk_weighting fourier_features
# 6/7. Conditioned model with the chosen fixes, then re-run the analysis
python -m src.train --override configs/conditioned.yaml \
    --override outputs/<baseline_run_id>/pilot/chosen_override.yaml --tag final-<fix> --parent_run_id <baseline_run_id>
python -m src.failure_analysis --run_id <final_run_id> --compare_to <baseline_run_id>
# 8. Test set, once
python -m src.evaluate --run_id <final_run_id> --baseline_run_id <conditioned_baseline_run_id>
```

Smoke test on a laptop (no OpenFOAM):

```bash
python -m src.synthetic --config configs/smoke.yaml
python -m src.data_prepare --config configs/smoke.yaml
python -m src.train --config configs/smoke.yaml --tag baseline
```

## Notes

- **One source of truth.** Re sets (train 100–800, held-out 150–1000), angles, domain, sensor count and noise
  levels are read from `src/datagen/config.py`. Change them there, re-run the generator, then `data_prepare`.
- **Sensors.** Placement, readings and noise are the generator's (σ = level × std of that run's signal over the
  25 sensors). `data.layout` and `data.noise_level` pick which stored set a run uses.
- **Re = 1000 for diagnostics.** Training airfoils only exist at Re 100–800, so the failure curve also runs
  single-case PINNs on representative validation airfoils (Re 150–1000). Test airfoils are never used.
- **Random-Re batches** (generator `--random-re`, split `none`) are prepared like the rest and can be used for
  single-case runs. The conditioned model only trains on them with `training.use_random_re: true`, and then
  without any run at a validation / test Re value; note that they still cover the held-out Re range, which
  weakens the "unseen Re" claim.
- **Devices.** `training.device: auto` picks CUDA, then Apple-silicon MPS, then CPU. MPS has no float64, so
  `lbfgs_float64` falls back to float32 there.
- Single-case runs select the checkpoint by training loss; the conditioned model by validation error.
- Causal training is not implemented (every case is steady; time-averaged runs are treated as steady fields).
