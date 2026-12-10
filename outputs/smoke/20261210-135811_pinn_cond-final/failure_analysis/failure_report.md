# Failure analysis — `20261210-135811_pinn_cond-final`

## Overall

| split | cases | rel L2 u | rel L2 v | rel L2 p | mean | PDE residual |
|---|---|---|---|---|---|---|
| train | 30 | 0.3345 | 0.5330 | 1.0625 | 0.6433 | 3.316e-02 |
| val | 36 | 0.3522 | 0.5770 | 1.0530 | 0.6608 | 3.403e-02 |

## Failure modes

| mode | signal | value | threshold | triggered | severity |
|---|---|---|---|---|---|
| ntk_ill_conditioning | ntk_condition | 1.704e+10 | 100000000.0 | **yes** | 170.37 |
| bc_violation | bc_residual | 0.04065 | 0.001 | **yes** | 40.65 |
| continuity_error | continuity_ratio | 9.53 | 1.0 | **yes** | 9.53 |
| localized_failure | wall_error_ratio | 2.361 | 2.0 | **yes** | 1.18 |
| hard_aoa | aoa_error_ratio | 1.304 | 1.5 | no | 0.87 |
| high_re_failure | re_error_ratio | 1.092 | 1.5 | no | 0.73 |
| under_observed | sensor_distance_ratio | 1.034 | 2.0 | no | 0.52 |
| sensor_overfitting | sensor_overfit_ratio | 1.978 | 5.0 | no | 0.40 |
| spectral_bias | high_freq_fraction | 0.1032 | 0.3 | no | 0.34 |
| gradient_pathology | grad_norm_ratio | 1.948 | 10.0 | no | 0.19 |
| poor_re_generalization | re_gen_gap | 0.02712 | 0.25 | no | 0.11 |
| hard_geometry | geometry_error_ratio | n/a | 1.5 | no | 0.00 |
| optimizer_stall | stall_improvement | n/a | 0.01 | no | 0.00 |

## Candidate mitigations for triggered modes

- **ntk_ill_conditioning** (Large max/min NTK eigenvalue ratio): `ntk_weighting`
- **bc_violation** (No-slip or far-field residual above threshold): none registered
- **continuity_error** (Continuity residual large relative to the momentum residual): none registered
- **localized_failure** (Error concentrated near the wall / edges): none registered

## Error by Re

|                  |     mean |       std |   count |
|:-----------------|---------:|----------:|--------:|
| ('train', 100.0) | 0.612989 | 0.0819295 |       6 |
| ('train', 200.0) | 0.630918 | 0.0889666 |       6 |
| ('train', 400.0) | 0.645836 | 0.10463   |       6 |
| ('train', 600.0) | 0.65724  | 0.119423  |       6 |
| ('train', 800.0) | 0.669533 | 0.132856  |       6 |
| ('val', 150.0)   | 0.628064 | 0.0974935 |       6 |
| ('val', 350.0)   | 0.646093 | 0.111161  |       6 |
| ('val', 500.0)   | 0.654905 | 0.121641  |       6 |
| ('val', 700.0)   | 0.667081 | 0.134805  |       6 |
| ('val', 900.0)   | 0.680589 | 0.147076  |       6 |
| ('val', 1000.0)  | 0.687776 | 0.152978  |       6 |

## Error by AoA

|   aoa |     mean |        std |   count |
|------:|---------:|-----------:|--------:|
|    -4 | 0.801413 | 0.0580976  |      22 |
|     4 | 0.561308 | 0.014475   |      22 |
|    12 | 0.59574  | 0.00826395 |      22 |

## Worst 4 cases

| airfoil   |   aoa |   re | split   |   rel_l2_u |   rel_l2_v |   rel_l2_p |   rel_l2_mean |
|:----------|------:|-----:|:--------|-----------:|-----------:|-----------:|--------------:|
| afl_010   |    -4 | 1000 | val     |   0.356666 |    1.33299 |    1.04397 |      0.911209 |
| afl_010   |    -4 |  900 | val     |   0.35202  |    1.29133 |    1.04637 |      0.896573 |
| afl_010   |    -4 |  700 | val     |   0.341519 |    1.20761 |    1.05249 |      0.867206 |
| afl_002   |    -4 |  800 | train   |   0.381993 |    1.13948 |    1.0501  |      0.857192 |

## Compared with `20261210-135800_pinn_cond-baseline`

| signal | before | after | change |
|---|---|---|---|
| re_error_ratio | 1.092 | 1.092 | +0.0% |
| re_gen_gap | 0.02712 | 0.02712 | +0.0% |
| aoa_error_ratio | 1.304 | 1.304 | +0.0% |
| grad_norm_ratio | 1.948 | 1.948 | +0.0% |
| ntk_condition | 1.704e+10 | 1.704e+10 | +0.0% |
| wall_error_ratio | 2.361 | 2.361 | +0.0% |
| high_freq_fraction | 0.1032 | 0.1032 | +0.0% |
| bc_residual | 0.04065 | 0.04065 | +0.0% |
| sensor_overfit_ratio | 1.978 | 1.978 | +0.0% |
| sensor_distance_ratio | 1.034 | 1.034 | +0.0% |
| continuity_ratio | 9.53 | 9.53 | +0.0% |

- Modes fixed: none
- New modes: none
