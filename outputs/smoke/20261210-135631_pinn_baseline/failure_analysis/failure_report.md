# Failure analysis — `20261210-135631_pinn_baseline`

## Overall

| split | cases | rel L2 u | rel L2 v | rel L2 p | mean | PDE residual |
|---|---|---|---|---|---|---|
| train | 1 | 0.2698 | 0.5804 | 1.6668 | 0.8390 | 3.281e-02 |

## Failure modes

| mode | signal | value | threshold | triggered | severity |
|---|---|---|---|---|---|
| ntk_ill_conditioning | ntk_condition | 4.538e+11 | 100000000.0 | **yes** | 4538.26 |
| bc_violation | bc_residual | 0.04186 | 0.001 | **yes** | 41.86 |
| continuity_error | continuity_ratio | 7.513 | 1.0 | **yes** | 7.51 |
| localized_failure | wall_error_ratio | 1.16 | 2.0 | no | 0.58 |
| under_observed | sensor_distance_ratio | 0.7068 | 2.0 | no | 0.35 |
| spectral_bias | high_freq_fraction | 0.1035 | 0.3 | no | 0.35 |
| sensor_overfitting | sensor_overfit_ratio | 1.493 | 5.0 | no | 0.30 |
| gradient_pathology | grad_norm_ratio | 2.174 | 10.0 | no | 0.22 |
| high_re_failure | re_error_ratio | n/a | 1.5 | no | 0.00 |
| poor_re_generalization | re_gen_gap | n/a | 0.25 | no | 0.00 |
| hard_aoa | aoa_error_ratio | n/a | 1.5 | no | 0.00 |
| hard_geometry | geometry_error_ratio | n/a | 1.5 | no | 0.00 |
| optimizer_stall | stall_improvement | n/a | 0.01 | no | 0.00 |

## Candidate mitigations for triggered modes

- **ntk_ill_conditioning** (Large max/min NTK eigenvalue ratio): `ntk_weighting`
- **bc_violation** (No-slip or far-field residual above threshold): none registered
- **continuity_error** (Continuity residual large relative to the momentum residual): none registered

## Worst 1 cases

| airfoil   |   aoa |   re | split   |   rel_l2_u |   rel_l2_v |   rel_l2_p |   rel_l2_mean |
|:----------|------:|-----:|:--------|-----------:|-----------:|-----------:|--------------:|
| afl_001   |     4 |  100 | train   |   0.269765 |   0.580384 |    1.66675 |      0.838967 |
