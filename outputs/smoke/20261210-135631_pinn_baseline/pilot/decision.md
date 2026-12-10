# Pilot decision

Baseline: `20261210-135631_pinn_baseline` · budget 50% · seeds [1, 2] · scored on validation only

**No candidate passed all criteria: keep the baseline.**

## Criteria
1. Primary: Δ validation rel. L2 (mean u, v, p), mean over seeds
2. Targeted: Δ in the metric of the mode the candidate addresses
3. Physics: validation PDE residual not worse than control (+1 std)
4. Guardrail: no Re or AoA slice more than 5% worse
5. Significance: improvement larger than the control's seed std
6. Cost: time per iteration (tie-break)

Control: val_rel_l2_mean = 0.9380 ± 0.3982

## Scores

| candidate        |   primary_mean |   primary_std |   delta_primary |   delta_primary_rel | targeted                   |   targeted_mean_rel | pde_ok   | worst_slice   |   worst_slice_degradation | guardrail_ok   | significant   |   time_per_iter_ms | passes   |
|:-----------------|---------------:|--------------:|----------------:|--------------------:|:---------------------------|--------------------:|:---------|:--------------|--------------------------:|:---------------|:--------------|-------------------:|:---------|
| ntk_weighting    |         0.8603 |       0.1971  |        -0.07764 |            -0.08278 | grad_norm_ratio +10.0%     |             0.09998 | True     |               |                    0      | True           | False         |             160.9  | False    |
| fourier_features |         1.285  |       0.02031 |         0.3474  |             0.3704  | val_error_high_freq -68.1% |            -0.6806  | False    | re_100        |                    0.3704 | False          | False         |              50.81 | False    |

## Contribution matrix (relative change vs control; negative = better)

|                  |   val_rel_l2_mean |   val_rel_l2_u |   val_rel_l2_v |   val_rel_l2_p |   val_pde_mean |   val_cont_abs_mean |   grad_norm_ratio |   val_wall_error_ratio |   val_error_high_freq |   val_residual_high_freq |   val_bc_farfield |   val_bc_wall |   val_sensor_overfit_ratio |   val_cp_err |
|:-----------------|------------------:|---------------:|---------------:|---------------:|---------------:|--------------------:|------------------:|-----------------------:|----------------------:|-------------------------:|------------------:|--------------:|---------------------------:|-------------:|
| fourier_features |            +37.0% |         +30.6% |         +27.7% |         +52.0% |         +62.5% |              +34.7% |            -78.4% |                  +9.7% |                -68.1% |                  +143.6% |            -78.9% |         -0.0% |                    +101.6% |       -47.7% |
| ntk_weighting    |             -8.3% |          +9.3% |         -20.0% |          -1.2% |         -30.2% |              -19.5% |            +10.0% |                  -0.2% |                 +8.6% |                    -1.6% |            +19.6% |         -0.0% |                      +4.4% |        +0.0% |
