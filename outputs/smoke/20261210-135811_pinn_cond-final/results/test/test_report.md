# Test evaluation — `20261210-135811_pinn_cond-final`

Models: final (`20261210-135811_pinn_cond-final`), baseline (`20261210-135800_pinn_cond-baseline`)
Modes: ['zero_shot', 'finetuned']

## By evaluation split

|                                             |   rel_l2_u |   rel_l2_v |   rel_l2_p |   rel_l2_vel |   rel_l2_mean |   pde_mean |   cont_abs_mean |   cp_err |   cl_err |   cd_err |   inference_time_s |   cfd_time_s |   finetune_time_s |
|:--------------------------------------------|-----------:|-----------:|-----------:|-------------:|--------------:|-----------:|----------------:|---------:|---------:|---------:|-------------------:|-------------:|------------------:|
| ('baseline', 'finetuned', 'fit')            |     0.3281 |     0.5491 |      1.068 |       0.3382 |        0.6483 |    0.03042 |          0.1315 |    1.221 |   0.9974 |   0.6401 |           0.00712  |           60 |            0.4382 |
| ('baseline', 'finetuned', 'heldout_angles') |     0.3213 |     0.71   |      1.068 |       0.3242 |        0.6998 |    0.02992 |          0.1216 |    1.223 |   0.9985 |   0.613  |           0.007184 |           60 |            0.4412 |
| ('baseline', 'finetuned', 'test_extrap')    |     0.4155 |     0.6874 |      1.023 |       0.4242 |        0.7088 |    0.03017 |          0.1322 |    1.2   |   0.9989 |   0.912  |           0.007139 |           60 |            0.4446 |
| ('baseline', 'finetuned', 'test_unseen')    |     0.3496 |     0.4647 |      1.045 |       0.3572 |        0.6198 |    0.03532 |          0.1427 |    1.222 |   0.9963 |   0.7169 |           0.007132 |           60 |            0.4582 |
| ('baseline', 'zero_shot', 'fit')            |     0.3145 |     0.4778 |      1.071 |       0.3177 |        0.621  |    0.03411 |          0.1449 |    1.155 |   0.9982 |   0.6244 |           0.006977 |           60 |            0      |
| ('baseline', 'zero_shot', 'heldout_angles') |     0.3041 |     0.2781 |      1.075 |       0.304  |        0.5525 |    0.03306 |          0.1333 |    1.165 |   0.9905 |   0.5974 |           0.006991 |           60 |            0      |
| ('baseline', 'zero_shot', 'test_extrap')    |     0.3599 |     0.6004 |      1.043 |       0.3624 |        0.6679 |    0.04296 |          0.1572 |    1.089 |   0.9988 |   0.9004 |           0.007019 |           60 |            0      |
| ('baseline', 'zero_shot', 'test_unseen')    |     0.3407 |     0.7734 |      1.06  |       0.3456 |        0.7248 |    0.03761 |          0.1489 |    1.108 |   1.001  |   0.7124 |           0.007067 |           60 |            0      |
| ('final', 'finetuned', 'fit')               |     0.3281 |     0.5491 |      1.068 |       0.3382 |        0.6483 |    0.03042 |          0.1315 |    1.221 |   0.9974 |   0.6401 |           0.0071   |           60 |            0.5592 |
| ('final', 'finetuned', 'heldout_angles')    |     0.3213 |     0.71   |      1.068 |       0.3242 |        0.6998 |    0.02992 |          0.1216 |    1.223 |   0.9985 |   0.613  |           0.007128 |           60 |            0.4396 |
| ('final', 'finetuned', 'test_extrap')       |     0.4155 |     0.6874 |      1.023 |       0.4242 |        0.7088 |    0.03017 |          0.1322 |    1.2   |   0.9989 |   0.912  |           0.007219 |           60 |            0.4482 |
| ('final', 'finetuned', 'test_unseen')       |     0.3496 |     0.4647 |      1.045 |       0.3572 |        0.6198 |    0.03532 |          0.1427 |    1.222 |   0.9963 |   0.7169 |           0.007143 |           60 |            0.4574 |
| ('final', 'zero_shot', 'fit')               |     0.3145 |     0.4778 |      1.071 |       0.3177 |        0.621  |    0.03411 |          0.1449 |    1.155 |   0.9982 |   0.6244 |           0.00768  |           60 |            0      |
| ('final', 'zero_shot', 'heldout_angles')    |     0.3041 |     0.2781 |      1.075 |       0.304  |        0.5525 |    0.03306 |          0.1333 |    1.165 |   0.9905 |   0.5974 |           0.006984 |           60 |            0      |
| ('final', 'zero_shot', 'test_extrap')       |     0.3599 |     0.6004 |      1.043 |       0.3624 |        0.6679 |    0.04296 |          0.1572 |    1.089 |   0.9988 |   0.9004 |           0.006994 |           60 |            0      |
| ('final', 'zero_shot', 'test_unseen')       |     0.3407 |     0.7734 |      1.06  |       0.3456 |        0.7248 |    0.03761 |          0.1489 |    1.108 |   1.001  |   0.7124 |           0.007074 |           60 |            0      |

## By Re

|                                                    |   rel_l2_vel |   rel_l2_p |   rel_l2_mean |
|:---------------------------------------------------|-------------:|-----------:|--------------:|
| ('baseline', 'finetuned', 'fit', 100.0)            |       0.2962 |      1.087 |        0.6173 |
| ('baseline', 'finetuned', 'fit', 400.0)            |       0.3726 |      1.054 |        0.6742 |
| ('baseline', 'finetuned', 'fit', 600.0)            |       0.3878 |      1.043 |        0.6842 |
| ('baseline', 'finetuned', 'heldout_angles', 100.0) |       0.2967 |      1.081 |        0.6784 |
| ('baseline', 'finetuned', 'heldout_angles', 200.0) |       0.3258 |      1.071 |        0.6645 |
| ('baseline', 'finetuned', 'heldout_angles', 600.0) |       0.3778 |      1.039 |        0.778  |
| ('baseline', 'finetuned', 'test_extrap', 1000.0)   |       0.4242 |      1.023 |        0.7088 |
| ('baseline', 'finetuned', 'test_unseen', 150.0)    |       0.3272 |      1.064 |        0.6018 |
| ('baseline', 'finetuned', 'test_unseen', 500.0)    |       0.3869 |      1.035 |        0.6861 |
| ('baseline', 'finetuned', 'test_unseen', 900.0)    |       0.3876 |      1.017 |        0.5893 |
| ('baseline', 'zero_shot', 'fit', 100.0)            |       0.2691 |      1.088 |        0.641  |
| ('baseline', 'zero_shot', 'fit', 400.0)            |       0.3589 |      1.057 |        0.6009 |
| ('baseline', 'zero_shot', 'fit', 600.0)            |       0.3735 |      1.05  |        0.6012 |
| ('baseline', 'zero_shot', 'heldout_angles', 100.0) |       0.2706 |      1.086 |        0.5423 |
| ('baseline', 'zero_shot', 'heldout_angles', 200.0) |       0.3049 |      1.077 |        0.561  |
| ('baseline', 'zero_shot', 'heldout_angles', 600.0) |       0.37   |      1.052 |        0.5643 |
| ('baseline', 'zero_shot', 'test_extrap', 1000.0)   |       0.3624 |      1.043 |        0.6679 |
| ('baseline', 'zero_shot', 'test_unseen', 150.0)    |       0.31   |      1.078 |        0.6933 |
| ('baseline', 'zero_shot', 'test_unseen', 500.0)    |       0.3677 |      1.048 |        0.5985 |
| ('baseline', 'zero_shot', 'test_unseen', 900.0)    |       0.3948 |      1.038 |        0.9142 |
| ('final', 'finetuned', 'fit', 100.0)               |       0.2962 |      1.087 |        0.6173 |
| ('final', 'finetuned', 'fit', 400.0)               |       0.3726 |      1.054 |        0.6742 |
| ('final', 'finetuned', 'fit', 600.0)               |       0.3878 |      1.043 |        0.6842 |
| ('final', 'finetuned', 'heldout_angles', 100.0)    |       0.2967 |      1.081 |        0.6784 |
| ('final', 'finetuned', 'heldout_angles', 200.0)    |       0.3258 |      1.071 |        0.6645 |
| ('final', 'finetuned', 'heldout_angles', 600.0)    |       0.3778 |      1.039 |        0.778  |
| ('final', 'finetuned', 'test_extrap', 1000.0)      |       0.4242 |      1.023 |        0.7088 |
| ('final', 'finetuned', 'test_unseen', 150.0)       |       0.3272 |      1.064 |        0.6018 |
| ('final', 'finetuned', 'test_unseen', 500.0)       |       0.3869 |      1.035 |        0.6861 |
| ('final', 'finetuned', 'test_unseen', 900.0)       |       0.3876 |      1.017 |        0.5893 |
| ('final', 'zero_shot', 'fit', 100.0)               |       0.2691 |      1.088 |        0.641  |
| ('final', 'zero_shot', 'fit', 400.0)               |       0.3589 |      1.057 |        0.6009 |
| ('final', 'zero_shot', 'fit', 600.0)               |       0.3735 |      1.05  |        0.6012 |
| ('final', 'zero_shot', 'heldout_angles', 100.0)    |       0.2706 |      1.086 |        0.5423 |
| ('final', 'zero_shot', 'heldout_angles', 200.0)    |       0.3049 |      1.077 |        0.561  |
| ('final', 'zero_shot', 'heldout_angles', 600.0)    |       0.37   |      1.052 |        0.5643 |
| ('final', 'zero_shot', 'test_extrap', 1000.0)      |       0.3624 |      1.043 |        0.6679 |
| ('final', 'zero_shot', 'test_unseen', 150.0)       |       0.31   |      1.078 |        0.6933 |
| ('final', 'zero_shot', 'test_unseen', 500.0)       |       0.3677 |      1.048 |        0.5985 |
| ('final', 'zero_shot', 'test_unseen', 900.0)       |       0.3948 |      1.038 |        0.9142 |

## By AoA bin

|                                          |   rel_l2_vel |   rel_l2_p |   rel_l2_mean |
|:-----------------------------------------|-------------:|-----------:|--------------:|
| ('baseline', 'finetuned', 'high (8-12)') |       0.3749 |      1.048 |        0.6784 |
| ('baseline', 'finetuned', 'low (0-6)')   |       0.345  |      1.059 |        0.7264 |
| ('baseline', 'finetuned', 'neg (<0)')    |       0.3565 |      1.046 |        0.5814 |
| ('baseline', 'zero_shot', 'high (8-12)') |       0.347  |      1.056 |        0.594  |
| ('baseline', 'zero_shot', 'low (0-6)')   |       0.313  |      1.069 |        0.5594 |
| ('baseline', 'zero_shot', 'neg (<0)')    |       0.3312 |      1.066 |        0.8274 |
| ('final', 'finetuned', 'high (8-12)')    |       0.3749 |      1.048 |        0.6784 |
| ('final', 'finetuned', 'low (0-6)')      |       0.345  |      1.059 |        0.7264 |
| ('final', 'finetuned', 'neg (<0)')       |       0.3565 |      1.046 |        0.5814 |
| ('final', 'zero_shot', 'high (8-12)')    |       0.347  |      1.056 |        0.594  |
| ('final', 'zero_shot', 'low (0-6)')      |       0.313  |      1.069 |        0.5594 |
| ('final', 'zero_shot', 'neg (<0)')       |       0.3312 |      1.066 |        0.8274 |

## Test airfoils by thickness

|                                                                   |   rel_l2_mean |
|:------------------------------------------------------------------|--------------:|
| ('baseline', 'finetuned', Interval(0.121, 0.177, closed='right')) |        0.6643 |
| ('baseline', 'zero_shot', Interval(0.121, 0.177, closed='right')) |        0.6964 |
| ('final', 'finetuned', Interval(0.121, 0.177, closed='right'))    |        0.6643 |
| ('final', 'zero_shot', Interval(0.121, 0.177, closed='right'))    |        0.6964 |

## Test airfoils by camber

|                                                                     |   rel_l2_mean |
|:--------------------------------------------------------------------|--------------:|
| ('baseline', 'finetuned', Interval(0.0202, 0.0591, closed='right')) |        0.6643 |
| ('baseline', 'zero_shot', Interval(0.0202, 0.0591, closed='right')) |        0.6964 |
| ('final', 'finetuned', Interval(0.0202, 0.0591, closed='right'))    |        0.6643 |
| ('final', 'zero_shot', Interval(0.0202, 0.0591, closed='right'))    |        0.6964 |

## New shape vs new Re

| model    | mode      |   test_re |   nearest_train_re |   test_airfoil_error |   train_airfoil_error_nearest_re |        gap |   gap_ratio |
|:---------|:----------|----------:|-------------------:|---------------------:|---------------------------------:|-----------:|------------:|
| baseline | finetuned |       150 |                100 |               0.6018 |                           0.6173 |  -0.0155   |      0.9749 |
| baseline | finetuned |       500 |                400 |               0.6861 |                           0.6742 |   0.01193  |      1.018  |
| baseline | finetuned |       900 |                800 |               0.5893 |                         nan      | nan        |    nan      |
| baseline | finetuned |      1000 |                800 |               0.7088 |                         nan      | nan        |    nan      |
| baseline | zero_shot |       150 |                100 |               0.6933 |                           0.641  |   0.0523   |      1.082  |
| baseline | zero_shot |       500 |                400 |               0.5985 |                           0.6009 |  -0.002439 |      0.9959 |
| baseline | zero_shot |       900 |                800 |               0.9142 |                         nan      | nan        |    nan      |
| baseline | zero_shot |      1000 |                800 |               0.6679 |                         nan      | nan        |    nan      |
| final    | finetuned |       150 |                100 |               0.6018 |                           0.6173 |  -0.0155   |      0.9749 |
| final    | finetuned |       500 |                400 |               0.6861 |                           0.6742 |   0.01193  |      1.018  |
| final    | finetuned |       900 |                800 |               0.5893 |                         nan      | nan        |    nan      |
| final    | finetuned |      1000 |                800 |               0.7088 |                         nan      | nan        |    nan      |
| final    | zero_shot |       150 |                100 |               0.6933 |                           0.641  |   0.0523   |      1.082  |
| final    | zero_shot |       500 |                400 |               0.5985 |                           0.6009 |  -0.002439 |      0.9959 |
| final    | zero_shot |       900 |                800 |               0.9142 |                         nan      | nan        |    nan      |
| final    | zero_shot |      1000 |                800 |               0.6679 |                         nan      | nan        |    nan      |

## Cost

Inference 0.007s per case vs CFD 60.0s (x8425); fine-tuning adds 0.5s.
