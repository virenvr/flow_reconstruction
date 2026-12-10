# Test evaluation — `20261206-200157_pinn_abl-ntk_s1`

Models: final (`20261206-200157_pinn_abl-ntk_s1`), abl-fourier_s1 (`20261206-201457_pinn_abl-fourier_s1`)
Modes: ['zero_shot']

## By evaluation split

|                                                   |   rel_l2_u |   rel_l2_v |   rel_l2_p |   rel_l2_vel |   rel_l2_mean |   pde_mean |   cont_abs_mean |   cp_err |   cl_err |   cd_err |   inference_time_s |   cfd_time_s |   finetune_time_s |
|:--------------------------------------------------|-----------:|-----------:|-----------:|-------------:|--------------:|-----------:|----------------:|---------:|---------:|---------:|-------------------:|-------------:|------------------:|
| ('abl-fourier_s1', 'zero_shot', 'fit')            |     0.2044 |     0.665  |      1.051 |       0.2112 |        0.6401 |  0.0007969 |         0.02191 |   0.8695 |   0.989  |   0.9739 |             0.3093 |        606   |                 0 |
| ('abl-fourier_s1', 'zero_shot', 'heldout_angles') |     0.2031 |     0.6765 |      1.065 |       0.2091 |        0.6481 |  0.0007503 |         0.0212  |   0.8564 |   0.9951 |   0.9759 |             0.2924 |        430.5 |                 0 |
| ('abl-fourier_s1', 'zero_shot', 'test_extrap')    |     0.2073 |     0.6932 |      1.033 |       0.2133 |        0.6445 |  0.0008111 |         0.02333 |   0.8773 |   1.001  |   0.995  |             0.3031 |       1445   |                 0 |
| ('abl-fourier_s1', 'zero_shot', 'test_unseen')    |     0.2079 |     0.6798 |      1.052 |       0.2142 |        0.6466 |  0.0007235 |         0.02182 |   0.8643 |   0.9972 |   0.9811 |             0.3048 |        725.7 |                 0 |
| ('final', 'zero_shot', 'fit')                     |     0.264  |     0.6189 |      1.004 |       0.2682 |        0.6289 |  0.01847   |         0.0798  |   1.035  |   0.9869 |   0.902  |             0.2746 |        606   |                 0 |
| ('final', 'zero_shot', 'heldout_angles')          |     0.2639 |     0.5855 |      1.002 |       0.2671 |        0.6173 |  0.01842   |         0.07936 |   1.038  |   0.9931 |   0.9046 |             0.2825 |        430.5 |                 0 |
| ('final', 'zero_shot', 'test_extrap')             |     0.269  |     0.6093 |      1.004 |       0.2724 |        0.6274 |  0.01791   |         0.07861 |   1.055  |   0.9971 |   0.9506 |             0.2861 |       1445   |                 0 |
| ('final', 'zero_shot', 'test_unseen')             |     0.2662 |     0.6082 |      1.004 |       0.2697 |        0.6262 |  0.01798   |         0.07874 |   1.037  |   0.9948 |   0.9196 |             0.2874 |        725.7 |                 0 |

## By Re

|                                                          |   rel_l2_vel |   rel_l2_p |   rel_l2_mean |
|:---------------------------------------------------------|-------------:|-----------:|--------------:|
| ('abl-fourier_s1', 'zero_shot', 'fit', 100.0)            |       0.1979 |      1.059 |        0.6323 |
| ('abl-fourier_s1', 'zero_shot', 'fit', 200.0)            |       0.2068 |      1.059 |        0.6295 |
| ('abl-fourier_s1', 'zero_shot', 'fit', 400.0)            |       0.2173 |      1.053 |        0.6594 |
| ('abl-fourier_s1', 'zero_shot', 'fit', 600.0)            |       0.2219 |      1.05  |        0.6495 |
| ('abl-fourier_s1', 'zero_shot', 'fit', 800.0)            |       0.2165 |      1.029 |        0.6316 |
| ('abl-fourier_s1', 'zero_shot', 'heldout_angles', 100.0) |       0.193  |      1.067 |        0.6401 |
| ('abl-fourier_s1', 'zero_shot', 'heldout_angles', 200.0) |       0.2081 |      1.069 |        0.6491 |
| ('abl-fourier_s1', 'zero_shot', 'heldout_angles', 400.0) |       0.2158 |      1.07  |        0.6536 |
| ('abl-fourier_s1', 'zero_shot', 'heldout_angles', 600.0) |       0.2153 |      1.065 |        0.6515 |
| ('abl-fourier_s1', 'zero_shot', 'heldout_angles', 800.0) |       0.2134 |      1.053 |        0.646  |
| ('abl-fourier_s1', 'zero_shot', 'test_extrap', 1000.0)   |       0.2133 |      1.033 |        0.6445 |
| ('abl-fourier_s1', 'zero_shot', 'test_unseen', 150.0)    |       0.2038 |      1.061 |        0.6401 |
| ('abl-fourier_s1', 'zero_shot', 'test_unseen', 350.0)    |       0.2172 |      1.061 |        0.6491 |
| ('abl-fourier_s1', 'zero_shot', 'test_unseen', 500.0)    |       0.2182 |      1.055 |        0.6498 |
| ('abl-fourier_s1', 'zero_shot', 'test_unseen', 700.0)    |       0.217  |      1.046 |        0.6483 |
| ('abl-fourier_s1', 'zero_shot', 'test_unseen', 900.0)    |       0.2145 |      1.037 |        0.6458 |
| ('final', 'zero_shot', 'fit', 100.0)                     |       0.2633 |      1.002 |        0.6358 |
| ('final', 'zero_shot', 'fit', 200.0)                     |       0.2655 |      1.004 |        0.617  |
| ('final', 'zero_shot', 'fit', 400.0)                     |       0.2708 |      1.005 |        0.6408 |
| ('final', 'zero_shot', 'fit', 600.0)                     |       0.2697 |      1.004 |        0.6245 |
| ('final', 'zero_shot', 'fit', 800.0)                     |       0.2734 |      1.004 |        0.6241 |
| ('final', 'zero_shot', 'heldout_angles', 100.0)          |       0.2595 |      1.002 |        0.6316 |
| ('final', 'zero_shot', 'heldout_angles', 200.0)          |       0.2651 |      1.002 |        0.6222 |
| ('final', 'zero_shot', 'heldout_angles', 400.0)          |       0.2694 |      1.003 |        0.6145 |
| ('final', 'zero_shot', 'heldout_angles', 600.0)          |       0.271  |      1.003 |        0.6106 |
| ('final', 'zero_shot', 'heldout_angles', 800.0)          |       0.2705 |      1.003 |        0.6076 |
| ('final', 'zero_shot', 'test_extrap', 1000.0)            |       0.2724 |      1.004 |        0.6274 |
| ('final', 'zero_shot', 'test_unseen', 150.0)             |       0.2645 |      1.003 |        0.6311 |
| ('final', 'zero_shot', 'test_unseen', 350.0)             |       0.2704 |      1.004 |        0.6253 |
| ('final', 'zero_shot', 'test_unseen', 500.0)             |       0.2708 |      1.004 |        0.624  |
| ('final', 'zero_shot', 'test_unseen', 700.0)             |       0.2711 |      1.004 |        0.6242 |
| ('final', 'zero_shot', 'test_unseen', 900.0)             |       0.2719 |      1.004 |        0.6261 |

## By AoA bin

|                                                |   rel_l2_vel |   rel_l2_p |   rel_l2_mean |
|:-----------------------------------------------|-------------:|-----------:|--------------:|
| ('abl-fourier_s1', 'zero_shot', 'high (8-12)') |       0.2188 |      1.043 |        0.574  |
| ('abl-fourier_s1', 'zero_shot', 'low (0-6)')   |       0.2075 |      1.072 |        0.7042 |
| ('abl-fourier_s1', 'zero_shot', 'neg (<0)')    |       0.2098 |      1.029 |        0.6539 |
| ('final', 'zero_shot', 'high (8-12)')          |       0.2693 |      1     |        0.5669 |
| ('final', 'zero_shot', 'low (0-6)')            |       0.2677 |      1.004 |        0.6563 |
| ('final', 'zero_shot', 'neg (<0)')             |       0.2724 |      1.01  |        0.6676 |

## Test airfoils by thickness

|                                                                          |   rel_l2_mean |
|:-------------------------------------------------------------------------|--------------:|
| ('abl-fourier_s1', 'zero_shot', Interval(0.0621, 0.087, closed='right')) |        0.661  |
| ('abl-fourier_s1', 'zero_shot', Interval(0.087, 0.114, closed='right'))  |        0.651  |
| ('abl-fourier_s1', 'zero_shot', Interval(0.114, 0.148, closed='right'))  |        0.6422 |
| ('abl-fourier_s1', 'zero_shot', Interval(0.148, 0.177, closed='right'))  |        0.6309 |
| ('final', 'zero_shot', Interval(0.0621, 0.087, closed='right'))          |        0.6218 |
| ('final', 'zero_shot', Interval(0.087, 0.114, closed='right'))           |        0.6216 |
| ('final', 'zero_shot', Interval(0.114, 0.148, closed='right'))           |        0.6291 |
| ('final', 'zero_shot', Interval(0.148, 0.177, closed='right'))           |        0.6329 |

## Test airfoils by camber

|                                                                                          |   rel_l2_mean |
|:-----------------------------------------------------------------------------------------|--------------:|
| ('abl-fourier_s1', 'zero_shot', Interval(0.0057799999999999995, 0.0182, closed='right')) |        0.6425 |
| ('abl-fourier_s1', 'zero_shot', Interval(0.0182, 0.0281, closed='right'))                |        0.6389 |
| ('abl-fourier_s1', 'zero_shot', Interval(0.0281, 0.0414, closed='right'))                |        0.6485 |
| ('abl-fourier_s1', 'zero_shot', Interval(0.0414, 0.0591, closed='right'))                |        0.6552 |
| ('final', 'zero_shot', Interval(0.0057799999999999995, 0.0182, closed='right'))          |        0.6159 |
| ('final', 'zero_shot', Interval(0.0182, 0.0281, closed='right'))                         |        0.6268 |
| ('final', 'zero_shot', Interval(0.0281, 0.0414, closed='right'))                         |        0.628  |
| ('final', 'zero_shot', Interval(0.0414, 0.0591, closed='right'))                         |        0.6347 |

## New shape vs new Re

| model          | mode      |   test_re |   nearest_train_re |   test_airfoil_error |   train_airfoil_error_nearest_re |        gap |   gap_ratio |
|:---------------|:----------|----------:|-------------------:|---------------------:|---------------------------------:|-----------:|------------:|
| abl-fourier_s1 | zero_shot |       150 |                100 |               0.6401 |                           0.6323 |  0.007781  |      1.012  |
| abl-fourier_s1 | zero_shot |       350 |                400 |               0.6491 |                           0.6594 | -0.01031   |      0.9844 |
| abl-fourier_s1 | zero_shot |       500 |                400 |               0.6498 |                           0.6594 | -0.009572  |      0.9855 |
| abl-fourier_s1 | zero_shot |       700 |                600 |               0.6483 |                           0.6495 | -0.001257  |      0.9981 |
| abl-fourier_s1 | zero_shot |       900 |                800 |               0.6458 |                           0.6316 |  0.01425   |      1.023  |
| abl-fourier_s1 | zero_shot |      1000 |                800 |               0.6445 |                           0.6316 |  0.01295   |      1.021  |
| final          | zero_shot |       150 |                100 |               0.6311 |                           0.6358 | -0.004734  |      0.9926 |
| final          | zero_shot |       350 |                400 |               0.6253 |                           0.6408 | -0.01551   |      0.9758 |
| final          | zero_shot |       500 |                400 |               0.624  |                           0.6408 | -0.01686   |      0.9737 |
| final          | zero_shot |       700 |                600 |               0.6242 |                           0.6245 | -0.0002369 |      0.9996 |
| final          | zero_shot |       900 |                800 |               0.6261 |                           0.6241 |  0.001977  |      1.003  |
| final          | zero_shot |      1000 |                800 |               0.6274 |                           0.6241 |  0.00329   |      1.005  |

## Cost

Inference 0.293s per case vs CFD 692.2s (x2364); fine-tuning adds 0.0s.
