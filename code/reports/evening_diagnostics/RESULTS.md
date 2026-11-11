# Evening and high-price diagnostics

No model trained, refitted, tuned or improved. All five original unified and buffer-only models diagnosed. 2024/2025 DA and RT covered; 2026 DA replay used for price diagnostics only. 2026 power diagnostics use only240 matched hours from September21-30; October generation actuals are absent in the preserved workbook.2026 actual load is reconstructed from the eight preserved actual regional loads. The full720-hour price diagnosis is kept separate. Official forecast benchmark remains deferred.

## 1. Hour and month
2025 hourly errors from16:00 through22:59. Bias is prediction minus actual; negative is underprediction.

| target_name | model | scheme | hour_start | n | mae | bias | underprediction_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DA | physical_LSTM | buffer_global | 16 | 333 | 9.109 | -6.713 | 0.760 |
| DA | physical_LSTM | buffer_global | 17 | 333 | 12.582 | -7.782 | 0.724 |
| DA | physical_LSTM | buffer_global | 18 | 333 | 20.177 | -10.347 | 0.724 |
| DA | physical_LSTM | buffer_global | 19 | 333 | 26.821 | -15.280 | 0.694 |
| DA | physical_LSTM | buffer_global | 20 | 333 | 25.429 | -17.490 | 0.763 |
| DA | physical_LSTM | buffer_global | 21 | 333 | 19.092 | -15.726 | 0.832 |
| DA | physical_LSTM | buffer_global | 22 | 333 | 12.614 | -11.207 | 0.886 |
| DA | physical_ols_asinh | global | 16 | 333 | 8.806 | -1.405 | 0.616 |
| DA | physical_ols_asinh | global | 17 | 333 | 12.923 | 2.884 | 0.447 |
| DA | physical_ols_asinh | global | 18 | 333 | 18.970 | 4.377 | 0.444 |
| DA | physical_ols_asinh | global | 19 | 333 | 40.221 | 16.179 | 0.474 |
| DA | physical_ols_asinh | global | 20 | 333 | 31.830 | 9.437 | 0.465 |
| DA | physical_ols_asinh | global | 21 | 333 | 14.830 | -3.838 | 0.592 |
| DA | physical_ols_asinh | global | 22 | 333 | 10.105 | -6.990 | 0.796 |
| RT | physical_MLP | buffer_global | 16 | 333 | 12.446 | -8.093 | 0.679 |
| RT | physical_MLP | buffer_global | 17 | 333 | 16.270 | -10.829 | 0.643 |
| RT | physical_MLP | buffer_global | 18 | 333 | 22.480 | -17.059 | 0.694 |
| RT | physical_MLP | buffer_global | 19 | 333 | 32.085 | -25.191 | 0.733 |
| RT | physical_MLP | buffer_global | 20 | 333 | 28.641 | -23.957 | 0.784 |
| RT | physical_MLP | buffer_global | 21 | 333 | 25.882 | -24.491 | 0.850 |
| RT | physical_MLP | buffer_global | 22 | 333 | 15.351 | -14.244 | 0.823 |
| RT | physical_ols_asinh | global | 16 | 333 | 12.916 | -7.488 | 0.670 |
| RT | physical_ols_asinh | global | 17 | 333 | 16.729 | -7.625 | 0.610 |
| RT | physical_ols_asinh | global | 18 | 333 | 20.882 | -11.403 | 0.613 |
| RT | physical_ols_asinh | global | 19 | 333 | 32.681 | -11.033 | 0.523 |
| RT | physical_ols_asinh | global | 20 | 333 | 28.370 | -8.639 | 0.517 |
| RT | physical_ols_asinh | global | 21 | 333 | 22.516 | -15.402 | 0.652 |
| RT | physical_ols_asinh | global | 22 | 333 | 12.829 | -9.257 | 0.676 |

2025 OLS16:00-22:59 accounts for49.8% of DA absolute error and45.7% of RT absolute error while containing29.2% of evaluated hours. The worst hourly MAE for the representative models is19:00-19:59, before the old20:00-21:59 window. DA OLS has positive mean bias at17-20, so late-day error is not universally underprediction.

For19:00-21:59, negative monthly mean bias appears in5/11 months for DA OLS,10/11 for DA LSTM+buffer,9/11 for RT OLS and11/11 for RT MLP+buffer. DA LSTM+buffer20:00-21:59 bias changes from+47.31 in2024 to-16.61 in2025. Do not assume a time-invariant downward bias. Full month/hour output: by_month_hour.csv.

## 2. Forecast-time regimes

| year | n_train | high_load_mw | low_buffer_gw | fast_net_ramp_gw | fast_solar_drop_gw |
| --- | --- | --- | --- | --- | --- |
| 2024 | 6601 | 59765.258 | 17.990 | 6.937 | 4.510 |
| 2025 | 14641 | 59307.021 | 19.008 | 6.839 | 5.368 |
| 2026 | 22633 | 59890.759 | 19.001 | 7.263 | 6.473 |

Low buffer means <= training Q25 (19.008GW in2025), a relative planning-capacity state, not actual operating reserve. High load uses training Q75. Fast ramp/drop uses Q75 of positive training3-hour changes;2025 thresholds are6.839GW net-load increase and5.368GW solar decline. Changes use the same forecast issue curve and consecutive UTC hours. Initial hours or missing gaps remain missing. Absolute buffer<5GW is separately retained from the previous experiment. No gate uses realized future load or price.

| target_name | scenario | n | actual_mean | mae | bias | underprediction_rate |
| --- | --- | --- | --- | --- | --- | --- |
| DA | high_load_roomy | 1127 | 28.461 | 8.697 | -7.220 | 0.865 |
| RT | high_load_roomy | 1127 | 28.393 | 11.992 | -10.136 | 0.800 |
| DA | high_load_low_buffer | 1103 | 60.617 | 29.738 | 9.194 | 0.519 |
| RT | high_load_low_buffer | 1103 | 53.617 | 25.068 | -8.339 | 0.589 |
| DA | normal_load_low_buffer | 899 | 49.382 | 13.864 | -9.243 | 0.714 |
| RT | normal_load_low_buffer | 899 | 52.492 | 23.288 | -17.818 | 0.641 |
| DA | normal_load_roomy | 4863 | 24.916 | 7.616 | -4.717 | 0.759 |
| RT | normal_load_roomy | 4863 | 23.953 | 9.233 | -6.162 | 0.672 |
| DA | fast_ramp_low_buffer | 765 | 63.788 | 33.449 | 11.016 | 0.535 |
| RT | fast_ramp_low_buffer | 765 | 61.147 | 29.578 | -12.554 | 0.616 |
| DA | buffer_below_5 | 148 | 109.035 | 108.060 | 76.996 | 0.257 |
| RT | buffer_below_5 | 148 | 96.946 | 59.097 | 4.822 | 0.399 |

High load with roomy relative buffer is much easier than high load with low buffer. Normal-load/low-buffer hours also have high prices and large RT errors. Ramp+low-buffer hours are difficult. These groups differ in season, hour, weather and other factors; associations do not establish causality. The absolute<5GW group has substantial DA OLS overprediction, so blindly raising all tight-buffer forecasts would be inappropriate. Scenario groups overlap except the four load-by-buffer cells.

## 3. High-price hours and contiguous episodes
Prices>100 and>200 are retrospective labels only, never forecast routing variables.

| target_name | scheme | model | scenario | n | actual_mean | prediction_mean | mae | bias | underprediction_rate | absolute_error_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DA | buffer_global | physical_LSTM | price_above_100 | 149 | 163.333 | 79.134 | 91.936 | -84.199 | 0.893 | 0.158 |
| DA | global | physical_ols_asinh | price_above_100 | 149 | 163.333 | 136.888 | 91.912 | -26.445 | 0.758 | 0.149 |
| RT | buffer_global | physical_MLP | price_above_100 | 223 | 161.774 | 41.493 | 121.747 | -120.280 | 0.991 | 0.238 |
| RT | global | physical_ols_asinh | price_above_100 | 223 | 161.774 | 56.964 | 114.093 | -104.809 | 0.933 | 0.238 |
| DA | buffer_global | physical_LSTM | price_above_200 | 26 | 341.602 | 97.718 | 243.883 | -243.883 | 1.000 | 0.073 |
| DA | global | physical_ols_asinh | price_above_200 | 26 | 341.602 | 276.512 | 229.267 | -65.089 | 0.808 | 0.065 |
| RT | buffer_global | physical_MLP | price_above_200 | 31 | 376.209 | 46.759 | 329.450 | -329.450 | 1.000 | 0.090 |
| RT | global | physical_ols_asinh | price_above_200 | 31 | 376.209 | 73.269 | 318.902 | -302.940 | 0.935 | 0.092 |

RT OLS underpredicts93.3% of>$100 hours and93.5% of>$200 hours in2025. Buffered MLP underpredicts every>$200 hour. DA has more model-dependent behavior. Conditional upper-tail underprediction alone is not proof of unconditional bias or tradable predictability, particularly for median/MAE objectives.>$200 samples are only26 DA hours and31 RT hours in2025.

Events are contiguous hourly runs of actual price>$100, split at missing UTC hours. Their ranking uses actual peak price, not forecast errors.

| event_id | target_name | year | start_central | end_central | hours | peak_price | mean_price | mean_forecast_buffer_gw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DA_2024_2316 | DA | 2024 | 2024-05-08 16:00:00-05:00 | 2024-05-08 21:00:00-05:00 | 6 | 2224.740 | 1026.010 | 13.138 |
| DA_2024_2726 | DA | 2024 | 2024-05-26 18:00:00-05:00 | 2024-05-26 21:00:00-05:00 | 4 | 1522.070 | 767.703 | 3.013 |
| DA_2025_452 | DA | 2025 | 2025-02-20 00:00:00-06:00 | 2025-02-20 09:00:00-06:00 | 10 | 913.720 | 305.097 | 10.113 |
| DA_2025_2545 | DA | 2025 | 2025-05-20 18:00:00-05:00 | 2025-05-20 21:00:00-05:00 | 4 | 538.070 | 349.575 | 4.403 |
| DA_2026_396 | DA | 2026 | 2026-10-07 18:00:00-05:00 | 2026-10-07 21:00:00-05:00 | 4 | 170.410 | 164.670 | -3.660 |
| DA_2026_416 | DA | 2026 | 2026-10-08 18:00:00-05:00 | 2026-10-08 21:00:00-05:00 | 4 | 152.280 | 149.858 | -1.535 |
| RT_2024_2315 | RT | 2024 | 2024-05-08 15:00:00-05:00 | 2024-05-08 21:00:00-05:00 | 7 | 3052.648 | 1146.409 | 14.217 |
| RT_2024_4779 | RT | 2024 | 2024-08-20 19:00:00-05:00 | 2024-08-20 20:00:00-05:00 | 2 | 3048.163 | 2368.845 | -3.567 |
| RT_2025_2423 | RT | 2025 | 2025-05-16 16:00:00-05:00 | 2025-05-16 21:00:00-05:00 | 6 | 1673.438 | 476.123 | 0.259 |
| RT_2025_1503 | RT | 2025 | 2025-04-07 01:00:00-05:00 | 2025-04-07 07:00:00-05:00 | 7 | 1551.888 | 367.798 | 10.057 |

Representative examples (local start hour):2024 May8 DA19:00 actual$2224.74 versus original OLS$52.07 despite net-load forecast error only-1.140GW;2025 May16 RT19:00 actual$1673.44 versus OLS$198.43 despite net-load OVERprediction+4.639GW;2025 Feb20 DA07:00 actual$913.72 versus OLS$259.55 with net-load UNDERprediction-5.840GW. Cold morning spikes and evening spikes need separate interpretations. No event is claimed to prove a plant-efficiency mechanism.

## 4. Upstream power versus downstream mapping

| target_name | year | scheme | model | scenario | n | load_mae_gw | load_bias_gw | wind_mae_gw | wind_bias_gw | solar_mae_gw | solar_bias_gw | net_load_mae_gw | net_load_bias_gw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DA | 2025 | global | physical_ols_asinh | all | 7992 | 1.795 | -1.022 | 2.526 | -0.263 | 1.487 | -0.943 | 3.377 | 0.184 |
| DA | 2025 | global | physical_ols_asinh | 20:00-21:59 | 666 | 2.068 | -1.509 | 2.971 | -0.792 | 0.036 | 0.023 | 3.277 | -0.740 |
| DA | 2025 | global | physical_ols_asinh | price_above_200 | 26 | 3.081 | -1.358 | 2.037 | 0.182 | 0.604 | -0.000 | 3.100 | -1.539 |
| RT | 2025 | global | physical_ols_asinh | all | 7992 | 1.795 | -1.022 | 2.526 | -0.263 | 1.487 | -0.943 | 3.377 | 0.184 |
| RT | 2025 | global | physical_ols_asinh | 20:00-21:59 | 666 | 2.068 | -1.509 | 2.971 | -0.792 | 0.036 | 0.023 | 3.277 | -0.740 |
| RT | 2025 | global | physical_ols_asinh | price_above_200 | 31 | 4.296 | -1.609 | 2.957 | 2.648 | 0.141 | 0.028 | 5.840 | -4.285 |

In2025 evening hours, load bias=-1.509GW, wind bias=-0.792GW and solar bias=+0.023GW; net-load bias=-0.740GW. Wind MAE2.971GW is larger than load2.068GW; solar MAE only0.036GW at20:00-21:59 because production is mostly near zero then. This does not rule out the earlier solar-exit mechanism. During2025 RT>$200 hours, mean net-load error=-4.285GW, combining load underprediction-1.609GW and wind overprediction+2.648GW.

Frozen-weight sensitivity experiment: substitute actual load, wind, solar separately and jointly, recompute net load/buffer and design interactions, then run existing models without fitting. All baseline inference was checked against saved forecasts. The original period/scenario membership is retained. Actual future power is explicitly infeasible information; these are diagnostics, not forecast scores, performance bounds or causal contribution estimates. The input distribution changes, and forecast weather/other omitted conditions remain unchanged.

| target_name | model | scheme | actual_load | actual_solar | actual_wind | all_actual_power | original |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DA | physical_LSTM | buffer_global | 21.228 | 22.198 | 22.241 | 21.163 | 22.260 |
| DA | physical_ols_asinh | global | 27.525 | 23.666 | 21.478 | 24.655 | 23.330 |
| RT | physical_MLP | buffer_global | 26.936 | 27.232 | 26.251 | 25.442 | 27.261 |
| RT | physical_ols_asinh | global | 26.417 | 25.505 | 23.093 | 23.161 | 25.443 |

For2025 evening hours, replacing wind alone helps each representative model; replacing solar alone changes little. Replacing all power lowers buffered DA LSTM MAE22.260->21.163 and RT MLP27.261->25.442, but worsens DA OLS23.330->24.655. Thus perfect MW alone does not fix the price problem. In RT>$200 hours, original OLS MAE318.902->300.398 and buffered MLP329.450->324.628 under joint actual-power substitution; large errors remain.

Even with actual net-load error within1GW,139 evening hours in2025 remain: buffered DA LSTM bias-16.886 and MAE19.143; buffered RT MLP bias-14.910 and MAE17.400. This points to limitations beyond net-load accuracy, but cannot identify outages, transmission constraints, marginal plant efficiency or prices of reserves as the cause.

| target_name | year | scheme | model | netload_error_group | period | n | mae | rmse | bias | underprediction_rate | actual_mean | prediction_mean | absolute_error_sum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DA | 2025 | buffer_global | physical_LSTM | netload_within_1gw | 20:00-21:59 | 139 | 19.143 | 35.440 | -16.886 | 0.856 | 55.419 | 38.533 | 2660.931 |
| DA | 2025 | global | physical_ols_asinh | netload_within_1gw | 20:00-21:59 | 139 | 23.845 | 60.751 | 4.138 | 0.482 | 55.419 | 59.556 | 3314.403 |
| RT | 2025 | buffer_global | physical_MLP | netload_within_1gw | 20:00-21:59 | 139 | 17.400 | 27.769 | -14.910 | 0.820 | 43.721 | 28.810 | 2418.594 |
| RT | 2025 | global | physical_ols_asinh | netload_within_1gw | 20:00-21:59 | 139 | 17.976 | 31.542 | -0.996 | 0.504 | 43.721 | 42.724 | 2498.716 |

## Conclusions
The evening focus should include19:00 as well as20-21. High load alone is an incomplete tightness classification. Upstream load/wind errors contribute, particularly in some RT spikes, but the current price mapping and missing supply/market information also matter. Neither a universal upward bias correction nor a plant-efficiency explanation is established. No model changes are made in this diagnostic stage.


## Supplementary 2026 actual-power coverage

 year  hours  complete_power_actuals
 2023   6601                    6601
 2024   8040                    8040
 2025   7992                    7992
 2026    720                     240

substitution                                                    actual_load  actual_solar  actual_wind  all_actual_power  original
target_name scheme        model                period      n                                                                      
DA          buffer_global physical_LSTM        20:00-21:59 20       15.6004       19.5005      19.1947           18.3417   18.3699
                                               all         240       6.2859        6.4724       7.0191            6.6345    6.6918
                          physical_MLP         20:00-21:59 20       15.3968       17.4527      17.5740           16.2844   17.4242
                                               all         240       7.3553        7.5003       7.3493            6.8490    7.7201
                          physical_lightgbm    20:00-21:59 20       22.7502       24.9112      13.8411           13.4144   24.5778
                                               all         240       8.2096        8.5825       7.6479            6.8448    8.9021
                          physical_ols_asinh   20:00-21:59 20       94.4537       80.7698      48.5091           61.8694   80.8060
                                               all         240      28.3321       28.3747      18.9442           21.2419   26.8686
                          physical_ridge_asinh 20:00-21:59 20       93.7595       79.9050      47.8298           61.3765   79.9413
                                               all         240      28.1291       28.1773      18.7736           21.0767   26.6560
            global        physical_LSTM        20:00-21:59 20       15.9295       14.8279      14.0307           12.7659   15.5898
                                               all         240       7.1864        6.8921       7.1802            6.6890    7.2566
                          physical_MLP         20:00-21:59 20       49.2368       39.4415      32.4852           42.3999   39.4325
                                               all         240      13.8374       12.1164      11.8517           12.6213   12.5584
                          physical_lightgbm    20:00-21:59 20       22.7629       25.3334      14.6261           13.6629   25.1052
                                               all         240       8.4213        8.8498       7.6332            6.6775    9.0908
                          physical_ols_asinh   20:00-21:59 20      130.4415      104.1946      58.4382           83.3964  104.2527
                                               all         240      37.9802       37.7449      23.1516           27.1909   34.9961
                          physical_ridge_asinh 20:00-21:59 20      129.2547      103.2007      57.6381           82.4641  103.2587
                                               all         240      37.6266       37.4134      22.8967           26.9140   34.6741

These240 hours cover only10 days and20 evening hours. They must not be compared to the full720-hour replay as a feature-only effect. All substitutions and original predictions in this supplementary table use the same240-hour sample.
