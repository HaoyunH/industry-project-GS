# DA / RT: evening errors, supply buffer and load regimes

Historical research comparison; USD/MWh. Existing own wind/solar forecasts are retained for matched comparison. These are not official STWPF/STPPF-vintage scores or a fresh blind test. DA and RT are both forecast; RT excludes gas by default. No storage predictors were added. Original Week 2 baseline outputs and presentation are unchanged.

## 1. Diagnosis
Evening means 20:00-21:59 America/Chicago (HE21/22), not HE20. Baseline evening errors are about twice other hours. Bias is prediction minus actual; DA OLS evening bias is positive, so underprediction is not universal. Prices above $200 account for 6.47% of DA OLS absolute error and 9.24% of RT OLS absolute error in 2025. Extreme spikes are important but do not explain most total absolute error.

## 2. Supply buffer
37 public MORA reports downloaded, zero parse failures. Monthly planning proxy = thermal + hydro - expected thermal outages + forecast wind + forecast solar - forecast load. Storage and imports are excluded. This is not installed nameplate capacity or actual hourly operating reserve. Features: buffer GW, buffer fraction, and shortfall below 5 GW.

Availability is the later of the report/archive posted date plus two local days and HTTP Last-Modified; a later correction cannot be selected before its availability. Original historical object revisions are not fully certified, so availability remains a research assumption. Sources: https://www.ercot.com/gridinfo/resource/2024 and https://www.ercot.com/news/release/2023-10-02-ercot-introduces-new .

Coverage on model rows: 2023 744/6601; 2024 8040/8040; 2025 7992/7992; 2026 DA replay 720/720. Capacity experiments restrict all variants to the same covered training rows: 8784 for 2025 and 16776 for 2026. They must not be compared directly to full-history baselines as a feature-only effect. No capacity fit for 2024: only 744 prior covered hours.

## 3. Models
Fixed high-load gate: forecast system load >= training-only 75th percentile. Never use realized future load or price for routing. Separate experts retain the original estimators and losses: OLS/Ridge on asinh(price/20); LightGBM quantile 0.5; neural masked MAE. Full native 23/24/25-hour day sequences are retained for LSTM. Each expert gets the original update budget, so splitting roughly doubles fitting cost. No threshold or parameter tuning on 2025/2026.

Full original-sample 2025 comparison:

| target_name | model | mae_before | mae_after | mae_improvement |
| --- | --- | --- | --- | --- |
| DA | physical_LSTM | 14.9071 | 13.1556 | 1.7515 |
| DA | physical_MLP | 11.5251 | 41.4203 | -29.8952 |
| DA | physical_lightgbm | 13.7453 | 14.6473 | -0.9019 |
| DA | physical_ols_asinh | 11.5246 | 16.8330 | -5.3083 |
| DA | physical_ridge_asinh | 11.5508 | 16.0434 | -4.4925 |
| RT | physical_LSTM | 14.0480 | 14.9007 | -0.8527 |
| RT | physical_MLP | 15.9297 | 16.0156 | -0.0859 |
| RT | physical_lightgbm | 14.2145 | 14.1798 | 0.0347 |
| RT | physical_ols_asinh | 13.3887 | 15.8800 | -2.4913 |
| RT | physical_ridge_asinh | 13.4929 | 15.8823 | -2.3894 |

## 4. Matched supply-buffer comparison
2025 MAE; every column uses the same restricted training and evaluation rows.

| target_name | model | buffer_global | buffer_split | global | split |
| --- | --- | --- | --- | --- | --- |
| DA | physical_LSTM | 12.1447 | 11.7366 | 13.3762 | 12.8552 |
| DA | physical_MLP | 13.3668 | 15.6565 | 10.1910 | 20.1291 |
| DA | physical_lightgbm | 10.1327 | 10.2522 | 9.8278 | 10.4711 |
| DA | physical_ols_asinh | 11.9217 | 12.7458 | 11.0392 | 11.5896 |
| DA | physical_ridge_asinh | 11.7133 | 12.7561 | 10.5594 | 11.4396 |
| RT | physical_LSTM | 14.1964 | 15.0629 | 13.7269 | 14.4547 |
| RT | physical_MLP | 13.9186 | 14.1961 | 13.9324 | 14.0139 |
| RT | physical_lightgbm | 13.8624 | 13.6915 | 14.0565 | 13.8391 |
| RT | physical_ols_asinh | 12.8037 | 13.2026 | 12.3302 | 12.6213 |
| RT | physical_ridge_asinh | 12.6542 | 12.8118 | 12.2753 | 12.4536 |

All years, RMSE, bias and paired seven-day block-bootstrap 95% intervals (1000 draws; improvement positive is better):

| target_name | year | cohort | model | scheme | n | mae_before | mae_after | mae_improvement | rmse_before | rmse_after | bias_before | bias_after | bootstrap_improvement_low | bootstrap_improvement_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DA | 2024 | full | physical_LSTM | split | 8040 | 17.7968 | 23.0954 | -5.2987 | 74.4600 | 88.7970 | 8.4516 | 11.9574 | -9.0251 | -1.8529 |
| DA | 2024 | full | physical_MLP | split | 8040 | 18.8315 | 23.2848 | -4.4532 | 84.2013 | 114.4593 | 7.3152 | 10.3892 | -7.7869 | -1.9124 |
| DA | 2024 | full | physical_lightgbm | split | 8040 | 16.2217 | 17.5312 | -1.3095 | 59.7625 | 68.5622 | 6.1069 | 7.7387 | -3.8996 | 0.8316 |
| DA | 2024 | full | physical_ols_asinh | split | 8040 | 17.6396 | 6.05e+12 | -6.05e+12 | 80.2665 | 2.216e+14 | -4.8513 | -6.05e+12 | -1.815e+13 | 1.9163 |
| DA | 2024 | full | physical_ridge_asinh | split | 8040 | 17.3556 | 18.1316 | -0.7760 | 81.6705 | 112.2825 | -3.8163 | 3.5809 | -4.3744 | 1.6185 |
| DA | 2025 | capacity_overlap | physical_LSTM | buffer_global | 7992 | 13.3762 | 12.1447 | 1.2315 | 26.0106 | 27.6940 | -11.2167 | -7.0652 | 0.3675 | 2.0470 |
| DA | 2025 | capacity_overlap | physical_LSTM | buffer_split | 7992 | 13.3762 | 11.7366 | 1.6396 | 26.0106 | 25.9561 | -11.2167 | -6.4655 | 0.7668 | 2.5086 |
| DA | 2025 | capacity_overlap | physical_LSTM | split | 7992 | 13.3762 | 12.8552 | 0.5210 | 26.0106 | 26.1226 | -11.2167 | -10.6746 | -0.0173 | 1.0217 |
| DA | 2025 | capacity_overlap | physical_MLP | buffer_global | 7992 | 10.1910 | 13.3668 | -3.1758 | 22.9446 | 30.3770 | -6.0968 | -7.8163 | -4.4518 | -2.0433 |
| DA | 2025 | capacity_overlap | physical_MLP | buffer_split | 7992 | 10.1910 | 15.6565 | -5.4655 | 22.9446 | 48.7852 | -6.0968 | -3.3947 | -8.9705 | -2.9572 |
| DA | 2025 | capacity_overlap | physical_MLP | split | 7992 | 10.1910 | 20.1291 | -9.9381 | 22.9446 | 88.8161 | -6.0968 | 3.2296 | -24.5023 | -2.1048 |
| DA | 2025 | capacity_overlap | physical_lightgbm | buffer_global | 7992 | 9.8278 | 10.1327 | -0.3048 | 24.3345 | 24.0931 | -7.7276 | -7.6859 | -0.5859 | -0.0153 |
| DA | 2025 | capacity_overlap | physical_lightgbm | buffer_split | 7992 | 9.8278 | 10.2522 | -0.4244 | 24.3345 | 24.4632 | -7.7276 | -8.0161 | -0.7217 | -0.1332 |
| DA | 2025 | capacity_overlap | physical_lightgbm | split | 7992 | 9.8278 | 10.4711 | -0.6433 | 24.3345 | 25.2616 | -7.7276 | -8.7029 | -0.8979 | -0.4173 |
| DA | 2025 | capacity_overlap | physical_ols_asinh | buffer_global | 7992 | 11.0392 | 11.9217 | -0.8825 | 24.7772 | 40.1995 | -6.5536 | -3.0056 | -2.5514 | 0.5142 |
| DA | 2025 | capacity_overlap | physical_ols_asinh | buffer_split | 7992 | 11.0392 | 12.7458 | -1.7066 | 24.7772 | 46.9133 | -6.5536 | -4.8958 | -3.9126 | 0.0529 |
| DA | 2025 | capacity_overlap | physical_ols_asinh | split | 7992 | 11.0392 | 11.5896 | -0.5504 | 24.7772 | 25.8174 | -6.5536 | -6.5867 | -1.4219 | 0.2081 |
| DA | 2025 | capacity_overlap | physical_ridge_asinh | buffer_global | 7992 | 10.5594 | 11.7133 | -1.1539 | 24.0997 | 40.5930 | -7.0915 | -3.0203 | -2.7900 | 0.2007 |
| DA | 2025 | capacity_overlap | physical_ridge_asinh | buffer_split | 7992 | 10.5594 | 12.7561 | -2.1967 | 24.0997 | 46.5827 | -7.0915 | -5.4875 | -4.1920 | -0.6685 |
| DA | 2025 | capacity_overlap | physical_ridge_asinh | split | 7992 | 10.5594 | 11.4396 | -0.8802 | 24.0997 | 25.3419 | -7.0915 | -8.1356 | -1.6204 | -0.2576 |
| DA | 2025 | full | physical_LSTM | split | 7992 | 14.9071 | 13.1556 | 1.7515 | 27.1904 | 24.0528 | -13.3809 | -6.4485 | 0.6348 | 2.6984 |
| DA | 2025 | full | physical_MLP | split | 7992 | 11.5251 | 41.4203 | -29.8952 | 26.7723 | 309.7787 | -4.7194 | 24.9391 | -83.3846 | -1.2580 |
| DA | 2025 | full | physical_lightgbm | split | 7992 | 13.7453 | 14.6473 | -0.9019 | 29.3239 | 36.7389 | 4.5363 | 1.8870 | -3.0761 | 1.4751 |
| DA | 2025 | full | physical_ols_asinh | split | 7992 | 11.5246 | 16.8330 | -5.3083 | 30.2368 | 46.7235 | -3.6590 | -11.5908 | -10.0161 | -2.6763 |
| DA | 2025 | full | physical_ridge_asinh | split | 7992 | 11.5508 | 16.0434 | -4.4925 | 30.0092 | 41.2771 | -3.8735 | -11.7588 | -8.6623 | -2.1087 |
| DA | 2026 | capacity_overlap | physical_LSTM | buffer_global | 720 | 8.5319 | 8.6566 | -0.1247 | 14.9034 | 15.8200 | -4.1516 | -4.3325 | -0.8539 | 0.5543 |
| DA | 2026 | capacity_overlap | physical_LSTM | buffer_split | 720 | 8.5319 | 8.5008 | 0.0311 | 14.9034 | 14.9909 | -4.1516 | -3.5531 | -0.3274 | 0.4075 |
| DA | 2026 | capacity_overlap | physical_LSTM | split | 720 | 8.5319 | 8.7566 | -0.2247 | 14.9034 | 15.2210 | -4.1516 | -2.8158 | -0.9661 | 0.5076 |
| DA | 2026 | capacity_overlap | physical_MLP | buffer_global | 720 | 9.7255 | 9.0579 | 0.6676 | 15.2161 | 15.6614 | 1.2543 | -0.6965 | -0.0760 | 1.3652 |
| DA | 2026 | capacity_overlap | physical_MLP | buffer_split | 720 | 9.7255 | 9.0760 | 0.6495 | 15.2161 | 15.3308 | 1.2543 | -1.1862 | -0.3099 | 1.6173 |
| DA | 2026 | capacity_overlap | physical_MLP | split | 720 | 9.7255 | 9.2611 | 0.4645 | 15.2161 | 13.6272 | 1.2543 | 2.4188 | -0.2649 | 1.0941 |
| DA | 2026 | capacity_overlap | physical_lightgbm | buffer_global | 720 | 9.3477 | 8.4726 | 0.8751 | 14.9481 | 13.5518 | -6.1988 | -4.9174 | 0.4369 | 1.3715 |
| DA | 2026 | capacity_overlap | physical_lightgbm | buffer_split | 720 | 9.3477 | 8.3743 | 0.9734 | 14.9481 | 13.5005 | -6.1988 | -4.8343 | 0.1553 | 1.8744 |
| DA | 2026 | capacity_overlap | physical_lightgbm | split | 720 | 9.3477 | 9.4617 | -0.1140 | 14.9481 | 14.5952 | -6.1988 | -6.0606 | -0.6400 | 0.3952 |
| DA | 2026 | capacity_overlap | physical_ols_asinh | buffer_global | 720 | 13.6836 | 13.9647 | -0.2810 | 27.9079 | 29.9527 | 5.9462 | 7.1636 | -0.9170 | 0.2970 |
| DA | 2026 | capacity_overlap | physical_ols_asinh | buffer_split | 720 | 13.6836 | 12.1087 | 1.5749 | 27.9079 | 23.0907 | 5.9462 | 2.5308 | -0.9956 | 4.5664 |
| DA | 2026 | capacity_overlap | physical_ols_asinh | split | 720 | 13.6836 | 12.1313 | 1.5524 | 27.9079 | 23.2444 | 5.9462 | 2.6735 | -0.0708 | 3.5907 |
| DA | 2026 | capacity_overlap | physical_ridge_asinh | buffer_global | 720 | 13.5317 | 13.7317 | -0.2000 | 27.6836 | 29.6571 | 5.7374 | 6.9133 | -0.8180 | 0.3810 |
| DA | 2026 | capacity_overlap | physical_ridge_asinh | buffer_split | 720 | 13.5317 | 11.8973 | 1.6344 | 27.6836 | 23.6540 | 5.7374 | 3.0949 | -0.4888 | 4.1842 |
| DA | 2026 | capacity_overlap | physical_ridge_asinh | split | 720 | 13.5317 | 11.9693 | 1.5624 | 27.6836 | 23.2327 | 5.7374 | 2.8138 | 0.0782 | 3.4763 |
| DA | 2026 | full | physical_LSTM | split | 720 | 8.8990 | 9.0379 | -0.1389 | 14.6089 | 15.0345 | -5.0750 | -3.5658 | -0.7433 | 0.3622 |
| DA | 2026 | full | physical_MLP | split | 720 | 10.8160 | 8.8404 | 1.9756 | 18.9016 | 14.3397 | -5.8954 | -3.0496 | 0.6068 | 3.3553 |
| DA | 2026 | full | physical_lightgbm | split | 720 | 9.9346 | 10.1587 | -0.2241 | 15.4370 | 15.8588 | -5.3082 | -5.0220 | -0.9009 | 0.3975 |
| DA | 2026 | full | physical_ols_asinh | split | 720 | 19.7952 | 15.7941 | 4.0011 | 52.5461 | 27.7487 | 5.7013 | -7.4493 | -2.1524 | 11.5471 |
| DA | 2026 | full | physical_ridge_asinh | split | 720 | 19.6645 | 15.7918 | 3.8728 | 52.1459 | 27.2749 | 5.4798 | -7.7528 | -2.3544 | 11.5630 |
| RT | 2024 | full | physical_LSTM | split | 8040 | 19.3581 | 22.6880 | -3.3298 | 74.5570 | 81.3505 | 1.3401 | 4.5979 | -5.6015 | -1.2911 |
| RT | 2024 | full | physical_MLP | split | 8040 | 17.0270 | 18.6090 | -1.5820 | 75.2332 | 78.5199 | -1.5030 | -0.2736 | -2.4942 | -0.7501 |
| RT | 2024 | full | physical_lightgbm | split | 8040 | 15.3472 | 16.5169 | -1.1697 | 72.9512 | 74.3298 | 0.0446 | 1.2893 | -2.6791 | -0.0172 |
| RT | 2024 | full | physical_ols_asinh | split | 8040 | 16.6812 | 2835.9357 | -2819.2545 | 68.8487 | 96559.2584 | -11.8432 | -2826.9535 | -8462.9305 | 2.2274 |
| RT | 2024 | full | physical_ridge_asinh | split | 8040 | 16.1183 | 14.8990 | 1.2193 | 68.6068 | 65.9900 | -10.6928 | -4.7066 | 0.1977 | 2.1240 |
| RT | 2025 | capacity_overlap | physical_LSTM | buffer_global | 7992 | 13.7269 | 14.1964 | -0.4695 | 35.8749 | 35.7588 | -10.7723 | -10.8042 | -0.9577 | -0.0073 |
| RT | 2025 | capacity_overlap | physical_LSTM | buffer_split | 7992 | 13.7269 | 15.0629 | -1.3360 | 35.8749 | 36.8306 | -10.7723 | -10.9179 | -1.8854 | -0.8414 |
| RT | 2025 | capacity_overlap | physical_LSTM | split | 7992 | 13.7269 | 14.4547 | -0.7278 | 35.8749 | 35.7064 | -10.7723 | -11.2105 | -1.1738 | -0.0939 |
| RT | 2025 | capacity_overlap | physical_MLP | buffer_global | 7992 | 13.9324 | 13.9186 | 0.0138 | 35.1471 | 35.3281 | -9.9434 | -10.1815 | -0.4590 | 0.4623 |
| RT | 2025 | capacity_overlap | physical_MLP | buffer_split | 7992 | 13.9324 | 14.1961 | -0.2637 | 35.1471 | 34.8778 | -9.9434 | -9.6557 | -0.6738 | 0.1148 |
| RT | 2025 | capacity_overlap | physical_MLP | split | 7992 | 13.9324 | 14.0139 | -0.0815 | 35.1471 | 34.9051 | -9.9434 | -8.7662 | -0.3480 | 0.2044 |
| RT | 2025 | capacity_overlap | physical_lightgbm | buffer_global | 7992 | 14.0565 | 13.8624 | 0.1942 | 36.7755 | 36.4538 | -11.7231 | -11.4474 | 0.0680 | 0.3431 |
| RT | 2025 | capacity_overlap | physical_lightgbm | buffer_split | 7992 | 14.0565 | 13.6915 | 0.3650 | 36.7755 | 36.3079 | -11.7231 | -11.0368 | 0.2210 | 0.5230 |
| RT | 2025 | capacity_overlap | physical_lightgbm | split | 7992 | 14.0565 | 13.8391 | 0.2175 | 36.7755 | 36.5949 | -11.7231 | -11.3233 | 0.1189 | 0.3297 |
| RT | 2025 | capacity_overlap | physical_ols_asinh | buffer_global | 7992 | 12.3302 | 12.8037 | -0.4735 | 33.5308 | 33.3038 | -4.1432 | -2.3120 | -0.9425 | -0.0879 |
| RT | 2025 | capacity_overlap | physical_ols_asinh | buffer_split | 7992 | 12.3302 | 13.2026 | -0.8724 | 33.5308 | 34.0847 | -4.1432 | -6.6806 | -1.5105 | -0.3234 |
| RT | 2025 | capacity_overlap | physical_ols_asinh | split | 7992 | 12.3302 | 12.6213 | -0.2911 | 33.5308 | 34.0684 | -4.1432 | -5.8686 | -0.6097 | -0.0201 |
| RT | 2025 | capacity_overlap | physical_ridge_asinh | buffer_global | 7992 | 12.2753 | 12.6542 | -0.3788 | 33.6380 | 33.2965 | -4.8789 | -3.1046 | -0.7777 | -0.0463 |
| RT | 2025 | capacity_overlap | physical_ridge_asinh | buffer_split | 7992 | 12.2753 | 12.8118 | -0.5365 | 33.6380 | 33.4973 | -4.8789 | -5.6958 | -0.9338 | -0.1978 |
| RT | 2025 | capacity_overlap | physical_ridge_asinh | split | 7992 | 12.2753 | 12.4536 | -0.1783 | 33.6380 | 33.9304 | -4.8789 | -5.9474 | -0.3607 | -0.0096 |
| RT | 2025 | full | physical_LSTM | split | 7992 | 14.0480 | 14.9007 | -0.8527 | 35.8717 | 36.8736 | -11.3943 | -9.9830 | -1.6419 | -0.3118 |
| RT | 2025 | full | physical_MLP | split | 7992 | 15.9297 | 16.0156 | -0.0859 | 36.6832 | 38.8347 | -13.6414 | -11.3927 | -0.7216 | 0.4087 |
| RT | 2025 | full | physical_lightgbm | split | 7992 | 14.2145 | 14.1798 | 0.0347 | 36.7358 | 36.2886 | -12.1156 | -11.3270 | -0.1926 | 0.2449 |
| RT | 2025 | full | physical_ols_asinh | split | 7992 | 13.3887 | 15.8800 | -2.4913 | 35.1177 | 40.1319 | -8.3340 | -12.6084 | -4.5751 | -1.3174 |
| RT | 2025 | full | physical_ridge_asinh | split | 7992 | 13.4929 | 15.8823 | -2.3894 | 35.2055 | 40.2644 | -8.8116 | -13.0145 | -4.4551 | -1.2258 |

## Interpretation
DA LSTM improves in 2025: full-sample MAE 14.9071 to 13.1556; on the capacity overlap, global 13.3762 to 11.7366 with buffer plus splitting. Evening MAE in the overlap improves 25.7697 to 23.7789. However, splitting worsens DA LSTM in 2024 and does not consistently improve the 2026 replay.

RT LightGBM overlap MAE improves 14.0565 to 13.6915 with buffer plus splitting; evening MAE 28.262 to 27.327. Improvement interval 0.221 to 0.523. It still underpredicts evenings substantially and is worse in absolute MAE than overlap OLS/Ridge; feature improvement does not imply best overall model.

Full-history splitting worsens most 2025 models. DA MLP deteriorates to 41.4203. Unregularized OLS expert fits are unstable in 2024 (DA MAE about 6.05e12; RT 2835.94), associated with rank-deficient expert designs, shifted feature support, and explosive inverse-asinh extrapolation; these are failed candidates, retained for audit and not deployment. Ridge avoids that explosive behavior. No clipping or test-based retuning was used to conceal failures.

2026 has only the existing 720-hour DA historical replay, not a full-year evaluation; no corresponding RT replay was fabricated. DA LightGBM capacity-overlap MAE 9.3477 to 8.3743 (see exact CSV). Small replay sample and selection across models limit inference. Bootstrap intervals are conditional on this single-seed historical specification and do not account for model selection or all vintage uncertainty.

Keep the current baseline alongside these experiments. There is insufficient cross-year evidence to replace every price model with a split model. Supply-buffer proxies cannot by themselves establish plant heat-rate/efficiency or a causal explanation of the evening premium.

## Files and reproduction
Run from code with its existing environment: `python -m powerforecast.price_regimes diagnose`, `python -m powerforecast.capacity_buffer`, `python -m powerforecast.price_regimes fit`, `python -m powerforecast.price_regimes compare`. These are also exposed in local_workflow.py. Predictions and fitted bundles are retained under runs/. metrics.csv and comparison.csv contain exact results; by_period/month/hour_start/load_regime/price_regime.csv contain diagnostic breakdowns. validation.json records 67 passing tests, exact saved-model inference checks and 885 unchanged original handoff files.
