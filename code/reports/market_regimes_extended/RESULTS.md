# Extended coverage: SARA + MORA price experiments

Only capacity coverage changes. Original targets, upstream forecasts, feature formulas, model architectures, losses, optimizer settings, seeds, update budgets and high-load gating methodology are retained. DA and RT are both evaluated. No storage/import predictor, realized future input, new gas feature or official-renewable replacement was introduced. Existing own renewable forecasts remain an explicitly historical research specification, not an official STWPF/STPPF-vintage trading backtest.

## 1. Original error diagnosis
Original predictions are unchanged. Evening is 20:00-21:59 America/Chicago (HE21/22). 2025 baseline MAE:

| target_name | model | period | n | mae | bias |
| --- | --- | --- | --- | --- | --- |
| DA | physical_LSTM | 20:00-21:59 | 666 | 27.6324 | -24.7853 |
| DA | physical_LSTM | other_hours | 7326 | 13.7503 | -12.3441 |
| DA | physical_MLP | 20:00-21:59 | 666 | 23.4625 | -11.8790 |
| DA | physical_MLP | other_hours | 7326 | 10.4399 | -4.0685 |
| DA | physical_ols_asinh | 20:00-21:59 | 666 | 23.3297 | 2.7994 |
| DA | physical_ols_asinh | other_hours | 7326 | 10.4514 | -4.2461 |
| RT | physical_LSTM | 20:00-21:59 | 666 | 26.7115 | -22.6065 |
| RT | physical_LSTM | other_hours | 7326 | 12.8968 | -10.3750 |
| RT | physical_MLP | 20:00-21:59 | 666 | 27.5219 | -24.4659 |
| RT | physical_MLP | other_hours | 7326 | 14.8758 | -12.6574 |
| RT | physical_ols_asinh | 20:00-21:59 | 666 | 25.4428 | -12.0208 |
| RT | physical_ols_asinh | other_hours | 7326 | 12.2928 | -7.9988 |

Prices above $200 account for 6.47% of DA OLS absolute error and 9.24% of RT OLS absolute error. Evening errors are materially larger, but price spikes do not account for most total absolute error. Bias is prediction minus actual; DA OLS evening bias is positive.

## 2. Capacity coverage and source reconciliation

| year | first_delivery_date | last_delivery_date | original_hours | capacity_hours |
| --- | --- | --- | --- | --- |
| 2023 | 2023-04-01 | 2023-12-31 | 6601 | 6601 |
| 2024 | 2024-02-01 | 2024-12-31 | 8040 | 8040 |
| 2025 | 2025-02-01 | 2025-12-31 | 7992 | 7992 |
| 2026 | 2026-09-21 | 2026-10-20 | 720 | 720 |

2023 April: SARA spring March-April maintenance scenario. May: SARA spring May scenario. June-September: revised summer SARA. October-November: fall SARA. December2023 onward: existing MORA ledger. No interpolation, seasonal extrapolation, unrelated-data filling, rescaling to fit outcomes or missing-test-hour removal. 2025 October21 remains absent in all original and new variants.

SARA thermal aggregate uses expected seasonal contributions (not installed nameplate): thermal + switchable - switchable unavailable + available mothball + private-use-network contribution + separately listed co-located LFL generation + planned thermal. Add expected hydro and subtract typical planned plus unplanned thermal outages. Storage, imports and report wind/solar contributions are excluded. The resulting conventional capacity is 52.156 GW in April, 55.713 in May, 67.593 in June-September, and 56.780 in October-November. This is comparable in concept and scale to MORA thermal + hydro - expected thermal outages, but seasonal and monthly reporting granularity differ.

Buffer = available conventional planning capacity + existing forecast wind + existing forecast solar - existing forecast load. Predictors remain buffer GW, buffer fraction, max(5-buffer GW,0). It is a planning proxy, not actual hourly operating reserve and not a plant-efficiency measure.

Sources: https://www.ercot.com/gridinfo/resource/2023 ; https://www.ercot.com/news/release/2023-10-02-ercot-introduces-new . Raw workbooks/checksums and component mapping: data/raw/sara/manifest.json. Revised summer file uses May5 archive posting, not just its May3 printed release. Availability uses later of publication plus two local days and HTTP Last-Modified. No report is joined before availability. Historical original-object revisions remain incompletely certified.

## 3. Fixed high/low-load experiment
Training-only forecast system load 75th percentile; no realized test load or price routing. Two experts keep original fit settings, each with the original update budget; split costs roughly twice the fitting budget. LSTM retains entire native 23/24/25-hour feature sequences and masks only the expert loss. Unchanged non-buffer fits are reused after checking sample keys, labels, load/net-load inputs, feature order, training endpoint and gate. Global baseline parity is checked against original saved predictions.

| target_name | year | cohort | cutoff_mw | n_train | n_train_high | n_test | n_test_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DA | 2024 | full | 59765.2581 | 6601 | 1651 | 8040 | 1901 |
| DA | 2024 | capacity_overlap | 59765.2581 | 6601 | 1651 | 8040 | 1901 |
| DA | 2025 | full | 59307.0207 | 14641 | 3661 | 7992 | 2230 |
| DA | 2025 | capacity_overlap | 59307.0207 | 14641 | 3661 | 7992 | 2230 |
| DA | 2026 | full | 59890.7589 | 22633 | 5659 | 720 | 330 |
| DA | 2026 | capacity_overlap | 59890.7589 | 22633 | 5659 | 720 | 330 |
| RT | 2024 | full | 59765.2581 | 6601 | 1651 | 8040 | 1901 |
| RT | 2024 | capacity_overlap | 59765.2581 | 6601 | 1651 | 8040 | 1901 |
| RT | 2025 | full | 59307.0207 | 14641 | 3661 | 7992 | 2230 |
| RT | 2025 | capacity_overlap | 59307.0207 | 14641 | 3661 | 7992 | 2230 |

## 4. Same-sample comparison
All capacity-overlap rows now equal full-history rows, so the following comparisons share original training and test timestamps. MAE in USD/MWh. global=original unified model; split=high/low experts; buffer_global=buffer added to unified model; buffer_split=buffer plus experts.

| target_name | year | model | buffer_global | buffer_split | global | split |
| --- | --- | --- | --- | --- | --- | --- |
| DA | 2024 | physical_LSTM | 35.3341 | 26.6939 | 17.7968 | 23.0954 |
| DA | 2024 | physical_MLP | 22.6199 | 24.9462 | 18.8315 | 23.2848 |
| DA | 2024 | physical_lightgbm | 15.3129 | 18.5644 | 16.2217 | 17.5312 |
| DA | 2024 | physical_ols_asinh | 17.2871 | 7.639e+12 | 17.6396 | 6.050e+12 |
| DA | 2024 | physical_ridge_asinh | 17.1510 | 18.4633 | 17.3556 | 18.1316 |
| DA | 2025 | physical_LSTM | 10.8816 | 12.8850 | 14.9071 | 13.1556 |
| DA | 2025 | physical_MLP | 15.0892 | 32.5708 | 11.5251 | 41.4203 |
| DA | 2025 | physical_lightgbm | 12.5334 | 14.5671 | 13.7453 | 14.6473 |
| DA | 2025 | physical_ols_asinh | 11.1175 | 17.3919 | 11.5246 | 16.8330 |
| DA | 2025 | physical_ridge_asinh | 11.1337 | 15.8346 | 11.5508 | 16.0434 |
| DA | 2026 | physical_LSTM | 8.4834 | 8.3530 | 8.8990 | 9.0379 |
| DA | 2026 | physical_MLP | 8.4615 | 9.2624 | 10.8160 | 8.8404 |
| DA | 2026 | physical_lightgbm | 9.1122 | 9.0534 | 9.9346 | 10.1587 |
| DA | 2026 | physical_ols_asinh | 16.3493 | 14.7936 | 19.7952 | 15.7941 |
| DA | 2026 | physical_ridge_asinh | 16.2654 | 14.9240 | 19.6645 | 15.7918 |
| RT | 2024 | physical_LSTM | 20.2459 | 20.9005 | 19.3581 | 22.6880 |
| RT | 2024 | physical_MLP | 15.0176 | 18.4813 | 17.0270 | 18.6090 |
| RT | 2024 | physical_lightgbm | 14.6010 | 17.2226 | 15.3472 | 16.5169 |
| RT | 2024 | physical_ols_asinh | 16.0287 | 1013.8327 | 16.6812 | 2835.9357 |
| RT | 2024 | physical_ridge_asinh | 15.8259 | 18.0276 | 16.1183 | 14.8990 |
| RT | 2025 | physical_LSTM | 14.7316 | 15.5694 | 14.0480 | 14.9007 |
| RT | 2025 | physical_MLP | 14.2706 | 16.5377 | 15.9297 | 16.0156 |
| RT | 2025 | physical_lightgbm | 13.9820 | 13.9282 | 14.2145 | 14.1798 |
| RT | 2025 | physical_ols_asinh | 13.4171 | 16.4484 | 13.3887 | 15.8800 |
| RT | 2025 | physical_ridge_asinh | 13.5295 | 16.0055 | 13.4929 | 15.8823 |

2025 evening MAE/bias:

| target_name | model | scheme | mae | bias |
| --- | --- | --- | --- | --- |
| DA | physical_LSTM | buffer_global | 22.2603 | -16.6080 |
| DA | physical_MLP | buffer_global | 28.8708 | -9.9430 |
| DA | physical_lightgbm | buffer_global | 28.5452 | 11.4829 |
| DA | physical_ols_asinh | buffer_global | 23.1985 | 4.0898 |
| DA | physical_ridge_asinh | buffer_global | 22.8954 | 3.1591 |
| DA | physical_LSTM | buffer_split | 24.6373 | -9.8650 |
| DA | physical_MLP | buffer_split | 43.6153 | 12.6563 |
| DA | physical_lightgbm | buffer_split | 40.0676 | 16.2845 |
| DA | physical_ols_asinh | buffer_split | 27.3857 | -6.8411 |
| DA | physical_ridge_asinh | buffer_split | 25.9772 | -7.3401 |
| DA | physical_LSTM | global | 27.6324 | -24.7853 |
| DA | physical_MLP | global | 23.4625 | -11.8790 |
| DA | physical_lightgbm | global | 28.9949 | 11.3735 |
| DA | physical_ols_asinh | global | 23.3297 | 2.7994 |
| DA | physical_ridge_asinh | global | 23.2220 | 2.3332 |
| DA | physical_LSTM | split | 27.1622 | -13.1882 |
| DA | physical_MLP | split | 51.8893 | 16.3391 |
| DA | physical_lightgbm | split | 37.4677 | 12.8613 |
| DA | physical_ols_asinh | split | 26.9866 | -9.7176 |
| DA | physical_ridge_asinh | split | 25.2331 | -11.9436 |
| RT | physical_LSTM | buffer_global | 27.4618 | -23.8703 |
| RT | physical_MLP | buffer_global | 27.2614 | -24.2240 |
| RT | physical_lightgbm | buffer_global | 28.2802 | -26.5129 |
| RT | physical_ols_asinh | buffer_global | 24.9028 | -13.5070 |
| RT | physical_ridge_asinh | buffer_global | 24.9501 | -14.1103 |
| RT | physical_LSTM | buffer_split | 28.8297 | -25.0554 |
| RT | physical_MLP | buffer_split | 28.5495 | -21.9894 |
| RT | physical_lightgbm | buffer_split | 28.2569 | -25.5851 |
| RT | physical_ols_asinh | buffer_split | 27.6533 | -18.9990 |
| RT | physical_ridge_asinh | buffer_split | 27.3143 | -19.6043 |
| RT | physical_LSTM | global | 26.7115 | -22.6065 |
| RT | physical_MLP | global | 27.5219 | -24.4659 |
| RT | physical_lightgbm | global | 28.4569 | -26.7895 |
| RT | physical_ols_asinh | global | 25.4428 | -12.0208 |
| RT | physical_ridge_asinh | global | 25.4422 | -12.7195 |
| RT | physical_LSTM | split | 27.3157 | -21.1905 |
| RT | physical_MLP | split | 27.2990 | -22.7305 |
| RT | physical_lightgbm | split | 28.3931 | -24.9072 |
| RT | physical_ols_asinh | split | 27.1698 | -19.1661 |
| RT | physical_ridge_asinh | split | 27.1199 | -19.5859 |

Paired MAE/RMSE/bias comparisons and seven-day block-bootstrap 95% improvement intervals (1000 draws):

| target_name | year | cohort | model | scheme | n | mae_before | mae_after | mae_improvement | rmse_before | rmse_after | bias_before | bias_after | bootstrap_improvement_low | bootstrap_improvement_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DA | 2024 | capacity_overlap | physical_LSTM | buffer_global | 8040 | 17.7968 | 35.3341 | -17.5373 | 74.4600 | 123.4741 | 8.4516 | 26.9625 | -25.4947 | -10.0082 |
| DA | 2024 | capacity_overlap | physical_LSTM | buffer_split | 8040 | 17.7968 | 26.6939 | -8.8971 | 74.4600 | 84.4476 | 8.4516 | 16.1860 | -12.4786 | -5.3887 |
| DA | 2024 | capacity_overlap | physical_LSTM | split | 8040 | 17.7968 | 23.0954 | -5.2987 | 74.4600 | 88.7970 | 8.4516 | 11.9574 | -9.0251 | -1.8529 |
| DA | 2024 | capacity_overlap | physical_MLP | buffer_global | 8040 | 18.8315 | 22.6199 | -3.7883 | 84.2013 | 142.9520 | 7.3152 | 11.3791 | -9.9835 | 0.4595 |
| DA | 2024 | capacity_overlap | physical_MLP | buffer_split | 8040 | 18.8315 | 24.9462 | -6.1146 | 84.2013 | 139.3925 | 7.3152 | 9.6187 | -12.3164 | -1.9101 |
| DA | 2024 | capacity_overlap | physical_MLP | split | 8040 | 18.8315 | 23.2848 | -4.4532 | 84.2013 | 114.4593 | 7.3152 | 10.3892 | -7.7869 | -1.9124 |
| DA | 2024 | capacity_overlap | physical_lightgbm | buffer_global | 8040 | 16.2217 | 15.3129 | 0.9088 | 59.7625 | 56.5176 | 6.1069 | 6.0558 | -0.0296 | 2.0641 |
| DA | 2024 | capacity_overlap | physical_lightgbm | buffer_split | 8040 | 16.2217 | 18.5644 | -2.3426 | 59.7625 | 72.4902 | 6.1069 | 9.2801 | -5.6628 | 0.3808 |
| DA | 2024 | capacity_overlap | physical_lightgbm | split | 8040 | 16.2217 | 17.5312 | -1.3095 | 59.7625 | 68.5622 | 6.1069 | 7.7387 | -3.8996 | 0.8316 |
| DA | 2024 | capacity_overlap | physical_ols_asinh | buffer_global | 8040 | 17.6396 | 17.2871 | 0.3524 | 80.2665 | 76.9615 | -4.8513 | -4.5710 | 0.1586 | 0.5998 |
| DA | 2024 | capacity_overlap | physical_ols_asinh | buffer_split | 8040 | 17.6396 | 7.639e+12 | -7.639e+12 | 80.2665 | 2.793e+14 | -4.8513 | -7.639e+12 | -2.292e+13 | 3.2532 |
| DA | 2024 | capacity_overlap | physical_ols_asinh | split | 8040 | 17.6396 | 6.050e+12 | -6.050e+12 | 80.2665 | 2.216e+14 | -4.8513 | -6.050e+12 | -1.815e+13 | 1.9163 |
| DA | 2024 | capacity_overlap | physical_ridge_asinh | buffer_global | 8040 | 17.3556 | 17.1510 | 0.2046 | 81.6705 | 77.7142 | -3.8163 | -4.0643 | -0.0075 | 0.5146 |
| DA | 2024 | capacity_overlap | physical_ridge_asinh | buffer_split | 8040 | 17.3556 | 18.4633 | -1.1076 | 81.6705 | 111.8049 | -3.8163 | 3.7160 | -4.4691 | 1.1820 |
| DA | 2024 | capacity_overlap | physical_ridge_asinh | split | 8040 | 17.3556 | 18.1316 | -0.7760 | 81.6705 | 112.2825 | -3.8163 | 3.5809 | -4.3744 | 1.6185 |
| DA | 2025 | capacity_overlap | physical_LSTM | buffer_global | 7992 | 14.9071 | 10.8816 | 4.0255 | 27.1904 | 23.4060 | -13.3809 | -6.3443 | 2.7760 | 5.1136 |
| DA | 2025 | capacity_overlap | physical_LSTM | buffer_split | 7992 | 14.9071 | 12.8850 | 2.0222 | 27.1904 | 28.2619 | -13.3809 | -4.8468 | -0.7277 | 3.7877 |
| DA | 2025 | capacity_overlap | physical_LSTM | split | 7992 | 14.9071 | 13.1556 | 1.7515 | 27.1904 | 24.0528 | -13.3809 | -6.4485 | 0.6348 | 2.6984 |
| DA | 2025 | capacity_overlap | physical_MLP | buffer_global | 7992 | 11.5251 | 15.0892 | -3.5641 | 26.7723 | 37.0869 | -4.7194 | -3.4087 | -5.3429 | -2.2554 |
| DA | 2025 | capacity_overlap | physical_MLP | buffer_split | 7992 | 11.5251 | 32.5708 | -21.0457 | 26.7723 | 208.0581 | -4.7194 | 16.7109 | -55.5716 | -2.3996 |
| DA | 2025 | capacity_overlap | physical_MLP | split | 7992 | 11.5251 | 41.4203 | -29.8952 | 26.7723 | 309.7787 | -4.7194 | 24.9391 | -83.3846 | -1.2580 |
| DA | 2025 | capacity_overlap | physical_lightgbm | buffer_global | 7992 | 13.7453 | 12.5334 | 1.2119 | 29.3239 | 27.7521 | 4.5363 | 2.9136 | 0.5724 | 1.8987 |
| DA | 2025 | capacity_overlap | physical_lightgbm | buffer_split | 7992 | 13.7453 | 14.5671 | -0.8218 | 29.3239 | 37.9665 | 4.5363 | 2.6419 | -3.0427 | 1.5820 |
| DA | 2025 | capacity_overlap | physical_lightgbm | split | 7992 | 13.7453 | 14.6473 | -0.9019 | 29.3239 | 36.7389 | 4.5363 | 1.8870 | -3.0761 | 1.4751 |
| DA | 2025 | capacity_overlap | physical_ols_asinh | buffer_global | 7992 | 11.5246 | 11.1175 | 0.4071 | 30.2368 | 27.6911 | -3.6590 | -3.1121 | 0.2572 | 0.5709 |
| DA | 2025 | capacity_overlap | physical_ols_asinh | buffer_split | 7992 | 11.5246 | 17.3919 | -5.8673 | 30.2368 | 59.3450 | -3.6590 | -10.7000 | -12.5515 | -1.9871 |
| DA | 2025 | capacity_overlap | physical_ols_asinh | split | 7992 | 11.5246 | 16.8330 | -5.3083 | 30.2368 | 46.7235 | -3.6590 | -11.5908 | -10.0161 | -2.6763 |
| DA | 2025 | capacity_overlap | physical_ridge_asinh | buffer_global | 7992 | 11.5508 | 11.1337 | 0.4172 | 30.0092 | 27.4932 | -3.8735 | -3.4562 | 0.2779 | 0.5645 |
| DA | 2025 | capacity_overlap | physical_ridge_asinh | buffer_split | 7992 | 11.5508 | 15.8346 | -4.2837 | 30.0092 | 47.3039 | -3.8735 | -9.7161 | -8.5317 | -1.7141 |
| DA | 2025 | capacity_overlap | physical_ridge_asinh | split | 7992 | 11.5508 | 16.0434 | -4.4925 | 30.0092 | 41.2771 | -3.8735 | -11.7588 | -8.6623 | -2.1087 |
| DA | 2026 | capacity_overlap | physical_LSTM | buffer_global | 720 | 8.8990 | 8.4834 | 0.4155 | 14.6089 | 15.2543 | -5.0750 | -5.2646 | -0.5709 | 1.5279 |
| DA | 2026 | capacity_overlap | physical_LSTM | buffer_split | 720 | 8.8990 | 8.3530 | 0.5460 | 14.6089 | 14.4976 | -5.0750 | -4.0741 | -0.4330 | 1.6536 |
| DA | 2026 | capacity_overlap | physical_LSTM | split | 720 | 8.8990 | 9.0379 | -0.1389 | 14.6089 | 15.0345 | -5.0750 | -3.5658 | -0.7433 | 0.3622 |
| DA | 2026 | capacity_overlap | physical_MLP | buffer_global | 720 | 10.8160 | 8.4615 | 2.3545 | 18.9016 | 13.7694 | -5.8954 | -2.6212 | 1.0828 | 3.7423 |
| DA | 2026 | capacity_overlap | physical_MLP | buffer_split | 720 | 10.8160 | 9.2624 | 1.5535 | 18.9016 | 15.6480 | -5.8954 | -5.8508 | 0.0758 | 3.2130 |
| DA | 2026 | capacity_overlap | physical_MLP | split | 720 | 10.8160 | 8.8404 | 1.9756 | 18.9016 | 14.3397 | -5.8954 | -3.0496 | 0.6068 | 3.3553 |
| DA | 2026 | capacity_overlap | physical_lightgbm | buffer_global | 720 | 9.9346 | 9.1122 | 0.8224 | 15.4370 | 14.4448 | -5.3082 | -3.6596 | 0.2727 | 1.4587 |
| DA | 2026 | capacity_overlap | physical_lightgbm | buffer_split | 720 | 9.9346 | 9.0534 | 0.8812 | 15.4370 | 15.0317 | -5.3082 | -4.2378 | 0.2544 | 1.6156 |
| DA | 2026 | capacity_overlap | physical_lightgbm | split | 720 | 9.9346 | 10.1587 | -0.2241 | 15.4370 | 15.8588 | -5.3082 | -5.0220 | -0.9009 | 0.3975 |
| DA | 2026 | capacity_overlap | physical_ols_asinh | buffer_global | 720 | 19.7952 | 16.3493 | 3.4458 | 52.5461 | 35.4932 | 5.7013 | 1.8326 | 0.9100 | 6.6436 |
| DA | 2026 | capacity_overlap | physical_ols_asinh | buffer_split | 720 | 19.7952 | 14.7936 | 5.0016 | 52.5461 | 24.2937 | 5.7013 | -8.3263 | -2.7956 | 14.3865 |
| DA | 2026 | capacity_overlap | physical_ols_asinh | split | 720 | 19.7952 | 15.7941 | 4.0011 | 52.5461 | 27.7487 | 5.7013 | -7.4493 | -2.1524 | 11.5471 |
| DA | 2026 | capacity_overlap | physical_ridge_asinh | buffer_global | 720 | 19.6645 | 16.2654 | 3.3991 | 52.1459 | 35.3910 | 5.4798 | 1.6354 | 0.9031 | 6.5664 |
| DA | 2026 | capacity_overlap | physical_ridge_asinh | buffer_split | 720 | 19.6645 | 14.9240 | 4.7405 | 52.1459 | 24.5913 | 5.4798 | -8.2699 | -2.6002 | 13.7535 |
| DA | 2026 | capacity_overlap | physical_ridge_asinh | split | 720 | 19.6645 | 15.7918 | 3.8728 | 52.1459 | 27.2749 | 5.4798 | -7.7528 | -2.3544 | 11.5630 |
| RT | 2024 | capacity_overlap | physical_LSTM | buffer_global | 8040 | 19.3581 | 20.2459 | -0.8878 | 74.5570 | 73.4560 | 1.3401 | 1.1780 | -2.6335 | 0.5718 |
| RT | 2024 | capacity_overlap | physical_LSTM | buffer_split | 8040 | 19.3581 | 20.9005 | -1.5424 | 74.5570 | 77.0585 | 1.3401 | 0.9927 | -3.4046 | 0.2406 |
| RT | 2024 | capacity_overlap | physical_LSTM | split | 8040 | 19.3581 | 22.6880 | -3.3298 | 74.5570 | 81.3505 | 1.3401 | 4.5979 | -5.6015 | -1.2911 |
| RT | 2024 | capacity_overlap | physical_MLP | buffer_global | 8040 | 17.0270 | 15.0176 | 2.0094 | 75.2332 | 73.1579 | -1.5030 | -1.2070 | 0.9190 | 3.2717 |
| RT | 2024 | capacity_overlap | physical_MLP | buffer_split | 8040 | 17.0270 | 18.4813 | -1.4543 | 75.2332 | 82.0402 | -1.5030 | 2.0132 | -2.6388 | -0.4192 |
| RT | 2024 | capacity_overlap | physical_MLP | split | 8040 | 17.0270 | 18.6090 | -1.5820 | 75.2332 | 78.5199 | -1.5030 | -0.2736 | -2.4942 | -0.7501 |
| RT | 2024 | capacity_overlap | physical_lightgbm | buffer_global | 8040 | 15.3472 | 14.6010 | 0.7462 | 72.9512 | 72.4101 | 0.0446 | -0.7692 | 0.1818 | 1.3160 |
| RT | 2024 | capacity_overlap | physical_lightgbm | buffer_split | 8040 | 15.3472 | 17.2226 | -1.8754 | 72.9512 | 75.3420 | 0.0446 | 2.3671 | -3.7049 | -0.4272 |
| RT | 2024 | capacity_overlap | physical_lightgbm | split | 8040 | 15.3472 | 16.5169 | -1.1697 | 72.9512 | 74.3298 | 0.0446 | 1.2893 | -2.6791 | -0.0172 |
| RT | 2024 | capacity_overlap | physical_ols_asinh | buffer_global | 8040 | 16.6812 | 16.0287 | 0.6525 | 68.8487 | 69.1359 | -11.8432 | -10.6688 | 0.4694 | 0.8216 |
| RT | 2024 | capacity_overlap | physical_ols_asinh | buffer_split | 8040 | 16.6812 | 1013.8327 | -997.1514 | 68.8487 | 33984.3185 | -11.8432 | -998.5509 | -2992.4379 | 1.7789 |
| RT | 2024 | capacity_overlap | physical_ols_asinh | split | 8040 | 16.6812 | 2835.9357 | -2819.2545 | 68.8487 | 96559.2584 | -11.8432 | -2826.9535 | -8462.9305 | 2.2274 |
| RT | 2024 | capacity_overlap | physical_ridge_asinh | buffer_global | 8040 | 16.1183 | 15.8259 | 0.2924 | 68.6068 | 69.1578 | -10.6928 | -10.4060 | 0.2073 | 0.3868 |
| RT | 2024 | capacity_overlap | physical_ridge_asinh | buffer_split | 8040 | 16.1183 | 18.0276 | -1.9092 | 68.6068 | 162.3987 | -10.6928 | -1.4036 | -6.6661 | 1.5237 |
| RT | 2024 | capacity_overlap | physical_ridge_asinh | split | 8040 | 16.1183 | 14.8990 | 1.2193 | 68.6068 | 65.9900 | -10.6928 | -4.7066 | 0.1977 | 2.1240 |
| RT | 2025 | capacity_overlap | physical_LSTM | buffer_global | 7992 | 14.0480 | 14.7316 | -0.6836 | 35.8717 | 36.5289 | -11.3943 | -11.5238 | -1.3383 | -0.1190 |
| RT | 2025 | capacity_overlap | physical_LSTM | buffer_split | 7992 | 14.0480 | 15.5694 | -1.5214 | 35.8717 | 37.1305 | -11.3943 | -12.3738 | -2.0603 | -1.0003 |
| RT | 2025 | capacity_overlap | physical_LSTM | split | 7992 | 14.0480 | 14.9007 | -0.8527 | 35.8717 | 36.8736 | -11.3943 | -9.9830 | -1.6419 | -0.3118 |
| RT | 2025 | capacity_overlap | physical_MLP | buffer_global | 7992 | 15.9297 | 14.2706 | 1.6591 | 36.6832 | 36.0058 | -13.6414 | -11.5086 | 1.3132 | 2.0374 |
| RT | 2025 | capacity_overlap | physical_MLP | buffer_split | 7992 | 15.9297 | 16.5377 | -0.6080 | 36.6832 | 44.3250 | -13.6414 | -8.8815 | -3.7412 | 1.0526 |
| RT | 2025 | capacity_overlap | physical_MLP | split | 7992 | 15.9297 | 16.0156 | -0.0859 | 36.6832 | 38.8347 | -13.6414 | -11.3927 | -0.7216 | 0.4087 |
| RT | 2025 | capacity_overlap | physical_lightgbm | buffer_global | 7992 | 14.2145 | 13.9820 | 0.2325 | 36.7358 | 36.5768 | -12.1156 | -11.7125 | 0.0924 | 0.3889 |
| RT | 2025 | capacity_overlap | physical_lightgbm | buffer_split | 7992 | 14.2145 | 13.9282 | 0.2863 | 36.7358 | 36.3544 | -12.1156 | -11.0364 | 0.0475 | 0.5292 |
| RT | 2025 | capacity_overlap | physical_lightgbm | split | 7992 | 14.2145 | 14.1798 | 0.0347 | 36.7358 | 36.2886 | -12.1156 | -11.3270 | -0.1926 | 0.2449 |
| RT | 2025 | capacity_overlap | physical_ols_asinh | buffer_global | 7992 | 13.3887 | 13.4171 | -0.0285 | 35.1177 | 35.2284 | -8.3340 | -9.0791 | -0.2102 | 0.1545 |
| RT | 2025 | capacity_overlap | physical_ols_asinh | buffer_split | 7992 | 13.3887 | 16.4484 | -3.0597 | 35.1177 | 41.7937 | -8.3340 | -12.9820 | -5.6184 | -1.5869 |
| RT | 2025 | capacity_overlap | physical_ols_asinh | split | 7992 | 13.3887 | 15.8800 | -2.4913 | 35.1177 | 40.1319 | -8.3340 | -12.6084 | -4.5751 | -1.3174 |
| RT | 2025 | capacity_overlap | physical_ridge_asinh | buffer_global | 7992 | 13.4929 | 13.5295 | -0.0366 | 35.2055 | 35.3369 | -8.8116 | -9.4812 | -0.2087 | 0.1328 |
| RT | 2025 | capacity_overlap | physical_ridge_asinh | buffer_split | 7992 | 13.4929 | 16.0055 | -2.5126 | 35.2055 | 39.8125 | -8.8116 | -12.9809 | -4.3758 | -1.4279 |
| RT | 2025 | capacity_overlap | physical_ridge_asinh | split | 7992 | 13.4929 | 15.8823 | -2.3894 | 35.2055 | 40.2644 | -8.8116 | -13.0145 | -4.4551 | -1.2258 |

## Reading the results
2025 DA LSTM benefits most from buffer without splitting: MAE 14.9071 to 10.8816, RMSE 27.1904 to 23.4060, bias -13.3809 to -6.3443, evening MAE 27.632 to 22.260. MAE improves in 9/11 evaluated months. However, 2024 DA LSTM worsens from 17.797 to 35.334; no robust cross-year dominance is established.

RT MLP with buffer improves in both 2024 (17.027 to 15.018) and2025 (15.9297 to 14.2706). All11 evaluated months improve in2025, but evening MAE barely moves (27.522 to27.261), so this does not resolve the evening issue. RT LightGBM with buffer also improves in2024 (15.347 to14.601) and2025 (14.2145 to13.9820); adding splitting gives13.9282 in2025 but worsens2024 to17.223. Original2025 OLS remains lower at13.3887 than these nonlinear candidates.

Splitting is not a universal gain. DA MLP remains worse with buffer, and unregularized OLS experts retain extreme2024 extrapolation failures (about7.64e12 DA MAE with buffer); those candidates are unusable. Failed results are retained, not clipped or hidden.

2026 is only the existing720-hour DA replay (September21-October20), not a full-year or fresh blind test. No RT2026 evaluation is fabricated. With buffer, DA OLS/Ridge/LightGBM/MLP/LSTM all improve on that replay, but this small seasonal window cannot override2024 failures. Results are single-seed development/replay evidence; conditional bootstrap intervals do not cover model selection or all publication-vintage uncertainty. No automatic model promotion or presentation changes.

## Reproduction and validation
From code with its existing environment: python -m powerforecast.capacity_buffer ; python -m powerforecast.price_regimes diagnose ; python -m powerforecast.price_regimes fit ; python -m powerforecast.price_regimes compare . The earlier short-coverage experiment is retired. Current full-sample runs in reports/market_regimes_extended provide the reusable fitted baseline.

69 tests passed. Saved inference and target-invariance checked across DA2024/25/26 and RT2024/25 MLP/LSTM/LightGBM buffer models. Full and covered non-buffer forecasts match exactly; estimator implementation unchanged. All885 files in WEEK2_HANDOFF (Adi) unchanged. Details in validation.json.
