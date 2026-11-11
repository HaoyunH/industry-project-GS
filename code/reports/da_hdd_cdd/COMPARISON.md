# DA temperature update

Raw temperature was removed from DA price features; HDD/CDD remain. Full physical design: 42 → 38 inputs. No storage, recent prices or same-delivery actuals were added. RT and upstream component models were not changed.

Old means the previous LOCAL run on the same machine. All 29 comparisons have identical targets and delivery hours. Neural budgets, seeds, training windows and gas inputs were retained. The 2026 period is the same known 720-hour historical reconstruction, not a fresh holdout.

| Year | Model | Hours | MAE old | MAE new | RMSE old | RMSE new | Bias old | Bias new |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 | netload_ols_asinh | 8040 | 35.4036 | 35.4036 | 325.5789 | 325.5789 | 28.2340 | 28.2340 |
| 2024 | physical_LSTM | 8040 | 23.4508 | 18.3898 | 96.9839 | 88.2879 | 13.5589 | 7.9913 |
| 2024 | physical_MLP | 8040 | 25.6013 | 25.9816 | 150.6975 | 153.6519 | 14.3049 | 15.0845 |
| 2024 | physical_lightgbm | 8040 | 17.0516 | 17.0515 | 61.6676 | 61.6676 | 7.8659 | 7.8658 |
| 2024 | physical_ols | 8040 | 66.9844 | 66.9844 | 192.8007 | 192.8007 | 15.5087 | 15.5087 |
| 2024 | physical_ols_asinh | 8040 | 28.9278 | 28.9278 | 278.6451 | 278.6451 | 19.5258 | 19.5258 |
| 2024 | physical_ridge_asinh | 8040 | 28.4731 | 28.5120 | 271.4084 | 271.7808 | 19.1809 | 19.2371 |
| 2024 | seasonal_ols | 8040 | 111.1042 | 111.1042 | 159.1316 | 159.1316 | 79.9283 | 79.9283 |
| 2024 | seasonal_ols_asinh | 8040 | 24.8419 | 24.8419 | 56.9113 | 56.9113 | 14.7374 | 14.7374 |
| 2024 | weather_gas_ols_asinh | 8040 | 17.6380 | 17.6380 | 50.3297 | 50.3297 | 7.5796 | 7.5796 |
| 2024 | weekday_hour_median | 8040 | 13.1335 | 13.1335 | 49.5209 | 49.5209 | 2.2773 | 2.2773 |
| 2025 | netload_ols_asinh | 7992 | 14.7815 | 14.7815 | 40.8042 | 40.8042 | 9.0784 | 9.0784 |
| 2025 | physical_LSTM | 7992 | 12.6030 | 11.7932 | 27.3914 | 27.9568 | -1.7143 | -1.3820 |
| 2025 | physical_MLP | 7992 | 14.9523 | 15.9969 | 37.1197 | 40.3566 | 4.0142 | 1.4277 |
| 2025 | physical_lightgbm | 7992 | 24.4624 | 21.1731 | 55.8576 | 48.0528 | 16.2982 | 12.8530 |
| 2025 | physical_ols | 7992 | 69.8949 | 69.8949 | 107.6880 | 107.6880 | -22.4273 | -22.4273 |
| 2025 | physical_ols_asinh | 7992 | 13.7247 | 13.7247 | 29.3548 | 29.3548 | -7.3048 | -7.3048 |
| 2025 | physical_ridge_asinh | 7992 | 13.5737 | 13.5714 | 29.0418 | 29.0463 | -7.2267 | -7.2187 |
| 2025 | seasonal_ols | 7992 | 38.1412 | 38.1412 | 51.0292 | 51.0292 | 8.5639 | 8.5639 |
| 2025 | seasonal_ols_asinh | 7992 | 13.7627 | 13.7627 | 27.9591 | 27.9591 | -6.8730 | -6.8730 |
| 2025 | weather_gas_ols_asinh | 7992 | 16.3903 | 16.3903 | 28.9410 | 28.9410 | 7.7417 | 7.7417 |
| 2025 | weekday_hour_median | 7992 | 13.0124 | 13.0124 | 28.0937 | 28.0937 | -9.7952 | -9.7952 |
| 2026 | physical_LSTM | 720 | 10.3919 | 11.2246 | 16.5444 | 18.1690 | -8.4238 | -9.7752 |
| 2026 | physical_MLP | 720 | 12.1588 | 12.1186 | 19.0780 | 19.5639 | -8.9996 | -8.3887 |
| 2026 | physical_lightgbm | 720 | 9.7002 | 9.9590 | 15.2398 | 15.6651 | -6.0350 | -5.8568 |
| 2026 | physical_ols | 720 | 61.5922 | 61.5922 | 98.9869 | 98.9869 | -21.1878 | -21.1878 |
| 2026 | physical_ols_asinh | 720 | 17.1807 | 17.1807 | 34.8649 | 34.8649 | -2.6696 | -2.6696 |
| 2026 | physical_ridge_asinh | 720 | 17.1790 | 17.1809 | 34.8921 | 34.8964 | -2.6531 | -2.6526 |
| 2026 | weekday_hour_median | 720 | 15.1030 | 15.1030 | 22.3001 | 22.3001 | -12.3292 | -12.3292 |

Unpenalized OLS is effectively unchanged because raw temperature is an exact linear combination of HDD/CDD and the intercept. Ridge penalties and nonlinear/neural models need not be invariant to removing the duplicate representation.

2025 LSTM improves MAE but slightly worsens RMSE; 2026 LSTM worsens both. Improvements are not uniform. No model was selected or tuned using these outcomes.

See old_vs_new.csv for WAPE, coverage and interval widths; paired_daily_errors.csv for seven-day-block bootstrap differences; errors_by_hour_ending.csv, errors_by_month.csv and errors_by_regime.csv for matched stratified errors.
