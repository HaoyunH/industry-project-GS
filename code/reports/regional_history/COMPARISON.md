# Regional historical-load experiment

Eight features: mean actual load by month, weekday and hour from the latest complete annual file published before each issue. Units are GW for inputs. Sources are crosschecked against ERCOT index dates and identical downloaded-file hashes. Available time is HTTP Last-Modified plus a conservative 24-hour buffer. No recent actual-load lags are assumed. Historical object-version certification remains incomplete; these are reconstructed as-of inputs, not live desk records.

## Matched comparisons

Load controls were retrained on identical eligible rows (2022-01-10 onward); do not compare their values directly with the older component scores that used different training rows. Annual normalization/trend projection, weather, model parameters and seed are the same within each pair. Price comparisons use the existing OOF load/wind/solar inputs unchanged; DA already excludes raw temperature. No storage inputs.

| Family | Year | Target / model | N | MAE before | MAE after | RMSE before | RMSE after | Bias before | Bias after |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| load | 2024 | bottom_up_system_load / LightGBM | 8040 | 1761.6053 | 1740.2740 | 2345.8774 | 2312.6580 | -881.9997 | -46.4269 |
| load | 2024 | coast / LightGBM | 8040 | 697.6041 | 762.3268 | 1044.2429 | 1121.1382 | -50.1125 | 373.3699 |
| load | 2024 | east / LightGBM | 8040 | 88.6772 | 95.6865 | 118.9599 | 127.1571 | -24.2196 | 1.1566 |
| load | 2024 | far_west / LightGBM | 8040 | 201.0789 | 190.0901 | 265.3160 | 250.0320 | 121.2465 | 145.3421 |
| load | 2024 | net_load / LightGBM | 8040 | 3362.4979 | 3524.8912 | 4231.0946 | 4405.9863 | 607.2387 | 1482.7556 |
| load | 2024 | north / LightGBM | 8040 | 239.4803 | 209.9435 | 260.6949 | 232.1614 | -237.6152 | -207.2653 |
| load | 2024 | north_central / LightGBM | 8040 | 817.0827 | 773.5420 | 1090.6427 | 1031.1697 | -574.0179 | -439.5962 |
| load | 2024 | south_central / LightGBM | 8040 | 368.8001 | 427.2482 | 510.7811 | 570.4951 | 5.0489 | 122.6220 |
| load | 2024 | southern / LightGBM | 8040 | 234.8814 | 254.5228 | 308.2742 | 327.9257 | -78.2881 | -24.0362 |
| load | 2024 | system_load / LightGBM | 8040 | 1873.7366 | 1814.5428 | 2482.9935 | 2419.8225 | -945.7294 | -70.2124 |
| load | 2024 | west / LightGBM | 8040 | 70.6510 | 63.8625 | 93.6178 | 86.1887 | -44.0420 | -18.0197 |
| load | 2025 | bottom_up_system_load / LightGBM | 7992 | 2230.2369 | 1795.3623 | 2817.0446 | 2424.2521 | -1789.6070 | -1022.4643 |
| load | 2025 | coast / LightGBM | 7992 | 674.7931 | 627.5706 | 898.3788 | 834.0710 | -443.3882 | -207.0785 |
| load | 2025 | east / LightGBM | 7992 | 131.8825 | 120.2385 | 170.7127 | 160.5651 | -115.2248 | -93.3925 |
| load | 2025 | far_west / LightGBM | 7992 | 256.3878 | 253.6271 | 332.0597 | 337.7641 | 42.9462 | 125.7095 |
| load | 2025 | net_load / LightGBM | 7992 | 3467.6287 | 3438.7839 | 4409.9291 | 4363.6544 | -625.3843 | 73.0758 |
| load | 2025 | north / LightGBM | 7992 | 144.0309 | 137.0515 | 184.2807 | 181.4691 | -49.5015 | 2.2956 |
| load | 2025 | north_central / LightGBM | 7992 | 990.6743 | 837.0050 | 1273.6734 | 1144.0079 | -789.2024 | -530.9994 |
| load | 2025 | south_central / LightGBM | 7992 | 434.4022 | 417.0524 | 595.7610 | 577.1132 | -258.3858 | -202.7679 |
| load | 2025 | southern / LightGBM | 7992 | 266.9903 | 258.2860 | 352.4358 | 343.3065 | -151.4804 | -107.6373 |
| load | 2025 | system_load / LightGBM | 7992 | 2350.5860 | 1913.7431 | 2933.6682 | 2556.1044 | -1831.5523 | -1133.0922 |
| load | 2025 | west / LightGBM | 7992 | 76.0758 | 75.4125 | 97.7209 | 95.6455 | -25.3701 | -8.5939 |
| DA | 2024 | North Hub DA / netload_ols_asinh | 8040 | 35.4036 | 29.0938 | 325.5789 | 267.6336 | 28.2340 | 14.3114 |
| DA | 2024 | North Hub DA / physical_LSTM | 8040 | 18.3898 | 22.0967 | 88.2879 | 88.8167 | 7.9913 | 12.1872 |
| DA | 2024 | North Hub DA / physical_MLP | 8040 | 25.9816 | 24.9962 | 153.6519 | 115.5431 | 15.0845 | 17.0833 |
| DA | 2024 | North Hub DA / physical_lightgbm | 8040 | 17.0515 | 17.4431 | 61.6676 | 61.5912 | 7.8658 | 8.2540 |
| DA | 2024 | North Hub DA / physical_ols | 8040 | 66.9844 | 90.9085 | 192.8007 | 198.1945 | 15.5087 | -34.7318 |
| DA | 2024 | North Hub DA / physical_ols_asinh | 8040 | 28.9278 | 26.7700 | 278.6451 | 234.4748 | 19.5258 | 8.0760 |
| DA | 2024 | North Hub DA / physical_ridge_asinh | 8040 | 28.5120 | 26.3429 | 271.7808 | 234.8276 | 19.2371 | 9.3281 |
| DA | 2024 | North Hub DA / seasonal_ols | 8040 | 111.1042 | 111.1042 | 159.1316 | 159.1316 | 79.9283 | 79.9283 |
| DA | 2024 | North Hub DA / seasonal_ols_asinh | 8040 | 24.8419 | 24.8419 | 56.9113 | 56.9113 | 14.7374 | 14.7374 |
| DA | 2024 | North Hub DA / weather_gas_ols_asinh | 8040 | 17.6380 | 19.5040 | 50.3297 | 51.8203 | 7.5796 | -14.1601 |
| DA | 2024 | North Hub DA / weekday_hour_median | 8040 | 13.1335 | 13.1335 | 49.5209 | 49.5209 | 2.2773 | 2.2773 |
| DA | 2025 | North Hub DA / netload_ols_asinh | 7992 | 14.7815 | 13.2574 | 40.8042 | 30.8771 | 9.0784 | -4.6338 |
| DA | 2025 | North Hub DA / physical_LSTM | 7992 | 11.7932 | 14.3169 | 27.9568 | 26.4102 | -1.3820 | -12.8808 |
| DA | 2025 | North Hub DA / physical_MLP | 7992 | 15.9969 | 12.5103 | 40.3566 | 29.2252 | 1.4277 | -6.2239 |
| DA | 2025 | North Hub DA / physical_lightgbm | 7992 | 21.1731 | 20.5910 | 48.0528 | 45.2062 | 12.8530 | 10.7945 |
| DA | 2025 | North Hub DA / physical_ols | 7992 | 69.8949 | 64.1924 | 107.6880 | 100.0992 | -22.4273 | 19.5212 |
| DA | 2025 | North Hub DA / physical_ols_asinh | 7992 | 13.7247 | 12.0603 | 29.3548 | 30.8929 | -7.3048 | -3.7173 |
| DA | 2025 | North Hub DA / physical_ridge_asinh | 7992 | 13.5714 | 12.0542 | 29.0463 | 30.5187 | -7.2187 | -3.9530 |
| DA | 2025 | North Hub DA / seasonal_ols | 7992 | 38.1412 | 38.1412 | 51.0292 | 51.0292 | 8.5639 | 8.5639 |
| DA | 2025 | North Hub DA / seasonal_ols_asinh | 7992 | 13.7627 | 13.7627 | 27.9591 | 27.9591 | -6.8730 | -6.8730 |
| DA | 2025 | North Hub DA / weather_gas_ols_asinh | 7992 | 16.3903 | 13.7663 | 28.9410 | 26.7812 | 7.7417 | 0.5750 |
| DA | 2025 | North Hub DA / weekday_hour_median | 7992 | 13.0124 | 13.0124 | 28.0937 | 28.0937 | -9.7952 | -9.7952 |
| DA | 2026 | North Hub DA / physical_LSTM | 720 | 11.2246 | 8.9166 | 18.1690 | 14.8978 | -9.7752 | -6.2020 |
| DA | 2026 | North Hub DA / physical_MLP | 720 | 12.1186 | 12.6873 | 19.5639 | 23.7850 | -8.3887 | -7.7371 |
| DA | 2026 | North Hub DA / physical_lightgbm | 720 | 9.9590 | 9.6091 | 15.6651 | 15.2106 | -5.8568 | -5.9999 |
| DA | 2026 | North Hub DA / physical_ols | 720 | 61.5922 | 51.0910 | 98.9869 | 99.1157 | -21.1878 | -2.9914 |
| DA | 2026 | North Hub DA / physical_ols_asinh | 720 | 17.1807 | 18.9727 | 34.8649 | 45.6147 | -2.6696 | 3.8712 |
| DA | 2026 | North Hub DA / physical_ridge_asinh | 720 | 17.1809 | 18.8427 | 34.8964 | 45.2480 | -2.6526 | 3.6665 |
| DA | 2026 | North Hub DA / weekday_hour_median | 720 | 15.1030 | 15.1030 | 22.3001 | 22.3001 | -12.3292 | -12.3292 |
| RT | 2024 | North Hub RT / weekday_hour_median | 8040 | 13.9037 | 13.9037 | 73.0821 | 73.0821 | -1.9002 | -1.9002 |
| RT | 2024 | North Hub RT / seasonal_ols_asinh | 8040 | 19.7144 | 19.7144 | 73.6684 | 73.6684 | 5.4532 | 5.4532 |
| RT | 2024 | North Hub RT / physical_ols_raw | 8040 | 64.4403 | 114.9074 | 148.9172 | 173.6490 | -13.0740 | -83.3923 |
| RT | 2024 | North Hub RT / physical_ols_asinh | 8040 | 17.8528 | 18.2598 | 100.3734 | 82.7063 | 2.0534 | -7.4346 |
| RT | 2024 | North Hub RT / physical_ridge_asinh | 8040 | 17.8969 | 17.8803 | 100.9838 | 84.8814 | 2.2581 | -5.9254 |
| RT | 2024 | North Hub RT / physical_lightgbm | 8040 | 15.1419 | 14.7726 | 72.7890 | 72.6282 | 0.1664 | -0.3014 |
| RT | 2024 | North Hub RT / physical_MLP | 8040 | 18.4999 | 18.2860 | 82.9890 | 78.9075 | 1.1021 | 2.0804 |
| RT | 2024 | North Hub RT / physical_LSTM | 8040 | 18.5045 | 19.6826 | 77.7070 | 75.1396 | -0.2651 | 3.2904 |
| RT | 2024 | North Hub RT / gas_ridge_asinh | 8040 | 17.4233 | 18.5530 | 96.9841 | 83.1787 | 0.4123 | -8.0320 |
| RT | 2024 | North Hub RT / gas_lightgbm | 8040 | 14.8801 | 14.4831 | 73.2195 | 72.7535 | -1.2066 | -1.5453 |
| RT | 2025 | North Hub RT / weekday_hour_median | 7992 | 14.7999 | 14.7999 | 37.9357 | 37.9357 | -10.5210 | -10.5210 |
| RT | 2025 | North Hub RT / seasonal_ols_asinh | 7992 | 15.1624 | 15.1624 | 37.5841 | 37.5841 | -9.0468 | -9.0468 |
| RT | 2025 | North Hub RT / physical_ols_raw | 7992 | 52.9789 | 46.0838 | 74.3472 | 73.2140 | -41.5574 | 31.2691 |
| RT | 2025 | North Hub RT / physical_ols_asinh | 7992 | 17.2065 | 13.5646 | 37.3503 | 35.5645 | -15.4100 | -8.1576 |
| RT | 2025 | North Hub RT / physical_ridge_asinh | 7992 | 17.1831 | 13.6606 | 37.3387 | 35.6258 | -15.3803 | -8.6403 |
| RT | 2025 | North Hub RT / physical_lightgbm | 7992 | 14.7512 | 14.0767 | 36.9820 | 36.4294 | -13.0814 | -11.8893 |
| RT | 2025 | North Hub RT / physical_MLP | 7992 | 16.0442 | 16.0205 | 37.1757 | 36.9341 | -14.3882 | -13.7921 |
| RT | 2025 | North Hub RT / physical_LSTM | 7992 | 15.7254 | 14.0250 | 37.2651 | 35.9045 | -14.3947 | -11.5074 |
| RT | 2025 | North Hub RT / gas_ridge_asinh | 7992 | 15.1432 | 13.3239 | 35.9767 | 35.5894 | -11.2098 | -4.7730 |
| RT | 2025 | North Hub RT / gas_lightgbm | 7992 | 13.0956 | 12.7952 | 34.1876 | 33.8802 | -2.8726 | -2.8040 |

Load errors are MW; price errors are USD/MWh. Derived net-load forecasts use the same own wind/solar forecasts in both versions. Regional bottom-up forecasts sum the eight regional forecasts; source sum residuals are recorded in load_audit.json. None of the same-delivery regional actuals enters the predictors.

DA uses 38 → 46 physical inputs; RT uses 35 → 43 without gas or 38 → 46 with gas. Calendar-only references are unchanged. No hyperparameter search or architecture change. Existing own renewable forecasts are research inputs, not official ERCOT STWPF/STPPF.

2025 results are development results. The 2026 DA reconstruction reuses the known 720-hour sample. No new untouched test or trading-profit claim.

Publication records: data/raw/load_archive/publication_manifest.json. Per-issue evidence: data/feature_store/regional_history_inputs.parquet and availability_audit.json. Original observation tables and protected regional/storage history remain unchanged; hourly has added profile/audit columns only.
