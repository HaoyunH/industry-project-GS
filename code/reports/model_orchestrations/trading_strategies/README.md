# Frozen next-day trading research handoff

These are **historically simulated candidate strategies**, not live positions or certified executable returns. The current handoff includes three sell signals, a common-account risk replay, sizing challengers, fitted mathematical risk parameters and an evidence-linked project paper.

## Start here

- [Entire-project research paper, offline HTML](../../final_project/FINAL_PROJECT_REPORT.html) and [Markdown](../../final_project/FINAL_PROJECT_REPORT.md).
- [Random Forest explanation](random_forest/README.md), [XGBoost explanation](xgboost/README.md), [recent-median explanation](recent_median/README.md).
- [Exact inputs, frozen thresholds and artifact checksums](contract.json).
- [Common-account strategy results](../../final_project/strategy_comparison.csv) and [paired median comparison](../../final_project/median_paired_comparison.csv).
- [Account and quantity rules](../position_sizing/README.md), [mathematical sizing](../mathematical_sizing/README.md).

## Common process

At 09:00 Central on the previous day, use eligible historical prices and future-known forecast features. Forecast tomorrow's hourly RT level and RT-minus-DA spread. If the predicted mean peak spread is below minus the strategy buffer minus $1/MWh, propose financial sell offers for HE07–22. Each limit is predicted RT + buffer + $1, with a -$50/MWh floor. Hours clear independently. Filled sells earn DA minus RT minus the assumed per-MWh charge. The historical replay requires strictly better clearing prices; ties are unfilled. Market participation, allocation, fees and capital requirements remain unverified.

Train price estimators on 2023; select buffers on 2024; replay the already-researched 2025 period. These are not the operational 15-minute estimators. Tomorrow's cleared DA price, tomorrow's dispatch and tomorrow's actual weather/power cannot enter the prior-morning input. Expanded RF/XGB use a published planning-headroom proxy, not measured future reserves. No battery effect is claimed in their training features.

## Offline inference

Use Python 3.12, `git lfs pull` and `python -m pip install -e './code[trading]'`. Only load trusted checkout joblib files. From the repository root:

```sh
PYTHONPATH=code python -m powerforecast.trading_strategy_inference \
  --model random_forest \
  --input code/reports/model_orchestrations/trading_strategies/example_as_of_features.csv \
  --output output/example_rf_orders.csv
```

Choose `xgboost` or `recent_median` for the other rules. The August 12, 2025 CSV contains historical features, not a live recommendation. The expected-orders file allows parity checking without target labels. Inference checks offsets, prior-day issuance, full peak coverage, declared availability and artifact hashes. It cannot authenticate the values or original vintage supplied by a caller. It outputs **unsigned research proposals**, not exchange orders. Apply the common account/sizing rules before treating a quantity as admissible; nothing transmits an order.

The recent baseline recomputes rolling medians outside this inference entry point using `hourly_price_challengers.recent_shape`: same-hour observations shifted 2–28 exact UTC days. The supplied feature CSV includes those results. The exact numeric feature lists for RF/XGB are stored per target in `contract.json`; inference reorders columns by each saved bundle.

## Evidence

`evidence/` includes selected common-account constant-quantity and residual-jump-tail hourly/daily ledgers, hit rates, source feature audits, fitting windows, residual parameters and probability calibration. Fields include issue/delivery clocks, submitted and filled quantities, limit, forecast, actual DA/RT labels, P&L, risk estimates and cash/reserve accounting. Labels are evaluation evidence only. The $5m account, seven-calendar-day cash lock and 0.01MW granularity are research assumptions, not ICE margin or lot specifications.

Fitted RF/XGB binaries use Git LFS. Runtime versions are in `runtime_versions.json`; broad dependency ranges do not promise binary compatibility. Existing 15-minute native LightGBM/NumPy artifacts remain under `../rt15_current/`.

The HTML paper can be read independently. Regenerating all experiments needs ignored `output/` caches and source archives not duplicated in this handoff; the paper's evidence register lists original paths and hashes. No `.env`, API key, confidential slide or anonymous data-service session is included.
