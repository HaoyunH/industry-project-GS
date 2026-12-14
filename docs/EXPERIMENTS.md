# Experiments, source entry points and canonical periods

This is a procedural map for the **source-only** repository. Data, fitted models, result CSV/JSON files, reports and presentations are local outputs, not files distributed in Git. Use `python -m powerforecast.orchestrate list`, then `plan` and `check` for the workflow before running a stage. A script may require local artifacts created by another workflow.

## Model and strategy procedures

All module names below are under `src/powerforecast/`. The orchestrator resolves staged calls and prerequisites; these are real implementation locations, not independent commands guaranteed to work on an empty clone.

| Research area | Implementation entry points | Inputs → computation → local outputs |
|---|---|---|
| Public data and hourly price history | `trading_history_data.run`, `trading_walkforward.build_panel`; ingestion modules referenced by their source | Raw public archives → normalisation, native-hour completeness and readiness rules → eligible price panel and source metadata |
| Seasonal physical forecasts/history | `trading_physical_history_data.actuals`, `.build` | Load/fuel archives → monthly Ridge load/wind/solar fits and 49-day-lagged physical columns → own forecast feature tables |
| Main long-history model grid | `trading_physical_history.prepare`, `.forecast`, `.evaluate` | Eligible price/physical panels → annual chronological fits and validation-selected policies → models, predictions, order/account ledgers and metrics |
| Rich weather extension | `code/scripts/build_historical_weather_inputs.py`, `code/scripts/add_recent_physical_history.py` | Original archived weather and mature physical labels → weather-adjusted physical forecasts and explicit early model aliases → richer input/fit outputs |
| Matched RL/supervised strategies | `trading_rl_history.run`, `trading_rl` | Out-of-training supervised forecasts and account states → seed/side validation and continuous policy replay → agents, decisions and metrics |
| No-percentage-limit replay | `trading_funding.run` | Saved matched forecasts/validation choices → restore 1MW proposals without research percentage caps → separate accounting/strategy diagnostics |
| Settlement-calendar cash audit | `ercot_settlement_cash.run` | Local proposals, archived prices and official calendar → DA/RT invoice netting and scheduled cash replay → cash ledgers; not complete participant collateral |
| Recent price-only refresh | `trading_latest.collect`, `.analyze` | Public price reports and older frozen price-only models → unchanged strategy replay → separate extension outputs |
| Forecast ensembles | `trading_ensemble.run` | Earlier-out-of-training parent forecasts → mean/consensus/meta-regression → forecasts, quantities, validation and evaluation outputs |
| Price-only RT15 | `rt15_experiment.compare` | Prior settlements with declared timing policy → fixed price/change models → matched next-quarter errors |
| Two-part RT15 | `rt15_basis_model_comparison.compare` | Cutoff-aligned system/local price and grid snapshots → separate component models → North Hub forecast and component diagnostics |
| Stochastic/price-regime studies | `stochastic`, `price_regimes`; `trading_jump_sizing.run` | Seasonal residuals/price changes → persistence, variance, jumps or regimes → forecasts/scenarios and risk-sizing challengers |
| Original regional-load, DA, battery/outage and SHAP work | Corresponding ingestion/model modules and `code/scripts/` | Study-specific admitted data → original model/ablation/explanation procedure → local report artifacts |

Source signatures and workflow plans define required arguments. Fitting, evaluation, report generation and live data collection are different stages; do not infer that a generated report was re-fitted merely because it exists locally.

## Canonical cohort boundaries

| Cohort | Scope | Training/selection/account distinction |
|---|---|---|
| Long-history grid | 2011–December 3, 2026; December 2010 warmup; 2011/12 provisional; one incomplete 2013 day excluded | Expanding or rolling three-year fits, previous-year validation, next-year test. Original continuous $10m research account and shared controls; 100 alternative model/window paths, not one portfolio. |
| Matched supervised/RL | 2015–December 3, 2026 | Common 2015 start; supervised and agent alternatives share account assumptions. Rolling Y−4..Y−2 training, Y−1 validation, Y testing. |
| No-percentage-limit | Same 2015 cohort | Same forecasts and validation choices; 1MW proposals restored; research percentage caps and drawdown halt removed. Not the original account result. |
| Recent ensemble | 333 matched 2025 days and 336 matched 2026 days | Base fit 2023; meta fit/chronological selection 2024; periods already explored. Separate from long-history mean/median combinations. |
| December 10 extension | 2026 through December 10 | Older price/calendar LightGBM and recent-hour median only, with existing rules. Does not extend the richer physical/weather model. |
| Two-part RT15 | January–June 2026 training; July–November 2026 testing | Matched quarter-hour rows, two-quarter label gap, separate one-/five-minute archive-delay sensitivities. |
| Original RT15/paper studies | Study-specific 2014–15, 2024–25 archives and short original-publication 2026 captures | Different targets, publication assumptions and samples; not an exact reproduction of the paper's node/features/split. |

For the main 2026 rolling fit, actual historical membership is training January 1, 2022–December 30, 2024 (1,095 days), validation January 1–December 30, 2025 (364 days), and testing January 1–December 3, 2026 (337 days). Boundary labels are purged; there is no automatic refit on validation labels. A different period/configuration is a new run, not a silent update to this definition.

## Local audit obligations

Record actual coverage and exclusions, fold membership, source clocks, model aliases, resolved parameters/seeds and hashes in generated local audits. Preserve the December 6 shared-account correction and any superseded result locally; never compare superseded and corrected accounting as equivalent. Data reconstruction may be blocked where original vintages were not retained. A failed prerequisite check is a useful finding, not permission to fabricate inputs.
