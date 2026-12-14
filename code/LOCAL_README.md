> Historical workflow notes. All data/models/results mentioned below are now **local only**. Follow the root README and HANDOFF.md for current orchestration; no datasets are distributed in this Git tree.

# Current forecasting workflow

The notebook reads current saved results; model training is disabled by default. Run from the project root after installing `requirements.txt`, installing `code` in editable mode, and running `code/scripts/setup_data_link.py`.

- `reports/regional_sum`: current DA/RT forecasts using the sum of eight regional load forecasts.
- `reports/market_regimes_extended`: full-coverage SARA/MORA buffer and load-regime experiments.
- `reports/evening_diagnostics`: frozen-model evening/high-price diagnostics.
- `reports/regional_history`: retained regional-history comparisons. Four necessary DA baseline prediction CSVs are in `data/evaluation_inputs/regional_history_da_baseline`.
- `reports/power_components`: upstream forecast metrics and source/publication metadata.
- `data/evaluation_inputs/da_2026`: frozen inputs and labels for the 720-hour historical replay.

From `code`, use `python current_prices.py` for current price fits and `python -m powerforecast.regional_load` for regional load inputs. `local_workflow.py` lists individual stages. Model and data-generation modules are in `powerforecast/`.

DA excludes raw temperature and storage predictors. RT is the primary target; DA is a historical reference. Own wind/solar forecasts in saved experiments are explicitly historical research inputs, not ERCOT STWPF/STPPF vintage forecasts. 2025 is development and 2026 is a known historical replay. Missing original archives and historical revision limitations remain documented in the root README.

The handoff source is read-only and is not required at runtime. Raw-source and preserved-history integrity checks use `data/source_integrity.json`.
