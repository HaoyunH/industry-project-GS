# ERCOT power forecasting

Research on North Hub electricity prices, regional load forecasts, supply buffers, and evening price errors. Real-time (RT) prices are the primary target; day-ahead (DA) prices are retained as an explicitly labeled historical research reference.

**Final project handoff:** [research paper (offline HTML)](code/reports/final_project/FINAL_PROJECT_REPORT.html), [paper source](code/reports/final_project/FINAL_PROJECT_REPORT.md), and [frozen next-day trading strategies with model explainers](code/reports/model_orchestrations/trading_strategies/README.md). This includes matched strategy/median comparisons, mathematical position sizing, original experiment scopes, SHAP limitations and saved evidence. Trading results are historical auction simulations; no live trading or executable futures profitability is established.

This repository includes source code, supplied and collected data, fitted models, saved predictions, evaluation tables, and weekly HTML presentations.

## Start here

| Item | Location |
| --- | --- |
| Week 1 presentation | `week 1 pre/WEEK_1_PRESENTATION.html` |
| Week 2 presentation | `week 2 pre/WEEK_2_PRESENTATION.html` |
| Latest Week 3 presentation | `week 3 pre/WEEK_3_PRESENTATION.html` |
| Interactive notebook | `code/industry project.ipynb` |
| Current regional-load price baseline | `code/reports/regional_sum/` |
| Expanded supply-buffer experiments | `code/reports/market_regimes_extended/` |
| Evening and high-price diagnostics | `code/reports/evening_diagnostics/` |
| Battery, outage and 5 GW experiments | [Research results and next-day forecast](code/reports/battery_outage/RESULTS.md) |
| Model inputs, outputs and saved fits | [Model workflows and 15-minute comparison](code/reports/model_orchestrations/README.md) |

Download or clone the repository and open the HTML files in a browser. The decks include embedded figures and navigation. Week 2 slide 9 switches between daily, weekly, and monthly views. Historical deck text and slide numbering are preserved; the notebook contains some earlier slide references.

## Data and targets

Prices are in USD/MWh; load, generation, and capacity are generally in MW, with selected reported quantities converted to GW. The North Hub settlement point is `HB_NORTH`. Hourly RT labels average four 15-minute settlement intervals, with interval completeness and daylight-saving checks retained in the data-processing code.

| Directory or table | Contents |
| --- | --- |
| `data/hourly_net_load.csv` | Main 2021–2025 hourly history, observed quantities, weather/gas inputs, available own forecasts, and regional history features |
| `data/raw/` | Native-load archives, DA/RT price archives, fuel-mix sources, SARA/MORA workbooks, official forecast samples, and source/publication manifests |
| `data/processed/` | Normalized observations and model history |
| `data/feature_store/` | Weather and gas vintage ledgers, own out-of-sample power forecasts, regional forecasts/history profiles, and capacity ledgers |
| `data/preserved/` | Full eight-region actual-load and storage-charging histories, including retained observations beyond the main table |
| `data/evaluation_inputs/da_2026/` | Frozen inputs and labels for the 720-hour historical DA replay |
| `data/reference_predictions/` | Retained non-DA reference prediction tables |
| `data/evaluation_inputs/regional_history_da_baseline/` | Four necessary baseline prediction tables for the retained regional-history comparison |

The eight regions are Coast, East, Far West, North, North Central, Southern, South Central, and West. Storage charging is preserved as an observation, not used as a model predictor. `code/DATA_LINEAGE.md` documents producers and source paths. Source manifests and preservation hashes are retained for provenance.

Some original raw weather archives and component-training publication records were not supplied. Existing processed tables and forecasts are included, but complete upstream reconstruction cannot be promised from this snapshot alone. Missing originals must not be replaced silently.

## Forecast design and timing

- The forecast issue time is 09:00 America/Chicago on the preceding calendar day. UTC keys distinguish repeated fall-back hours; native days have 23, 24, or 25 hours.
- Eight regional LightGBM models predict actual regional load; their hourly sum supplies the current system-load forecast. Wind and solar forecasts in the saved historical experiments are system-level own-model forecasts. Forecast net load is forecast load minus forecast wind minus forecast solar.
- Regional history predictors are published annual-history profiles, admitted using publication metadata plus a collection buffer. They are not contemporaneous regional actual loads.
- DA predictors exclude raw temperature and retain heating/cooling measures, calendar terms, forecast power quantities, regional history, and a historical Henry Hub gas proxy. The default RT specification excludes gas. No storage or target-hour actual quantities enter the predictors.
- High load means forecast load at or above the training sample's 75th percentile. The threshold is learned from the training period and held fixed for the following evaluation period.
- The capacity proxy combines seasonal SARA and monthly MORA planning estimates: expected conventional capacity after thermal outages, excluding storage and imports. Buffer = conventional capacity + forecast wind + forecast solar − forecast load. Additional inputs express the buffer as a supply fraction and its shortfall below 5 GW.
- Capacity values are planning scenarios, not actual hourly operating reserves. The later hourly-capacity archive investigation has not been incorporated into these scores.
- No practical availability of a 60-lag quote window is assumed. Historical price-lag studies remain separate research diagnostics.

**Official renewable-vintage policy:** new desk-oriented work should use ERCOT STWPF/STPPF versions published by the issue time. The included historical comparison uses explicitly labeled own forecasts and is not an official-vintage desk backtest. Official samples and their adapters are included; they have not yet replaced the historical inputs in the reported scores. ERCOT potential-generation forecasts and realized output are different quantities, especially under curtailment.

## Models and evaluation periods

The main price comparisons use transformed OLS, ridge, LightGBM, MLP, and LSTM. Supply-buffer experiments compare a unified model, separate high/low-load models, a unified model with buffer features, and separate models with buffer features. Model definitions, losses, fixed seeds, training budgets, and saved feature lists are retained in the code and fitted bundles. Additional Week 2 work includes AR/ARMA, dynamic regression, mean reversion, jumps, GARCH, Markov diagnostics, and grouped SHAP examples.

| Role | Retained price-model period |
| --- | --- |
| Initial training inputs | April–December 2023 |
| 2024 evaluation | February–December 2024; training on 2023 |
| 2025 evaluation | February–December 2025, excluding October 21; training on 2023–2024 |
| 2026 DA historical replay | September 21–October 20, 2026; 720 hours; training on 2023–2025 |

Upstream power-model history begins earlier than the price-model training inputs. Annual folds and publication admission are recorded in their audits. The 2025 results are development results; the 2026 window has already been inspected and is not an untouched test or a full-year evaluation. Broader 2026 raw labels do not imply complete forecast inputs or valid historical model versions for all of 2026.

## Latest findings

- Supply buffers help some models, but high/low-load splits do not consistently improve MAE. In 2025, DA LSTM MAE falls from 14.91 to 10.88 with the buffer; RT MLP falls from 15.93 to 14.27. The original RT OLS remains lower at 13.39 in that comparison.
- Results vary across years. In particular, the DA LSTM buffer gain in 2025 does not carry over to 2024. Experiments use a single seed and do not establish robustness across retraining runs.
- Evening errors remain large. High load is more difficult when accompanied by a low planning buffer or a fast forecast net-load ramp. Fast ramp uses consecutive 3-hour increases within the same forecast-issue curve and a training-only threshold.
- Replacing power forecasts with future actuals in frozen models explains only part of the price errors. This is retrospective sensitivity analysis, not a deployable forecast, causal decomposition, or performance bound.
- Neither a plant-efficiency mechanism nor the cause of a particular price spike has been established. Hourly supply availability and official forecast vintages remain next steps.

Exact metrics, sample counts, thresholds, prediction parity checks, and limitations are in the report CSVs and JSON audits.

## Repository map

`code/powerforecast/` contains ingestion, normalization, publication admission, weather/gas processing, regional load, price models, capacity experiments, SHAP, and diagnostics. `code/scripts/` contains runnable helpers. `code/tests/` checks data reconstruction, timing, daylight saving, feature admission, and model contracts.

`code/reports/regional_history/` contains matched regional-history comparisons. Its DA baseline predictions live in `data/evaluation_inputs/regional_history_da_baseline/`. `code/reports/power_components/` contains upstream forecast metrics and publication metadata. Frozen 2026 inputs live in `data/evaluation_inputs/da_2026/`. Buffer experiments reuse their own full-sample runs in `code/reports/market_regimes_extended/`.

`data/source_integrity.json` records hashes of raw sources and the preserved regional/storage histories for the integrity tests. Runtime paths use this repository's code and data.

## Setup

Use Python 3.12 and Git LFS. Fitted model files are stored with LFS; data tables and source archives are included directly.

```sh
git lfs install
git clone <repository-url>
cd <repository-directory>
git lfs pull
python -m venv code/.venv
```

Activate the environment (`code/.venv/Scripts/Activate.ps1` on Windows; `source code/.venv/bin/activate` on macOS/Linux), then run:

```sh
python -m pip install -r code/requirements.txt
python -m pip install --no-deps -e ./code
python code/scripts/setup_data_link.py
```

The setup helper creates `code/data` as a local junction on Windows or a relative symbolic link elsewhere, pointing to the repository's `data/`. It does not copy data or access a handoff folder. Exact historical package versions are recorded in `code/requirements.txt` and runtime evidence; saved binaries may require a compatible environment.

## Inspect and reproduce

Open `code/industry project.ipynb` after setup. Training is disabled by default; the notebook reads existing results and checks the hourly history.

Run from `code/` with the environment activated:

```sh
python -m pytest -q
python data_pipeline.py --output work/hourly_rebuilt.csv
```

The following commands are explicit regeneration steps and can overwrite the corresponding report outputs. They are not needed to view the saved results.

```sh
# Regional load forecasts, followed by the current DA/RT baseline
python -m powerforecast.regional_load
python current_prices.py

# Capacity collection may download current source objects
python -m powerforecast.capacity_buffer
python -m powerforecast.price_regimes diagnose
python -m powerforecast.price_regimes fit
python -m powerforecast.price_regimes compare

# Diagnostic sensitivity analysis using existing frozen fitted models
python -m powerforecast.evening_diagnostics

# Rebuild the Week 2 HTML after refreshing its source results
python presentations/week2/build_week2.py
```

Raw-data regeneration requires original archives that are not all included; the stage listing reports missing inputs before execution. Current price fits use the included forecast tables and frozen replay inputs. Recollection can retrieve revised source objects and does not recreate an original historical vintage automatically. Preserve the shipped snapshot for exact comparison with the presentations. Week 1 and Week 3 HTML files are retained snapshots; no general rebuild command is claimed for them.

## Data provenance and access

Underlying market data and reports originate from ERCOT; weather inputs originate from NOAA HRRR and the historical gas proxy from ALFRED. Source URLs, retrieval/publication metadata, and limitations are recorded with the data. Inclusion here does not change third-party data terms or assert that historical revisions are fully certified. No API credentials or local login state are included.
