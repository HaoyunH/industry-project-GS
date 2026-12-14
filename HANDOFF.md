# Source-only research handoff

This Git repository contains the source, experiment configurations, tests and model/strategy documentation needed to orchestrate ERCOT North Hub forecasting research. It does **not** distribute market data, fitted weights, predictions, result tables, generated reports or presentations. Existing local artifacts are preserved; a fresh clone must acquire or prepare the declared prerequisites before fitting.

## Read in this order

1. [Root README](README.md): environment setup and quick start.
2. [Experiments and entry points](docs/EXPERIMENTS.md): real source procedures and canonical cohort boundaries.
3. [Model catalogue](docs/MODEL_CATALOG.md): inputs, targets, training procedure and explainers for every model family.
4. [Data dictionary](docs/DATA_DICTIONARY.md): variable meanings, units, information clocks and forecast provenance.
5. [Backtest assumptions](docs/BACKTEST_ASSUMPTIONS.md): trading arithmetic, selection, account policies and interpretation.

## Inspect a workflow before running it

Use Python 3.12 and the root installation instructions. From the repository root:

```sh
python -m powerforecast.orchestrate list
python -m powerforecast.orchestrate plan --workflow main_history
python -m powerforecast.orchestrate check --workflow main_history
```

`plan` shows the stages and prerequisites; `check` identifies missing local inputs/dependencies before expensive work. Run a named stage from that plan using `python -m powerforecast.orchestrate run --workflow main_history --stage STAGE_NAME`, replacing `STAGE_NAME` with the listed stage. Follow declared dependencies rather than invoking every module in arbitrary order. A successful prerequisite check does not certify historical publication vintages or trading execution.

## Repository and local workspace boundary

| Versioned source | Local only; excluded from Git |
|---|---|
| `src/powerforecast/`: ingestion, features, models, strategies and orchestration | `data/`: downloaded and processed observations/features |
| `configs/`: workflow/model/strategy settings | `output/`, `runs/`: fits, predictions, metrics, audits and ledgers |
| `code/scripts/`, tests, environment specifications | `code/reports/`, `presentations/`: generated research reports and decks |
| `docs/` and this handoff | `.env`, keys, credentials, confidential source material and external binaries |

`code/powerforecast` is a compatibility link to the canonical `src/powerforecast` package. Source procedures can still write legacy local paths; those paths are not bundled evidence or promised files in a clone. Obtain any shared historical data through an authorised route outside Git, or reconstruct it using the appropriate source procedures. Never replace missing historical forecasts with future actuals to make a run succeed.

## Candidate to inspect first

If switching an older data-bearing checkout to this branch, first preserve its data and generated artifacts outside the checkout. Git removes formerly tracked files when applying their removal from the source tree. In the author's active workspace, the original artifact directories have already been moved to a separate local store and ignored compatibility links preserve the existing research paths. No shared Git history is rewritten.

The selected supervised trading reference is rolling-three-year LightGBM, input group `physical_history_weather_2021`, predicting RT and RT-minus-DA separately. Its historical 2026 procedure trains January 1, 2022–December 30, 2024, validates January 1–December 30, 2025 and tests January 1–December 3, 2026. Rich-weather tests begin only in 2023; earlier years explicitly alias the physical-history version. See the [tree model card](docs/model_cards/trees.md).

The [experiment map](docs/EXPERIMENTS.md) distinguishes the 2011-start grid, 2015-start matched comparison, no-percentage-limit replay, December 10 price-only extension and separate RT15 experiments. Their periods, policies and models differ; do not pool them or label an older price-only extension as the current richer model.

## What to preserve when running locally

Record the source revision, resolved config, dependency versions and seeds; data-source version/hash and availability policy; actual train/validation/test membership; saved preprocessing/weights; prediction issue and delivery clocks; strategy decisions/limits/fills; account/cost conventions; metrics and failures. Keep these generated records locally, outside the Git source commit. Parent-model forecasts used for stacking or RL must be traceable and generated outside the parent fitting sample.

## Before a desk trial

This code produces research proposals and transmits no orders. Freeze an approved model/strategy version and run prospectively timestamped paper orders. Reconcile input vintages, source latency, auction acceptance, fees and funded exposure rules with the desk. Source reproducibility is not evidence that a strategy is approved or ready for live trading.
