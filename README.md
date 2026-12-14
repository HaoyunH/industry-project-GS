# ERCOT forecasting and DA/RT strategy research

**Source-only repository:** code,experiment configurations,orchestration procedures,tests and model documentation. Data,trained weights,predictions,metrics,reports and presentations stay on the local machine and are excluded from Git.

Start with [HANDOFF.md](HANDOFF.md),[experiment procedures](docs/EXPERIMENTS.md),[model catalogue](docs/MODEL_CATALOG.md),[data dictionary](docs/DATA_DICTIONARY.md) and [backtest assumptions](docs/BACKTEST_ASSUMPTIONS.md).

## Setup

Use Python3.12. A shallow clone of the approved source-only branch avoids downloading earlier data-bearing Git history.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[research,dev]'
# Optional RL: python -m pip install -e '.[rl]'
```

`requirements/research-lock.txt` and `requirements/rl-lock.txt` record direct dependency versions. [Environment metadata](requirements/environment.json) describes the tested environment; transitive dependencies and cross-platform numerical identity are not fully locked. Credentials belong in a local ignored `.env`.

## Run a model

```sh
python -m powerforecast.orchestrate list
python -m powerforecast.orchestrate plan --workflow selected_trading
python -m powerforecast.orchestrate check --workflow selected_trading
python -m powerforecast.orchestrate run --workflow selected_trading --model lightgbm --stage all
```

The selected workflow reads **local** prepared price/features tables, fits separate RT and RT-minus-DA models, selects thresholds using validation only,backtests the test period and writes a local report. Each new run records its resolved settings,input/source hashes,actual splits,weights,predictions,orders and metrics under `output/orchestrated/<run_id>/`. Nothing is uploaded.

Run stages separately with `--stage fit`, then `validate`,`backtest` and `report` using the recorded `--run-id`. A missing input stops the procedure rather than substituting future observations or silently downloading a newer data version. [Workflow configs](configs/workflows/) specify prerequisites and commands; [experiment procedures](docs/EXPERIMENTS.md) explain ingestion and legacy studies.

The selected 2026 configuration trains **2022-01-01–2024-12-30**,validates **2025-01-01–2025-12-30**,and tests **2026-01-01–2026-12-03**. It has146 specified input columns and separate fitted RT/spread targets. The new workflow selects thresholds using its declared no-percentage-cap validation rules; it does not silently claim parity with earlier differently constrained accounts. Change the config and create a new run to study another period.

Other workflows cover the historical model grid,RL,ensembles andRT15 studies. Legacy stages must be selected explicitly and may reuse existing local caches; their original prerequisite datasets and study clocks still apply. RT15 configs contain local snapshot paths that must be configured for the chosen cohort.

## Layout

```text
src/powerforecast/      ingestion,features,models,trading,evaluation,orchestration
configs/               model parameters,feature lists,workflow stages,strategy rules
docs/                  model cards,inputs/outputs,splits,assumptions,procedure map
code/scripts/          historical research and report entrypoints
tests/                 portable tests using generated fixtures
code/tests/            original research tests; some require local datasets
requirements/          recorded environment specifications
```

`code/powerforecast` remains a compatibility link to `src/powerforecast`. `code/data` points to the local `data/` directory. All `data/`,`output/`,`runs/`,`code/reports/` and `presentations/` contents are ignored. Removing them from Git tracking does **not** delete the local files. Earlier committed datasets remain in shared Git history; this PR does not rewrite that history.

## Checks

```sh
python -m pytest tests -q            # portable source/contracts, no supplied data
python -m pytest code/tests -q       # original checks with local research data
```

CI checks the source-only boundary and portable orchestration contracts. Full training and data-dependent tests run locally. The model cards distinguish own physical forecasts from ERCOT forecasts,original-vintage limitations,weather coverage,day-ahead versusRT15 neural models and exploratory versus untouched evaluation. This repository produces research simulations,not live orders.
