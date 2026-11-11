# Active data

`hourly_net_load.csv` contains the 2021-2025 main history, local weather/gas inputs, available own OOF forecasts and protected regional/storage values. Its observations and model inputs were not changed during cleanup.

- `processed/`: original main history, native load, DA/RT labels and the actual wind/solar intermediate needed by history generation.
- `feature_store/`: main temperature/regional-weather/gas ledgers, own OOF MW forecasts and official forecast samples/vintages. Publication and availability metadata remain separate from delivery time.
- `raw/`: original load/fuel/price sources, official forecast snapshots and source manifests. Recovered 2021-2025 DA/RT archives match Adi's source hashes. The 2026 DA annual snapshot is stored separately.
- `preserved/regional_load_and_storage.*`: complete original eight-zone load and storage-charging history, including 2026; checked against superseded CSVs before their deletion. Related raw sources are retained.
- `evaluation_inputs/da_2026/`: original 720-hour inputs and target labels. These outcomes are known and are not a fresh holdout.
- `reference_predictions/`: non-DA reference predictions retained for the remaining studies.

Data generation is documented in `code/DATA_LINEAGE.md`; `code/data_pipeline.py` rebuilds hourly using local inputs. Large originals absent from the handoff remain absent; no substitutes or publication timestamps were invented. Own forecasts are not ERCOT-issued STWPF/STPPF.

`source_integrity.json` records hashes used to verify retained raw sources and preserved regional/storage history. The original handoff remains read-only. Necessary DA baseline prediction tables for the regional-history comparison are in `evaluation_inputs/regional_history_da_baseline/`.
