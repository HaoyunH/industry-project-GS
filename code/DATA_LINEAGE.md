# Main-line data generation

The generation code is retained independently of model fitting. No downloads or training were run during cleanup. Existing main input tables were not replaced.

| Data | Producer | Upstream source |
|---|---|---|
| Native system and regional load | `load_archive.py`, `load_clean.py` | `data/raw/load_archive/ercot_native_load_*.zip` |
| Actual wind/solar | `public_data.py: fuelmix_hourly` | `data/raw/fuelmix/` |
| North Hub DA labels | `public_data.py: normalize_prices` | `data/raw/prices/`; original manifests retained |
| North Hub RT labels | `context_data.py`, `context_normalize.py` | `data/raw/context/RTMLZHBSPP_*.zip`; four-interval checks retained |
| Combined original history | `research_dataset.py: build_research_dataset` | Native load, DA/RT, fuel and optional-context observations from the original workflow |
| Temperature vintages | `hrrr.py`, `hrrr_grib.py` | Original HRRR archive; existing `hrrr_temperature_vintages.parquet` retained |
| Regional wind/cloud vintages | `renewable_weather.py`, `renewable_grib.py` | HRRR regional points; existing `renewable_weather_vintages.parquet` retained |
| Henry Hub vintages | `gas_vintages.py` | ALFRED historical vintages; existing weekly as-of ledger retained |
| Official ERCOT forecasts | `public_forecasts.py`, `prospective.py`, `ercot_published_forecasts.py`, `scripts/check_published_forecasts.py` | Original CSV/ZIP snapshots, listings and publication/capture metadata |
| Own OOF MW inputs | `physical_price.py: components` | Earlier published annual load/generation labels and archived weather; existing OOF inputs retained |
| Frozen 2026 evaluation | `physical_holdout.py` | Retained input tables/targets under `data/evaluation_inputs/da_2026` and working copies in `reports/physical_price/final2026` |
| Current hourly table | `data_pipeline.py: build_hourly` | Local processed/feature-store tables and the protected regional/storage history |
| Protected regional/storage history | `preserved_history.py` | Original parser functions; load/fuel source workbooks retained |

The 2021–2025 DA and RT ZIPs recovered from the old backup match the hashes in Adi's source manifests. The later 2026 annual DA snapshot is kept separately from the original frozen evaluation labels; it is not a forecast-time availability claim.

The protected table has 51,119 hourly keys. Its values were checked against every superseded hourly CSV before deletion. The full history, its CSV export and raw sources remain; the main table keeps the Adi 2021–2025 period.

Some original inputs were never shipped: full raw HRRR archives, component-training annual-file metadata and certain original observational-context files. Their producers remain, and the supplied processed tables remain usable. Retaining code does not certify those absent originals or create their historical publication timestamps.

To rebuild the current hourly table without overwriting it, from the project folder:

```powershell
code/.venv/Scripts/python.exe code/data_pipeline.py --output code/work/hourly_rebuilt.csv
```

`build_hourly()` can instead be called without an output path to verify the result in memory. Its numeric columns were checked against the current 43,824 × 88 table. Original raw-generation functions are available directly in the modules above; they are not automatically executed by the notebook.

Cleanup records: `work/data_cleanup/deleted_files.csv`, `protected_checks.json`, `retained_sources.json` and `summary.json`. Unused backup datasets and old notebook outputs were removed; required source code remains in the active code directory; unused code backups and temporary folders were subsequently removed. The handoff directory is unchanged.
