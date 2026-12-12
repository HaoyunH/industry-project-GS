> Historical workflow notes. All data/models/results mentioned below are now **local only**. Follow the root README and HANDOFF.md for current orchestration; no datasets are distributed in this Git tree.

# Main-line data generation

Data-generation code and model fitting have separate entry points.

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
| Frozen 2026 evaluation | `physical_holdout.py` | Retained input tables/targets under `data/evaluation_inputs/da_2026` and frozen physical inputs under the same data directory |
| Current hourly table | `data_pipeline.py: build_hourly` | Local processed/feature-store tables and the protected regional/storage history |
| Protected regional/storage history | `preserved_history.py` | Original parser functions; load/fuel source workbooks retained |

Source manifests identify the 2021–2025 DA and RT archives. The 2026 annual DA snapshot is separate from the frozen evaluation labels; its inclusion is not a forecast-time availability claim.

The preserved table has 51,119 hourly keys. Its full history, CSV export and raw sources are included; the main table covers 2021–2025.

Some original inputs were never shipped: full raw HRRR archives, component-training annual-file metadata and certain original observational-context files. Their producers remain, and the supplied processed tables remain usable. Retaining code does not certify those absent originals or create their historical publication timestamps.

To rebuild the current hourly table without overwriting it, from the project folder:

```powershell
code/.venv/Scripts/python.exe code/data_pipeline.py --output code/work/hourly_rebuilt.csv
```

`build_hourly()` can instead be called without an output path to verify the result in memory. Its numeric columns were checked against the current 43,824 × 88 table. Original raw-generation functions are available directly in the modules above; they are not automatically executed by the notebook.

Source integrity checks use `data/source_integrity.json`. Raw sources, source publication manifests and preserved regional/storage histories are included.
