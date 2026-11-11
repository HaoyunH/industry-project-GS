# Week 2 models

Open `industry project.ipynb` with **Python (ERCOT replication)**. The environment is `.venv`; `requirements.txt` lists dependencies for the retained code.

Scope follows the ten main slides of `presentations/week2/WEEK_2_PRESENTATION.html`. Keep seasonal/physical OLS and ridge, LightGBM, MLP/LSTM, AR/ARMA, dynamic/MA(5) diagnostics, OU/jumps/GARCH and daily Markov diagnostics. Physical SHAP and the ERCOT sample adapter remain. Earlier architecture pilots, weather sequences, holiday, training-window and broad calendar experiments are excluded from active code.

Core model files and parameters are unchanged. Shared modules retain only required functions: `weather_experiments.py` now contains weather alignment, `linear_fuel.py` contains input preparation, and `benchmark.py` retains the median/Fourier/LightGBM references used by the mathematical studies.

All data are preserved: weather/gas version ledgers, OOF physical forecasts, native actuals, regional load/storage, original publication metadata and frozen evaluation inputs. Own forecasts remain distinct from ERCOT STWPF/STPPF. `code/data` points to the project data folder, never to the handoff.

Results and logs are under `work/replication`; the active comparison has 76 score rows. Superseded code backups, temporary files and unused archived datasets were deleted after dependency verification; required generation code remains active. See `cleanup_manifest.json` and `work/data_cleanup/summary.json`. The Adi handoff remains unchanged.

From the project directory:

```powershell
code/.venv/Scripts/python.exe code/rerun_models.py
code/.venv/Scripts/python.exe code/compare_replication.py
```

The batch resumes completed stages; notebook training is disabled by default. Original component training remains blocked by missing archives. Known historical evaluation outcomes are not a fresh holdout.

To recreate the environment, install `requirements.txt` and then `pip install --no-deps -e ./code` from the project directory. Existing unused third-party libraries were not uninstalled.

Data collection, parsing and history generation code are retained; see `DATA_LINEAGE.md`. `data_pipeline.py` rebuilds the current hourly table, and `preserved_history.py` retains the original regional/storage parsers.

DA now excludes raw temperature and retains HDD/CDD (38 full physical inputs). No storage features are used; the preserved charging history is unchanged. `da_temperature.py` reruns the matched ablation and historical 2026 replay into `reports/da_hdd_cdd`, preserving previous local results. See that folder’s `COMPARISON.md` and `old_vs_new.csv`. RT and upstream physical models are unchanged. Legacy temperature columns are supported only when loading old weights.

The active extension uses eight published regional annual-history profiles. Run `regional_experiment.py` for matched load/DA/RT comparisons; see `reports/regional_history/COMPARISON.md`. Features are admitted by publication plus 24h; they are not recent actual-load lags. Earlier raw-temperature and no-region scores remain as baselines. `hourly` also contains profile values and publication-audit columns, with missing values before source availability.


## Current load and price pipeline

`python -m powerforecast.regional_load` builds annual out-of-sample forecasts for all eight regions. DA/RT use their sum as `forecast_load_mw` and recompute net load. Missing or unpublished regional inputs raise an error. `python current_prices.py` reruns the current price models into `reports/regional_sum`; 2026 is a known historical replay. `python presentations/week2/build_week2.py` updates both local HTML copies. The presentation has 13 slides; load results are on slides 4–6. Earlier matched ablations remain in `reports/regional_history`. No storage is used. Renewable inputs remain the explicitly labeled historical own-forecast replication; this does not claim an official ERCOT-vintage desk backtest.
