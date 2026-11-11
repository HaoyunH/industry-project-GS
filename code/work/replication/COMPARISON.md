# Model replication

Scores below are newly rerun; reference scores were backed up before fitting.
Retained model implementations, parameters and model-library versions were preserved. Windows/native runtimes can differ from the original macOS environment.
All 2025/2026 outcomes are already known; this is a replication, not a fresh holdout.

## Stage status

- physical_prices: completed
- physical_neural: completed
- realtime: completed
- ar_arma: completed
- stochastic: completed
- physical_components: skipped_missing_data; data/processed/renewable_weather_daily, data/raw/generation_year_archives
- da2026_tabular: completed
- da2026_neural: completed

## Comparison

| Stage | Score rows | Match within 1e-6 | Largest absolute MAE difference | Same count |
|---|---:|---:|---:|---|
| ar_arma | 24 | 20 | 0.000032 | True |
| da2026 | 7 | 4 | 0.222109 | True |
| physical_neural | 4 | 0 | 1.814105 | True |
| physical_prices | 18 | 16 | 0.823414 | True |
| realtime | 20 | 12 | 0.393886 | True |
| stochastic | 3 | 3 | 0.000000 | True |

Differences are reported, not tuned away. Missing raw component-training archives are not replaced with future actuals.
The retained models and parameters are unchanged; unused helper branches were removed. Scoped checks are recorded in verification.json. Model-library versions match, while Python patch/platform differ.
Each stage log and any per-model failure table must also be checked; a completed script may contain individual failed candidates.
See model_comparison.csv for MAE/RMSE/bias and sample counts; the main price unit is USD/MWh, power-target errors are MW.
