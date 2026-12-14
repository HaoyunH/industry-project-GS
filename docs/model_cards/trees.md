# Random forest, LightGBM and XGBoost

**Inputs → model → outputs:** the exact saved feature group → fitted nonlinear decision trees → hourly RT price and a separately fitted RT−DA spread. The strategy uses average peak spread for direction and hourly RT predictions for limits. Forecasting and strategy are separate artifacts.

## Selected rolling LightGBM reference

| Setting | Saved 2026 configuration |
|---|---|
| Group | `physical_history_weather_2021`; 146 pre-imputation feature columns |
| Training | January 1, 2022–December 30, 2024; 1,095 days |
| Validation | January 1–December 30, 2025; 364 days |
| Test | January 1–December 3, 2026; 337 days |
| Trees / leaves | 200 / maximum 11 leaves per tree |
| Learning rate / min leaf observations | 0.035 / 100 |
| L2 penalty / seed | 20 / 17 |
| Preprocessing | Mean imputation with indicators, then standardisation, fitted on training only |
| 2026 matched-rule buy/sell buffers | $40 / $0 per MWh, validation-selected; enabled only after positive side validation profit |

The 146 columns comprise 20 seasonal/calendar, 38 price/history, 8 own seasonal physical forecast/availability, 16 lagged physical-history and 64 weather/richer physical/planning fields. Forecasts are our own, not a full official ERCOT-vintage archive. Before 2023 the richer group explicitly aliases the non-weather physical-history fit. For a new run, the exact locally generated schema/parameters take precedence over these descriptive counts.

The main grid's random forest has 64 trees, depth 8, minimum leaf 40, feature fraction 0.5 and sample fraction 0.7 (`bounded_v2`). Read XGBoost settings and separate earlier tree procedures from their resolved source/configuration; locally generated bundles should preserve those settings. They are not interchangeable with LightGBM.

**Strength/weakness:** trees capture thresholds and interactions without a prescribed linear equation. They can underestimate rare extremes, particularly outside observed training conditions. A low MAE does not establish well-calibrated spike risk, and trade profits depend on which limits fill. Buying/selling buffer differences are strategy choices, not properties of the learning algorithm.

**Explainability:** run-specific tree SHAP values, feature-group ablations and actual decision examples. Highly correlated variables can share attribution. A SHAP value explains a forecast relative to a selected background, not the causal effect of changing the grid.

**Source:** `src/powerforecast/trading_physical_history.py` and `src/powerforecast/trading_physical_comparison.py`. Local fits write `models/<input_version>/<year>/<window>/<group>/` bundles/audits under `output/trading_physical_history/`; none of those data/model/result files is included in Git. The separate December 10 extension procedure requires an older locally fitted `lightgbm_calendar_price` model and different trading rules.
