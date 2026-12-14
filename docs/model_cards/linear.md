# OLS, ridge, elastic net and Fourier regression

**Inputs → model → output:** the run's calendar/price/physical/weather columns → a fitted linear combination → RT price or RT−DA spread. Fourier-only OLS retains seasonal calendar terms. Separate earlier experiments include median-residual corrections and transformed target specifications; do not assume those transformations appear in the long-history raw-target OLS.

| Model | Difference |
|---|---|
| OLS | Minimises squared residuals without coefficient penalty |
| Ridge | Adds a squared-coefficient penalty, reducing instability from overlapping predictors |
| Elastic net | Combines squared and absolute coefficient penalties |
| Fourier OLS | Uses sine/cosine seasonal terms rather than the complete feature set |

In the long-history grid, mean imputation with missingness indicators and standardisation are fitted on training data; targets are raw RT levels or raw spreads. Read exact penalties and feature lists from each saved estimator. For 2026 rolling folds, train 2022–December 30, 2024, validate 2025 through December 30 and test 2026 through December 3, with boundary purges.

**Assumptions and limits:** a linear conditional relationship is restrictive. OLS forecasting does not require normally distributed prices. Classical coefficient significance claims additionally require appropriate residual assumptions; time dependence, heteroskedasticity and collinearity must be examined. Scaling is not proof that those assumptions hold. Correlated weather/net-load/physical columns make individual coefficients difficult to interpret.

**Explainability:** coefficients in their transformed feature space, residual/seasonal diagnostics and run-specific linear SHAP values. Report the feature units and preprocessing. Neither coefficient sign nor SHAP establishes causality.

**Source:** `src/powerforecast/trading_physical_history.py`, estimator definitions in `src/powerforecast/trading_physical_comparison.py`, and original dynamic-regression modules. Generate preprocessing, coefficients, diagnostics and result tables locally; those artifacts are excluded from Git. A simpler median-residual regression is a challenger, not a synonym for all OLS runs.
