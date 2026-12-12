# AR/ARMA, seasonality and stochastic risk models

These studies have different purposes. A stochastic scenario model is not automatically a superior point forecaster or a profitable trading rule.

| Model | Inputs → fitted quantity → output/use |
|---|---|
| AR(1), ARMA(1,1) long-history controls | Completed daily peak-average prices/spreads → autoregressive/moving-average parameters → next eligible daily peak forecast, repeated across hourly rows |
| Dynamic regression / ARIMAX-style studies | Eligible lagged target and covariates → serial dependence plus explanatory effects → price/load forecast |
| Fourier regression | Calendar phase → sine/cosine coefficients → seasonal component/forecast |
| Mean reversion / OU | Seasonally adjusted residuals → reversion and diffusion parameters → conditional mean/variance and scenarios |
| Jump extensions | Residual changes → jump frequency/size assumptions in addition to diffusion → stress/tail scenarios and sizing challengers |
| GARCH | Conditional-mean residuals → changing variance → volatility/interval forecast, not necessarily an improved mean |
| Regime diagnostics | Price/residual history → latent/state-conditioned behavior → regime probabilities/diagnostics |

The main AR controls use the last completed D−2 state at the prior-day 09:00 issue, filtered without future smoothing. They are flat hourly controls deliberately fitted to the daily 16-hour peak mean, not full hourly-seasonal ARMA models. See `classical` in `trading_physical_history.py` and state-transition logic in `trading_walkforward.py`.

Original stochastic/price-regime and mathematical-sizing procedures are in `src/powerforecast/stochastic.py`, `price_regimes.py` and `trading_jump_sizing.py`. Their calibration windows, convergence, distribution assumptions and cost/account rules must be written into generated local run audits. Those fitted parameters, scenarios, reports and result tables are not included in Git. Do not transfer a fitted risk distribution to another horizon without recalibration.

**Assumptions/limits:** stationarity or stable residual structure is a hypothesis to test. Negative prices make an unqualified log-price transformation invalid. Simple Gaussian/constant-jump models can badly misrepresent scarcity tails. Estimated regimes are statistical summaries, not proven physical mechanisms. Differencing is not automatically required merely because the series is a price; it changes the target and must be justified.

**Explainability:** equations, parameters with units, seasonal/residual plots, likelihood/convergence and prediction-interval calibration. Scenario distributions and risk-size outputs should be separated from realised PnL. Parameter confidence does not certify future extreme-loss bounds.
