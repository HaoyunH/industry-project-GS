# Model catalogue

Model names do not uniquely identify an experiment. Always retain `(model, target, feature_group, window, data_version, strategy/account_version, period, cost)` with a result. [Experiment map](EXPERIMENTS.md) locates source procedures; [assumptions](BACKTEST_ASSUMPTIONS.md) define comparable cohorts.

| Family | What enters → what is estimated → output | Model card |
|---|---|---|
| Seasonal naive/median | Prior eligible corresponding prices → empirical seasonal profile → RT and optional DA/spread baseline | [Baselines](model_cards/baselines.md) |
| OLS/ridge/elastic net/Fourier | Calendar, eligible prices and selected physical/weather groups → linear coefficients/regularised regression → price or spread | [Linear](model_cards/linear.md) |
| AR/ARMA and stochastic | Past prices or residuals → persistence, volatility, jumps/regimes → forecast or scenarios | [Mathematical](model_cards/mathematical.md) |
| Random forest/LightGBM/XGBoost | Same declared feature groups → nonlinear trees → RT and spread, or quantiles in separate studies | [Trees](model_cards/trees.md) |
| ANN/RNN/LSTM | Declared covariate rows/day curves → finite neural fit → RT and spread | [Neural](model_cards/neural.md) |
| RT15 change/two-part models | Cutoff-aligned price/grid snapshots → price correction or statewide/local decomposition → next-quarter North Hub SPP | [RT15](model_cards/rt15.md) |
| Ensembles | Earlier-out-of-training model forecasts → average, median, consensus or fitted weights → forecast/sizing decision | [Ensembles](model_cards/ensembles.md) |
| DQN/A2C/PPO | Eligible price/grid/model state plus account history → nine-action policy around frozen LightGBM limits → buy/sell/hold and buffer | [RL](model_cards/rl.md) |

## Source map

- Long-history source: `trading_physical_history_data.py`, `trading_physical_history.py`; weather extension scripts `build_historical_weather_inputs.py` and `add_recent_physical_history.py`.
- Matched supervised/RL: `trading_rl_history.py`, with 2015 start and parent LightGBM predictions.
- No-percentage-limit and funding: `trading_funding.py`, `trading_capital.py`, `ercot_settlement_cash.py`. These alter accounting/policy evaluation, not forecast weights.
- Older recent price-only extension: `trading_latest.py`; the December 10 output remains separate.
- Earlier hourly/DA, regional load, battery/outage and price-stress procedures remain in the source package and `code/scripts/`. Their generated reports under `code/reports/` remain local and are excluded from Git. Their forecasts, vintages and dates differ from the long-history grid.
- Official ERCOT forecasts, news, weather/precipitation and physical-data probes may be admitted in some short studies and absent/rejected in others. Presence of a downloader does not establish that its data entered a model.

## Interpretation

The selected rolling physical/weather LightGBM is a trading research reference, not universally the best price forecaster, buy specialist, year-specific winner or live strategy. The 15-minute LSTM is a different model and target from the next-day LSTM. Original SHAP plots belong to their saved fitted models; do not reuse them as explanations of later refits without recomputation.

The source-only checkout does not contain data, fitted binaries, predictions, metric tables or presentations. Use the workflow plan/check commands in [HANDOFF](../HANDOFF.md) before fitting or evaluating locally. Generated schemas and audit records must remain local.

The main grid has nine fitted families, mean/median forecast combinations and six price-only controls, across four feature groups and two windows. Early rich-group aliases are not independently trained weather models. Preserve failures, missing coverage and superseded accounting versions alongside successful runs.
