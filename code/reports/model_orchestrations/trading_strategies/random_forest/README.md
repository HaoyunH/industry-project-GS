# Random Forest sell candidate

**Inputs → model → output:** calendar/Fourier terms, forecast temperature, own load/wind/solar/net load, published regional history, eligible RT/DA price lags and recent summaries, plus planning headroom → two frozen Random Forest regressions → hourly North Hub RT price and RT-minus-DA spread in USD/MWh.

Each regression averages 150 trees with at least 40 training observations per leaf, 80% candidate-feature fraction and seed 17. Imputation and scaling fit only training data. The model trains in 2023. The $5/MWh block trigger buffer is selected on 2024 and frozen for 2025. Exact feature lists and binary hashes are in the parent `contract.json`.

When mean predicted peak RT-minus-DA < -$6/MWh, propose sells for HE07–22. Hourly limits are predicted RT + $6, floored at -$50. These limits and risk requests are formed before observing DA clearing prices. A historical filled sell earns DA minus RT less the assumed charge. Hours may fill independently.

On the common-account 2025 replay at $1/MWh cost: 19/23 traded days profitable, $2,591.26 net, $253.86 maximum drawdown, 128MWh filled. This is selective and a small sample. The median earns more dollars with more exposure. Residual-jump-tail sizing earns $1,508.08 with $128.39 drawdown and 72.02MWh; it is not an exposure-matched proof of better sizing. No new strategy-specific global SHAP study is claimed.

Artifacts: `../random_forest_rt.joblib`, `../random_forest_spread.joblib`. Use the parent inference command with `--model random_forest`. This is a historical research candidate, not a live execution service.
