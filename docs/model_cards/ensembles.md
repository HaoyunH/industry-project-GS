# Forecast averages, voting and stacking

**Inputs → combiner → outputs:** saved parent-model forecasts generated outside the parents' fitting samples → declared aggregation/fit → RT/spread forecasts or an agreement-based position adjustment. Every ensemble must identify its parent run IDs and training clocks.

Two distinct retained experiments must not be conflated:

1. **Long-history combinations:** equal mean and median across nine fitted models (OLS, ridge, elastic net, forest, LightGBM, XGBoost, ANN, RNN, LSTM) within each feature group/window. These are not an exact four-member ANN/LightGBM/OLS/median ensemble. Each combination receives its own validation-selected strategy thresholds.
2. **Recent family/meta experiment:** naive (recent median), linear (ridge/OLS/elastic net), trees (forest/LightGBM/XGBoost) and neural (ANN/RNN/LSTM) groups. Base training is 2023, meta training uses 2024 base-out-of-training forecasts with three chronological validation windows and label-readiness purges. Ridge alpha is 100. The evaluation uses 333 common 2025 and 336 common 2026 days, already inspected.

Family consensus requests 0MW below 3/4 family agreement, 0.5MW for 3/4, and 1MW for 4/4, subject to common controls. Agreement is a heuristic, not a probability. The ridge stack's saved buy/sell enablement can differ from the family mean; a combiner is also a different trading policy.

The original family/stacking comparisons did not establish a consistent ensemble advantage. Recompute matched metrics locally rather than copying earlier tables into a new run. Models share data/features, so their mistakes may be correlated. Averaging can dilute a useful specialist; fitted weights can overfit a small meta sample.

**Explainability:** report parent predictions, weights/family votes and final action side by side. A combiner's SHAP attribution to parent outputs is not attribution to the original physical inputs or evidence of independent confirmation.

**Source:** `src/powerforecast/trading_ensemble.py`; long-history `combined_mean`/`combined_median` procedures in `trading_physical_history.py`. Meta-fold audits, resolved contracts, weights, overlay metrics and ledgers are generated locally and excluded from Git. An exact four-member ensemble remains a proposed experiment unless an explicitly configured local run establishes it.
