# Two-part LightGBM

**Inputs → model → output.** One cutoff-aligned row of older North Hub prices, peer-hub prices and spreads, cleared day-ahead price, calendar, system price and changes, reliability adder, upper and lower dispatch limits, and demand-response and emergency-response quantities goes into two sets of decision trees. Each tree model predicts a correction to its own starting price.

- Statewide correction starts from the latest statewide dispatch energy price plus the reliability adder.
- North Hub correction starts from the older North settlement minus the matching older statewide component. The finished difference can be positive or negative.
- Adding the statewide prediction and local difference produces one North Hub price for the next 15-minute settlement.

Train January–June 2026 on 17,199 matched quarters with a two-quarter label gap before the July 1 split. Score July–November on 13,155 matched quarters and 18 spike episodes. MAE is **$3.50/MWh** under the one-minute assumed dispatch delay and **$4.12/MWh** at five minutes. Historical publication vintages were unavailable for many rows. [Fit and input construction](../../../../powerforecast/rt15_basis_model_comparison.py) · [Feature schemas and frozen models](../models) · [Metrics](../results/metrics.csv)
