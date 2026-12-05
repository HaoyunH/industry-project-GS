# Two-part LSTM

**Inputs → model → output.** Eight consecutive 15-minute issue-time snapshots go into each of two separately trained LSTMs. An LSTM is a neural network that can retain or discard parts of the earlier snapshots as it reads forward. The statewide and local targets and their starting prices are the same as in [LightGBM](../lightgbm/README.md). The two model outputs sum to the North Hub forecast.

Each snapshot has 12 inputs. Prices and spreads include older North Hub settlement, the cleared day-ahead price gap, the older peer-hub price and North-to-peer difference, the latest statewide energy plus adder, the recent statewide energy price change, and the older North-to-statewide difference. Grid inputs are the latest reliability adder, change in the upper dispatch limit, and current lower dispatch limit. Time of day and weekday complete the row. Scaling is fitted on the training set and preserved with the weights.

Training uses the same 17,199 January–June 2026 quarters as the tree. The 13,155 July–November test quarters give **$3.47/MWh** MAE with the one-minute archive delay and **$4.16/MWh** at five minutes. The observed tree–LSTM difference is small relative to its paired uncertainty. [Fit and sequence fields](../../../../powerforecast/rt15_basis_model_comparison.py) · [Frozen weights](../models) · [Paired uncertainty](../results/paired_mae.csv)
