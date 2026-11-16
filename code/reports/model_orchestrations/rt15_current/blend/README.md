# Equal-weight two-part blend

**Inputs → model → output.** Run the two frozen families at the same cutoff and dispatch delay. Average their statewide predictions and average their North Hub differences. Sum those two averages for the final next-quarter North Hub forecast.

On the 10,179 matched August–November 2026 archive quarters, the equal blend scored **$3.77/MWh** with the one-minute assumed dispatch delay. LSTM scored **$3.82** and LightGBM **$3.87** on those same rows. With five minutes, the blend scored **$4.48** versus **$4.56** for LightGBM and **$4.60** for LSTM. More elaborate monthly weighting offered little improvement. All options were close on the 110 matched whole-event quarters. The dates were previously inspected. Treat the equal blend as a simple research reference pending live validation. [Scoring code](../../../../powerforecast/rt15_component_blend.py) · [Matched metrics](../results/component_blend.csv)
