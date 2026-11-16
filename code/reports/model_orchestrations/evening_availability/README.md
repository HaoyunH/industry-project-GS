# North Hub next-day evening operating availability

## What 5 GW means

The older planning buffer is anticipated dispatchable capacity plus forecast wind and solar minus forecast demand. For example, 75 GW of supply against 70 GW of demand leaves 5 GW (5,000 MW) of estimated spare power. The prior feature is `max(5 GW - planning buffer, 0)`. It measures how far the estimate falls below our reference threshold. The threshold is a modeling choice, and the buffer is a planning estimate separate from ERCOT's operational reserve and scarcity measures.

## Inputs, model and output

Use the original ERCOT Short-Term System Adequacy report posted by 09:00 Central on the day before delivery. Use the report's hourly available generation, available reserve capacity, offline capacity, combined reserve capability, and North-region generation capacity fields, in GW. The operating values are features in their own right. No overlapping quantities are added or subtracted to invent a free-MW number. Add prior real-time and already-cleared auction prices and recent price profiles. The six-week same-weekday/hour median is the starting forecast.

A regularized linear quantile regression predicts the correction to that median. It fits the 60th percentile of the correction and gives each 19:00–21:59 Central training row twice the weight. The model produces one hourly North Hub real-time settlement price in USD/MWh. The evening-only overlay preserves the existing adequacy model at other hours. The routing rule falls back to the six-week median when a timely adequacy report is unavailable. The previous day's published adequacy forecast for the same delivery hour is available as an experimental revision feature, with its own earlier publication cutoff.

The reserve capability field is a system-wide forecast. No battery state of charge or battery-specific usable MWh is fed to the regression. ERCOT publishes a separate live, aggregate ancillary capability report whose battery contribution is limited by state of charge and reserve duration. The retained public listing spans Nov 9–16, 2026. It cannot supply a consistent prior-day input over the earlier fit period. Intraday snapshot values would belong in a separately issued update.

## Matched results

On 45 evening hours across 15 delivery days, Oct 31–Nov 14, 2026, the previous adequacy model scored $34.12/MWh MAE with −$22.12/MWh bias. The evening overlay scored $28.98/MWh MAE and −$15.17/MWh bias. It improved 10 of 15 evenings. With the Nov 11 spike evening removed, MAE was $23.16 vs $18.27. On 21 matched evening hours scored against original quarter-hour settlements aggregated to the hour, it was $52.71 vs $46.72. Whole-day MAE was $16.77 vs $16.12 across 359 hours.

With the same fitted evening model setup, market-only inputs scored $41.08/MWh and adding published operating availability reached $28.98. Adding the prior-day revisions moved MAE to $29.37. The fixed-threshold test missed the one $200+ evening hour, forecasting $64.17 against $407.86. ERCOT's available reserve capacity forecast was 23.77 GW for that hour. It ranged from 17.91 to 42.79 GW across all 45 evening hours. This operating field and the earlier 5 GW planning-buffer threshold describe different quantities.

This is an exploratory time-ordered replay. The fit used 344 October hours before the first test cutoff, including 42 evening hours. Candidate feature families and weights were examined on the already viewed test period. Historical market inputs and training labels come from finalized archives as proxies for original settles. A fresh test across different conditions and more spike days is still needed to promote the model.

## Reproduce

From the repository root, prepare the price archives and Python environment described in the price challenger README. `adequacy_vintages.parquet` retains original identifiers, posting timestamps and hashes. `predictions.csv` stores original and revised forecasts on the matched replay. `metrics.csv` reports the evening and all-hour comparisons.

```sh
export PYTHONPATH=code
export OMP_NUM_THREADS=1
p=code/reports/model_orchestrations
python -m powerforecast.evening_availability \
  --operating "$p/price_stress/operating_predictions.parquet" \
  --ledger "$p/evening_availability/adequacy_vintages.parquet" \
  --rt-cache output/rt15 --output output/evening_availability
```

[ERCOT short-term adequacy](https://www.ercot.com/mp/data-products/data-product-details?id=NP3-763-CD) · [Live ancillary capability](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-328-CD)
