# Quarter-hour ERCOT North Hub production runner

## Forecast and backtest

At each 15-minute boundary, predict the North Hub settlement price for the interval starting at that boundary. The current served forecast is the most recent original North Hub SCED price available at the boundary. A five-minute dispatch price is often available sooner than the most recent 15-minute settlement. In one original-issue example, the 02:30 UTC forecast could read the SCED posted at 02:25:21, while the latest eligible settlement was posted at 02:17:01.

The challenger predicts `next settled price - latest SCED price`, then adds the forecast change back to the SCED price. It uses the recent SCED movement, ERCOT's look-ahead price and slope, the difference from the most recently published settlement and the system energy price difference. Another fitted version adds original hourly ERCOT forecasts of load, wind, solar, net load and available reserve capacity, using the latest eligible same-hour report as of each quarter. Renewable fields are hourly generation-potential forecasts. The model does not upload data or issue trades.

- **Ordinary holdout, 288 quarters Nov 12–14, 2026.** Train on 187 available earlier labels. Latest settlement carry-forward scored $4.06/MWh, fitted one-lag regression $11.33/MWh, latest SCED $1.93/MWh, and SCED-differenced regression $1.80/MWh. The hourly fundamentals version also scored $1.80/MWh and assigned zero weight to every added physical feature. There were no $200+ observations in this period.
- **Spike-day replay, 96 quarters Nov 11, 2026.** Fit the regressions using only 91 earlier labels. Latest SCED scored $14.23/MWh. SCED change scored $14.23 and the added-fundamentals model $14.24. The exploratory stress rule scored $13.08 and flagged 8 of 8 quarters above $200 with one false alert. These eight quarters belong to a single event. The same prior spike was already analyzed when developing the stress rule.
- Both windows are short and previously inspected. The one-lag coefficient on most recently published settlement moved from 0.92 in the pre-spike fit to 0.75 when fitting through the spike day. It is a diagnostic using the nearest eligible settlement, with its observed delay. The direct differenced model has a better quiet-period result and remains a shadow challenger pending a fresh multi-event evaluation.

## Serving

Run from the repository root on a scheduler at minutes 0, 15, 30 and 45. Use a UTC-aligned host clock, a unique output path per interval, and monitor process failures and missing-source entries. The process writes JSON atomically with the issue time, generation time, model, forecast, and source document identifiers and posting timestamps. It accepts source publications through the scheduled boundary and must finish within 90 seconds. If SCED is unavailable or stale it uses the latest eligible fresh settlement. If neither is fresh it exits with an error. A candidate bundle adds a side-by-side shadow forecast when its inputs are complete. Passing `--activate-challenger` is a deliberate change to the served forecast.

```sh
p=code/reports/model_orchestrations
export PYTHONPATH=code
issue_key=$(date -u +%Y%m%dT%H%M)
python -m powerforecast.rt15_production serve \
  --bundle "$p/rt15_production/price_change.joblib.gz" \
  --output "output/live_rt15/${issue_key}.json"
```

To replay a retained publication boundary, add `--replay-issue 2026-11-13T02:30:00Z`. The output marks the run as historical. A historical-list replay was verified against live public ERCOT endpoints and saved in `replay_example.json`. The runner is implemented and tested. It has not been installed as a scheduled service on a production host.

## Rerun model fitting

The normalized vintages in this folder retain original report IDs, hashes and posting times. The experiment uses the timestamp-admitted physical panel alongside the existing price-stress quarter-hour panel.

```sh
export PYTHONPATH=code
p=code/reports/model_orchestrations
python -m powerforecast.rt15_production train \
  --quarter "$p/price_stress/quarter_predictions.parquet" \
  --inputs "$p/rt15_production/admitted_inputs.parquet" \
  --output output/rt15_differenced
```

[ERCOT SCED](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-788-CD) · [Look-ahead dispatch](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-970-CD) · [Load forecast](https://www.ercot.com/mp/data-products/data-product-details?id=NP3-565-CD) · [Wind forecast](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-732-CD) · [Solar forecast](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-737-CD) · [Operating adequacy](https://www.ercot.com/mp/data-products/data-product-details?id=NP3-763-CD)
