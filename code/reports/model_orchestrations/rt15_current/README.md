# Fifteen-minute ERCOT forecasting handoff

The primary output is the wholesale real-time settlement price in USD/MWh at ERCOT North Hub for the quarter starting at the forecast issue. The two-part models also return the statewide price component and the North Hub premium or discount. With the original benchmark still unresolved, the current North Hub research reference is the equal-weight blend. Keep both component models and latest published prices as separate comparisons in any trading evaluation.

| Model | Where it fits | Explainer |
| --- | --- | --- |
| Two-part LightGBM | Tabular North Hub point forecast | [Inputs, model and outputs](lightgbm/README.md) |
| Two-part LSTM | Eight-quarter sequence model for North Hub | [Inputs, model and outputs](lstm/README.md) |
| Equal blend | Default archive-based North Hub research reference | [Matched results and formula](blend/README.md) |
| ERCOT outlook revision | Experimental downward correction to the two-part forecasts | [Rule, cutoff and event evidence](revision/README.md) |
| Dispatch and prior-price proxy | Separate live experiment for the Amistad resource node | [Sources and live results](amistad/README.md) |
| Historical reserve tree and price-only models | North Hub reference for 2015 and the historical replication gap | [Dates and comparable baselines](historical/README.md) |

## Run the frozen two-part models

From the repository root with Python 3.12 and dependencies installed from `code`, run:

```sh
python -m pip install -e './code[research]'
python -m powerforecast.rt15_current_inference \
  --model blend --delay 1 \
  --models code/reports/model_orchestrations/rt15_current/models \
  --input path/to/as_of_features.csv --output path/to/forecast.csv
```

Use `--model lightgbm` or `--model lstm` to get one family. Choose `--delay 1` or `--delay 5` to load the weights for the corresponding assumed dispatch timing used in training. The caller builds the row-level inputs and applies the corresponding source cutoffs. The models and schema in `models/` use native LightGBM text and NumPy tensor arrays. The inference function checks declared input availability and sequence continuity. It relies on the caller for authentic source timestamps, vintage selection and the feature values.

The feature CSV has one row per 15-minute issue with explicit-offset `issue_at_utc` and `latest_input_available_at_utc` columns. The availability column is the latest original source availability time across that row's input values, including the two anchors. The rest of the columns are numeric. The per-component JSON files list the exact columns and anchor fields. For the LSTM or blend, supply at least eight consecutive rows including the target issue. The first seven rows are history for the first possible complete forecast. The output includes `issue_at_utc`, `system_usd_per_mwh`, `north_basis_usd_per_mwh`, `north_hub_usd_per_mwh`, model name and archive delay setting.

The training and replay code uses separate archived source inputs. Raw downloads and per-quarter research panels are local artifacts. Published summaries and frozen weights are in this handoff. Archive-based results rely on one- or five-minute assumed dispatch publication delays and two-quarter settlement lags. The original-source outlook replay and the Amistad live test each have their own clocks and cohorts. For trading research, the forecast CSV represents a price estimate. Executable prices, timing, costs, positions and P&L need their own data and evaluation.
