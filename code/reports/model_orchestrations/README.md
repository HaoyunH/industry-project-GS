# ERCOT model runs and files

## Final research and trading handoff

See the [project research paper](../final_project/FINAL_PROJECT_REPORT.md), [offline HTML](../final_project/FINAL_PROJECT_REPORT.html), and [frozen strategy inputs → models → outputs](trading_strategies/README.md). The new handoff compares Random Forest, XGBoost and the recent-median sell rule under the same account assumptions, preserves neural/statistical challengers, and records jump-risk sizing fits. Historical simulations are not live trades or a certified executed-contract backtest.

These workflows predict North Hub wholesale electricity prices. A model’s issue time is the time at which its inputs must be available. Delivery is the period whose price we predict. The hourly and quarter-hour workflows have different cutoffs and targets.

## 15-minute real-time settlement price

See the [current North Hub research handoff](rt15_current/README.md) for the frozen two-part LightGBM, LSTM, their blend, original-outlook revision and Amistad baselines.

**Inputs → model → output.** Past North Hub settlement prices available when the target interval starts, the change between the two most recent price inputs, and repeating calendar patterns → weekday/quarter-hour median, last published eligible price, ridge regression on price changes, 60 bagged trees, LightGBM predicting the price directly, or LightGBM predicting the change → one price in dollars per MWh for the next 15-minute settlement interval. The change models add their predicted change to the most recent price input.

For the November check, a forecast at 7:00 p.m. covers 7:00–7:15 p.m. The most recent price input used is for 6:30–6:45 p.m., provided it was published by 7:00 p.m. The price for 6:45–7:00 p.m. usually posts after 7:00 p.m. Moving the issue time later would shorten the time remaining in the target interval.

- [Results and protocol](rt_15min/RESULTS.md)
- [Scores](rt_15min/metrics.csv) and [quarter-hour input and prediction rows](rt_15min/predictions.parquet)
- [Saved fitted models and baseline tables](rt_15min/models). Each run includes `contract.json` with feature order, input age, train span, cutoff, output, and baseline rules.
- [Normalized source prices](rt_15min/source). The annual files provide final settlements. The original-publication CSV records ERCOT's document ID, observed price, source ZIP checksum and public timestamp for each retained report.
- Code lives in [data capture](../../powerforecast/rt15_data.py), [training](../../powerforecast/rt15_experiment.py) and [offline inference](../../powerforecast/rt15_inference.py). The inference entry point takes the saved feature rows and checks that their price timestamps precede the applicable cutoff. Training and scoring use actual prices. Saved-model inference reads only the inputs.

## Prior-morning hourly forecast and battery experiments

**Inputs → model → output.** At 9 a.m. Central on the preceding day, use calendar patterns, forecast temperatures, regional history, forecast demand, forecast wind and solar, and how far forecast net load exceeds 30, 40, 50 and 60 GW → weekday/hour median, OLS, ridge, LightGBM, MLP, or LSTM → one next-day North Hub price per delivery hour. The LSTM reads the forecast day in time order. RT forecasts predict the average of the four real-time settlement prices per hour. DA forecasts predict the hourly day-ahead settlement price. Gas-enabled variants add Henry Hub, quote age and the gas/net-load interaction.

- [Regional-load hourly RT models and outputs](../regional_sum/rt) and [DA models and outputs](../regional_sum/da). The two original workflows use saved regional demand forecasts and our own wind and solar forecasts.
- [Week 3 supply-buffer model files](../market_regimes_extended/runs) and [comparison](../market_regimes_extended/RESULTS.md). Planning headroom is added to the same forecast inputs. The high/low variants route using forecast demand.
- [Battery historical models](battery_replays/models) and [results](../battery_outage/RESULTS.md). The added inputs are installed battery MW, simulated charging MW, simulated discharging MW, energy stored at the beginning of the delivery hour, battery-adjusted headroom and its shortfall below 5 GW. Each persisted bundle records its model, target, variant, feature order and training span. The replay estimator uses the same feature construction as the November pipeline.
- [November 16 model files](battery_next_day/models) and [24-hour output](../battery_outage/nov16/next_day_rt.csv). Three models are fitted for this example. Scheduled outage MW is displayed alongside predictions. The capacity sensitivity and example battery schedule are derived outputs. The [portable wind and solar models](../battery_outage/renewable_models) and [regional load fits](../regional_history/load_inputs) supply upstream features.
- [Actual prior-day battery telemetry](battery_observed). This is available to develop a lagged-input experiment using captures made before issue. It was collected separately from fitting the quarter-hour and prior-morning models.

## Earlier research

- [AR, ARMA, and dynamic regression](../ar_arma) use calendar, past price and demand inputs as defined per separate diagnostic or forecast run. Output includes fitted or predicted prices, with those scopes identified individually.
- [Mean reversion, jumps, volatility and regime analysis](../stochastic) preserve fitted parameters, forecast diagnostics, scenario quantiles and saved results.
- [Regional load forecasts](../regional_history/load_inputs) use weather, time of year, and historical regional profiles to predict demand in MW by region. Summing the region forecasts provides the current hourly system-demand input.
- [Evening error diagnostics](../evening_diagnostics) preserve the retrospective actual-power comparison. This is an analysis of fitted models, with future observations substituted after delivery for diagnostic purposes.

This index links to the earlier artifacts in their existing locations. Original `.joblib`, `.pkl`, and `.pt` files on Git LFS require `git lfs pull` after cloning. For new fits, LightGBM native text is stored gzip compressed and Python bundles use compressed joblib. Load joblib only from the trusted checkout. See [verification.json](verification.json) for the saved model checks.

## Using yesterday’s actual battery output

ERCOT’s dashboard provides five-minute averages of actual charging, discharging and net flow for the current and previous day. [ERCOT release notice](https://www.ercot.com/services/comm/mkt_notices/M-B112223-01)

For a forecast made at 9 a.m. Monday for Tuesday, a captured Sunday dispatch curve can be used as a starting point. Monday evening readings arrive later. Tuesday can have different solar, net demand and starting stored energy. A practical comparison is Sunday’s same-hour dispatch versus a recent same-hour profile versus a weather-adjusted forecast. Use only readings captured before issue. For a 15-minute forecast, a separate experiment can use the most recent published battery readings instead of the historical daily proxy.

The previous fleet simulation used monthly installed MW as the power limit, assumed one, two or four hours of usable capacity, started empty, ranked low-net-load afternoon hours for charging and high-net-load evening hours for discharge, and enforced an energy balance with 90% efficiency. It modeled a potential fleet schedule from tomorrow’s forecast net load. Fleet charging and discharging can happen simultaneously in reality when different batteries operate differently, which the simplified fleet schedule excludes.

The captured example contains 288 November 14, 2026 observations. The capture happened after the previous November 15 9 a.m. model cutoff. The first-seen timestamp gates use of this saved copy and preserves uncertainty about the earlier dashboard version.
