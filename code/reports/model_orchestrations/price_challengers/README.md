# ERCOT North Hub price benchmarks

Outputs are in USD per MWh. MAE is the mean absolute difference between forecasts and actual prices. Bias is prediction minus actual, so negative bias means systematic underprediction. The spike columns use strict prices above $200/MWh. These are historical research results.

## Inputs, model, output

| Study | Inputs and forecast issue | Models | Output and evaluation |
| --- | --- | --- | --- |
| Paper approximation | 2014–15 final ERCOT real-time settlement archive, North Hub. Past price lags and calendar. Lag 1 assumes the just-ended quarter is known at issue. Lag 2 drops it. | Last eligible price, 60 fully grown bootstrap trees, and a three-layer 10-unit recurrent network trained on absolute error with Adam. | Price over the next 15 minutes. Random 70/30 replication attempt, then 2014-to-2015 forward tests. |
| 15-minute price-only comparison | North Hub past settlements, recent moves and range, calendar, and trailing intra-day and daily lags. The Nov 2026 inputs require original posted timestamps. | Seasonal price median, last eligible settlement, prior bagging and LightGBM, residual RNN, expanded LightGBM quantiles and a simple blend. | Price from issue to issue + 15 minutes. Match old and new predictions on 2024–25 archive intervals and the smaller original-publication 2026 panel. |
| 15-minute dispatch comparison | Latest five-minute North Hub SCED prices and look-ahead dispatch projections (RTD), checked against original publication timestamps. The last eligible settled price is also available to the regression. | Last SCED price, mean projected price of the next three subintervals, mean of SCED and RTD, median regression, and the previous settlement-price LightGBM. | Price over the next 15 minutes. Regression uses Nov 10–11 for fitting and Nov 12–14 for testing. Fixed rules use all 476 covered intervals Nov 10–14 and include a spike. |
| Next-day real time | At 09:00 Central on the previous day, use recent prices for already cleared auction days and already elapsed real-time hours, weather forecast features, and the project’s own load/wind/solar/net-load forecasts. | Weekday/hour median, today’s same-hour auction quote, recent same-hour median, ridge, median and upper-quantile LightGBM, residual, ensemble and rolling bias variants. A separate study forecasts the auction price and the RT-minus-DA spread, using planning capacity where admitted. | Tomorrow’s hourly average of four 15-minute North Hub real-time prices. |
| Day-ahead auction | Same issue time and input families. The market input may contain the auction price for the operating day already in progress. | Weekday/hour median, today’s same-hour auction quote, recent same-hour median, ridge, direct and residual price LightGBM, blends and trailing bias correction. | Tomorrow’s North Hub Day-Ahead Market price, one value per delivery hour. |

For the hourly panel, 2024 fits on Apr–Dec 2023 (6,601 rows), 2025 fits on available 2023–24 records (14,641 rows), and September 21–October 20, 2026 fits on available 2023–25 records (22,633 rows). Reported test counts are 8,040, 7,992, and 720 hours. Data have gaps in the 2025 physical forecast panel. All timestamp joins are in UTC and retain both of the fall repeated hours where present. Annual label archive availability is checked at the start of the main hourly tests. Tests were inspected in this project, so winner-by-window is exploratory. Hourly market features use finalized archives as proxies for as-published observations. Rolling calibration reads only completed earlier operating days from the current historical replay. This duration-based guard does not establish the original revision of the source prices. For 2026 RT the archive supplies test labels over the existing Sep–Oct forecast input panel. The physical features use own renewable forecasts, not ERCOT wind and solar forecast vintages.

## Why the paper benchmark differs

The 2014–15 study states that the target is a single network node and reports a mean of $20.15, a standard deviation of $59.22 and a maximum of $5,040.40. The publicly retrieved 70,080 North Hub values have a mean of $30.11, a standard deviation of $59.99 and a maximum of $5,258.88. The paper describes real-time demand (quarter-hour), wind conditions, demand forecasts and day-ahead prices (hourly), in addition to prices and calendar information. The aligned publication vintages, node identifier, exact bagging split, training windows and random seed are unavailable in the paper. Our 70/30 split follows the single-tree description as a sensitivity. Test MAE was $4.25/MWh for our 60-tree model and $4.25/MWh for our RNN. The paper's corresponding models reported $1.03 and $5.38. Its three-layer RNN used MATLAB scaled conjugate gradient, exogenous inputs and a recurrent feedback construction. Running a similar network is a model comparison, not the same fitted model. The single-tree split details are in §IV-A, the bagged result in §IV-B and the RNN scores in Figure 15. [Original study](https://arxiv.org/pdf/1805.05431).

## Reproduce and inspect

Run the following from the repository root with the existing project dependencies and the instructions in the repository README for the `code/data` link. The cache holds four public annual downloads in `source/archive_manifest.json`, the three normalized files in `source/`, and earlier 2023–25 normalized settlement inputs and `original_publications.csv` from the adjacent `rt_15min/source` directory. For original dispatch replay also place `dispatch/sced_north.parquet` and `dispatch/rtd_north.parquet` in the cache. Those parquet files retain original report IDs, publication timestamps, forecasts and per-document hashes. The full ZIPs are public ERCOT downloads and are excluded from this handoff.

```sh
export PYTHONPATH=code
export OMP_NUM_THREADS=1
p=code/reports/model_orchestrations/price_challengers
cache=output/rt15
legacy=code/reports/model_orchestrations/rt_15min/predictions.parquet
python -m powerforecast.paper_rt15 --cache "$cache" --output "$p/paper"
python -m powerforecast.hourly_price_challengers --cache "$cache" --output "$p/hourly"
python -m powerforecast.rt15_price_challengers --cache "$cache" --legacy "$legacy" --output "$p/quarter"
python -m powerforecast.rt_dispatch --cache "$cache" --legacy "$legacy" --output "$p/dispatch"
python -m powerforecast.rt_hourly_spread --cache "$cache" --hourly "$p/hourly" --output "$p/spread"
python -m powerforecast.price_challenger_deck --source "$p" --output "$p/ERCOT_PRICE_FORECASTS.html"
```

The `metrics.csv` files contain aggregate evaluation. Each prediction row contains the UTC delivery timestamp and actual/predicted prices, plus the split and estimator where the file is in long format. In the short-horizon wide files, forecast issue equals the delivery start and the next timestamp is 15 minutes later. Saved model files are LightGBM text, Joblib or PyTorch weights. The hourly contracts identify ordered feature families and `tree_split_counts.csv` records the number of splits using each feature, a usage measure rather than a causal explanation. Dispatch `contract.json` and `feature_panel.parquet` preserve the release-time audit. The paper's three full bagged model files use Git LFS. Publication times in the archive manifest refer to release of the annual ZIP, so distinguish them from the original interval reports.

[ERCOT market prices](https://www.ercot.com/mktinfo/prices) · [SCED reports](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-788-CD) · [RTD reports](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-970-CD)
