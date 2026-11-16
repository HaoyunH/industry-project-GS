# North Hub 15-minute real-time price comparison

We tested [Fata, Kadota and Schneider’s ERCOT result](https://arxiv.org/abs/1805.05431) on our own problem. Their paper reports **$1.03/MWh** test MAE for 60 bagged trees on 2014–15 ERCOT data. We used the same number of bagged trees as a comparison and added a tree model that predicts the price change. The price series, years, predictors and tree settings differ, so the reported $1.03 gives research context rather than an identical benchmark.

## Average error in dollars per MWh

| Evaluation period | Information allowed | Intervals | Weekday/quarter median | Last eligible price | 60 bagged trees | Best tree |
|---|---|---:|---:|---:|---:|---:|
| Feb–Dec 2024 | Latest price assumed available immediately | 32,160 | 13.69 | 5.88 | 6.07 | 5.37, change |
| Feb–Dec 2024 | At least one interval of publication slack | 32,160 | 13.69 | 8.52 | 8.43 | 7.19, direct |
| Feb–Dec 2025 | Latest price assumed available immediately | 32,064 | 15.24 | 4.18 | 4.73 | 4.04, change |
| Feb–Dec 2025 | At least one interval of publication slack | 32,064 | 15.24 | 6.40 | 6.84 | 6.02, change |
| Nov 9–14, 2026 | Original ERCOT document timestamps checked | 576 | 21.78 | 8.58 | 8.70 | 7.60, change |

The 2026 change model beats the last eligible price by $0.98/MWh, about 11%. At a $200/MWh alert threshold it flagged 3 of 8 high-price intervals and gave zero false alerts. The last-price baseline flagged 6 of 8 and gave two false alerts. Some high-price intervals occur consecutively, so these counts do not measure how often a model warns at the beginning of a new spike. The recent sample is short and provides no proof of broad improvement.

## Inputs → models → outputs

The target is [HB_NORTH’s 15-minute Settlement Point Price](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-905-CD). Issue time equals delivery start. The model inputs are seven price lags, the difference between the two newest inputs, and six calendar columns for daily, weekly and yearly patterns. The strict configuration uses intervals starting 30, 45, 60, 75, 135, 255 and 1,455 minutes before issue. It also requires each input’s publication to precede issue. During the original capture 673 reports arrived 121–125 seconds after interval close. The immediately preceding price therefore could not be used at the target interval’s start in those reports.

Training uses only completed prior years whose official annual archives were published before issue. The two archive tests reconstruct historical availability using zero or five minutes after interval close. The five-minute version uses the second preceding interval to leave time for publication. Archive prices can include later corrections. November 2026 evaluation uses original public report times and the first retained document for each interval. Final settlement revisions could change target values. All runs keep a single UTC quarter-hour key and explicitly distinguish repeated local hours. Every model within a run uses the same rows.

The weekday/quarter median uses prices for the same weekday and time from the training years. The last eligible price copies the latest price in the run’s allowed lag set. Ridge and one LightGBM version forecast the change from that price. The bagged trees and the other LightGBM version predict the price directly. The models use fixed settings across folds.

`predictions.parquet` has one row per issue time and run, with model inputs, source publication times, the actual settlement, and one prediction column per model. `metrics.csv` reports overall MAE, RMSE, bias, and counts/errors for realized prices above $200/MWh. The source and saved model files allow replay of those rows without a new download. The 15-minute models do not use hourly battery scenarios or the separate prior-day storage capture.

## Reproduce

Run from the repository’s `code/` directory with the Python environment installed.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m powerforecast.rt15_experiment \
  --cache reports/model_orchestrations/rt_15min/source --output work/rt15_refit

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m powerforecast.rt15_inference \
  --bundle reports/model_orchestrations/rt_15min \
  --input reports/model_orchestrations/rt_15min/predictions.parquet \
  --run 2026_publication_checked_lag2 --output work/rt15_replayed.csv

python -m powerforecast.storage_observations --output work/battery_captures
```

Use `powerforecast.rt15_data --year YEAR --output DIRECTORY` to reconstruct the normalized annual prices from the checked-in ERCOT workbooks. Use `--capture START END` in place of `--year YEAR` to obtain original public interval documents inside ERCOT’s rolling retention window.
