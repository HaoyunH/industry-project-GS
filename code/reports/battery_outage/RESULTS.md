# Battery dispatch and outage research

The November 16, 2026 North Hub real-time forecast is in [nov16/next_day_rt.csv](nov16/next_day_rt.csv). It reconstructs the November 15 09:00 Central information cutoff and was generated later that day, before the delivery period. It uses the fork’s eight-region demand forecast and own forecast wind and solar. The two annual renewable models from Aditya’s existing public-data research are included in portable LightGBM format. The trained price model uses real-time price labels through December 2025. All prices are USD/MWh and the schedule is shown on a UTC grid.

## How batteries enter the price model

- The installed power rating from the published monthly MORA report caps the rate of discharge in MW. The scenario uses an equal charging limit. One-, two- and four-hour scenarios multiply the rating by their duration to get modeled usable energy in MWh. Installed ratings do not measure the energy currently stored. A 200 MW battery with 400 MWh available takes two hours to discharge at 200 MW and, at 90% round-trip efficiency with losses assigned to charging, takes about 2.22 hours to fill from empty at 200 MW.
- The fleet simulation uses tomorrow's forecast net load to rank charging hours from noon through 4 p.m. and discharging hours from 5 through 11 p.m. Central. It starts empty, enforces energy conservation and power limits, and runs one cycle where the signal supports it. This is a deliberately simplified dispatch proxy. ERCOT's measured hourly charging/discharging and actual state of charge are separate quantities. Same-delivery measurements are excluded from model inputs.
- The model receives charge, discharge, stored energy at the start of each hour, fleet power and a revised supply buffer. Charging reduces headroom and discharging increases it. The example 200 MW / 400 MWh unit instead ranks hours by the model's predicted real-time prices. It assumes no fees, degradation, or additional dispatch constraints.
- MORA availability is inherited from the source workbook manifest and verified against the source hash. This research reconstruction uses publication date and HTTP modification time, with incomplete revision history. The [ERCOT storage dashboard](https://www.ercot.com/gridmktinfo/dashboards/energystorageresources) provides observed fleet dispatch. The [ERCOT fuel-mix documentation](https://www.ercot.com/gridmktinfo/dashboards/fuelmix) says storage charging is excluded from the system-load measure.

## Matched historical results

Every variant uses the same hours and public information cutoff within a fold. Early 2023 has no admitted monthly battery rating. The 2025 experiment consequently fits 8,784 hours and evaluates all 7,992 Week 3 hours. The September 21–October 20, 2026 day-ahead replay fits 16,776 hours and evaluates 720 hours. These training samples are smaller than Week 3's full cohorts. All comparisons below are within this run. The numbers are from one training seed.

- **2025 real-time LightGBM.** Average error was $13.85/MWh with the Week 3 planning buffer alone and $12.85 with the two-hour fleet simulation. Evening error over 19:00–21:59 fell from $29.26 to $27.78. The simpler regression without the buffer or battery inputs still had a lower average error of $12.33.
- **2025 day-ahead LightGBM.** The two-hour inputs reduced average error from $10.18 to $9.66. On the short 2026 replay, the same comparison moved from $8.45 to $8.56. For the 2025 day-ahead LSTM the average error rose from $11.98 to $12.54 even though evening error improved. Full results for five model families are in [metrics.csv](metrics.csv).
- **Extreme prices.** The new real-time LightGBM missed by about $340/MWh on average across the 31 hours above $200. The planning-buffer version missed by about $343. This shows the scale of the unresolved problem beyond the improvement on ordinary hours.
- **Sensitivity.** The four-hour battery assumption gave real-time LightGBM $12.64 average error in 2025 versus $12.85 at two hours and $12.95 at one. These are development comparisons. Changing the buffer warning level to 2.5, 7.5 or 10 GW barely moved the 2025 real-time tree’s accuracy relative to 5 GW. The November 16 CSV separately applies a physical ±5 GW shock to the conventional-supply estimate with the warning level held at 5 GW. Replace either change independently when testing sensitivity.

See [coverage.csv](coverage.csv) for original and admitted hour counts and [predictions.parquet](predictions.parquet) for the scored hourly records. The earlier spike-risk overlay is a separate model and was not used here.

## ERCOT outage data

The [Hourly Resource Outage Capacity report](https://www.ercot.com/mp/data-products/data-product-details?id=NP3-233-CD) reports scheduled outages and derates. The importer retains conventional/mixed resource, renewable and new-equipment categories separately. It selects the most recent report at or before 09:00 Central, subject to a three-hour limit, and leaves ambiguous repeated fall-back hours missing. The November 16 forecast joins all 24 hours to the 08:00 Central publication. See the document ID, original hash and retrieval time in [outage_coverage.json](outages/outage_coverage.json).

The captured archive overlaps 120 hours of the previous 720-hour replay and supplies no 2023–25 outage training coverage. The current fitted price models therefore use Week 3’s expected thermal outages in the planning buffer. The hourly outage columns are independently joined for inspection. Subtracting the entire scheduler total from the planning buffer would double-count some expected outages and mix resource categories. The ±5 GW scenario is an incremental hypothetical change, independent of those totals.

## Reproduce

Run from `code/` after following the repository setup instructions. The next-day command needs Git LFS regional model files, publicly available forecast weather for the requested day, monthly planning reports and an annual renewable model whose labels were available by issue. The shipped renewable files cover 2026.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m powerforecast.battery_experiment --output work/battery_replay
python -m powerforecast.outages 2026-11-16 2026-11-16 --output work/outages
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m powerforecast.battery_next_day 2026-11-16 \
  --outages ../code/reports/battery_outage/outages/outage_vintages.parquet \
  --output work/next_day
python -m pytest -q tests/test_storage.py tests/test_price_regimes.py
```

The ERCOT rolling listing can expire. The committed outage ledger and original November 16 ZIP preserve the captured version. Weather source manifests retain object URLs, hashes, retrieval dates and modification times.
