# Data dictionary and availability contract

Use the per-run locally generated feature list as the authoritative model schema. This source-only repository excludes data, fitted models, predictions and result files from Git. This dictionary explains shared semantics; not every study contains every field. ERCOT North Hub is `HB_NORTH`; it is not the system-wide price or a retail electricity bill.

## Keys, clocks and targets

| Field/concept | Meaning and units |
|---|---|
| `delivery_start_utc` | UTC start of the forecasted delivery interval; unique key with model/run ID |
| `delivery_date` | ERCOT operating day in `America/Chicago`; not the UTC calendar day |
| `hour_ending` | Local hour-ending label; HE07 is 06:00–07:00, HE22 is 21:00–22:00 |
| `issue_at_utc` | Forecast information cutoff; next-day runs normally use 09:00 Central on the preceding day |
| publication/available/receipt time | Distinct source clocks: published by source, permitted by the run's delay policy, and actually received. A modeled availability time is not an observed receipt time. |
| retrieval time and source version | When this copy was downloaded and which revision/checksum it contains; downloading a revised archive does not recover the original vintage |
| `rt_price_usd_mwh` | Hourly North Hub RT settlement target, average of four complete 15-minute prices; $/MWh |
| `da_actual` | Realized North Hub DA auction clearing price for that hour; label/fill benchmark, not tomorrow's known input at the prior-day cutoff |
| `predicted_rt` | Forecast of RT level; $/MWh |
| `predicted_spread` | Forecast of RT minus DA; positive favors buying DA, negative favors selling DA, before costs and thresholds |
| daily peak target | Mean across HE07–22, 16 delivery hours. This does not create executable ICE quotes or replicate ICE contract trading. |

Store timestamps in UTC and retain native local operating labels. Local days may have 23/24/25 hours; repeated hours must remain distinct in UTC. Never infer that an entire previous operating day's RT data is already available at a previous-day 09:00 cutoff.

## Long-history input groups

| Exact group | Additions to prices/calendar | 2026 input columns |
|---|---|---:|
| `prices_calendar` | Calendar/Fourier terms, historical DA/RT lags, trailing means/medians/ranges and same-hour profiles | 58 |
| `physical_seasonal` | Our monthly-refitted seasonal Ridge forecasts of load, wind and solar; derived net load and missingness flags | 66 |
| `physical_seasonal_history` | Previous group plus 49-day-old system/eight-region demand and reported generation by fuel | 82 |
| `physical_history_weather_2021` | Previous group plus archived forecast temperature, cloud and wind; derived weather terms; our weather-adjusted physical/regional forecasts and admitted planning capacity/headroom | 146 |

Counts are pre-imputation feature columns from this specific schema, not a guarantee that every period has observations. The imputer may add missing-value indicator columns internally. The procedure writes the full feature list alongside each locally fitted model; these generated files are not distributed in Git.

### Physical quantities

- Load, wind, solar, regional demand and generation output are in MW unless the name explicitly says GW. `historical_49d_gas_mw` is electricity generated using gas, **not a Henry Hub gas price**.
- Own forecast net load = forecast load − forecast wind − forecast solar. This is a simplifying residual-demand measure, not complete dispatch supply.
- Long-history own seasonal forecasts are fitted monthly on up to three past years of physical labels, requiring a declared 45-day label availability delay. History inputs use 49 days of lag. Current annual archives can include revisions; the delay does not certify vintage correctness.
- Missing early solar remains missing with a flag. A derived residual-demand calculation using a missing-solar fallback must retain its missingness flag; it does not assert that solar production was zero.
- Archived NOAA HRRR forecasts begin in the retained 2021 coverage. Own annual weather corrections begin in 2022; the first trainable weather-rich price test is 2023. Earlier richer model predictions are explicit aliases of `physical_seasonal_history`.
- Planning capacity/headroom is a published planning proxy, not measured future operating reserve. Headroom below 5 GW is a feature, not a guaranteed scarcity threshold.

These forecasts are **our own MW estimates**. They must not be labeled ERCOT load/wind/solar forecast vintages. The separate official-forecast substitution procedure and original publication samples have different dates and local prerequisites.

### Other retained experiments

- RT15 uses historical settlement/dispatch prices, statewide energy plus reliability adder, local basis, cleared DA price, grid limits and calendar only as admitted by that experiment. Price/output units are $/MWh.
- Battery fleet MW, stored energy MWh, charging/discharging MW, simulated schedules and observed dispatch are different variables. Do not merge the scenario-based hourly study with later actual dashboard captures.
- Outage notices/planning outages, live capacity and delayed SCED disclosures have distinct publication rules. A 60-day-delayed disclosure cannot be used as a contemporaneous observation.
- Gas quotes, news, precipitation/flood indicators and alternative-data probes are not automatically features of the selected long-history model. Their admission/rejection is documented in the individual study. Failed collection is not an evaluated feature effect.

## Trading and accounting fields

| Field | Meaning |
|---|---|
| `order_mw`, `filled_mw` | Signed proposed/filled MW: positive buys DA and sells RT; negative sells DA and buys RT |
| `limit_usd_mwh` | Bid/offer submitted before clearing; distinct from the eventual DA clearing price |
| `sized_*` | After that run's account/sizing controls; do not sum raw proposals when reporting executed simulation results |
| volume | Absolute MW × interval duration in hours = MWh; an hour at 1MW is 1MWh |
| gross PnL | Signed filled MWh × (RT − DA) |
| net PnL | Gross PnL minus the run's declared costs; $1/MWh is a research cost scenario |
| cash and reserve | Received cash and locked research/security amounts; separate from mark-to-settlement PnL |

Raw targets are evaluation evidence, not permitted predictors merely because they share a CSV with inputs. A result row must identify the model, forecast cutoff, data version, strategy version and cost/account policy.
