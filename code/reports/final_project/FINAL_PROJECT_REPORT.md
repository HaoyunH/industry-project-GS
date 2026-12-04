# ERCOT Electricity Forecasting and Trading Research

## From seasonal econometrics to short-horizon neural forecasts and risk-limited day-ahead/real-time strategies

Research synthesis · 4 December 2026 · Repository evidence available at preparation

This report summarizes project research, not investment advice, an institutional endorsement, or a claim of live trading. “Final” denotes this documented project snapshot; it does not mean that profitability or historical source availability has been independently certified.

## Abstract

This project investigates whether electricity-market forecasts can improve on simple historical medians and support a financially meaningful trading signal. The initial task predicts next-day ERCOT system load in MW, then uses load, wind, solar and related information to forecast North Hub day-ahead (DA) and real-time (RT) prices in USD/MWh. Subsequent work studies 15-minute RT settlement forecasting with eligible prior prices, five-minute dispatch information and cleared DA prices. The research compares seasonal and dynamic regressions, AR/ARMA models, mean-reversion and jump diagnostics, tree ensembles and neural networks. It examines physical headroom, storage, outages, local congestion and weather, with different evidence strength across sources and horizons. Grouped Shapley explanations characterize selected hourly forecasts, subject to small samples and dependent-feature limitations.

On 13,155 matched July–November 2026 archive quarters, two-part LightGBM and LSTM forecasts achieve MAE of approximately $3.50 and $3.47/MWh under a one-minute assumed dispatch delay. A separate 10,179-quarter August–November comparison yields $3.77/MWh for their equal blend. These are distinct cohorts. The published $1.03/MWh benchmark is not reproduced on a verified identical dataset. For next-day auction research, a Random Forest sell strategy wins on 19 of 23 filled trading days and earns $2,591 in the common-account 2025 replay; the recent same-hour median earns $5,467 over 227 traded days with much larger observed drawdown. Forecast-error jump-tail sizing reduces Random Forest profit to $1,508 and drawdown from $254 to $128 while reducing exposure. These already-researched dates support exploratory comparisons, not a fresh profitability confirmation. Original-vintage gaps, auction execution assumptions and missing dated futures quotes prevent an executable-profitability claim.

Keywords: ERCOT; electricity forecasting; net load; seasonal regression; LightGBM; LSTM; SHAP; virtual bidding; tail risk; jump diffusion.

## 1. Research questions and project progression

The work began with three questions: can a new model improve a conventional regression forecast; which available inputs explain any gain; and does better forecasting produce useful trading decisions? These became separate experiments rather than one all-purpose model.

- Initial data work: collect and validate hourly load, renewable generation and prices; preserve UTC delivery keys and local operating-day labels; inspect daily, weekly, monthly and seasonal patterns.
- Classical forecasting: compare seasonal naive and median rules with OLS, Fourier terms, historical-price regressions and stochastic diagnostics.
- Physical forecasting: estimate regional demand, wind and solar; construct forecast net load; test planning supply buffers, temperature effects and neural models.
- Short-horizon forecasting: move to the next 15-minute RT settlement, study available five-minute dispatch information, and separate statewide price movements from the North Hub premium or discount.
- Event research: investigate spike onset, magnitude and reversal using published outlook revisions, reserves, congestion, storage, outages and weather.
- Trading: translate prior-morning forecasts into next-day peak-hour financial auction orders; compare model-based signals with medians; test account constraints and position sizing.

The hourly and 15-minute studies answer different questions. A model that sees a dispatch update minutes before delivery cannot be used as though that update existed at the previous morning's auction decision. The trading strategies documented here use their own next-day estimators, not future outputs from the 15-minute model.

## 2. Literature foundations and their role

### 2.1 Seasonal econometrics and electricity-price processes

[Fiorenzani (2006)](https://link.springer.com/book/10.1057/9780230598348) supplied the initial conceptual sequence: examine electricity-market drivers, identify periodic behavior, fit dynamic regressions, and study mean reversion, volatility and jumps. The supplied examples motivated week-long actual/fitted/residual plots and AR/ARMA comparisons. This project applies those ideas to ERCOT; it does not replicate the book's French-market sample or reuse its estimated coefficients. The book's statistical framework is a foundation, not evidence that a particular ERCOT model must work. Risk modeling and point forecasting have different objectives: realistic jump scenarios can improve risk discussion without improving the average forecast.

### 2.2 Forecast evaluation and neural benchmarks

[Lago et al. (2021), with EPFtoolbox](https://github.com/jeslago/epftoolbox), motivates strong statistical benchmarks, common test periods and reproducibility. LASSO/elastic-net experiments here are not automatically a full replication of its LEAR specification. [Hong and Fan (2016)](https://doi.org/10.1016/j.ijforecast.2015.11.011) motivates probabilistic load evaluation in addition to point errors. [Lundberg and Lee (2017)](https://arxiv.org/abs/1705.07874) supplies the additive-attribution framework used to explain selected forecasts.

The planning literature shortlist included N-BEATS/N-BEATSx, N-HiTS, TFT, PatchTST, iTransformer and TiDE, alongside MLP, RNN and LSTM. Architectural interest is not a completed experiment: the saved measured neural comparisons summarized here are ANN/MLP, plain RNN and LSTM. A model without retained scored evidence is not reported as tested successfully.

### 2.3 The short-term ERCOT paper and replication gap

[Fata, Kadota and Schneider (2018)](https://arxiv.org/abs/1805.05431) compares regression trees, RNNs and ARIMA for short-term ERCOT prices. Our audit attributes the $1.03/MWh result to bagged trees; the paper also includes an RNN. Its target is an unidentified network node. The local 2014–2015 North Hub series differs: 70,080 values have mean $30.11/MWh, standard deviation $59.99 and maximum $5,258.88, versus the paper's reported $20.15, $59.22 and $5,040.40. The exact bagging split, node, original input vintages and neural implementation were not recovered. Our 70/30 sensitivity gives approximately $4.25/MWh for both the 60-tree model and a related RNN; it is not an exact reproduction. Details and later historical controls are retained in the paper-audit modules and [price-challenger explainer](../model_orchestrations/price_challengers/README.md).

### 2.4 Allocation and jump-risk research

[Moreira and Muir (2017)](https://www.nber.org/papers/w22208) motivates lagged-volatility allocation, while [Busseti, Ryu and Boyd (2016)](https://web.stanford.edu/~boyd/papers/kelly.html) motivates explicit growth/drawdown trade-offs. Our clipped sizing heuristics do not implement the latter paper's drawdown guarantee. [Deschatre, Féron and Hoffmann](https://arxiv.org/abs/1803.03803) motivates distinguishing continuous fluctuations from reverting price jumps. Our daily approximate jump estimation is not their high-frequency estimator.

## 3. Market, targets and units

ERCOT operates the grid and wholesale electricity market for most of Texas. Our principal price location is North Hub, `HB_NORTH`, rather than a household retail tariff. A price of $40/MWh is $0.04/kWh before retail network charges and other costs. MW measures power at a moment; MWh measures energy over time. A 200MW battery with two hours of usable duration stores approximately 400MWh before operating constraints and losses. ERCOT operates the market; the analysis does not assume ERCOT owns the batteries.

| Task | Output | Unit | Forecast cutoff and delivery |
|---|---|---|---|
| Load | System demand, or eight regional demands summed | MW | Prior-day 09:00 Central; tomorrow's hourly curve |
| Renewable components | Wind and solar quantities, then net load = load − wind − solar | MW | Same hourly issue; forecast inputs, not delivery-hour actuals |
| DA price | North Hub cleared day-ahead price | USD/MWh | Prior-day 09:00 Central, before tomorrow's auction clears |
| Prior-morning RT price | Mean of four RT settlement quarters in each delivery hour | USD/MWh | Prior-day 09:00 Central; colloquially “day-lagged RT,” not a uniform 24-hour lead |
| Short-horizon RT | North Hub price for the quarter starting at issue | USD/MWh | Issue at quarter start; labels published later |
| Two-part RT | Statewide component and North-minus-system component, summed | USD/MWh | Same short-horizon cutoff, with explicit delay assumptions |
| Trading forecast | Hourly RT level and RT-minus-DA spread | USD/MWh | Prior-day 09:00 Central for tomorrow HE07–22 |
| Trading decision | Direction, hourly sell/buy limits and common requested quantity | MW and USD/MWh | Submitted before clearing; fills are outcomes |
| Trading evaluation | Net profit, hit rate, exposure, drawdown and stress | USD, %, MWh | After delivery and assumed cash release |

The peak block HE07–22 corresponds to hour starts 06:00–21:00 Central, ending at 22:00. It comprises 16 hours. Native full local days can have 23 or 25 hours. UTC keys preserve repeated hours. A continuous 168-hour plot is seven elapsed days; it is not necessarily a seven-local-day week across daylight-saving changes.

## 4. Data sources, row structure and information timing

### 4.1 Sources and roles

| Source | Data and purpose | Availability qualification |
|---|---|---|
| ERCOT load archives | Actual hourly system and weather-zone demand; load labels and profiles | Final historical actuals are labels, not tomorrow inputs |
| ERCOT DA/RT settlement archives | North Hub hourly DA and quarter-hour RT prices | Annual archive release is not original interval publication |
| ERCOT wind NP4-732-CD and solar NP4-737-CD | Actual and forecast renewable fields; official-vintage adapters | Select forecasts by original publication cutoff; potential output and realized output differ |
| ERCOT load forecasts NP3-565-CD | Published load-forecast benchmark and possible input | Original forecast vintages needed for historical claims |
| NOAA HRRR | Forecast temperatures and later precipitation/cloud/gust fields | Weather run/object available by issue, not future observed weather |
| ALFRED/FRED gas history | Henry Hub proxy, quote age and interaction | Historical proxy; desk access not established; default RT excludes gas |
| ERCOT SARA/MORA | Seasonal/monthly expected conventional capacity after planned outages | Planning capacity, not five-minute operating reserves |
| ERCOT SCED and RTD | Dispatch energy prices, limits, projections and source revisions | Original report publication where captured; otherwise labeled assumed delays |
| ERCOT storage/outage/adequacy sources | Fleet ratings, observed dispatch, delayed disclosures and notices | Coverage and publication clocks vary; not silently backfilled |
| NOAA/NWS/MRMS and USGS | Station weather, radar, warnings, river diagnostics | Some source-specific replays; current retrospective gauge extracts excluded from fitting |
| ICE product specification | ERA daily RT peak mini contract definition | Specification supplies no executable historical entry quote |

Official product definitions: [wind](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-732-CD), [solar](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-737-CD), [SCED](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-788-CD), [RTD](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-970-CD), [prices](https://www.ercot.com/mktinfo/prices/). The public API is one collection mechanism; public archive downloads do not all require API credentials.

The earliest historical power experiments use our own load/wind/solar forecasts. Finding ERCOT forecast reports online does not mean those original vintages were incorporated into every historical result. Later short-horizon studies use specific ERCOT operational reports. The source-specific feature audit, not a general project description, determines what a scored model actually used.

### 4.2 What one data row means

A forecast row identifies issue time, delivery start, the latest input availability time, location and ordered numeric features. Labels are stored for training/scoring but are not passed to inference. Example field families are:

```text
issue_at_utc, delivery_start_utc, latest_input_available_at_utc
calendar hour / weekday / month / annual Fourier terms
forecast_load_mw, forecast_wind_mw, forecast_solar_mw
forecast_net_load_mw, planning buffer and threshold shortfalls
past available RT/DA prices and recent same-hour medians
target_rt_price_usd_mwh, target_da_price_usd_mwh  [labels only]
```

The shipped `trading_strategies/example_as_of_features.csv` contains a real historical August 12, 2025 peak-day feature panel with target labels excluded. The adjacent `contract.json` gives each fitted model's exact feature order, thresholds and artifact hashes. Its latest-availability clock is a declared replay bound at issue, not independent certification of every historical source vintage.

### 4.3 Point-in-time discipline

The intended rule is publication/receipt time ≤ forecast issue. Issue time, source measurement time, publication time and delivery time are distinct. Future realized weather, demand, renewable output and tomorrow's cleared DA price are excluded from prior-morning decisions. Cleared DA prices can enter an intraday forecast after publication. Finalized annual price histories remain proxies for original published prices in several replays; this limitation is retained rather than hidden.

The phrase “60-lag SCED” remains ambiguous. Sixty five-minute observations span five hours; a 60-day-delayed SCED disclosure becomes usable only after its delayed release. They are not interchangeable. Delayed unit disclosures can support retrospective diagnosis but cannot be inserted into a historical earlier cutoff. The inference tools validate declared clocks; they cannot authenticate a caller's source timestamps.

## 5. Inputs, transformations and hypotheses

### 5.1 Demand and supply fundamentals

Forecast temperature is represented by selected nonlinear temperature terms, heating/cooling features and regional aggregates. Calendar indicators and daily/weekly/annual sine/cosine terms capture recurring patterns. Regional history is admitted through publication metadata rather than pretending tomorrow's actual regional demand is known. Eight regional load models provide a summed demand forecast.

Forecast net load subtracts wind and solar from demand. It approximates the energy left for other resources, not a full dispatch solution. Nonlinear hinges at 30, 40, 50 and 60GW let a regression respond differently at higher demand. Planning headroom adds conventional expected capacity to forecast renewables and subtracts forecast load. A “5GW shortfall” feature is max(5GW − headroom, 0); it is a stress hypothesis, not a universal scarcity trigger. Available operating dispatch headroom is a different, later operational measure.

Past-price inputs include eligible RT lags, already-cleared DA lags, recent means/medians/ranges and the recent RT−DA difference. The recent strategy baseline specifically uses same-hour observations shifted 2–28 exact UTC days. It differs from a full-history weekday/hour median and from four corresponding weekday observations. Gas-enabled variants are separately labeled.

### 5.2 Transformations and neural sequences

Raw prices can be negative, so an ordinary logarithm is unsuitable. Some hourly models predict a scaled inverse-hyperbolic-sine price and invert with sinh; that can restrain extreme target influence but does not guarantee an unbiased arithmetic-mean forecast. Raw-price models and transformed models are therefore identified separately. Standardization and imputation are fitted on training rows. Net-load hinges are engineered inputs, not extra observed data.

A price-change model predicts the difference from an eligible anchor and then adds the anchor back. Differencing for this purpose does not establish that prices have a unit root or that an integrated ARIMA model is required. The short-horizon LSTM reads eight consecutive quarter-hour snapshots. The later trading ANN/RNN/LSTM experiment reads the next day's known covariate sequence, with historical-price lag features; it is not a 28-day realized-future-price sequence.

### 5.3 Battery, outage and alternative information

Charging increases current electricity demand; discharging supplies energy. Installed battery MW, stored MWh, charging rate, discharge rate and state of charge are different variables. Tomorrow's simulated arbitrage schedule is an assumption, not an ERCOT forecast. Earlier dispatch-schedule experiments are retained separately from observed past-only storage inputs.

The 2023 trading split has only December fleet coverage: 744 hours, 31 days and one distinct fleet rating. Its effect cannot be identified from a constant training variable. Matched no-fleet/fleet Ridge, LightGBM and LSTM experiments are diagnostics and excluded from primary ranks. Late-2026 battery captures cannot repair missing original 2023–2025 telemetry. Storage can matter economically even when the available feature fails to improve a particular replay.

Outage, reserve, local constraint and weather studies use their own cohorts. Rain, flooding, lightning, freezing, gusts and plant/corridor exposure are plausible ways to lose usable capacity, but measured weather at an approximate map location does not prove a price cause. Rain history modestly improved evening errors in one station replay while missing all 18 spike onsets. Statewide dispatch headroom stayed above 13GW through the studied November peak and first drop; adding it did not fix those reversals. This weakens a simple statewide-buffer explanation and motivates local deliverability tests. News/sentiment was proposed but no certified aligned historical news panel was fitted in the main trading comparison.

## 6. Model families actually examined

The following describes model families; the metric-source register and `model_results_index.csv` enumerate saved variants, native splits and sample counts. Source code alone is not evidence of a completed scored run.

| Family | Inputs → model → output | Purpose and finding |
|---|---|---|
| Seasonal naive / last price | Prior eligible comparable price → reuse → price | Essential persistence controls; strength depends on horizon |
| Weekday/hour or recent median | Eligible historical prices grouped by time → middle value → price/spread | Strong robust baselines; recent same-hour median is the trading reference |
| Seasonal OLS / Fourier ridge | Calendar indicators or periodic sine/cosine terms → weighted sum → price | Interpretable recurring structure; cannot anticipate unique shocks |
| Physical OLS, ridge, elastic net | Forecast weather, power, history → linear regression with optional shrinkage → price/spread | Competitive simple hourly models; raw OLS is sensitive to extremes |
| Dynamic regression / transfer-function studies | Eligible lagged prices/demand and disturbances → regression/ARMA structure → price | Tests serial dependence; fitted/in-sample curves kept distinct from forecasts |
| AR(1), AR(2), AR(24), seasonal AR | Past prices → autoregression → future price | Elementary mathematical benchmarks; poor long recursive forecasts in early hourly studies |
| ARMA(1,1), (2,1), (1,2), (2,2) | Past prices and innovations → recursive linear process → price | Alternative dynamics; no assumption of success from adding MA terms |
| OU / jump process / AR-GARCH | Seasonally adjusted price → stochastic dynamics → mean and uncertainty | Early hourly diagnostic scores poor; later forecast-error risk model has a separate sizing role |
| Markov regimes / spike classification | Price/stress state → regime or spike probability → conditional risk | Diagnostics and event alternatives; future smoothed regimes not used as known inputs |
| Bagged trees / Random Forest | Nonlinear feature splits averaged across trees → price/spread | Paper-style bagging and separate trading RF; they are different estimators |
| LightGBM / XGBoost | Calendar, price and physical features → sequential error-correcting trees → price/spread | Tabular challengers, feature ablations and quantiles |
| ANN / MLP | Numeric feature vector → layered nonlinear mapping → price | Feed-forward neural reference |
| Plain RNN | Ordered eligible snapshots/covariates → recurrent state → price | Sequence challenger with no LSTM gates |
| LSTM | Ordered snapshots/covariates → gated recurrent state → price | Hourly and quarter-hour versions differ in sequence and training data |
| Two-part tree/LSTM | Statewide anchor and older North basis → separate corrections → summed North price | Separates system movement and local premium/discount |
| Equal blend | Matched tree and LSTM forecasts → arithmetic average → price | Simple current short-horizon research reference |
| Stress/revision/phase rules | Price level, available outlook changes and grid signals → fixed adjustment → price/alert | Event-focused hypotheses; later revisions remain separately labeled |
| Gaussian OU / OU-jump sizing | Past block spreads or model errors → conditional distribution → requested MW | New mathematical allocation experiment, not a replacement price forecast |

Quantile outputs estimate conditional percentiles and are evaluated with pinball loss and coverage where retained. They are not interchangeable with an expected price for profit calculation. A fitted Markov diagnostic or a sampled stochastic scenario is not an executable trading strategy by itself. GAM, full canonical LEAR, Transformer architectures, news embeddings and fully conditioned jump intensities remain roadmap items unless a retained scored artifact explicitly establishes otherwise.

## 7. Training, selection and evaluation periods

| Experiment | Training | Selection / evaluation | Important distinction |
|---|---|---|---|
| Upstream power forecasts | Earlier completed load/renewable history, annual folds | Retained 2023–2025 component folds | Price-input readiness audits govern admission |
| Main hourly price comparison | Apr–Dec 2023: 6,601 rows | Feb–Dec 2024: 8,040 hours | First chronological evaluation |
| Main hourly price comparison | Available 2023–2024: 14,641 rows | Feb–Dec 2025, excluding missing October 21: 7,992 hours | Already inspected development evidence |
| Frozen hourly 2026 replay | Available 2023–2025: 22,633 rows | Sep 21–Oct 20, 2026: 720 hours | Historical replay, not a full year or untouched test |
| Early AR/ARMA | Source-specific historical fit | 8,040 / 8,016 hourly rows | Different cohort from 7,992-hour physical panel |
| Historical 15-minute references | 2014 training or 70/30 sensitivity | 2015 or held-out 2014–2015 rows | Hub/node and exact paper split unresolved |
| Original-report dispatch check | Nov 10–11, 2026: 187 training rows | Nov 12–14: 288 test quarters | Tiny original-publication study; rules also assessed over broader covered rows |
| Two-part LightGBM / LSTM | Jan–Jun 2026: 17,199 matched quarters; label gap before split | Jul–Nov: 13,155 matched quarters and 18 episodes | One-/five-minute assumed dispatch delays |
| Equal-blend comparison | Frozen component fits; matched availability | Aug–Nov: 10,179 quarters | Compare blend and components only on these rows |
| Next-day trading forecasts | 2023 physical/price training panel | Buffer selection 2024; replay 333 complete peak days in 2025 | Estimators remain trained on 2023; not annual hourly refits |
| Error-jump sizing | 335 daily errors in 2024 from 2023-trained forecasts | Frozen risk parameters in 2025; past-only state updates | 2025 already used for research; exploratory |

“Out of training” means the fitted estimator did not train on that row's target. It does not mean the analyst has never inspected that year. This distinction matters because the project repeatedly studied 2025/2026, selected models, investigated large misses and added sell strategies after seeing buy-side failure. New winning variants therefore do not receive an untouched-OOS label.

MAE measures typical absolute error; RMSE emphasizes large misses; bias is prediction minus actual. Load WAPE is useful, but percentage-price errors can mislead near zero or negative prices. Event analyses report prices above $200/MWh, onset, peak, reversal, evening hours and false alerts. Selecting a winner across many variants creates selection bias; bootstrap ranges do not remove it.

## 8. Forecast results

### 8.1 Hourly prices and physical inputs

On the matched 7,992-hour 2025 regional-sum RT panel, the weekday/hour median has MAE $14.80/MWh, physical asinh OLS $13.39, ridge $13.49, LightGBM $14.21, MLP $15.93 and LSTM $14.05. Gas-enabled LightGBM reaches $11.95 in that historical comparison, but the gas input's practical desk availability is unresolved. For DA on the same-sized panel, the median scores $13.01, physical asinh OLS $11.52, ridge $11.55 and physical LightGBM $13.75. Thus a more complex model does not automatically beat a careful regression.

Separate capacity-overlap comparisons show a DA LSTM improvement from $14.91 to $10.88 with a global buffer in 2025, but not in 2024. These are different runs/cohorts from the preceding regional-sum table. The early 8,016-hour AR/ARMA development comparison is substantially worse than its median: ARMA(2,2) approximately $43.98 MAE versus $11.99 for its weekday/hour median. This does not establish that all ARMA specifications fail; it rejects those frozen recursive specifications. Exact tables remain in native evidence files.

### 8.2 Short-horizon forecasts

| Matched 2026 cohort | Timing assumption | Model | MAE USD/MWh |
|---|---|---|---:|
| Jul–Nov, 13,155 quarters | 1-minute dispatch delay | Older settlement | 5.85 |
| Same cohort | Same | AR(1) | 5.83 |
| Same cohort | Same | ARMA(1,1) | 5.78 |
| Same cohort | Same | System + ARMA basis | 3.92 |
| Same cohort | Same | Direct LightGBM | 3.90 |
| Same cohort | Same | Two-part LightGBM | 3.50 |
| Same cohort | Same | Two-part LSTM | 3.47 |
| Aug–Nov, 10,179 quarters | 1-minute dispatch delay | Equal blend | 3.77 |
| Same Aug–Nov cohort | 5-minute dispatch delay | Equal blend | 4.48 |

The blend's higher headline error than $3.47 is not evidence it is worse: its cohort differs. Within the 10,179-quarter one-minute comparison, the blend's $3.77 beats LSTM $3.82 and LightGBM $3.87. With five minutes, its $4.48 compares with $4.56 and $4.60. Historical source delays materially affect accuracy.

The two-part models sum a forecast system component and a forecast North basis. At a quarter's start, a just-ended settled price may not yet be published; the admitted settlement anchor is consequently older. The label is the future settlement, not an ERCOT projection copied into the target. Latest eligible SCED energy plus reliability adder supplies an informative anchor, while the learned correction predicts what remains different at settlement.

### 8.3 Spikes, reversals and extra physical inputs

Low quiet-quarter MAE concealed concentrated errors. Early quiet-only comparisons favored a simple price-change model at about $1.80/MWh; those scores cannot be substituted for whole-period errors. Later two-part models and rules examined the statewide component, local basis and the revision of official outlooks. A November reversal remained difficult: the two-report correction changed LightGBM from $624.14 to $440.28/MWh and LSTM from $619.25 to $435.39 against a $270.30 settlement. It helped that inspected event, but a five-minute publication buffer almost removed the qualifying report pairs. This is timing-sensitive event evidence, not a proven universal reversal solution.

The “stress rule” is an explicitly coded adjustment using grid/price stress signals; it is not a new independently trained neural architecture. The “revision rule” uses only already published changes in forecasts for the same future interval. Exact versions, thresholds, delay assumptions and cohorts are preserved in their source and result tables. Some weather, reserve, battery and congestion additions helped a selected subset and hurt another. Predictive value must be measured on matched rows, not inferred from an economically plausible story.

## 9. Explainability: what SHAP did and did not establish

For each explanation, the prediction is expressed as a background/reference value plus feature-group contributions. Positive contributions push the prediction up; negative contributions push it down. A beeswarm shows these contributions across explained rows, with color representing the chosen feature/group value. It is an explanation of the fitted model relative to its reference data, not a measured causal effect on electricity prices.

The saved hourly RT tabular analyses use exact grouped interventional Shapley calculations on 48 evenly spaced 2025 hours with four training background rows. Groups are calendar, forecast temperature, load, wind, solar, net-load hinges and published regional history. The LSTM uses four full-day profiles (96 hourly outputs) and two background days. Its metadata text mentions six groups but its feature list contains seven; the explicit saved feature list and contribution arrays define the seven-group analysis. We preserve and flag this metadata inconsistency rather than treating the prose as a different experiment.

![Figure 1. LightGBM grouped Shapley contributions for 48 sampled 2025 hourly RT forecasts; USD/MWh contributions, not causal effects.](shap_tree.png)

The sampled LightGBM mean absolute contributions are approximately $4.17/MWh for net-load hinges, $2.32 for calendar, $2.27 for solar and $1.41 for wind. This indicates that this model uses nonlinear residual-demand structure in the selected examples. It does not show that a one-MW change causes that dollar change.

![Figure 2. LSTM grouped Shapley contributions for four selected 2025 day profiles, 96 hourly outputs; illustrative sample, not a population ranking.](shap_lstm.png)

In the LSTM sample, solar contributes $5.42/MWh in mean absolute terms, load $4.92, wind $4.47 and temperature $3.61. These numbers describe a different sample from the tree's 48 hours and should not be compared as causal importance or architecture superiority. In both analyses, replacing forecast quantities without recomputing all engineered net-load hinges can create inconsistent synthetic combinations. Correlated weather, calendar and power variables can redistribute credit. Background selection and limited event coverage also matter.

The project used these plots to check that models respond to plausible physical/time inputs, reveal different reliance on nonlinear features and guide hypotheses for ablation. We did not use small-sample SHAP rankings as proof that dropping or adding a variable improves forecasts. Exact additivity checks confirm reconstruction of explained predictions, not statistical representativeness. The new trading Random Forest has no newly fitted global SHAP study in this handoff; earlier hourly SHAP plots must not be relabeled as explanations of that strategy. `shap_methods.json` indexes retained methods, samples and limitations for the available models.

## 10. From forecasts to a potentially implementable strategy

### 10.1 Instrument and timing

The implemented historical replay is a financial DA energy-only bid/offer strategy, requiring eligible market access through an appropriate participant/QSE. It submits separate hourly orders over HE07–22. It is not an executed exchange futures trade and not a guaranteed flat full-block fill.

At 09:00 Central on D−1, predict each delivery hour's RT price and RT−DA spread. Form the mean predicted peak spread. The sell candidate activates when that mean is below −buffer−$1/MWh. Its hourly offer limit is predicted RT + buffer + $1, floored at −$50/MWh. A simulated hour clears only when observed DA is strictly above that submitted limit; ties are conservatively unfilled. No realized DA value chooses the signal, limit or requested quantity. In a sell position, profit per filled MW-hour is DA−RT−cost. The buy candidate reverses the direction and earns RT−DA−cost, subject to its own bid limits.

```text
Past available prices + calendar + forecast weather/load/wind/solar
  + published planning headroom for expanded tree models
    -> frozen RT estimator and frozen RT-minus-DA estimator
      -> preselected block trigger and 16 hourly offer limits
        -> account/risk sizing before clearing
          -> independently filled hours
            -> DA-minus-RT settlement less assumed costs
```

Random Forest's sell buffer is $5/MWh; XGBoost's is $2; the recent same-hour median's is $0. Each was selected from {0,2,5,10,20} using 2024 net P&L at $1/MWh, then frozen for 2025. The model-based variants predict spread directly as well as RT level. The median's spread is recent RT median minus recent DA median. Neither knows tomorrow's cleared DA price when submitting.

For a simple payoff illustration, selling 1MW in an hour cleared at $40/MWh and settled RT at $30 earns $9 after $1 cost. If RT instead settles at $200, that hour loses $161. This arithmetic illustration is not an invented historical trade; actual August/November rows are supplied in the ledgers.

### 10.2 Common account and execution assumptions

The main comparison requests 1MW and subjects every strategy to the same illustrative $5 million account: daily submitted stress ≤2% of settled cash; total unsettled stress ≤10%; 3MW request maximum for sizing challengers; assumed seven-calendar-day cash lock; 10% settled-cash drawdown halt; and a $5/MWh stress-cost cushion. Stress scenarios use RT=$5,000 for sells and −$250 for buys, not guaranteed price bounds. All submitted hours count toward stress, including those later unfilled. The higher-cost sensitivity uses $5/MWh. Fractional 0.01MW quantities are research scenarios; whole-MW sensitivity is separate. Neither proves actual broker/venue eligibility.

Actual cash calendars, margin calls, market impact, partial market allocation and participant charges remain unverified. A cash drawdown halt cannot prevent a large loss on an already committed hour. Earlier $100,000-account unguarded results are not mixed with this common-account comparison: a roughly $79,000 one-day short stress made that earlier capital assumption inadequate.

## 11. Strategy results and the median comparison

All following results use the same 333 complete peak days in the 2025 replay, $1/MWh assumed cost, the common account and the constant-1MW-requested policy. Actual filled exposure differs after limits and account caps.

| Sell signal | Profitable / traded days | Daily hit ratio | Net P&L USD | Max drawdown USD | Filled MWh |
|---|---:|---:|---:|---:|---:|
| Random Forest | 19 / 23 | 82.6% | 2,591.26 | 253.86 | 128.00 |
| XGBoost | 58 / 81 | 71.6% | 4,374.96 | 1,411.96 | 668.44 |
| LightGBM | 72 / 107 | 67.3% | 2,865.46 | 1,318.64 | 549.29 |
| Recent same-hour median | 147 / 227 | 64.8% | 5,467.37 | 2,230.78 | 2,089.47 |
| LSTM | 105 / 185 | 56.8% | −965.38 | 2,242.06 | 1,774.09 |

The median makes more total profit than Random Forest by $2,876.11 on these dates. Even restricting the median to Random Forest's 23 active days gives $3,064.13 versus Random Forest's $2,591.26, although fills and exposure still differ. Random Forest's advantage is fewer trades and smaller observed dollar losses, not higher total profit. Its 23 traded days are a small sample. The denominator excludes no-fill days, while a filled breakeven day counts in the denominator but not as a win. Hourly hit ratios differ: Random Forest wins 89/128 filled hours (69.5%). A profitable-day rate is not directional forecast accuracy over every quarter or hour.

The RNN wins 97/154 traded days (63.0%) and earns approximately $2,678; ANN wins 29/43 (67.4%) and earns approximately $1,087. The LSTM wins more often than it loses but loses overall because loss magnitude dominates. Buy variants generally have much lower winning-day rates. No-fill strategies have undefined hit ratios rather than demonstrated 0% predictive skill. Complete variants and costs are in `strategy_comparison.csv`, `existing_strategy_hit_ratios.csv` and the native sizing metrics.

![Figure 3. Common-account 2025 auction simulation at $1/MWh assumed cost: strategies versus median and Random Forest sizing. Different filled MWh mean dollar curves are not exposure-matched returns.](strategy_results.png)

`median_paired_comparison.csv` compares each model's daily P&L with the median on identical dates and also on the model's active days. Its exploratory circular seven-day bootstrap intervals concern historical paired dollar differences; they are not corrected for strategy selection and cannot establish future alpha. Profit divided by $5 million is only about 0.052% for Random Forest and 0.109% for the median before unverified fixed access/funding costs. High hit ratio alone is therefore insufficient evidence of commercial attractiveness.

## 12. Mathematical position sizing

### 12.1 Earlier rules and controls

The project compares constant quantity, inverse volatility, inverse variance, predicted edge divided by variance, empirical worst-5%-tail budgeting and a clipped 10%-fraction quadratic Kelly approximation. Risk estimates use only the latest 60 completed peak days, with at least 20, and declared label readiness after delivery. Reference normalization uses 2024 and is frozen for 2025. First-experiment matched constant controls use each rule's 2024 average active-day submitted quantity. This matches calibration exposure, not realized 2025 MWh.

### 12.2 Seasonality, Brownian fluctuations and jumps

The daily peak-average spread or forecast error is modeled on additive levels so negative values remain valid. Let P(t)=s(t)+X(t), with annual Fourier/weekday seasonality s. We fit:

```text
dX(t) = -kappa X(t) dt + sigma dW(t) + Y dN(t)

X(t+h) = exp(-kappa h) X(t)
       + sigma integral[t,t+h] exp(-kappa(t+h-u)) dW(u)
       + sum[t < tau_j <= t+h] exp(-kappa(t+h-tau_j)) Y_j
```

W is Brownian motion, N is Poisson with intensity lambda, and normal jump marks Y have mean muJ and standard deviation sigmaJ. This is an uncompensated jump convention. Conditional mean adds lambda muJ(1−exp(−kappa h))/kappa; variance is (sigma²+lambda(sigmaJ²+muJ²)) × (1−exp(−2kappa h))/(2kappa). At kappa=0 the limits become Brownian variance sigma²h, jump mean lambda muJ h, and jump variance lambda E[Y²]h. Full derivation and units are in the mathematical-sizing explainer.

Seasonality is fitted robustly first. The transition likelihood uses Poisson counts and approximate moment-matched within-day attenuation. This is two-stage approximate estimation, not exact joint maximum likelihood. Scenario simulation uses exact OU Brownian variance and Poisson event times for the fitted process. Daily observations do not identify five-minute reversal speed precisely.

### 12.3 Fit forecast errors rather than only market volatility

The more useful challenger fits actual block DART minus predicted DART using 335 completed 2024 daily forecasts from estimators trained on 2023. It freezes those parameters for 2025; new error states enter only after their labels are declared available. For Random Forest, kappa is 3.797/day, sigma $21.447/MWh per square-root day, lambda 0.1418/day, jump mean −$41.376/MWh and jump standard deviation $178.993/MWh. These are statistical parameters, not measured physical event frequencies.

For each issue, 12,000 scenarios estimate full-block loss risk. Requested MW = $500 divided by the average loss in the worst 5% of modeled outcomes, with a $100 loss-estimate floor and 3MW cap. The common account constraints and rounding apply afterward. A probability-gated variant additionally asks for estimated win probability ≥60% and positive expected profit.

| Random Forest comparison | Fixed 1MW requested | Forecast-error jump-tail sizing |
|---|---:|---:|
| Net profit USD | 2,591.26 | 1,508.08 |
| Maximum drawdown USD | 253.86 | 128.39 |
| Worst day USD | −223.21 | −111.61 |
| Filled MWh | 128.00 | 72.02 |

On August 12, 2025, sizing requests 0.58MW and the replay earns $375.72 versus $647.79 at 1MW. On November 19, it requests 0.50MW and loses $111.61 versus $223.21. Both quantities are fixed before clearing, not selected after observing those outcomes. The residual sizing comparison is not exposure matched: lower dollar risk alone does not establish superior allocation.

Calibration is a warning. Random Forest's nominal 90% full-block interval covers 87.7%; LSTM's covers 74.5%. Every tested forecast-error probability model scores worse on Brier loss than a constant win probability learned from 2024 (about 0.2413). These are full-block diagnostics, not calibration of partially filled trades. The probability gate is consequently not reliable trading confidence. Parameter uncertainty, correlated hourly fills and misspecified tails remain unresolved.

## 13. What could actually be implemented next

The most defensible candidate is a frozen, conservative Random Forest sell signal with a median challenger, initially paper-traded through a qualified participant. It has a transparent RT-minus-DA trigger and bounded submitted quantity, while its own observed drawdown is smaller than the median's. That is a candidate operating process, not proof of an attractive investment. Keep XGBoost as a more active challenger and retain both constant-small-size and tail-size alternatives. Choose before a new period, then evaluate all on the same arrivals and actual charges.

A separate actual-contract route is [ICE ERA](https://www.ice.com/products/71544051), the ERCOT North RT Peak Daily Mini: cash-settled, 16MWh, referencing HE07–22. A long pays 16×(final reference settlement−entry price) before charges. That entry price must be a genuine available contract ask or bid, not tomorrow's realized DA price or an old settlement. The current product lists a sixth-clearing-business-day final payment rule; the research account's seven-calendar-day lock is not a claim to reproduce it. Historical contract rules and broker margin must be checked for each backtest period.

Public ERCOT prices provide settlement references but not dated ERA executable bid/ask, size or persistence. Public EIA and swap-report searches did not produce a usable matching quote tape. WRDS subscription access was discussed, but no qualifying export was incorporated. `public_swap_intake.py` and strict quote-intake code retain the research path without replacing missing quotes with fake executions. Required next data are dated contract identifiers, time-stamped bid/ask and sizes, official final settlement, variation-margin marks, actual charges and trading sessions. Until obtained, no futures profitability figure is reported.

The 15-minute model has different possible uses: storage control, dispatch decisions or very-short-horizon hedging where a real executable instrument exists. Our historical next-day auction profit does not validate any of those applications. Selling at a forecast future price is not a trade.

## 14. Limitations, reproducibility and conclusions

The results support four conclusions. First, load/renewable forecasts and nonlinear residual-demand features provide interpretable structure, but a simple seasonal or physical regression can remain highly competitive. Second, latest eligible dispatch information matters greatly for 15-minute prices, and a two-part local/system forecast is a useful research representation. Third, median-based trading remains difficult to beat in total historical dollars, even when a selective learned strategy has a higher hit rate and lower observed losses. Fourth, mathematical jump risk can reduce exposure before large mistakes, but the present probability estimates and unmatched exposure comparison do not establish optimal sizing.

The main threats to validity are incomplete original source vintages; small and selected event samples; numerous already-inspected variants; inconsistent cohorts across historical tables; single-seed neural fits; no selection-adjusted inference; incomplete operational latency; unverified order allocation, market access and costs; simplified cash/stress assumptions; missing actual-contract entry quotes; and nonstationary generation, storage and market rules. Excluding a variable because its historical panel is inadequate does not establish that the variable is economically irrelevant.

All headline comparisons link to retained metrics and ledgers. `evidence_index.csv` records original source path, row count and SHA-256; `model_results_index.csv` lists scored model names with native scope; `source_inventory.csv` distinguishes available code from evaluated evidence. The report renderer packages summaries without refitting. Frozen trading artifacts and exact schemas are under `model_orchestrations/trading_strategies`. Existing frozen 15-minute artifacts remain under `model_orchestrations/rt15_current`. Git LFS is required for model binaries. Confidential slides, credentials, environment files and public-source session tokens are not part of this report or the new handoff.

Final software verification passed 204 tests, including frozen-order parity, cutoff rejection, threshold-selection timing, shared account limits, jump-process moments and daylight-saving sequence behavior. HTML links, embedded figures and artifact checksums were also checked. These checks establish implementation consistency within the supplied assumptions, not historical execution or data-vintage certification. See `verification.json`.

## Appendix A. Reproduction and inference

Use Python 3.12, install the existing repository dependencies and trading extra, and restore LFS objects. Exact model runtime versions are recorded beside the trading bundles.

```sh
git lfs pull
python -m pip install -e './code[trading,dev]'
python code/scripts/setup_data_link.py
export PYTHONPATH=code
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Inspect frozen forecasts and order proposals; does not train or trade.
python -m powerforecast.trading_strategy_inference \
  --model random_forest \
  --input code/reports/model_orchestrations/trading_strategies/example_as_of_features.csv \
  --output output/example_random_forest_orders.csv

# Rebuild the offline paper using saved local experiment outputs.
python code/scripts/build_final_project_report.py

# Source-archive-dependent research regeneration, in dependency order.
python -m powerforecast.next_day_trading
python -m powerforecast.trading_model_expansion
python -m powerforecast.trading_battery_matched
python -m powerforecast.trading_sizing --extra-orders output/trading_model_expansion
python -m powerforecast.trading_jump_sizing
python -m powerforecast.trading_jump_residual
python -m powerforecast.trading_jump_report
```

Report rebuild/regeneration requires the source experiment outputs listed by the evidence index. The shipped HTML/CSV evidence can be read without those ignored output caches. Full upstream downloads and vintage reconstruction are not promised by a report-only snapshot. New collection can retrieve revised objects. Do not overwrite the supplied evidence when checking a historical result; regenerate into a separately preserved checkout/output snapshot.

## Appendix B. Inputs and outputs by saved workflow

- `regional_load` / `power_components`: past load and forecast weather/history → regional/system load and renewable forecasts → MW input tables and readiness audits.
- `price_models`, `current_prices`, `price_regimes`: eligible physical/time/capacity inputs → OLS/ridge/tree/MLP/LSTM → hourly DA or RT dollars/MWh, with target-specific schemas.
- `ar_arma` and stochastic modules: source-specific lagged/seasonal inputs → serial processes or stochastic paths → price diagnostics, forecast means, scenarios and residual checks.
- `paper_rt15*`: paper-like price/exogenous/history settings → single/bagged trees, reserve trees and neural comparisons → quarter-hour scores, replication-gap audits and labels.
- `rt15_basis_model_comparison`, `rt15_component_blend`: eligible system/local snapshots → two-part tree/LSTM/blend → quarter-hour North Hub, statewide and basis outputs.
- `rt15_two_part_revision` and follow-up event modules: original eligible projection pairs, system/basis revisions and physical diagnostics → explicit rule/challenger → adjusted forecasts and event scores.
- `next_day_trading`, `trading_model_expansion`: prior-morning physical/price features → separate RT/spread estimators → forecast tables, frozen thresholds, unsigned auction proposals and historical fills.
- `trading_sizing`: previous completed block outcomes plus frozen forecast edge → sizing/account rules → requested/permitted MW, reserves, cash dates and P&L ledgers.
- `trading_jump_sizing`, `trading_jump_residual`: completed spread/error history → fitted seasonal OU/jump distribution → scenario risk, requested MW and shared-account replay.
- `trading_strategy_inference`: caller-provided cutoff-safe feature CSV → trusted frozen RF/XGB or recent-median rule → unsigned sell-order proposal; it reads no target labels and places no orders.

## Appendix C. Reading the evidence correctly

The metric register preserves earlier exploratory failures as well as later successes. Its rows must be filtered by target, year, cohort, input-delay assumption, costs, capital and sizing policy before comparison. A historical “test” label is reproduced from the source; the main text explains when that period was subsequently reused. SHAP methods and values apply only to the specific fitted model and explained sample. Earlier weekly presentations remain historical snapshots, not current model contracts.

## Appendix D. Selected references

- Fiorenzani, S. (2006). Quantitative Methods for Electricity Trading and Risk Management. [Publisher](https://link.springer.com/book/10.1057/9780230598348).
- Lago, J., Marcjasz, G., De Schutter, B., and Weron, R. (2021). Forecasting day-ahead electricity prices: a review, best practices and an open-access benchmark. [DOI](https://doi.org/10.1016/j.apenergy.2021.116983); [implementation](https://github.com/jeslago/epftoolbox).
- Hong, T., and Fan, S. (2016). Probabilistic electric load forecasting: a tutorial review. [DOI](https://doi.org/10.1016/j.ijforecast.2015.11.011).
- Fata, E., Kadota, I., and Schneider, I. (2018). Comparison of Classical and Nonlinear Models for Short-Term Electricity Price Prediction. [Paper](https://arxiv.org/abs/1805.05431).
- Lundberg, S., and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. [Paper](https://arxiv.org/abs/1705.07874).
- Moreira, A., and Muir, T. Volatility Managed Portfolios. [NBER record](https://www.nber.org/papers/w22208).
- Busseti, E., Ryu, E., and Boyd, S. (2016). Risk-Constrained Kelly Gambling. [Author record](https://web.stanford.edu/~boyd/papers/kelly.html).
- Deschatre, T., Féron, O., and Hoffmann, M. Estimating fast mean-reverting jumps in electricity market models. [Paper](https://arxiv.org/abs/1803.03803).
- ERCOT. [Market prices](https://www.ercot.com/mktinfo/prices/), [product catalogue](https://www.ercot.com/mp/data-products), [nodal protocols](https://www.ercot.com/mktrules/nprotocols/current).
- ICE Futures U.S. ERCOT North RT Peak Daily Mini Fixed Price Future, ERA. [Specification](https://www.ice.com/products/71544051).
