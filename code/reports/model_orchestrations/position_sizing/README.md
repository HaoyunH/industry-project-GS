# Position sizing and expanded next-day trading models

## Research scope

The experiment asks **how much to trade**, alongside which forecast to use. Preserve the old constant-1MW experiment and the ten-slide deck. Compare each new strategy with the same forecast, direction, threshold, limits, dates, fees and account constraints, changing only quantity. Keep the dated-contract execution-data work open. No live orders are placed. The final research handoff publishes the code and evidence through a separately authorized PR.

This is a chronological **historical research replay**, not certified executable profitability. The evaluated 2025 dates have already supported extensive research. All new comparisons are exploratory; freeze any chosen rule before a new independent period.

## Inputs → models → output

Input cutoff: previous-day 09:00 Central. Output: tomorrow's North Hub hourly RT forecast and RT-minus-DA forecast, followed by financial buy/sell limit orders for HE07–22. Use only declared available calendar, archived forecast weather, our load/wind/solar/net-load estimates and prior price history. The new admitted feature group adds published planning-capacity headroom; it is not a real-time reserve measurement. Main learned models train in 2023, choose price buffers on 2024, and evaluate unchanged on 2025. Scalers and imputers fit on training rows only.

| Model | What it learns | How it supports a trade |
|---|---|---|
| Recent median | Middle same-hour prices from earlier days | Difference between typical RT and DA, plus RT estimate for limits |
| Ridge | Weighted effects with restrained coefficients | RT level and RT-minus-DA difference |
| Seasonal OLS | Daily/weekly/annual sine and cosine patterns | Simple seasonal price/difference benchmark |
| Dynamic OLS | Calendar, weather/physical estimates and admissible historical price lags | Direct regression of RT level and difference |
| Elastic net | Weighted regression with coefficient shrinkage and selection | Alternative linear benchmark |
| Random forest | Average of many branching decision trees | Nonlinear price/difference estimates |
| LightGBM | Trees that successively correct errors | Price-only ablation and physical-plus-planning ablation |
| XGBoost | Regularized boosted trees | Nonlinear challenger on the same expanded features |
| ANN | Feed-forward neural network | Nonlinear mapping from features to each delivery hour |
| RNN | Small recurrent neural network | Processes the future-known delivery-day covariate sequence |
| LSTM | Recurrent network with memory gates | Same sequence experiment with more controlled memory |
| AR(1) | Daily block prices/differences depend on the previous completed block | Minimal mathematical serial-dependence benchmark |
| ARMA(1,1) | Adds a lagged forecast-innovation effect | Mathematical alternative to plain AR |

The neural sequence contains the full next-day *forecast covariates*, plus lag features for past prices. It never contains tomorrow's realized prices. It is not the operational 15-minute model or a full 28-day raw-history architecture. Neural fits use 400 fixed training steps, squared loss, gradient clipping and seed 17. AR parameters fit on 2023 daily block observations and remain fixed; the state filters only completed blocks available by each issue. The tabular/neural training panel starts in April 2023; the price-only AR benchmark can use the full 2023 archive. All compare the same evaluation peak dates.

## Additional-input audit

- **Planning headroom:** admitted when `capacity_available_at_utc <= issue_at_utc`. Original historical object revisions remain incompletely certified.
- **Battery fleet MW:** 2023 coverage is December only, 744 hourly rows/31 days, with **one unique rating**. Matched Ridge/LightGBM/LSTM runs with and without it are retained as diagnostics. The fleet effect is unidentifiable from a constant training feature. Neural extrapolation to larger future fleet sizes is not evidence of a learned battery effect. Exclude all matched-cohort runs from the primary ranking.
- **Battery dispatch/state of charge, outage/adequacy feeds:** earlier original-publication tests cover late 2026, without a matched original-vintage 2023–2025 panel. Do not insert future captures into this split.
- **News, precipitation and flooding:** no aligned certified publication-time panel exists here yet. They remain proposed ablations.
- **Tomorrow's cleared DA price and tomorrow's SCED/RTD:** excluded from a prior-day morning forecast. They belong to a different forecast setting.

## Quantity rules

Every rule proposes one quantity shared across the submitted peak hours. Hours can fill independently. The risk calculation uses the full block to preserve correlation among hours.

1. **Constant 1MW requested:** the reference, subject to exactly the same account constraints as dynamic rules.
2. **Inverse volatility:** `q = reference_vol / recent_vol`, clipped to 0.1–3MW. Double the recent volatility means half the requested quantity, before caps.
3. **Inverse variance:** square that ratio, making exposure reductions stronger when volatility rises.
4. **Forecast edge over variance:** scale the inverse-variance quantity by positive predicted full-block net edge, with $100 as a fixed normalization. This is a sizing heuristic, not a proven optimal portfolio.
5. **Empirical tail-loss budget:** target a worst-5%-day average loss budget of 0.01% of account capital, estimated from earlier block outcomes. This is CVaR-inspired budgeting, not a replication of a stochastic bidding optimization paper.
6. **Conservative approximate Kelly:** `q = 0.1 × capital × predicted_edge / historical_second_moment`, capped at 3MW. This is a quadratic log-growth approximation with a 10% fraction. It is not exact Kelly, a drawdown probability guarantee, or a reliable estimate of the optimal trade size. Prediction and fill uncertainty can invalidate its suggested exposure.

Risk history: latest 60 completed peak days, at least 20. A block's outcome is assumed usable at 09:00 Central on the following day, so a prior-day 09:00 issue cannot use that unfinished day's final outcome. Reference volatility is the median of past-only rolling risk estimates over the 2024 calibration period, frozen for 2025. Normalizations and constants use 2024 only. The initial full-year 2023 volatility reference was dominated by scarcity shocks and saturated most proposed quantities at their cap; it is not used in the final calibrated comparison.

## Common account constraints

- Base account $5 million, with an additional $100,000 feasibility scenario. Capital is a research scenario, not verified required exchange margin.
- Maximum proposed 3MW. Daily submitted-order stress no greater than 2% of current settled cash. Total stress reserved on open/unsettled blocks no greater than 10%.
- Stress **all submitted hours**, not only hours later observed to fill. Use RT=-$250 for buys and RT=$5,000 for sells, plus a $5/MWh fee cushion. These are scenarios, not guaranteed settlement bounds.
- Reserve the submitted stress for 7 calendar days after delivery, releasing PnL only at the assumed cash date. This deliberately avoids using future profits for today's quantity. Actual cash calendars and daily margin marks are still required for an executable-account claim.
- Halt new positions after settled-cash drawdown above 10%. Already-cleared obligations remain exposed.
- Compare a 0.01MW **research** granularity with whole 1MW granularity. Neither proves venue eligibility or futures fills. Do not present fractional research quantities as executable ERA lots.
- Costs $1 and $5 per filled MWh are scenarios. Limits and signals remain frozen, while higher costs may change later risk halts. Bid/ask spreads, market impact, fixed access costs and capital funding are not verified.

The new constrained constant baseline can differ from the old unconstrained 1MW replay because it now reserves capital across overlapping days. Compare sizing rules **inside this common account**, not only against the old headline PnL.

## Fair comparisons and saved evidence

For each rule, also fit a constant quantity equal to its average submitted size on active days in 2024, then freeze it for 2025. This matches calibration-period exposure; it does not guarantee equal 2025 exposure. Report actual MWh, PnL per filled MWh, losses and drawdown alongside dollars so a larger position cannot masquerade as a better model.

Files in `output/trading_model_expansion`: fitted estimators/NPZ neural weights, feature clocks, feature-audit exclusions, forecast outputs, constant-size order/daily ledgers, and threshold manifest. Files in `output/trading_position_sizing`: per-rule quantity decisions, risk-history cutoffs, reserved exposure, daily/order ledgers, calibration constants and metrics. Local joblib objects are trusted-project artifacts only.

Run from repository root using the existing Python environment and `PYTHONPATH=code`:

```sh
python -m powerforecast.trading_model_expansion
python -m powerforecast.trading_battery_matched
python -m powerforecast.trading_sizing --extra-orders output/trading_model_expansion
python -m pytest code/tests/test_trading_sizing.py code/tests/test_next_day_trading.py -q
```

## Research grounding

- **Moreira & Muir, Volatility Managed Portfolios (2017):** motivates reducing exposure when lagged variance is high. Their evidence concerns other financial portfolios; any ERCOT benefit must be tested. [NBER working-paper record](https://www.nber.org/papers/w22208).
- **Busseti, Ryu & Boyd, Risk-Constrained Kelly Gambling (2016):** formulates log-growth allocation with drawdown constraints and explains a quadratic connection to mean-variance allocation. Our clipped fractional approximation does not implement their probability-bound guarantee. [Author paper and code](https://web.stanford.edu/~boyd/papers/kelly.html), [paper](https://arxiv.org/abs/1603.06183).
- **Mehdipourpicha & Bo, Risk-Constrained Bi-Level Optimization for Virtual Bidder Bidding Strategy in Day-Ahead Electricity Markets (2020):** motivates explicit tail-risk constraints for virtual bids. Our historical worst-tail budget is a simpler challenger. [University research record](https://scholarsmine.mst.edu/ele_comeng_facwork/4384/).

No research paper guarantees profit, correct tail calibration, or execution at an observed archive settlement price.
