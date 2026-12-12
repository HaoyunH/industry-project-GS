# Backtest procedure and comparison boundaries

This document defines source/configuration behavior. Data, fitted binaries, order ledgers, metrics, reports and other generated evidence stay local and are excluded from Git.

## What is being traded in the simulation

Next-day studies simulate financial DA-auction offers/bids at North Hub, offset by RT settlement. At 09:00 Central before the delivery day, the forecast selects direction and limits. The historical DA clearing price is observed only afterward for fill simulation. For the original hourly strategy, the average of 16 predicted peak spreads determines one block direction; hourly RT forecasts set different limits. Hours clear independently: this is not an all-or-none block contract.

For signed filled MWh `q`, gross profit is `q * (RT - DA)`. Positive q is buy DA/sell RT; negative is sell DA/buy RT. Net profit subtracts `abs(q) * assumed_cost`. Hourly RT is the mean of four complete quarter-hour settlements. Settlement against the RT price is not a manual RT market-order execution assumption. DA fill acceptance remains simulated; orders with a tie to the limit are conservatively treated as unfilled.

Primary cost is commonly $1/MWh, with $0 and some $5 sensitivities. These are not audited all-in fees. No simulated result proves actual auction acceptance, price impact, QSE access, broker terms, or ICE futures execution. Published settlement prices are not historical executable futures bid/ask quotes.

## Never pool these cohorts

| Cohort | Test dates | Account/rules |
|---|---|---|
| Long-history grid | 2011–December 3, 2026; 5,815 days, one incomplete 2013 day excluded | One continuous $10m research account per alternative; max 1MW/hour; original shared risk controls. 2011/12 provisional. |
| Matched RL/supervised | 2015–December 3, 2026; 4,355 days | Common 2015 start and original controls; not directly pooled with 2011-start accounts |
| No-percentage-limit replay | Same 2015 cohort | Saved forecasts and validation choices unchanged; all 1MW proposals restored; research 2% daily, 10% pending and 10% drawdown controls removed |
| December 10 price-only extension | 2026 through December 10 | Older frozen price/calendar LightGBM and median; existing strategy/account rules. Not an extension of the richer physical/weather LightGBM. |
| Recent ensemble experiment | 333 common 2025 days; 336 common 2026 days | Separate base/meta training and account policy; exploratory periods already inspected |
| RT15 | Study-specific matched quarter-hour cohorts | Forecast comparison, not automatically a strategy or order backtest |

Changing start date, account limits, publication delay, cost policy, feature set or target creates a distinct run. A cost sensitivity may hold positions fixed, while another experiment replays sizing under a new fee: inspect its contract before comparing.

## Train, validate, test

The long-history rolling fit uses years Y−4 through Y−2, validates on Y−1, and tests on Y; expanding retains all eligible earlier training history. Boundary labels are purged by the next issue cutoff. For the 2026 rolling model: training January 1, 2022–December 30, 2024 (1,095 days), validation January 1–December 30, 2025 (364 days), test January 1–December 3, 2026 (337 days). No model is automatically refitted on the validation year before testing.

Original long-history trading buffers and daily quote widths are chosen using validation only. The selected matched LightGBM rule independently selects buy/sell buffers in {0,5,20,40}, enables a side only after positive validation profit, and tests that fixed choice. For 2026, its buy buffer is $40 and sell buffer $0. Predicting RT and RT−DA uses separate fitted models; tomorrow's actual DA price is not subtracted at decision time.

All historical years have been inspected during research. Chronological fitting is necessary, but these rankings are not a pristine untouched final test. A desk evaluation needs a frozen forward protocol.

## Availability and revision limits

UTC joins, native-day checks and publication guards prevent many direct leakage errors. They do not recover unretained historical revisions. Physical annual archives use an explicit 45-day assumed publication delay and 49-day input lag; the data may contain later corrections. Original weather publication/init clocks are checked where retained. Rich-weather models alias simpler physical-history models before weather is trainable. Historical own MW forecasts must not be called official ERCOT forecasts.

Original RT15 report captures have stronger document-time evidence over their short retained windows. Other RT15 studies use modeled one-/five-minute delays. These timing experiments are distinct and should not be described as one fully certified live feed.

## Account controls, cash and collateral

The original long-history account uses the declared $9,000 positive/$−250 negative stress proxy, 2% daily submitted-risk cap, 10% pending-risk cap, 10% settled-cash drawdown halt, integer MW and a seven-calendar-day synthetic net-cash delay. These were research policies, **not ERCOT margin rules**, and $10m was chosen research capital. The no-percentage-limit replay removes the named controls; do not replace original account results silently.

The later `ercot_credit_actual` audit uses the official DA/RT invoice calendar, nets statement legs by invoice, and distinguishes debit due dates from credit payout dates. Its cash floor excludes a complete collateral reconstruction. Final archive prices are assigned to initial statements; unavailable initial/final/true-up vintages and historical daily credit factors prevent an exact participant funding calculation. Positive delivery PnL is not immediately spendable cash.

## Metrics

- MAE/RMSE/bias measure price predictions; they do not rank trade profitability directly. Negative bias is underprediction.
- Net dollar PnL, worst day, drawdown, traded volume, profit/MWh and side-specific results are the primary fixed-position strategy descriptions.
- Reported daily active-PnL Sharpe uses sqrt(365), includes eligible idle days, and assumes a zero cash benchmark. Some tables also retain HAC-7 sensitivity. No variance means undefined Sharpe, not zero risk. This omits unverified financing and access costs.
- Percentage returns and CAGR require an explicit funded-account denominator. A hindsight cash minimum is not a valid precommitted investment denominator. $1-normalised curves are accounting normalisations, not executable one-dollar strategies.
- Winning-trade ratios depend on whether the denominator is filled hours or traded days. A high hit rate can coexist with losses caused by a few large adverse moves.
- Ensembles, RL actions and source studies share inputs/errors; agreement is not a calibrated probability. SHAP values describe a specific fitted prediction model, not causal effects or automatically a trading decision.

## Superseded results

December 6, 2026: a legacy standalone-account stop was being applied before the intended shared account. The corrected proposal replay applies account controls only once. Earlier hourly PnL/Sharpe and the claim that every hourly model lost in 2019 are superseded. Forecast errors and daily-average paths were unaffected. Original artifacts remain in `output/trading_physical_history/pre_shared_account_fix_20261206/`; see the locally retained `shared_account_correction.json`. Never delete those records or rank them beside corrected runs as if they were current alternatives.
