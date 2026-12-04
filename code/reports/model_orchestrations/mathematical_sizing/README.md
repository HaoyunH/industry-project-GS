# Hit ratios and mathematical position sizing

## What a hit means

Daily hit ratio = profitable **filled trading days** / days with any fill. Filled-hour hit ratio = profitable filled delivery hours / filled delivery hours. Count profits after the assumed $1/MWh cost. Exclude no-fill days/hours. Keep break-even filled observations in the denominator, without counting them as wins. These are conditional trading outcomes, not accuracy on all predicted prices. Profit factor and average wins/losses accompany the percentages.

`output/trading_jump_sizing/existing_strategy_hit_ratios.csv` contains all 33 primary strategy variants and their six saved sizing policies. The headline comparison uses the common $5m research account, constant-1MW requested quantity before shared account caps, and the same historical 2025 evaluation dates. A high hit ratio with only 23 trading days is not a well-established future success probability.

## Brownian motion, seasonality and jumps

For the sizing experiment let P(t) be the **daily peak-average DA-minus-RT difference**, in dollars per MWh. It is a price difference, not a percentage return or a log-price, and can be negative.

Write

\[
P_t=s(t)+X_t,\qquad dX_t=-\kappa X_tdt+\sigma dW_t+Y_t dN_t.
\]

Here s(t) is a deterministic seasonal curve, W is Brownian motion, N is a Poisson counting process with intensity lambda, and independent jump marks Y have mean mu_J and standard deviation sigma_J. The Poisson process is **uncompensated**. With no mean reversion (kappa=0), the limit is seasonal arithmetic Brownian motion with compound-Poisson jumps.

The exact solution, conditional on the current state and event times tau_j, is

\[
P_{t+h}=s(t+h)+e^{-\kappa h}(P_t-s(t))
+\sigma\int_t^{t+h}e^{-\kappa(t+h-u)}dW_u
+\sum_{t<\tau_j\le t+h}e^{-\kappa(t+h-\tau_j)}Y_j.
\]

The Brownian integral is normal with variance sigma^2(1-exp(-2*kappa*h))/(2*kappa). It is not the whole distribution once jumps are present. For the uncompensated jump term:

\[
E[P_{t+h}|P_t]=s(t+h)+e^{-\kappa h}(P_t-s(t))+
\lambda\mu_J\frac{1-e^{-\kappa h}}{\kappa},
\]

\[
\operatorname{Var}(P_{t+h}|P_t)=
\frac{1-e^{-2\kappa h}}{2\kappa}
\left[\sigma^2+\lambda(\sigma_J^2+\mu_J^2)\right].
\]

Leaving out the jump mean would be incorrect for this uncompensated specification. A compensated jump process requires a different drift convention.

This is a **daily block model**. A fitted decay coefficient or mathematically implied half-life must not be represented as precisely measured five-minute spike decay. Daily aggregation loses intraday event/reversal information.

## Fit and simulation

1. Fit annual Fourier terms K=2 and weekday effects using robust regression on completed data.
2. Fit the Gaussian OU control and OU-jump challenger to residuals. For a one-day OU-jump transition, condition on a Poisson event count and moment-match the random within-day jump attenuation within each component. Optimize the approximate likelihood over kappa, sigma, lambda, jump mean and jump standard deviation, with disclosed bounds and multiple initial values. This is a two-stage approximate fit, **not exact joint maximum likelihood**.
3. Refit monthly on up to 730 past completed blocks. Initial data availability is assumed at 09:00 Central following delivery. Every retained fit records the latest admitted label time. Source archive vintages are not fully certified.
4. Simulate 12,000 conditional scenarios per delivery day. The OU Brownian variance/decay and Poisson event timing simulation are exact for the fitted SDE, even though parameter estimation is approximate. Conditional event times are uniform within the horizon. The horizon uses the actual gap from the last available block, often two days.
5. For the first experiment, recenter simulated risk around each unchanged ML full-block DART forecast, and leave auction signals and price limits frozen. Test Gaussian OU volatility scaling, jump-inclusive volatility scaling, a $500 worst-5%-tail loss budget per 1MW, and the same tail budget gated by a model-implied 60% probability of positive full-block profit. Model-implied probabilities need calibration; they are not known probabilities.

All proposed quantities pass through the same 2% submitted-order stress budget, 10% unsettled-reserve limit, 7-calendar-day synthetic cash lock, 10% cash drawdown halt, and quantity rounding as the earlier sizing experiment. Compare $1/$5 assumed per-MWh cost and 0.01/1MW quantity scenarios. The 0.01MW case is research-only; actual venue minima and quote sizes remain unverified.

For every first-experiment sizing rule, compare a constant quantity calibrated to its average active-day submitted quantity in 2024. This matches calibration exposure, not necessarily realized 2025 MWh. Keep dollar profit, PnL per MWh, drawdown, worst day and hit ratios together.

## Better conditioning: fit forecast errors

The second experiment models e(d) = actual block DART − predicted block DART. It fits the same seasonal OU-jump structure using **2024 predictions from price estimators trained on 2023**, then freezes those risk parameters for 2025. These errors are out of training relative to the price estimator. The research already used these years to develop models, so the new sizing evidence is still exploratory.

At every 2025 issue, state updating uses only forecast errors whose realized labels were already admitted. Simulated DART = today's ML forecast + simulated forecast error, retaining the fitted error mean/seasonality rather than forcing it to zero. This allows estimated bias and uncertainty to reduce or reject exposure. Test residual-jump tail budgeting and a 60%-probability/positive-expected-PnL gate. The gate thresholds are fixed, not optimized on 2025 outcomes.

The full-block error distribution does not jointly model which hourly auction limits will fill. It also uses point parameter estimates rather than integrating parameter uncertainty. Those limitations can cause overconfidence. Distribution calibration is scored against **full-block** realized outcomes; it must not be misreported as calibration of the actual partially filled strategy.

## Rerun

From repo root with the existing Python environment:

```sh
PYTHONPATH=code python -m powerforecast.trading_jump_sizing
PYTHONPATH=code python -m powerforecast.trading_jump_residual
PYTHONPATH=code python -m pytest code/tests/test_trading_jump_sizing.py code/tests/test_trading_sizing.py code/tests/test_next_day_trading.py -q
```

Outputs: `output/trading_jump_sizing/`. Parameter JSONs include training windows and convergence; scenario diagnostics record horizons and fit/state clocks; quantity schedules record forecast-conditioned probabilities, tail losses and requested MW; final order/daily ledgers retain the post-cap positions and realized historical outcomes. Tests cover exact conditional moments, jump-free limits, hit-ratio denominators and rejection of future sizing fits. They do not certify data revisions, market fills or broker margin.

## Recorded results and interpretation

On the saved 2025 replay with $1/MWh assumed cost, Random Forest's constant-quantity baseline won 19 of 23 filled trading days (82.6%) and 89 of 128 filled hours (69.5%). Forecast-error jump-tail sizing retained the same winning days while changing quantities: net PnL fell from $2,591.26 to $1,508.08, maximum drawdown fell from $253.86 to $128.39, and filled exposure fell from 128 to 72.02 MWh. These residual-model comparisons are **not exposure matched**; a reduction in dollar loss alone does not establish superior sizing. On August 12, requested rounded quantity was 0.58MW; on November 19 it was 0.50MW.

The Random Forest error fit used 335 completed 2024 daily observations. Approximate fitted parameters were kappa=3.797/day, Brownian sigma=21.447 dollars/MWh/sqrt(day), jump intensity=0.1418/day, jump mean=-41.376 dollars/MWh, and jump standard deviation=178.993 dollars/MWh. Parameter uncertainty is material and is not integrated into sizing.

The probability gate is not established as reliable: all five forecast-error probability models had worse Brier scores than the constant win probability learned from 2024 (approximately 0.2413). Random Forest's nominal 90% full-block interval covered approximately 87.7% of realized blocks. Calibration of full-block outcomes is distinct from predicting the profitability of partially filled hourly orders.

Verification: 22 tests passed, including the zero-mean-reversion Brownian limit, Monte Carlo conditional moments, missing/future clock rejection, and shared account constraints. The offline report is `output/trading_jump_sizing/MATHEMATICAL_SIZING_REPORT.html`; the complete saved hit ratios are `existing_strategy_hit_ratios.csv` in that directory. Rebuild the report with `PYTHONPATH=code python -m powerforecast.trading_jump_report` after regenerating experiment outputs.

## Research sources

- Deschatre, Féron & Hoffmann, *Estimating fast mean-reverting jumps in electricity market models*: motivates separating continuous dynamics from rapidly reverting jump shocks. Our daily aggregate approximation is not their high-frequency estimator. https://arxiv.org/abs/1803.03803
- Mari & Baldassari, *Ensemble Methods for Jump-Diffusion Models of Power Prices* (2021): electricity-price diffusion/jump modeling and estimation. We retain observed extremes for risk estimation and do not copy their reconstruction procedure. https://www.mdpi.com/1996-1073/14/8/2084
- Busseti, Ryu & Boyd, *Risk-Constrained Kelly Gambling* (2016): motivates explicit growth/drawdown tradeoffs. The current tail budgets do not implement its drawdown-probability guarantee. https://web.stanford.edu/~boyd/papers/kelly.html

The experiment places no live trades. Publishing the final handoff is a separate, explicitly authorized PR action.
