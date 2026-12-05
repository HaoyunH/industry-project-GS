# Next-day ERCOT trading research

Status: historical research, **not a verified profitable executable strategy**.
Keep the forecasting handoff unchanged. No upstream PR update is authorized.

## Inputs → models → outputs

At 09:00 Central on the previous day:

- Calendar and forecast temperature, load, wind, solar, net load, regional profiles.
- Prior real-time settlement history with the existing two-hour readiness buffer; prior cleared DA prices. Tomorrow's cleared DA prices are never features.
- Train only on 2023 rows. Declared component/region/load availability clocks must precede issue time. Missing clocks are exclusions, not guessed timestamps.
- Ridge spread regression, LightGBM spread regression, or independent LightGBM RT and DA forecasts. Compare with recent same-hour medians, limited always-buy, and no trade.
- Output: tomorrow's hourly RT forecast, RT-minus-DA spread and an hourly auction limit order. The 15-minute price-change model is **not** a next-day forecast and cannot consume tomorrow's inputs today.

Models are saved as local `joblib` artifacts in `output/next_day_trading`; only load trusted local artifacts. Feature order and source SHA256 are in `run.json`. Exact feature values are in `declared_features.parquet`, aligned with the sorted admitted input frame. Forecast records have issue and delivery UTC times in `hourly_forecasts.csv`.

## Auction strategy

Delivery: North Hub HE07–22 (06:00–22:00 local), 16 peak hours. Complete peak days only. The 09:00 forecast precedes the previous-day 10:00 DAM submission deadline.

Buy: choose whether to bid using predicted block RT-minus-DA spread. Submit 1MW variable hourly buy bids with limit = min(50, max(-250, predicted RT − threshold − 1)). A subsequent DA price strictly below that limit implies a price-taking fill in this research replay. Equality earns no fill. Partial fills are retained: **this is not a guaranteed flat-block exchange futures fill**. Cleared financial energy is economically exposed to RT-minus-DA through eligible market participation/QSE settlement.

Sell follow-up: reverse the signal and submit hourly financial sell offers with a minimum acceptable price of max(-50, predicted RT + threshold + 1). Earn DA-minus-RT when cleared. This was introduced after buy-side evaluation and is explicitly exploratory. It carries large scarcity-price downside; no finite stop protects an already-cleared hourly obligation.

Thresholds {0,2,5,10,20} are compared on 2024; the best 2024 choice is frozen on 2025. The selected buy family also comes from 2024, including no trade. This is chronological strategy research, not untouched OOS: these years appeared in earlier forecast research. 2026 physical rows are excluded because component availability clocks are missing. All candidate results are retained, including negative results.

The account starts at $100,000, max 1MW per hour. New positions halt after a drawdown above 10% using only delivery results available at the decision cutoff (assumed 09:00 on the day following delivery). This simplified account omits unsettled variation margin; it is **not a broker-certified collateral engine**. Costs are scenarios ($0.50, $1, $2, $5 per cleared MWh) with frozen order decisions, not confirmed tariffs. Price-taking auction fills omit market impact and participant credit constraints.

## Run and inspect

From repository root, using the existing project Python environment:

```sh
PYTHONPATH=code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m powerforecast.next_day_trading
PYTHONPATH=code python -m pytest code/tests/test_next_day_trading.py -q
```

Results: `output/next_day_trading/TRADING_RESEARCH.html` (offline, embedded chart), `metrics.csv`, per-model yearly order/daily ledgers, missing-timestamp and incomplete-day exclusion ledgers, `run.json`, model files. Seven-operating-day circular bootstrap intervals describe sampling uncertainty, not a profit guarantee. Peak daily losses, drawdown and removing the best winner are reported.

## Actual-contract action plan

1. **Identify:** ICE ERA, North Hub RT Peak Daily Mini, 16MWh per lot. A dated daily contract pays 16 × (official final settlement − purchase price) for a long, before fees. Its reference is ERCOT HE07–22, cash-settled; no battery or physical electricity is required for this futures payoff. Confirm current and historically applicable specifications and listing calendars.
2. **Acquire:** contract-specific dated bid/ask, timestamp, receipt time, displayed lot sizes and quote persistence at decision/order times. Require official final exchange settlement, publication time, historical margin schedules, broker fees and daily variation-margin marks. Public ERCOT reference prices alone supply the final payoff reference, not an executable entry price.
3. **Public search evidence:** EIA's website mentions ERCOT North, but the actual official 2023–2026 electricity workbooks downloaded here contain seven other hubs and no ERCOT rows. ICE's public ERA specification does not provide an executable historical quote tape. No substitute index, generic continuous future or settlement is accepted as an entry quote. Source manifest/checksums are in `output/next_day_trading/raw/eia_ice_sources.json`.
4. **Intake:** fill `ERA_actual_quote_template.csv` with genuine evidence. `validate_quotes` rejects missing/null entries, wrong exchange code, repeated security IDs, late or stale quotes, insufficient size and non-next-day orders. Schema validation is not source authentication or execution proof.
5. **Replay:** `contract_replay` is a long-only quote-conditional first implementation: buy one displayed lot at ask if predicted settlement exceeds ask + fees + a predeclared buffer. Reserve margin and stress a hypothetical -$250 settlement against a 2% account loss budget. The stress floor is an assumption, not a guaranteed limit. Require cash_settled_at_utc separately from price-publication time. Skip new orders while the earlier position awaits cash settlement; do not reuse future profits. Daily variation margin still needs real marks and a complete cash ledger. Quote persistence through execution remains required.
6. **Freeze and validate:** choose one rule and capital budget before a new forward period; use quote arrival latency, ask size, exchange sessions, brokerage access and realistic all-in charges. Compare no trade and simple spread/median rules on the same contracts. Require positive net results robust to costs, excluded winner, and uncertainty; do not keep tuning against the final period.
7. **Release gate:** only call it an executable profitable historical backtest after execution evidence, historical data-vintage audit, capital accounting and risk checks pass. Paper-trade the frozen rule before any capital commitment. No orders are placed by this code.

Sources: [ERCOT prices](https://www.ercot.com/mktinfo/prices/), [ERCOT protocols](https://www.ercot.com/mktrules/nprotocols/current), [ERA specification](https://www.ice.com/products/71544051), [ICE historical data service](https://www.ice.com/fixed-income-data-services/access-and-delivery/connectivity-and-feeds/ice-consolidated-history), [EIA wholesale files](https://www.eia.gov/electricity/wholesale/).

## First findings

The buy strategy selected on 2024 lost $890.15 in 2025 at $1/MWh cost. The exploratory sell LightGBM strategy earned $2,838.57 at $1 cost, $554.57 at $5 cost, and lost $625.84 on its worst observed day. Its seven-day bootstrap range includes losses (approximately -$380 to +$6,294). More seriously, the RT=$5,000 one-day scenario loses about $79,077 at the tested size. This fails a 2% loss budget on the illustrative $100,000 account. Around $4 million would be required for that particular stress at 1MW, reducing return on committed capital materially. No certified executable profitable strategy is established. Ten focused execution/timing/accounting tests pass after adding settlement-delay and risk-cutoff tests.

## Public-source follow-up and enforced risk budget

`public_swap_intake.py` downloads/audits the public ICE Trade Vault CSV reports without persisting the anonymous public session token. Two retained samples (2025-12-01 and 2026-10-14) contain 107 electricity report rows and mask all 107 underlying contract IDs. Seventeen Texas-region rows include capacity, options and a monthly swap, not an identifiable eligible dated ERA trade. Earlier sample requests for 2024-08-05 and 2025-08-05 return a retention-expired error (window starting 2025-11-29 at retrieval). The report may contain corrections/modifications of earlier executions; information availability starts at dissemination. No report price is treated as an executable quote. Raw records are local source evidence, not intended for redistribution. Official service: https://www.ice.com/ice-repository-and-confirmation-services/ice-trade-vault-north-america .

The new `enforce_stress=True` replay rejects the entire proposed block if submitted-limit exposure under the stress exceeds 2% of starting capital, using a $5/MWh fee cushion and 1MW granularity. It uses no future clearing prices. `risk_budget_metrics.csv` reports all candidates at $100k/$250k/$1m/$4.1m starting capital. At $100k, the LightGBM sell rule makes no trades under this gate. At $4.1m, its unchanged $2,838.57 profit is only approximately 0.069% of committed capital. Neither figure establishes an attractive realistic investment. Stress prices are assumptions, not guaranteed bounds, and simultaneous unsettled exposures still require actual margin marks.
