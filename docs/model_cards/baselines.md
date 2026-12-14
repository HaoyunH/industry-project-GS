# Seasonal and median baselines

**Inputs → model → outputs:** eligible historic prices grouped by delivery hour/weekday → repeat an earlier value or take a median → RT price; where DA is estimated too, predicted RT minus predicted DA is the spread.

| Identifier | Definition in the long-history comparison |
|---|---|
| `recent_hour_median` | Same-hour price median over the saved recent 27-day feature window |
| `median_weekday4` | Median of the preceding four matching weekdays at the same local hour, separately for DA and RT |
| `median_weekday_full` | Expanding eligible same-weekday/hour median, separately for DA and RT |
| seasonal naive | Copy the declared earlier daily/weekly corresponding value; retained in original forecasting studies |

`weekday_controls` collapses repeated local-hour values before shifting, so the first fall-back hour cannot predict the second using the same delivery day. Price-history windows and publication policy belong to the specific run, not to the generic word “median.”

No fitted coefficients or neural weights are needed. The history-selection procedure and saved prices are still model artifacts and must be reproducible. A selected trading rule additionally has validation-chosen direction thresholds/limits. Zero filled buys for a median strategy may reflect its selected rules; it does not mean RT never exceeds DA.

**Strength/weakness:** robust seasonal benchmark, transparent and resistant to isolated extremes; slow to adapt to structural changes and cannot directly react to new physical forecasts. The median price need not be the expected settlement payoff.

**Explainability:** display the exact historical observations used for a forecast. SHAP is generally less useful than this direct explanation. Full-history and recent medians are separate comparisons.

**Source:** long-history controls in `src/powerforecast/trading_physical_history.py`; market features in `src/powerforecast/hourly_price_challengers.py`. Generated histories, schemas and results stay local, outside Git. Training/timing/cost rules: [backtest assumptions](../BACKTEST_ASSUMPTIONS.md).
