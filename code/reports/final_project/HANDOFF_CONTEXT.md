# Teammate and AI handoff

Read `FINAL_PROJECT_REPORT.md` first. The corresponding HTML embeds its three figures and works offline. `EVIDENCE_REGISTER.md`, `evidence_index.csv` and `model_results_index.csv` locate native saved scores without pooling incomparable horizons or source assumptions.

The current short-horizon reference is the frozen two-part LightGBM/LSTM equal blend under `../model_orchestrations/rt15_current`. It forecasts North Hub quarter-hour RT settlement from cutoff-admitted system/local signals. One-/five-minute archive receipt assumptions and original-report event studies have different evidence strength. The published $1.03 paper benchmark has not been exactly reproduced.

The new trading handoff is `../model_orchestrations/trading_strategies`. It forecasts tomorrow at previous-day 09:00 Central; it cannot use tomorrow's live quarter-hour signals. Price models train on 2023, buffers select on 2024, and the historical 2025 replay is already researched. RF, XGB and median explainers state exact triggers. Frozen inference reads no actual targets and submits no order. Do not reuse a 2024-selected threshold during 2024 evaluation as though it had already been selected.

Random Forest's advantage is selectivity and smaller observed dollar losses, not total P&L superiority over the median. The median earns more over all dates and over Random Forest's active dates, with different exposure. Jump-tail sizing lowers dollar risk and profit; that second comparison is not exposure matched. Probability calibration does not justify a confident Kelly allocation.

Before changing a result, preserve the source snapshots and compare on identical dates, cutoffs, costs, account limits and exposure. Do not promote a historical inspected period into a fresh untouched test. Do not replace original forecast vintages with future actuals or present a current outage revision as historically known. No matched 2023–2025 battery-dispatch or news panel has been established for the new trading fits.

Use Python 3.12 and Git LFS. Exact binary runtime versions and checksums live beside the models. Full reruns require source caches under ignored `output/`; the report snapshots and frozen inference do not. Prior weekly decks remain historical snapshots. The final paper supersedes their scope/ranking claims where it explicitly reconciles them.

No verified historical executable ERA bid/ask tape, actual execution, audited margin model or guaranteed profitability is supplied. Do not transmit live orders. The PR is a research handoff for review; merge and any subsequent publication/trading decision belong to the maintainers/user.
