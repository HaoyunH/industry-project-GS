# Model and workflow configurations

- `workflows/selected_trading.json` is the executable fit/validate/backtest/report recipe. It names local inputs,exactsplitdates,thresholdcandidates,costs and limits. The new runner writes each execution under ignored `output/orchestrated/<run_id>/`.
- `experiments/lightgbm_physical_weather_rolling3y_2026.json` defines the saved candidate model parameters and146 source feature names; its RT and RT-minus-DA estimators fit separately.
- `strategies/selected_2026_no_percentage_caps.json` documents the earlier selected2026 rule. It is a reference; the new runner explicitly reselects using its declared validation policy.
- Other workflow JSON files register exact legacy stage commands and local prerequisites. RT15 snapshot paths must be set for the chosen cohort.

No datasets,weights,predictions or results are included. See [experiment procedures](../docs/EXPERIMENTS.md) for original study windows and [backtest assumptions](../docs/BACKTEST_ASSUMPTIONS.md) for accounting differences. Changing a configuration creates a new experiment,not a retroactive improvement of a saved result.
