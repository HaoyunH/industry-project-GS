# Proposed PR: Organize source-only ERCOT model workflows and research handoff

Target: `HaoyunH/industry-project-GS`, base `main`.
Head: `adityaaryan2408:aditya/reproducible-research-handoff`.

The repository mixed research code with data, fitted models and generated results, and its README described older study cohorts. This change makes the current Git tree source-only and provides executable procedures for fitting, validation, backtesting and reporting against local data.

## Changes

- Move the package to `src/powerforecast`, retaining the `code/powerforecast` compatibility link and historical script entry points.
- Remove data, weights, predictions, results and presentations from Git tracking. Preserve the author's files outside the checkout with ignored local links; do not delete datasets or rewrite shared Git history.
- Add versioned workflow/model/strategy configurations and `powerforecast.orchestrate list/plan/check/run`.
- Record exact splits, resolved parameters, source/data hashes, fitted weights and outputs **locally** for each new selected-model run. Separate validation selection from test evaluation and refuse to overwrite an existing fit.
- Document every model family and its original procedure, input/output definitions, study cohorts, limitations and local dependencies. Keep original research procedures accessible without shipping their data.
- Add portable generated-fixture tests and a Git-index guard against accidentally publishing artifacts again.

## Validation

- 265 local tests passed, including original research checks and new orchestration tests.
- Actual local 2026 LightGBM fit, validation, backtest and report completed using the 146-feature input matrix. Test PnL $12,720.90, daily-PnL Sharpe 1.616996 and maximum drawdown $960.21 match the selected no-percentage-cap reference for that year.
- Model check reports 26,280 training rows, 8,736 validation rows and 8,088 test rows, with the configured readiness boundaries.
- Default source tests use generated data; GitHub CI does not require private/local datasets. Remote CI has not run because this branch has not been published.
- Git index contains source/config/documentation only; data and results remain local. High-confidence credential scan found no credentials in source text.

## Review notes

This is a research procedure, not a live order interface. Original publication-vintage assumptions, simulated clearing and research costs remain documented. The new workflow selects rules under its declared no-cap validation policy; other historical accounts are not silently relabelled as the same experiment.

Previously committed artifacts remain in old Git history. Reviewers should preserve any data-bearing checkout before switching branches, or use a fresh shallow source-only checkout and populate its ignored local inputs separately.
