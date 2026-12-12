"""Predict a five-minute system price curve and reconcile it with North Hub settlement."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .paper_rt15_reserve_tail import complete_events
from .rt15_dispatch_reference import FEATURES, inputs, original_sced
from .rt15_experiment import score
from .rt15_geography import settlement_ledger
from .rt15_system_basis import CUTOFF, fit, system_quarter
from .rt_dispatch import FIVE, QUARTER, TZ

STEPS = ["system_first_5min", "system_second_5min", "system_third_5min"]


def falling_dispatch(data):
    return data.current.ge(150) & (data.move5.lt(-10) | data.move15.lt(-30))


def make_targets(issues, dispatch):
    clock = pd.date_range(issues.min(), issues.max() + 2*FIVE, freq=FIVE)
    averages = system_quarter(clock, dispatch, duration=FIVE)
    separated = pd.DataFrame({field: averages.reindex(issues + k*FIVE).to_numpy()
                              for k, field in enumerate(STEPS)}, index=issues)
    separated["system_actual"] = separated[STEPS].mean(axis=1, skipna=False)
    direct = system_quarter(issues, dispatch)
    usable = separated.system_actual.notna() & direct.notna()
    if not np.allclose(separated.loc[usable, "system_actual"], direct.loc[usable], rtol=0, atol=1e-6):
        raise ValueError("Five-minute averages do not reconcile to the quarter")
    # Use the same 15-minute coverage rule for both targets.
    return separated.where(direct.notna())


def forecasts(train, test, output, *, features=FEATURES):
    def estimate(name, column, anchor, weight=None):
        return fit(train, test, features, column, anchor, output / f"{name}.joblib.gz", sample_weight=weight)

    direct = estimate("north_direct", "actual", "dispatch_reference")
    basis = estimate("north_basis", "basis_actual", "old_system_basis")
    system = estimate("system_quarter", "system_actual", "current")
    predictions = pd.DataFrame({"reference": test.dispatch_reference, "direct": direct, "basis": basis,
                                "quarter_system": system, "quarter_components": system+basis}, index=test.index)
    for step in STEPS:
        predictions[f"{step}_estimate"] = estimate(step, step, "current")
    curve = predictions[[f"{step}_estimate" for step in STEPS]].mean(axis=1)
    weighted = [
        estimate(step+"_more_weight_on_drops", step, "current",
                 1+((train.current-train[step]).clip(lower=0, upper=250) / 50))
        for step in STEPS
    ]
    weighted_curve = pd.concat(weighted, axis=1).mean(axis=1)
    falling = falling_dispatch(test)
    # All gates use only the issue-time price and prior movement.
    predictions["system_curve"] = curve
    predictions["curve_components"] = curve+basis
    predictions["gated_drop_curve"] = (weighted_curve+basis).where(falling, predictions.quarter_components)
    predictions["equal_mix"] = .5*(predictions.curve_components+predictions.quarter_components)
    predictions["falling_gate"] = falling
    return predictions


def summarize(block, events, names, folder, source):
    phases = complete_events(events, block.index)
    episodes = phases.merge(block.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    episodes.to_csv(folder / f"{source}_event_phases.csv", index=False)
    groups = {"all": block, "above_200": block.loc[block.actual.gt(200)],
              "falling_gate": block.loc[block.falling_gate], **dict(list(episodes.groupby("phase")))}
    rows = []
    for name, frame in groups.items():
        if frame.empty:
            continue
        days = pd.DatetimeIndex(frame.event_start if "event_start" in frame else frame.index).tz_convert(TZ).date
        for model in names:
            change = frame[model].sub(frame.actual).abs() - frame.quarter_components.sub(frame.actual).abs()
            by_day = change.groupby(days).agg(["sum", "size"])
            indices = np.random.default_rng(17).integers(0, len(by_day), (5000, len(by_day)))
            sample = by_day["sum"].to_numpy()[indices].sum(axis=1) / by_day["size"].to_numpy()[indices].sum(axis=1)
            lower, upper = np.quantile(sample, [.025, .975])
            rows.append({"sample": source, "phase": name, "model": model,
                         "whole_events": phases.event_start.nunique(), **score(frame.actual, frame[model]),
                         "mae_minus_quarter_components": change.mean(),
                         "paired_day_low": lower, "paired_day_high": upper})
    block.to_parquet(folder / f"{source}_predictions.parquet")
    return rows


def compare_prior(block, events, prior, delay):
    earlier = pd.read_parquet(prior / f"lag{delay}_predictions.parquet")
    names = ["spike_weighted_when_active", "move_weighted_when_active"]
    matched = block.join(earlier[["actual", *names]], how="inner", rsuffix="_earlier")
    if not matched.actual.equals(matched.actual_earlier):
        raise ValueError("Prior holdout used different prices")
    phases = complete_events(events, matched.index)
    scored = phases.merge(matched.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    cohorts = {"all": matched, **dict(list(scored.groupby("phase")))}
    return [{"delay_minutes": delay, "phase": phase, "model": name, **score(rows.actual, rows[name])}
            for phase, rows in cohorts.items() for name in ["direct", "quarter_components", "curve_components",
                                                           "gated_drop_curve", *names]]


def run(hubs, dispatch, releases, settlements, market, output, prior_tail=None):
    output.mkdir(parents=True, exist_ok=True)
    archive = pd.read_parquet(hubs)
    label_dates = archive.assign(settlement_posted=archive.index+2*QUARTER)
    sced = pd.read_parquet(dispatch).assign(published=lambda rows: rows.run)
    actual_sources = original_sced(releases)
    actual_prices = (pd.concat([settlement_ledger(folder) for folder in settlements]).sort_values("settlement_posted")
                     .drop_duplicates("issue_at_utc").set_index("issue_at_utc").sort_index())
    ledger = pd.read_parquet(market).set_index("issue_at_utc").sort_index()
    targets = make_targets(archive.index, sced)
    events = event_cohorts(archive.HB_NORTH)
    events = events.loc[events.event_start.ge(CUTOFF)]
    scores, scope, paired = [], [], []
    for delay in (1, 5):
        folder = output / f"delay_{delay}min"
        folder.mkdir(exist_ok=True)
        modeled = inputs(archive.index, sced, label_dates, delay).join(targets)
        modeled["basis_actual"] = modeled.actual-modeled.system_actual
        train = modeled.loc[modeled.label_posted.le(CUTOFF)].dropna(subset=STEPS+["basis_actual"])
        test = modeled.loc[modeled.index >= CUTOFF]
        original = inputs(ledger.index, actual_sources, actual_prices, delay)
        if not np.allclose(original.actual, ledger.actual.reindex(original.index), atol=.00001, rtol=0):
            raise ValueError("Original-release labels disagree")
        models = ["reference", "direct", "quarter_components", "curve_components", "gated_drop_curve", "equal_mix"]
        matched = pd.concat([test.assign(sample="archive"), original.assign(sample="original_release")])
        matched = pd.concat([matched, forecasts(train, matched, folder)], axis=1)
        for source, sample in matched.groupby("sample"):
            if source == "original_release":
                previous = ledger.loc[sample.index]
                sample = sample.assign(latest_north=previous.north_sced, forward_rule=previous.combined_decay_and_adder)
            elif prior_tail:
                paired.extend(compare_prior(sample, events, prior_tail, delay))
            scores.extend(dict(row, delay_minutes=delay) for row in summarize(
                sample, events, models + (["latest_north", "forward_rule"] if source == "original_release" else []),
                folder, source))
        scope.append({"delay": delay, "train_n": len(train), "archive_n": len(test), "original_n": len(original),
                      "last_training_delivery": train.index.max(), "last_training_availability": train.label_posted.max()})
    pd.DataFrame(scores).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(scope).to_csv(output / "scope.csv", index=False)
    if paired:
        pd.DataFrame(paired).to_csv(output / "matched_prior_tail.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hubs", "dispatch", "releases", "market", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--settlements", type=Path, nargs="+", required=True)
    parser.add_argument("--prior-tail", type=Path)
    run(**vars(parser.parse_args()))
