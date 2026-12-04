"""Choose ERCOT look-ahead weights using only earlier complete spike events."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .rt15_experiment import score
from .rt15_forward_holdout import COLLECTED, PUBLISHED

GRID = (0., .125, .25, .5, .75, 1.)
FIXED = .25
CAP = 50.
WARMUP_EVENTS = 2


def adjustment(gap, weight):
    return (gap.fillna(0.)*weight).clip(lower=-CAP, upper=CAP)


def learned_weight(train):
    if train.gap.dropna().empty:
        return FIXED
    loss = {value: (train.dispatch + adjustment(train.gap, value)-train.actual).abs().mean()
            for value in GRID}
    return min(GRID, key=lambda value: (loss[value], abs(value-FIXED), value))


def north_ramp_only(frame):
    return frame.north_sced + (.5*frame.north_sced_move.clip(lower=0)).where(frame.SystemLambda.ge(200), 0.)


def apply(frame, weights, include_stress=False):
    forecast = {"dispatch": frame.dispatch,
                "fixed_quarter": frame.dispatch+adjustment(frame.gap, FIXED),
                "learned_pooled": frame.dispatch+adjustment(frame.gap, weights["pooled"]),
                "learned_by_direction": frame.dispatch+adjustment(
                    frame.gap, np.where(frame.gap.lt(0), weights["down"], weights["up"]),
                )}
    if include_stress:
        pre = north_ramp_only(frame)
        gate = frame.SystemLambda.ge(200)
        forecast = {name: (pre+(point-frame.dispatch)).where(gate, frame.dispatch)
                    for name, point in forecast.items() if name != "dispatch"}
        forecast["dispatch"] = frame.dispatch
        forecast["original_stress"] = frame.prior_stress_rule
    return frame.assign(**forecast), tuple(forecast)


def validate(frame, clock, delay):
    deadline = frame.issue_at_utc-pd.Timedelta(minutes=delay)
    field = "latest_received" if clock == COLLECTED else "latest_posted"
    if (frame.dispatch_available.gt(deadline).any() or frame[field].gt(deadline).any()
            or frame.actual_posted.lt(frame.issue_at_utc+pd.Timedelta(minutes=15)).any()):
        raise ValueError("Invalid release times in original look-ahead input")


def run(mirror, original, hubs, output):
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(mirror)
    data = data.loc[data.complete_on_both].assign(gap=lambda x:x.latest_mean-x.dispatch)
    if data.empty:
        raise ValueError("No matched complete events in the mirrored input")
    events = event_cohorts(pd.read_parquet(hubs).HB_NORTH)
    nov = pd.read_parquet(original)
    november = nov.loc[nov.issue_at_utc.between("2026-11-11T06:00Z", "2026-11-12T06:00Z", inclusive="left")].copy()
    calm = nov.loc[nov.issue_at_utc.ge("2026-11-12T06:00Z")].copy()
    # Preserve the exact original stress gate and ramp when transferring the archived North weight.
    for frame in (november, calm):
        if (frame.rtd_published.gt(frame.issue_at_utc).any()
                or frame.sced_published.gt(frame.issue_at_utc).any()
                or frame.energy_adder_posted_at.gt(frame.issue_at_utc).any()):
            raise ValueError("Original November panel contains future source data")
        frame["dispatch"] = frame.north_sced
        frame["gap"] = frame.north_rtd-frame.north_sced
    endpoints = november.assign(
        zero_weight=north_ramp_only(november),
        full_weight=north_ramp_only(november) + adjustment(november.gap, 1.).where(november.SystemLambda.ge(200), 0.),
    )
    endpoints = endpoints.assign(
        minimum_achievable=endpoints[["zero_weight", "full_weight"]].min(axis=1),
        maximum_achievable=endpoints[["zero_weight", "full_weight"]].max(axis=1),
    )
    endpoints["minimum_possible_error"] = np.maximum(
        endpoints.minimum_achievable-endpoints.actual, endpoints.actual-endpoints.maximum_achievable,
    ).clip(lower=0)
    endpoints[["issue_at_utc", "actual", "minimum_achievable", "maximum_achievable",
               "minimum_possible_error"]].to_csv(output/"november_weight_range_diagnostic.csv", index=False)
    evaluated, stats, choices = [], [], []
    for (delay, clock), sample in data.groupby(["delay_minutes", "clock"]):
        validate(sample, clock, delay)
        ready = sample.groupby("event").actual_posted.max()
        past_test = []
        for i, (event, test) in enumerate(sample.groupby("event")):
            end, = events.loc[events.event_start.eq(event) & events.phase.eq("first_sub_200"), "quarter"]
            if not pd.DatetimeIndex(test.issue_at_utc).sort_values().equals(pd.date_range(event, end, freq="15min")):
                raise ValueError("Declared whole spike episode is incomplete")
            if i < WARMUP_EVENTS:
                continue
            train = sample.loc[sample.event.lt(event) & sample.event.isin(ready.loc[ready.le(event)].index)]
            weights = weights_for(train)
            formatted, keys = apply(test, weights)
            past_test.append(formatted)
            choices.append({"sample":"walk_forward", "clock":clock, "delay_minutes": delay,
                            "fit_at":event, "past_events":train.event.nunique(),
                            "last_training_label":train.actual_posted.max(), **weights})
        if past_test:
            combo = pd.concat(past_test, ignore_index=True)
            evaluated.append(combo.assign(sample="walk_forward"))
            stats.extend(assess(combo, keys, events, "walk_forward", clock, delay))
        if delay != 0:
            continue
        cutoff = november.issue_at_utc.min()
        train = sample.loc[sample.event.isin(ready.loc[ready.le(cutoff)].index)]
        weights = weights_for(train)
        choices.append({"sample":"november_transfer", "clock":clock,"delay_minutes":delay,
                        "fit_at":cutoff, "past_events":train.event.nunique(),
                        "last_training_label":train.actual_posted.max(), **weights})
        for label, frame in (("november_transfer", november), ("later_quiet_transfer", calm)):
            result, keys = apply(frame, weights, include_stress=True)
            stats.extend(assess(result, keys, events, label, clock, delay))
            evaluated.append(result.assign(sample=label, clock=clock, delay_minutes=delay))
    pd.DataFrame(choices).to_csv(output/"weight_ledger.csv", index=False)
    pd.DataFrame(stats).to_csv(output/"metrics.csv", index=False)
    pd.concat(evaluated, ignore_index=True).to_parquet(output/"predictions.parquet", index=False)


def weights_for(train):
    pooled = learned_weight(train)
    return {"pooled": pooled, "down": learned_weight(train.loc[train.gap.lt(0)]),
            "up": learned_weight(train.loc[train.gap.gt(0)])}


def assess(data, keys, events, sample, clock, delay):
    phases = events.merge(data, left_on="quarter", right_on="issue_at_utc")
    cohorts = {"all":data} | dict(list(phases.groupby("phase")))
    return [{"sample":sample, "clock":clock, "delay_minutes":delay, "cohort":phase, "model":name,
             **score(frame.actual.to_numpy(), frame[name].to_numpy())}
            for phase, frame in cohorts.items() for name in keys]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("mirror", "original", "hubs", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
