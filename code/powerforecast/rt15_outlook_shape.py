"""Test if a falling five-minute outlook curve warns of a large settlement drop."""

import argparse
from pathlib import Path

import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .rt15_forward_holdout import PUBLISHED
from .rt15_revision_extrapolation import prepare
from .rt15_stress_weight import WARMUP_EVENTS, assess

MODELS = ("dispatch", "capped_agreement", "declining_curve", "declining_and_revised", "trained_curve")
WEIGHTS = (0., .125, .25, .5, .75, 1.)
CAP = 100.


def inputs(frame, clock, delay):
    frame = prepare(frame, clock, delay)
    one, two, three = (frame[f"latest_{i}_quote"] for i in (1, 2, 3))
    return frame.join(curve_features(frame.dispatch, one, two, three, frame.revision.where(frame.outlook_versions.eq(2))))


def curve_features(dispatch, first, middle, last, revision):
    declining = dispatch.ge(200) & first.gt(middle) & middle.gt(last)
    confirmed = declining & revision.lt(0)
    return pd.DataFrame({"curve_declines": declining, "revision_confirms": confirmed, "curve_move": last-first})


def blend(frame, weight, gate):
    return frame.capped_agreement + (weight*frame.curve_move).clip(lower=-CAP, upper=0).where(gate, 0.)


def forecasts(test, train, issue):
    if train.actual_posted.isna().any() or train.actual_posted.gt(issue).any():
        raise ValueError("Settlement labels are unavailable at calibration")
    matched = train.loc[train.revision_confirms]
    weight = 0. if matched.empty else min(
        WEIGHTS, key=lambda w: ((blend(matched, w, matched.revision_confirms)-matched.actual).abs().mean(), w)
    )
    frame = test.assign(declining_curve=blend(test, .5, test.curve_declines),
                        declining_and_revised=blend(test, .5, test.revision_confirms),
                        trained_curve=blend(test, weight, test.revision_confirms))
    return frame, {"fit_at": issue, "weight": weight, "training_events": train.event.nunique(),
                   "training_activations": len(matched), "last_training_label": train.actual_posted.max()}


def run(mirror, original, hubs, output):
    prices = pd.read_parquet(hubs).HB_NORTH
    phases = event_cohorts(prices)
    data = pd.read_parquet(mirror).loc[lambda x: x.complete_on_both]
    direct = pd.read_parquet(original)
    panels, fits = [], []
    for (clock, delay), frame in data.groupby(["clock", "delay_minutes"]):
        frame = inputs(frame, clock, delay)
        completed = frame.groupby("event").actual_posted.max()
        for i, (event, test) in enumerate(frame.groupby("event", sort=True)):
            end, = phases.loc[phases.event_start.eq(event) & phases.phase.eq("first_sub_200"), "quarter"]
            if not pd.DatetimeIndex(test.issue_at_utc).sort_values().equals(pd.date_range(event, end, freq="15min")):
                raise ValueError("Incomplete spike episode")
            if i < WARMUP_EVENTS:
                continue
            train = frame.loc[frame.event.lt(event) & frame.event.isin(completed.loc[completed.le(event)].index)]
            result, fit = forecasts(test, train, event)
            panels.append(result.assign(sample="walk_forward"))
            fits.append(dict(fit, sample="walk_forward", clock=clock, delay_minutes=delay))
        if clock == PUBLISHED:
            transfer = inputs(direct.loc[direct.delay_minutes.eq(delay)], clock, delay).assign(clock=clock)
            issue = transfer.issue_at_utc.min()
            train = frame.loc[frame.event.lt(issue) & frame.event.isin(completed.loc[completed.le(issue)].index)]
            result, fit = forecasts(transfer, train, issue)
            panels.append(result)
            fits.append(dict(fit, sample="november_transfer", clock=clock, delay_minutes=delay))
    panel = pd.concat(panels, ignore_index=True)
    # Realized settlement changes are used only to define diagnostic scoring cohorts.
    prior = pd.DatetimeIndex(panel.issue_at_utc)-pd.Timedelta(minutes=15)
    panel["realized_change"] = panel.actual-prices.reindex(prior).to_numpy()
    stats, coverage = [], []
    for (sample, clock, delay), frame in panel.groupby(["sample", "clock", "delay_minutes"]):
        stats.extend(assess(frame, MODELS, phases, sample, clock, delay))
        drops = frame.loc[frame.realized_change.le(-100)]
        if not drops.empty:
            stats.extend({**row, "cohort": "realized_drop_at_least_100"}
                         for row in assess(drops, MODELS, phases, sample, clock, delay) if row["cohort"] == "all")
        coverage.append({"sample": sample, "clock": clock, "delay_minutes": delay, "quarters": len(frame),
                         "declines": int(frame.curve_declines.sum()), "confirmed": int(frame.revision_confirms.sum()),
                         "drops": len(drops), "declines_on_drops": int(drops.curve_declines.sum()),
                         "confirmed_on_drops": int(drops.revision_confirms.sum())})
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fits).to_csv(output/"fit_ledger.csv", index=False)
    pd.DataFrame(stats).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)
    panel.to_parquet(output/"predictions.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("mirror", "original", "hubs", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
