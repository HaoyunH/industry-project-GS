"""Evaluate downward ERCOT outlook revisions on chronological North Hub spike events."""

import argparse
from pathlib import Path

import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .rt15_forward_holdout import COLLECTED, PUBLISHED
from .rt15_stress_weight import WARMUP_EVENTS, assess, validate

WEIGHTS = (0., .25, .5, .75, 1.)
CAP = 150.
MODELS = ("dispatch", "capped_agreement", "latest_on_agreement", "half_revision", "learned_revision")


def prepare(frame, clock, delay):
    validate(frame, clock, delay)
    paired = frame.outlook_versions.eq(2)
    suffix = "received" if clock == COLLECTED else "posted"
    previous_clock = frame[f"previous_{suffix}"]
    latest_clock = frame[f"latest_{suffix}"]
    deadline = frame.issue_at_utc-pd.Timedelta(minutes=delay)
    if (frame.loc[paired, ["previous_mean", "latest_mean", "previous_run", "latest_run"]].isna().any().any()
            or (paired & (previous_clock.isna() | latest_clock.isna() | previous_clock.gt(deadline)
                          | frame.previous_run.ge(frame.latest_run))).any()):
        raise ValueError("Incomplete or unavailable paired outlook vintages")
    revision = frame.latest_mean-frame.previous_mean
    downward = paired & frame.dispatch.ge(200) & frame.latest_mean.lt(frame.dispatch) & revision.lt(0)
    return frame.assign(downward=downward, revision=revision,
                        latest_on_agreement=frame.latest_mean.where(downward, frame.capped_agreement))


def predict(frame, weight):
    adjustment = (weight*frame.revision).clip(lower=-CAP, upper=0).where(frame.downward, 0.)
    return frame.latest_on_agreement+adjustment


def select_weight(train):
    gated = train.loc[train.downward]
    if gated.empty:
        return 0.
    return min(WEIGHTS, key=lambda weight: ((predict(gated, weight)-gated.actual).abs().mean(), weight))


def apply(frame, train, sample, fit_at, clock, delay):
    if train.actual_posted.gt(fit_at).any() or train.issue_at_utc.ge(fit_at).any():
        raise ValueError("Training data exceed the fit cutoff")
    weight = select_weight(train)
    predictions = frame.assign(sample=sample, clock=clock, delay_minutes=delay, fit_at=fit_at,
                               half_revision=predict(frame, .5), learned_revision=predict(frame, weight))
    fit = {"sample": sample, "clock": clock, "delay_minutes": delay, "fit_at": fit_at, "weight": weight,
           "training_events": train.event.nunique(), "gated_training_quarters": int(train.downward.sum()),
           "last_training_label": train.actual_posted.max()}
    return predictions, fit


def run(mirror, original, hubs, output):
    data = pd.read_parquet(mirror)
    data = data.loc[data.complete_on_both]
    direct = pd.read_parquet(original)
    prices = pd.read_parquet(hubs).HB_NORTH
    phases = event_cohorts(prices)
    predictions, ledgers = [], []
    for (delay, clock), group in data.groupby(["delay_minutes", "clock"]):
        group = prepare(group, clock, delay)
        ready = group.groupby("event").actual_posted.max()
        for i, (event, test) in enumerate(group.groupby("event", sort=True)):
            end, = phases.loc[phases.event_start.eq(event) & phases.phase.eq("first_sub_200"), "quarter"]
            if not pd.DatetimeIndex(test.issue_at_utc).sort_values().equals(pd.date_range(event, end, freq="15min")):
                raise ValueError("Declared whole spike episode is incomplete")
            if i < WARMUP_EVENTS:
                continue
            train = group.loc[group.event.lt(event) & group.event.isin(ready.loc[ready.le(event)].index)]
            result, fit = apply(test, train, "walk_forward", event, clock, delay)
            predictions.append(result)
            ledgers.append(fit)
        if clock == PUBLISHED:
            transfer = prepare(direct.loc[direct.delay_minutes.eq(delay)], PUBLISHED, delay)
            fit_at = transfer.issue_at_utc.min()
            train = group.loc[group.event.lt(fit_at) & group.event.isin(ready.loc[ready.le(fit_at)].index)]
            for sample, test in transfer.groupby("sample"):
                result, fit = apply(test, train, sample, fit_at, clock, delay)
                predictions.append(result)
                ledgers.append(fit)
    panel = pd.concat(predictions, ignore_index=True)
    # Realized price changes describe test cohorts after every forecast is frozen.
    panel["prior_quarter_actual"] = prices.reindex(
        pd.DatetimeIndex(panel.issue_at_utc) - pd.Timedelta(minutes=15)
    ).to_numpy()
    panel["realized_change"] = panel.actual-panel.prior_quarter_actual
    metrics, coverage = [], []
    for (sample, clock, delay), frame in panel.groupby(["sample", "clock", "delay_minutes"]):
        metrics.extend(assess(frame, MODELS, phases, sample, clock, delay))
        drops = frame.loc[frame.realized_change.le(-100)]
        if not drops.empty:
            drop_metrics = assess(drops, MODELS, phases, sample, clock, delay)
            metrics.extend({**row, "cohort": "realized_drop_at_least_100"}
                           for row in drop_metrics if row["cohort"] == "all")
        reversals = frame.issue_at_utc.isin(phases.loc[phases.phase.eq("first_sub_200"), "quarter"])
        coverage.append({"sample": sample, "clock": clock, "delay_minutes": delay, "quarters": len(frame),
                         "gated_quarters": int(frame.downward.sum()), "reversals": int(reversals.sum()),
                         "gated_reversals": int((reversals & frame.downward).sum()),
                         "prior_quarter_actuals": int(frame.prior_quarter_actual.notna().sum()),
                         "drops_at_least_100": len(drops), "gated_drops": int(drops.downward.sum())})
    output.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(output/"predictions.parquet", index=False)
    pd.DataFrame(ledgers).to_csv(output/"fit_ledger.csv", index=False)
    pd.DataFrame(metrics).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("mirror", "original", "hubs", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
