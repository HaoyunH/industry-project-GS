"""Test an upward outlook adjustment on top of the saved North Hub reversal forecasts."""

import argparse
from pathlib import Path

import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .rt15_forward_holdout import PUBLISHED
from .rt15_outlook_shape import CAP, WEIGHTS, inputs
from .rt15_stress_weight import assess

MODELS = ("dispatch", "capped_agreement", "trained_curve", "rise_revision_half",
          "rise_level_half", "rise_level_learned")


def rising_features(frame):
    first, middle, last = (frame[f"latest_{i}_quote"] for i in (1, 2, 3))
    rising = first.lt(middle) & middle.lt(last) & last.ge(200)
    return frame.assign(rise_revision=rising & frame.revision.gt(0),
                        rise_level=rising & frame.latest_mean.gt(frame.dispatch))


def raise_forecast(base, frame, weight, gate):
    return base+(weight*frame.curve_move).clip(0, CAP).where(frame[gate], 0.)


def fit(train, cutoff):
    if train.actual_posted.isna().any() or train.actual_posted.gt(cutoff).any():
        raise ValueError("Missing or late fitting labels")
    eligible = train.loc[train.rise_level]
    if eligible.empty:
        return 0., 0
    # The existing downward adjustment is inactive on a rising outlook.
    weight = min(WEIGHTS, key=lambda w: (
        (raise_forecast(eligible.capped_agreement, eligible, w, "rise_level")-eligible.actual).abs().mean(), w,
    ))
    return weight, len(eligible)


def run(mirror, prior, hubs, output):
    prices = pd.read_parquet(hubs).HB_NORTH
    phases = event_cohorts(prices)
    data = pd.read_parquet(mirror).loc[lambda x: x.complete_on_both]
    forecast = rising_features(pd.read_parquet(prior))
    panels, ledger, metrics = [], [], []
    for (clock, delay), raw in data.groupby(["clock", "delay_minutes"]):
        available = rising_features(inputs(raw, clock, delay))
        ready = available.groupby("event").actual_posted.max()
        base = forecast.loc[forecast.clock.eq(clock) & forecast.delay_minutes.eq(delay)]
        historical = base.loc[base["sample"].eq("walk_forward")]
        slices = [(event, test) for event, test in historical.groupby("event")]
        if clock == PUBLISHED:
            direct = base.loc[base["sample"].ne("walk_forward")]
            slices.append((direct.issue_at_utc.min(), direct))
        for cutoff, test in slices:
            earlier = available.loc[available.event.lt(cutoff) & available.event.isin(ready.loc[ready.le(cutoff)].index)]
            weight, active = fit(earlier, cutoff)
            anchor = test.trained_curve
            panels.append(test.assign(
                rise_revision_half=raise_forecast(anchor, test, .5, "rise_revision"),
                rise_level_half=raise_forecast(anchor, test, .5, "rise_level"),
                rise_level_learned=raise_forecast(anchor, test, weight, "rise_level"),
            ))
            ledger.append({"clock": clock, "delay_minutes": delay, "fitted_at": cutoff, "weight": weight,
                           "prior_events": earlier.event.nunique(), "eligible_training_quarters": active,
                           "last_training_label": earlier.actual_posted.max()})
    results = pd.concat(panels, ignore_index=True)
    prev = pd.DatetimeIndex(results.issue_at_utc)-pd.Timedelta(minutes=15)
    results["realized_change"] = results.actual-prices.reindex(prev).to_numpy()
    coverage = []
    for (sample, clock, delay), frame in results.groupby(["sample", "clock", "delay_minutes"]):
        metrics.extend(assess(frame, MODELS, phases, sample, clock, delay))
        rising = frame.loc[frame.realized_change.ge(100)]
        falling = frame.loc[frame.realized_change.le(-100)]
        for group, subset in (("rise_at_least_100", rising), ("drop_at_least_100", falling)):
            if not subset.empty:
                metrics.extend({**m, "cohort": group}
                               for m in assess(subset, MODELS, phases, sample, clock, delay) if m["cohort"] == "all")
        coverage.append({"sample": sample, "clock": clock, "delay_minutes": delay, "quarters": len(frame),
                         "rise_level_count": int(frame.rise_level.sum()), "large_rises": len(rising),
                         "large_rises_with_signal": int(rising.rise_level.sum()),
                         "large_drops_with_rise_signal": int(falling.rise_level.sum())})
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ledger).to_csv(output/"fit_ledger.csv", index=False)
    pd.DataFrame(metrics).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)
    results.to_parquet(output/"predictions.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("mirror", "prior", "hubs", "output"):
        parser.add_argument("--"+field, required=True, type=Path)
    run(**vars(parser.parse_args()))
