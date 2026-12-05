"""Check whether repeated Amistad outlooks confirm crossing the spike threshold."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_reserve_tail import complete_events
from .rt15_amistad import NODE, design, load_inputs
from .rt15_curve_results import closed_episodes
from .rt15_experiment import score
from .rt_dispatch import QUARTER

MODELS = ("local_dispatch", "conditional_outlook", "one_release", "two_releases", "two_plus_dispatch_move",
          "two_large_gaps", "two_large_gaps_and_move")
WINDOWS = {"november_11": ("2026-11-12T02:00Z", "2026-11-12T07:45Z"),
           "november_16": ("2026-11-16T05:00Z", "2026-11-16T19:30Z")}


def predict(frame):
    latest = frame.local_outlook
    earlier = frame.earlier_outlook
    dispatch = frame.local_dispatch
    crossing = latest.notna() & (latest.gt(200) != dispatch.gt(200))
    consistent = crossing & earlier.notna() & earlier.gt(200).eq(latest.gt(200))
    local_support = consistent & np.sign(frame.local_change).eq(np.sign(latest-dispatch))
    gap, old_gap = latest-dispatch, earlier-dispatch
    large = gap.abs().ge(50) & old_gap.abs().ge(50) & np.sign(gap).eq(np.sign(old_gap))
    large_support = large & np.sign(frame.local_change).eq(np.sign(gap))
    half = dispatch+.5*gap
    return frame.assign(
        crossing=crossing, consistent=consistent, local_support=local_support,
        conditional_outlook=latest.fillna(dispatch), one_release=half.where(crossing, dispatch),
        two_releases=half.where(consistent, dispatch), two_plus_dispatch_move=half.where(local_support, dispatch),
        two_large_gaps=half.where(large, dispatch), two_large_gaps_and_move=half.where(large_support, dispatch),
    )


def run(market, settlements, output, buffers=(0, 5)):
    if not buffers or not np.isfinite(buffers).all() or len(set(buffers)) != len(buffers) or min(buffers) < 0:
        raise ValueError("Buffers must be distinct nonnegative numbers of minutes")
    actual, dispatch, outlook = load_inputs(market, settlements)
    phases = closed_episodes(actual[NODE])
    # Select exact local-day study windows before making the matched comparisons.
    # Keep preceding labels for lag selection and the episode audit.
    history = actual.loc[actual.index.to_series().map(
        lambda stamp: any(pd.Timestamp(left)-5*QUARTER <= stamp <= pd.Timestamp(right)
                          for left, right in WINDOWS.values())).to_numpy()]
    panels, coverage, metrics = [], [], []
    for buffer in buffers:
        panel = design(history, dispatch, outlook, buffer)
        if "earlier_outlook" not in panel:
            panel["earlier_outlook"] = np.nan
        panel = predict(panel)
        for window, (left, right) in WINDOWS.items():
            frame = panel.loc[left:right].copy()
            whole = complete_events(phases, frame.index)
            stamps = [stamp for onset, points in whole.groupby("event_start")
                      for stamp in pd.date_range(onset, points.quarter.max(), freq=QUARTER)]
            frame["realized_change"] = frame.actual-actual[NODE].reindex(frame.index-QUARTER).to_numpy()
            groups = {"all": frame, "whole_events": frame.loc[stamps],
                      "realized_rise_100": frame.loc[frame.realized_change.ge(100)],
                      "realized_drop_100": frame.loc[frame.realized_change.le(-100)],
                      **{phase: frame.loc[points.quarter] for phase, points in whole.groupby("phase")}}
            panels.append(frame.assign(window=window, buffer=buffer, whole_event=frame.index.isin(stamps)))
            coverage.append({"window": window, "buffer": buffer, "quarters": len(frame),
                             "latest_outlook": int(frame.local_outlook.notna().sum()),
                             "paired_outlook": int(frame.earlier_outlook.notna().sum()),
                             "complete_events": whole.event_start.nunique(), "whole_event_quarters": len(stamps),
                             "one_crossing": int(frame.crossing.sum()), "two_crossing": int(frame.consistent.sum())})
            metrics.extend({"window": window, "buffer": buffer, "cohort": cohort, "model": name,
                            **score(sample.actual.to_numpy(), sample[name].to_numpy())}
                           for cohort, sample in groups.items() if not sample.empty for name in MODELS)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(panels).reset_index().to_parquet(output/"predictions.parquet", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output/"metrics.csv", index=False)
    whole = metrics.loc[metrics.cohort.eq("whole_events")].copy()
    if not whole.empty:
        whole["absolute_error_sum"] = whole.n * whole.mae
        whole["error_sum"] = whole.n * whole.bias
        pooled = whole.groupby(["buffer", "model"], as_index=False).agg(
            windows=("window", "nunique"), quarters=("n", "sum"), absolute_error_sum=("absolute_error_sum", "sum"),
            error_sum=("error_sum", "sum"), detected=("above_200_detected", "sum"),
            false_alerts=("above_200_false_alerts", "sum"),
        )
        pooled.assign(mae=pooled.absolute_error_sum/pooled.quarters, bias=pooled.error_sum/pooled.quarters).drop(
            columns=["absolute_error_sum", "error_sum"]
        ).to_csv(output/"whole_episode_pooled.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", nargs="+", required=True, type=Path)
    parser.add_argument("--settlements", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument('--buffers', nargs='+', type=float, default=(0, 5))
    run(**vars(parser.parse_args()))
