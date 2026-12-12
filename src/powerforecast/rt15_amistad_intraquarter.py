"""Audit when original Amistad dispatch reports reveal within-quarter price changes."""

import argparse
from pathlib import Path

import pandas as pd

from .rt15_amistad import NODE, read_clocked
from .rt15_experiment import score
from .rt15_geography_shadow import sha
from .rt15_intraquarter_audit import observed_area
from .rt15_prior_quarter import combine_sced_adders
from .rt_dispatch import QUARTER

OFFSETS = (0, 15, 30, 60, 120, 300, 600)
MODELS = ("local_dispatch", "west_hub_split_moves", "raw_dispatch_update", "with_adder_update")


def carry(observation, seconds):
    if observation is None:
        return None
    width = QUARTER.total_seconds()
    return (observation["past_price_seconds"] +
            (width-seconds)*observation["latest_adjusted_dispatch"])/width


def audit(panel, dispatch, adjusted):
    results = []
    for row in panel.itertuples(index=False):
        for seconds in OFFSETS:
            cutoff = row.issue_at_utc+pd.Timedelta(seconds=seconds)
            if cutoff >= row.actual_posted:
                raise ValueError("Settlement entered pre-settlement update")
            sources = {}
            for prefix, data in (("raw", dispatch), ("adjusted", adjusted)):
                snapshot = observed_area(row.issue_at_utc, cutoff, data)
                if snapshot is not None:
                    if snapshot["last_dispatch_publication"] > cutoff:
                        raise ValueError("Dispatch input was not public by update")
                    sources.update({f"{prefix}_{key}": value for key, value in snapshot.items()})
                sources[f"{prefix}_point"] = carry(snapshot, seconds)
            results.append({"issue_at_utc": row.issue_at_utc, "cutoff_at_utc": cutoff,
                            "seconds_elapsed": seconds, "seconds_until_delivery_end": 900-seconds,
                            "window": row.window, "actual": row.actual, "actual_posted": row.actual_posted,
                            "actual_doc": row.actual_doc, "actual_hash": row.actual_hash,
                            "realized_change": row.realized_change, "whole_event": row.whole_event,
                            "local_dispatch": row.local_dispatch, "west_hub_split_moves": row.west_hub_split_moves,
                            **sources})
    return pd.DataFrame(results).rename(columns={"raw_point": "raw_dispatch_update",
                                                 "adjusted_point": "with_adder_update"})


def run(panel, market, adders, output):
    data = pd.read_parquet(panel).loc[lambda x: x.buffer.eq(0)]
    z = read_clocked(market, "sced").rename(columns={NODE: "lmp"})
    dispatch = z.dropna(subset=["lmp"]).sort_values("published").drop_duplicates("run").sort_values("run")
    original = pd.read_csv(adders, parse_dates=["run", "adder_posted"], dtype={"adder_doc": str})
    for path, digest in original[["raw_path", "adder_sha256"]].itertuples(index=False):
        if sha(Path(path).read_bytes()) != digest:
            raise ValueError("Original adder checksum mismatch")
    adjusted = combine_sced_adders(dispatch, original)
    replay = audit(data, dispatch, adjusted)
    fully_scored = replay.dropna(subset=list(MODELS))
    active = fully_scored.groupby("issue_at_utc").seconds_elapsed.nunique()
    matched = fully_scored.loc[fully_scored.issue_at_utc.isin(active.loc[active.eq(len(OFFSETS))].index)]
    metrics, coverage = [], []
    for window, sample in replay.groupby("window"):
        common = matched.loc[matched.window.eq(window)]
        closed = sample.loc[sample.whole_event].issue_at_utc.nunique()
        complete = closed > 0 and common.loc[common.whole_event].issue_at_utc.nunique() == closed
        end = common.loc[common.whole_event].issue_at_utc.max()
        groups = {"all_matched": common, "whole_event": common.loc[common.whole_event] if complete else common.iloc[0:0],
                  "large_drops": common.loc[common.realized_change.le(-100)],
                  "large_rises": common.loc[common.realized_change.ge(100)],
                  "first_sub_200": common.loc[common.issue_at_utc.eq(end)] if complete else common.iloc[0:0]}
        coverage.append({"window": window, "candidate_quarters": sample.issue_at_utc.nunique(),
                         "matched_quarters": common.issue_at_utc.nunique(), "whole_event_complete": complete,
                         "matched_large_drops": groups["large_drops"].issue_at_utc.nunique()})
        metrics.extend({"window": window, "cohort": cohort, "seconds_elapsed": seconds, "model": model,
                        **score(frame.actual.to_numpy(), frame[model].to_numpy())}
                       for cohort, group in groups.items() for seconds, frame in group.groupby("seconds_elapsed")
                       for model in MODELS)
    output.mkdir(parents=True, exist_ok=True)
    replay.to_parquet(output/"all_updates.parquet", index=False)
    matched.to_parquet(output/"matched_updates.parquet", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output/"metrics.csv", index=False)
    matched_metrics = metrics.assign(total_abs_error=metrics.mae*metrics.n)
    pooled = matched_metrics.groupby(["cohort", "seconds_elapsed", "model"], as_index=False).agg(
        quarters=("n", "sum"), total_abs_error=("total_abs_error", "sum"))
    pooled.assign(mae=pooled.total_abs_error/pooled.quarters).drop(columns="total_abs_error").to_csv(
        output/"pooled_metrics.csv", index=False)
    cases = matched.loc[matched.realized_change.le(-100) | matched.issue_at_utc.isin(
        data.loc[data.whole_event].groupby("window").issue_at_utc.max()
    )]
    cases.to_csv(output/"reversal_release_audit.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("panel", "adders", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    parser.add_argument("--market", required=True, nargs="+", type=Path)
    run(**vars(parser.parse_args()))
