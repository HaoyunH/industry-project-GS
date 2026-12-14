"""Check nearby resource-node and West Hub price moves against Amistad forecasts."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .rt15_amistad import NODE
from .rt15_experiment import score
from .rt15_geography import read_checked
from .rt_dispatch import FIVE, time_utc

PEERS = ("SKY1", "ECLIPSE_UN1")
WEST = "HB_WEST"
POINTS = (NODE, *PEERS, WEST)
REFERENCES = ("local_peers", "west_hub")
MODELS = ("local_dispatch", "two_large_gaps", *(f"{ref}_{suffix}" for ref in REFERENCES
                                           for suffix in ("shared", "local_basis", "split_moves")))


def original_inputs(frame, roots):
    files = {(feed, path.stem): path for root in roots for feed in ("sced", "rtd")
             for path in (root/feed).glob("*.zip")}

    @lru_cache(maxsize=None)
    def read(feed, doc, digest):
        raw = read_checked(files[feed, doc], digest)
        points = raw.loc[raw.SettlementPoint.isin(POINTS)].copy()
        price_time, flag = (("SCEDTimestamp", "RepeatedHourFlag") if feed == "sced"
                            else ("IntervalEnding", "IntervalRepeatedHourFlag"))
        points["stamp"] = [time_utc(value, part) for value, part in
                          points[[price_time, flag]].itertuples(index=False, name=None)]
        return points.pivot(index="stamp", columns="SettlementPoint", values="LMP").reindex(columns=POINTS)

    rows = []
    for row in frame.itertuples(index=False):
        quotes = {}
        for label, feed, doc, digest, posted, expected in (
            ("dispatch", "sced", row.dispatch_doc, row.dispatch_hash, row.dispatch_posted, row.local_dispatch),
            ("latest", "rtd", row.outlook_doc, row.outlook_hash, row.outlook_posted, row.local_outlook),
            ("previous", "rtd", row.earlier_outlook_doc, row.earlier_outlook_hash, row.earlier_outlook_posted,
             row.earlier_outlook),
        ):
            if pd.isna(doc):
                continue
            if pd.isna(posted) or posted > row.cutoff:
                raise ValueError("Geography input exceeds forecast cutoff")
            source = read(feed, doc, digest)
            targets = pd.date_range(row.issue_at_utc+FIVE, periods=3, freq=FIVE) if feed == "rtd" else source.index
            source = source.reindex(targets)
            if not source[NODE].notna().all() or not np.isclose(source[NODE].mean(), expected):
                raise ValueError("Retained source does not match the anchor or forecast horizon")
            if source[list(PEERS)].notna().all().all():
                quotes[f"local_peers_{label}"] = source[list(PEERS)].median(axis=1).mean()
            quotes[f"west_hub_{label}"] = source[WEST].mean(skipna=False)
        rows.append(quotes)
    return frame.join(pd.DataFrame(rows, index=frame.index))


def same_direction(current, previous, minimum):
    return current.abs().ge(minimum) & previous.abs().ge(minimum) & np.sign(current).eq(np.sign(previous))


def predict(frame):
    raw_latest = frame.local_outlook-frame.local_dispatch
    raw_previous = frame.earlier_outlook-frame.local_dispatch
    outputs = {}
    for reference in REFERENCES:
        shared_latest = frame[f"{reference}_latest"]-frame[f"{reference}_dispatch"]
        shared_previous = frame[f"{reference}_previous"]-frame[f"{reference}_dispatch"]
        basis_latest = raw_latest-shared_latest
        basis_previous = raw_previous-shared_previous
        shared = same_direction(shared_latest, shared_previous, 50)
        basis = same_direction(basis_latest, basis_previous, 50)
        # Move only the component confirmed by the two vintages.
        shared_delta = (.5*shared_latest).where(shared, 0.)
        basis_delta = (.5*basis_latest).where(basis, 0.)
        outputs.update({f"{reference}_shared": frame.local_dispatch+shared_delta,
                        f"{reference}_local_basis": frame.local_dispatch+basis_delta,
                        f"{reference}_split_moves": frame.local_dispatch+shared_delta+basis_delta,
                        f"{reference}_shared_signal": shared, f"{reference}_basis_signal": basis})
    return frame.assign(**outputs)


def run(panel, market, output):
    data = pd.read_parquet(panel).loc[lambda x: x.buffer.isin((0, 5))].reset_index(drop=True)
    forecasts = predict(original_inputs(data, market))
    metrics, coverage = [], []
    for (window, buffer), sample in forecasts.groupby(["window", "buffer"]):
        common = sample.dropna(subset=[f"{ref}_{label}" for ref in REFERENCES
                                      for label in ("dispatch", "latest", "previous")])
        if len(common) != len(sample):
            raise ValueError("Comparison requires complete local and regional reports at both vintages")
        cohorts = {"all": common, "whole_events": common.loc[common.whole_event],
                   "rise_at_least_100": common.loc[common.realized_change.ge(100)],
                   "drop_at_least_100": common.loc[common.realized_change.le(-100)]}
        for cohort, frame in cohorts.items():
            if frame.empty:
                continue
            metrics.extend({"window": window, "buffer": buffer, "cohort": cohort, "model": model,
                            **score(frame.actual.to_numpy(), frame[model].to_numpy())} for model in MODELS)
            coverage.append({"window": window, "buffer": buffer, "cohort": cohort, "quarters": len(frame),
                             **{f"{ref}_{part}": int(frame[f"{ref}_{part}_signal"].sum())
                                for ref in REFERENCES for part in ("shared", "basis")}})
    output.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(output/"predictions.parquet", index=False)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output/"metrics.csv", index=False)
    events = metrics.loc[metrics.cohort.eq("whole_events")].assign(total_error=lambda x: x.n*x.mae)
    pooled = events.groupby(["buffer", "model"], as_index=False).agg(
        quarters=("n", "sum"), total_error=("total_error", "sum"),
        detected=("above_200_detected", "sum"), false_alarms=("above_200_false_alerts", "sum"),
    )
    pooled.assign(mae=pooled.total_error/pooled.quarters).drop(columns="total_error").to_csv(
        output/"whole_event_pooled.csv", index=False
    )
    pd.DataFrame(coverage).to_csv(output/"signal_coverage.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--market", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(**vars(parser.parse_args()))
