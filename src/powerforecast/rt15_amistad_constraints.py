"""Test whether original hourly constraint reports warn of Amistad price reversals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .rt15_experiment import score
from .rt15_fundamentals import listing
from .rt15_geography_shadow import sha
from .rt_dispatch import time_utc
from .rt_grid_signals import read_payload

REPORT = 12302
LINE = "ESCOND_GANSO1_1"
AMISTAD_NAMES = ("ESCOND_GANSO1_1", "NELRIO")
MODELS = ("local_dispatch", "west_hub_split_moves", "line_decay", "line_decay_with_geography")


def read_constraints(roots):
    frames = []
    for root in roots:
        docs = listing(REPORT, root/"listing.json").set_index("DocID")
        for path in sorted((root/"raw").glob("*.zip")):
            doc = docs.loc[path.stem]
            content = path.read_bytes()
            raw = read_payload(content)
            keys = ["SCEDTimeStamp", "RepeatedHourFlag"]
            times = raw[keys].drop_duplicates().assign(
                run=lambda x: [time_utc(t, flag) for t, flag in x.itertuples(index=False, name=None)]
            )
            if times.empty or times.run.gt(doc.posted).any():
                raise ValueError("Hourly constraint report has invalid dispatch times")
            raw = raw.merge(times, on=keys, validate="many_to_one")
            relevant = (raw.loc[raw.ConstraintName.isin(AMISTAD_NAMES)]
                        .groupby(["run", "ConstraintName"]).ShadowPrice.max().unstack("ConstraintName"))
            by_run = relevant.reindex(index=sorted(times.run), columns=AMISTAD_NAMES).fillna(0.).clip(lower=0.)
            frames.append(by_run.reset_index().assign(posted=doc.posted, doc=path.stem, sha256=sha(content)))
    original = pd.concat(frames, ignore_index=True)
    return original.sort_values("posted").drop_duplicates(["doc", "run"])


def align(frame, runs):
    head = runs.sort_values("run").groupby("doc", sort=False).tail(1).sort_values("posted")
    head = head.assign(previous_line=head[LINE].shift(), previous_doc=head.doc.shift(),
                       previous_sha256=head.sha256.shift(), previous_posted=head.posted.shift())
    joined = pd.merge_asof(frame.sort_values("cutoff"), head, left_on="cutoff", right_on="posted",
                           tolerance=pd.Timedelta(minutes=75), direction="backward")
    if (joined.run.gt(joined.posted) | joined.posted.gt(joined.cutoff)
            | joined.previous_posted.gt(joined.posted)).any():
        raise ValueError("Constraint data exceed observation or forecast cutoff")
    return joined


def predict(frame):
    premium = (frame.local_dispatch-frame.west_hub_dispatch).clip(lower=0.)
    ratio = (frame.previous_line-frame[LINE])/frame.previous_line.where(frame.previous_line.gt(0.))
    current_pair = (frame.posted-frame.previous_posted).le(pd.Timedelta(minutes=75))
    gate = premium.ge(100.) & ratio.ge(.25) & current_pair
    discount = (.5*premium*ratio.clip(0., 1.)).clip(0., 100.).where(gate, 0.)
    return frame.assign(confirmed_decay=gate, constraint_discount=discount,
                        line_decay=frame.local_dispatch-discount,
                        line_decay_with_geography=frame.west_hub_split_moves-discount)


def run(panel, roots, output):
    runs = read_constraints(roots)
    frame = predict(align(pd.read_parquet(panel), runs))
    metrics, coverage = [], []
    for (window, buffer), sample in frame.groupby(["window", "buffer"]):
        drops = sample.loc[sample.realized_change.le(-100)]
        for cohort, evaluation in (("all", sample), ("whole_events", sample.loc[sample.whole_event]),
                                   ("large_drop", drops)):
            if evaluation.empty:
                continue
            metrics.extend({"window": window, "buffer": buffer, "cohort": cohort, "model": model,
                            **score(evaluation.actual.to_numpy(), evaluation[model].to_numpy())} for model in MODELS)
            coverage.append({"window": window, "buffer": buffer, "cohort": cohort, "quarters": len(evaluation),
                             "available_reports": int(evaluation.posted.notna().sum()),
                             "active_line": int(evaluation[LINE].gt(0).sum()),
                             "warnings": int(evaluation.confirmed_decay.sum()),
                             "median_report_age_minutes":
                                 (evaluation.issue_at_utc-evaluation.run).dt.total_seconds().median()/60})
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)
    runs.to_parquet(output/"constraint_runs.parquet", index=False)
    frame.to_parquet(output/"predictions.parquet", index=False)
    # Show which original report eventually exposed each run during a sharp drop or an event end.
    closing = frame.loc[frame.whole_event].groupby(["window", "buffer"]).issue_at_utc.transform("max")
    cases = frame.loc[frame.realized_change.le(-100) | frame.issue_at_utc.eq(closing)]
    samples = []
    for row in cases.itertuples(index=False):
        details = runs.loc[runs.run.ge(row.issue_at_utc) & runs.run.lt(row.issue_at_utc+pd.Timedelta(minutes=15))]
        details = details.sort_values("posted").drop_duplicates("run", keep="first").sort_values("run")
        samples.append(details.assign(issue_at_utc=row.issue_at_utc, scoring_buffer=row.buffer,
                                      original_cutoff=row.cutoff, settled=row.actual, published_shadow=getattr(row, LINE)))
    pd.concat(samples).to_csv(output/"retrospective_large_drop_report_check.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--roots", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(**vars(parser.parse_args()))
