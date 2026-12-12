"""Replay ERCOT's forward capacity-clearing price reports on exact quarters."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from .rt15_fundamentals import listing
from .rt15_reserve_capability import BASE_CURRENT, attach, evaluate, publication_ledger
from .rt_dispatch import FIVE, QUARTER, time_utc
from .rt_grid_signals import read_payload

SERVICES = ("REGUP", "REGDN", "RRS", "ECRS", "NSPIN")
OUTLOOK = [f"{kind}_{service}" for kind in ("cap_outlook", "cap_gap", "cap_ramp") for service in SERVICES]
REVISIONS = [f"cap_revision_{service}" for service in SERVICES] + ["cap_revision_available"]


def parse(blob, posted, columns=SERVICES, ending_flag="IntervalEndingRepeatedHourFlag"):
    raw = read_payload(blob)
    run, = raw[["RTDTimestamp", "RepeatedHourFlag"]].drop_duplicates().itertuples(index=False, name=None)
    issued = time_utc(*run)
    keys = ["IntervalEnding", ending_flag]
    end = pd.DatetimeIndex([time_utc(stamp, flag) for stamp, flag in raw[keys].itertuples(index=False, name=None)])
    values = raw[list(columns)].set_axis(end).apply(pd.to_numeric)
    if issued > posted or not end.is_unique or not (end > issued).all() or values.isna().any().any():
        raise ValueError("Invalid original indicative capacity report")
    return issued, values


def features(issues, snapshots):
    times = pd.DatetimeIndex(sorted(snapshots))
    rows = []
    for issue in issues:
        eligible = times[times.searchsorted(issue-QUARTER):times.searchsorted(issue, side="right")]
        ends = [issue + step*FIVE for step in (1, 2, 3)]
        choices = []
        for stamp in reversed(eligible):
            issued, report, document, sha = snapshots[stamp]
            values = report.reindex(ends)
            if not values.isna().any().any():
                choices.append((stamp, issued, values, document, sha))
            if len(choices) == 2:
                break
        if not choices:
            raise ValueError(f"No original capacity outlook available for {issue}")
        latest, run, values, doc, hash_ = choices[0]
        current = values.mean()
        spread = values.iloc[-1] - values.iloc[0]
        earlier, _, previous, prior_doc, prior_hash = choices[1] if len(choices) == 2 else (
            pd.NaT, pd.NaT, values, None, None)
        revision = current - previous.mean()
        rows.append({"issue_at_utc": issue, "cap_posted_at": latest, "cap_rtd_run_at": run,
                     "cap_prior_posted_at": earlier, "cap_doc_id": doc, "cap_sha256": hash_,
                     "cap_prior_doc_id": prior_doc, "cap_prior_sha256": prior_hash,
                     "cap_revision_available": int(len(choices) == 2),
                     **current.add_prefix("cap_outlook_").to_dict(),
                     **spread.add_prefix("cap_ramp_").to_dict(),
                     **revision.add_prefix("cap_revision_").to_dict()})
    return pd.DataFrame(rows)


def run(folder, panel, reserve):
    base = attach(pd.read_parquet(panel), publication_ledger(reserve))
    docs = listing(24889, folder / "listing.json").set_index("DocID").posted
    snapshots = {}
    for path in sorted((folder / "raw").glob("*.zip")):
        blob = path.read_bytes()
        posted = docs.loc[path.stem]
        if posted in snapshots:
            raise ValueError("Ambiguous posting time in the capacity outlook")
        issued, data = parse(blob, posted)
        snapshots[posted] = (issued, data, path.stem, hashlib.sha256(blob).hexdigest())
    frame = base.merge(features(base.issue_at_utc, snapshots), on="issue_at_utc", validate="one_to_one")
    if not frame.capacity_published_at_utc.le(frame.issue_at_utc).all():
        raise ValueError("Observed capacity price after forecast cutoff")
    for service in SERVICES:
        frame[f"cap_gap_{service}"] = frame[f"cap_outlook_{service}"] - frame[f"mcpc_{service}"]
    frame.to_parquet(folder / "admitted_outlooks.parquet", index=False)
    evaluate(frame, folder, {"capacity_outlook": BASE_CURRENT + OUTLOOK,
                             "capacity_outlook_and_revisions": BASE_CURRENT + OUTLOOK + REVISIONS},
             gate_columns=[f"cap_gap_{service}" for service in SERVICES])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "panel", "reserve"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
