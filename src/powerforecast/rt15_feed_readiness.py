"""Score actual deadline coverage using first successfully parsed ERCOT report files."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .rt15_dispatch_display import decode
from .rt15_geography_shadow import sha
from .rt15_release_latency import REPORTS, summarize
from .rt_dispatch import time_utc
from .rt_grid_signals import read_payload

DEADLINES = (15, 30, 45, 60)


def dispatch_key(folder, row):
    path = folder/f"{row.feed}_{row.document_id}.zip"
    original = read_payload(path.read_bytes())
    field = {"dispatch": "SCEDTimestamp", "energy_adder": "SCEDTimestamp", "outlook": "RTDTimestamp"}[row.feed]
    source = original[[field, "RepeatedHourFlag"]].drop_duplicates()
    stamp, flag = next(source.itertuples(index=False, name=None))
    if len(source) != 1:
        raise ValueError("Expected one original market run per released document")
    return time_utc(stamp, flag)


def paired_receipts(receipts):
    receipts = receipts.loc[receipts.feed.isin(("dispatch", "energy_adder"))].copy()
    if receipts.empty:
        return pd.Series(dtype="datetime64[ns, UTC]")
    table = receipts.sort_values("parsed_at").drop_duplicates(["issue_at_utc", "run", "feed"])
    values = table.pivot(index=["issue_at_utc", "run"], columns="feed", values="parsed_at")
    values = values.reindex(columns=["dispatch", "energy_adder"]).dropna()
    return values.max(axis=1).groupby(level="issue_at_utc").min()


def compare_display(output, measured, paired):
    comparisons = []
    for issue in sorted(measured):
        folder = output/"dispatch_display"/issue.strftime("%Y%m%dT%H%MZ")
        if not folder.is_dir():
            continue
        displayed = []
        for file in sorted(folder.glob("*.json")):
            record = json.loads(file.read_text())
            content = (folder/record["path"]).read_bytes()
            received, parsed = (pd.Timestamp(record[key]) for key in ("received_at", "parsed_at"))
            if (sha(content) != record["sha256"] or pd.Timestamp(record["issue_at_utc"]) != issue
                    or not issue <= received <= parsed):
                raise ValueError("Invalid original display snapshot")
            values = decode(content, received)
            if any(record[key] != value for key, value in values.items()):
                raise ValueError("Display extraction changed since first capture")
            displayed.append((pd.Timestamp(values["display_time_utc"]), parsed))
        first_display = min((parsed for run, parsed in displayed if run >= issue), default=pd.NaT)
        last_poll = max((parsed for _, parsed in displayed), default=pd.NaT)
        pair_time = paired.get(issue, pd.NaT)
        comparisons.append({"issue_at_utc": issue, "display_snapshots": len(displayed),
                            "last_display_poll_seconds": (last_poll-issue).total_seconds(),
                            "display_new_run_seconds": (first_display-issue).total_seconds(),
                            "zip_pair_seconds": (pair_time-issue).total_seconds(),
                            "display_ready_by_30s": pd.notna(first_display) and first_display <= issue+pd.Timedelta(seconds=30),
                            "zip_pair_ready_by_30s": pd.notna(pair_time) and pair_time <= issue+pd.Timedelta(seconds=30)})
    pd.DataFrame(comparisons, columns=["issue_at_utc", "display_snapshots", "last_display_poll_seconds",
                                       "display_new_run_seconds", "zip_pair_seconds",
                                       "display_ready_by_30s", "zip_pair_ready_by_30s"]).to_csv(
        output/"display_and_zip_deadlines.csv", index=False
    )


def run(output):
    summarize(output)
    path = output/"observed_report_latency.csv"
    receipts = (pd.read_csv(path, dtype={"document_id": str}, parse_dates=["issue_at_utc", "published", "parsed_at"])
                if path.read_text().strip()
                else pd.DataFrame(columns=["feed", "document_id", "issue_at_utc", "published", "parsed_at"]))
    stamped = [pd.to_datetime(folder.name, format="%Y%m%dT%H%MZ", utc=True)
               for folder in output.glob("2*") if folder.is_dir()]
    finished = receipts.groupby("issue_at_utc").feed.nunique()
    measured = [issue for issue in stamped if finished.get(issue, 0) == len(REPORTS)
                or pd.Timestamp.now(tz="UTC") > issue + pd.Timedelta(seconds=90)]
    receipts["run"] = [dispatch_key(output/row.issue_at_utc.strftime("%Y%m%dT%H%MZ"), row)
                       for row in receipts.itertuples(index=False)]
    if receipts.run.gt(receipts.published).any():
        raise ValueError("Parsed report cannot observe a later market run")
    ready = paired_receipts(receipts)
    rows = []
    for issue in sorted(measured):
        group = receipts.loc[receipts.issue_at_utc.eq(issue)]
        times = group.groupby("feed").parsed_at.min()
        when = {feed: times.get(feed, pd.NaT) for feed in REPORTS}
        when["same_run_dispatch_and_adder"] = ready.get(issue, pd.NaT)
        for feed, stamp in when.items():
            row = {"issue_at_utc": issue, "input": feed, "first_usable_at": stamp,
                   "seconds_from_boundary": (stamp-issue).total_seconds()}
            row.update({f"ready_by_{delay}s": pd.notna(stamp) and stamp <= issue+pd.Timedelta(seconds=delay)
                        for delay in DEADLINES})
            rows.append(row)
    pd.DataFrame(rows, columns=["issue_at_utc", "input", "first_usable_at", "seconds_from_boundary",
                               *[f"ready_by_{delay}s" for delay in DEADLINES]]).to_csv(
        output/"quarter_readiness.csv", index=False
    )
    compare_display(output, measured, ready)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
