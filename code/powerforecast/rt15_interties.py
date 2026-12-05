"""Compare published hourly DC tie measurements and schedules for North Hub."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .rt15_dispatch_headroom import evaluate
from .rt15_fundamentals import listing
from .rt15_production import timing
from .rt15_renewable_ramps import BASE_CURRENT
from .rt_dispatch import QUARTER
from .rt_grid_signals import read_payload

TIES = ["DC_E", "DC_L", "DC_N", "DC_R"]
ACTUAL = ["actual_net_import_mw", "actual_north_import_mw", "actual_north_import_move_mw"]
SCHEDULE = ["schedule_reported_net_import_mw", "schedule_reported_north_import_mw",
            "schedule_reported_net_revision_mw", "schedule_reported_ties"]


def normalize(blob, kind, doc):
    frame = read_payload(blob)
    if kind == "actual":
        local = pd.to_datetime(frame.TAGCLAST_TIME, format="%m/%d/%Y %H:%M:%S")
        dst = frame.TAGCLAST_TIME_DST.str.lower().map({"s": False, "d": True})
        if dst.isna().any():
            raise ValueError(f"Unknown DC tie clock flag in {doc.DocID}")
        stamp = local.dt.tz_localize("America/Chicago", ambiguous=dst.to_numpy()).dt.tz_convert("UTC")
        if stamp.gt(doc.posted).any() or stamp.nunique() != 1:
            raise ValueError(f"Invalid DC tie measurement in {doc.DocID}")
        tie = frame.TIE_LINE_ID
        imports = -pd.to_numeric(frame.MW_TIE)
    else:
        stamp = pd.to_datetime(frame.GMT_Interval_Ending, format="%m/%d/%Y %H:%M", utc=True)
        tie = frame.DC_Tie
        direction = frame.Import_Export.map({"IMPORT": 1, "EXPORT": -1})
        imports = pd.to_numeric(frame.MW) * direction
        if frame.MW.lt(0).any():
            raise ValueError(f"Negative unsigned schedule in {doc.DocID}")
    if not tie.isin(TIES).all() or not np.isfinite(imports).all():
        raise ValueError(f"Invalid DC tie values in {doc.DocID}")
    values = pd.DataFrame({"stamp": stamp, "tie": tie, "imports": imports})
    if values.duplicated(["stamp", "tie"]).any():
        raise ValueError(f"Duplicate DC tie and timestamp in {doc.DocID}")
    values = values.set_index(["stamp", "tie"]).imports.unstack().reindex(columns=TIES)
    if kind == "actual":
        values = values.dropna()
    return values.reset_index().assign(
        posted=doc.posted, doc_id=doc.DocID, sha256=hashlib.sha256(blob).hexdigest(),
    )


def records(folder, kind, report):
    docs = listing(report, folder / f"{kind}_listing.json")
    frames = []
    for doc in docs.itertuples(index=False):
        cache = folder / "raw" / kind / f"{doc.DocID}.zip"
        if cache.exists():
            frames.append(normalize(cache.read_bytes(), kind, doc))
    return pd.concat(frames, ignore_index=True).sort_values("posted")


def align(issues, actual, schedule, minutes):
    delay = pd.Timedelta(minutes=minutes)
    rows = []
    for issue in issues:
        deadline = issue - delay
        seen = actual.loc[actual.posted.le(deadline) & actual.stamp.ge(issue-pd.Timedelta(hours=3))]
        plans = schedule.loc[schedule.stamp.eq(issue + QUARTER) & schedule.posted.le(deadline)
                             & schedule.posted.ge(issue-pd.Timedelta(hours=3))]
        row = {"issue_at_utc": issue}
        for name, eligible in (("actual", seen), ("schedule", plans)):
            if eligible.empty:
                continue
            latest = eligible.iloc[-1]
            row.update({f"{name}_{key}": latest[key] for key in ("stamp", "posted", "doc_id", "sha256", *TIES)})
            if name == "actual":
                row["actual_net_import_mw"] = latest[TIES].sum()
                row["actual_north_import_mw"] = latest.DC_N
            else:
                # Missing cells stay missing in the ledger. The model uses
                # the sum of reported entries and the count of those entries.
                row["schedule_reported_net_import_mw"] = latest[TIES].sum()
                row["schedule_reported_north_import_mw"] = 0.0 if pd.isna(latest.DC_N) else latest.DC_N
                row["schedule_reported_ties"] = latest[TIES].count()
            if len(eligible) >= 2:
                previous = eligible.iloc[-2]
                row[f"{name}_previous_posted"] = previous.posted
                row[f"{name}_previous_doc_id"] = previous.doc_id
                if name == "actual":
                    row["actual_north_import_move_mw"] = latest.DC_N - previous.DC_N
                else:
                    row["schedule_reported_net_revision_mw"] = latest[TIES].sum() - previous[TIES].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def run(panel, output):
    base = pd.read_parquet(panel).sort_values("issue_at_utc")
    timing(base)
    for name in ("capacity_published_at_utc", "hubs_published_at_utc", "actual_load_posted"):
        if base[name].gt(base.issue_at_utc).any():
            raise ValueError(f"Baseline input {name} includes post-cutoff data")
    actual = records(output, "actual", 12359)
    schedule = records(output, "schedules", 24347)
    cohorts = {}
    for minutes in (0, 5):
        folder = output / f"delay_{minutes}min"
        folder.mkdir(exist_ok=True)
        features = align(base.issue_at_utc, actual, schedule, minutes)
        features.to_csv(folder / "physical_ledger.csv", index=False)
        merged = base.merge(features, on="issue_at_utc", validate="one_to_one")
        cohorts[minutes] = merged.dropna(subset=BASE_CURRENT + ACTUAL + SCHEDULE
                                        + ["actual", "actual_published_at"]).set_index("issue_at_utc", drop=False)
    common = cohorts[0].index.intersection(cohorts[5].index)
    if common.empty:
        raise ValueError("No forecast cutoffs have all required intertie observations")
    designs = {"market": BASE_CURRENT, "tie_actual": BASE_CURRENT + ACTUAL,
               "tie_actual_and_schedule": BASE_CURRENT + ACTUAL + SCHEDULE}
    for minutes, cohort in cohorts.items():
        evaluate(cohort.loc[common].reset_index(drop=True), output / f"delay_{minutes}min",
                 designs=designs, feature_columns=ACTUAL + SCHEDULE)
    pd.DataFrame([{"base_rows": len(base), "matched": len(common), "actual_reports": actual.doc_id.nunique(),
                   "schedule_reports": schedule.doc_id.nunique()}]).to_csv(output / "coverage.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.panel, args.output)
