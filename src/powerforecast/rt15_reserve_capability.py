"""Replay actual SCED reserve capability and screen older price spikes."""
import argparse
import hashlib
from datetime import time
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import joblib
import pandas as pd
from lightgbm import LGBMRegressor
from openpyxl import load_workbook
from openpyxl.utils.datetime import to_excel
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_experiment import score
from .rt15_fundamentals import listing
from .rt15_renewable_ramps import BASE_CURRENT
from .rt15_sequence_research import event_phases
from .rt_dispatch import QUARTER, time_utc
from .rt_grid_signals import read_payload

CAPABILITIES = {
    "CapREGUP_RRSTotal": "regup_or_rrs_gw",
    "CapREGUP_RRS_ECRSTotal": "regup_rrs_or_ecrs_gw",
    "CapREGUP_RRS_ECRS_NSPINTotal": "upward_combo_gw",
    "CapREGDNTotal": "regdown_gw",
}
CHANGE = [name.replace("_gw", "_change_gw") for name in CAPABILITIES.values()]


def publication_ledger(folder):
    docs = listing(24887, folder / "listing.json").set_index("DocID")
    rows = []
    for path in sorted((folder / "raw").glob("*.zip")):
        content = path.read_bytes()
        data = read_payload(content)
        if len(data) != 1:
            raise ValueError(f"Expected one SCED reading in {path.name}")
        point = data.iloc[0]
        posted = docs.loc[path.stem, "posted"]
        run = time_utc(point.SCEDTimestamp, point.RepeatedHourFlag)
        if run > posted or (point[list(CAPABILITIES)] < 0).any():
            raise ValueError(f"Invalid reserve measurement in {path.name}")
        rows.append({"reserve_posted_at": posted, "reserve_sced_at": run,
                     "reserve_doc_id": path.stem, "reserve_sha256": hashlib.sha256(content).hexdigest(),
                     **{name: float(point[field]) / 1000 for field, name in CAPABILITIES.items()}})
    return pd.DataFrame(rows).sort_values("reserve_posted_at")


def attach(frame, ledger):
    before = "reserve_posted_at"
    frame = frame.sort_values("issue_at_utc")
    frame.issue_at_utc = frame.issue_at_utc.astype("datetime64[ns, UTC]")
    ledger[before] = ledger[before].astype("datetime64[ns, UTC]")
    out = pd.merge_asof(frame, ledger, left_on="issue_at_utc", right_on=before, direction="backward",
                        tolerance=QUARTER)
    if not out.reserve_sced_at.le(out.reserve_posted_at).all():
        raise ValueError("Missing or noncausal original reserve-capability report")
    out = out.set_index("issue_at_utc", drop=False)
    previous = out.reindex(out.index - QUARTER).set_axis(out.index)
    for level, difference in zip(CAPABILITIES.values(), CHANGE):
        out[difference] = out[level] - previous[level]
    return out.reset_index(drop=True)


def evaluate(frame, folder, candidates=None, gate_columns=CHANGE):
    first = pd.Timestamp("2026-11-11T06:00Z")
    quiet = first + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    standard = BASE_CURRENT + list(CAPABILITIES.values()) + CHANGE
    variants = {"baseline": BASE_CURRENT, "reserve_levels": BASE_CURRENT + list(CAPABILITIES.values()),
                "reserve_levels_and_changes": standard}
    variants.update(candidates or {})
    all_cols = list(dict.fromkeys([column for columns in variants.values() for column in columns]))
    eligible = frame[all_cols].notna().all(axis=1)
    estimates, metrics = [], []
    saved = {}
    model_folder = folder / "models"
    model_folder.mkdir(exist_ok=True)
    for split, cutoff, start, stop in [
        ("spike_day", first, first, quiet), ("quiet", quiet, quiet, later),
        ("later_no_refit", quiet, later, frame.issue_at_utc.max() + QUARTER),
    ]:
        train = frame.loc[eligible & frame.issue_at_utc.lt(cutoff) & frame.actual_published_at.le(cutoff)]
        test = frame.loc[frame.issue_at_utc.ge(start) & frame.issue_at_utc.lt(stop)].copy()
        if not test[all_cols].notna().all().all():
            raise ValueError(f"Incomplete matched test for {split}")
        feature_gate = train[gate_columns].abs().quantile(.9)
        large_move = test[gate_columns].abs().gt(feature_gate).any(axis=1)
        predictions = {"latest_dispatch": test.sced_last, "stress_rule": test.stress_guided_rtd_with_ramp}
        for kind, features in variants.items():
            for label, model in (
                ("median_linear", make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))),
                ("lightgbm", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                           num_leaves=7, min_child_samples=8, verbosity=-1,
                                           n_jobs=1, random_state=2026)),
            ):
                name = f"{label}_{kind}"
                if split == "later_no_refit":
                    model = saved[name]
                else:
                    model.fit(train[features], train.actual - train.sced_last)
                if split == "quiet":
                    saved[name] = model
                    joblib.dump({"estimator": model, "features": features, "anchor": "sced_last",
                                 "training_max_publication": str(train.actual_published_at.max())},
                                model_folder / f"{name}.joblib.gz", compress=3)
                predictions[name] = test.sced_last + model.predict(test[features])
        cols = ["issue_at_utc", "actual", "reserve_sced_at", "reserve_posted_at",
                *sorted(set(all_cols) - set(BASE_CURRENT))]
        test = test[cols].assign(split=split, large_reserve_move=large_move, **predictions)
        estimates.append(test)
        masks = {"all_quarters": pd.Series(True, index=test.index), "large_reserve_move": large_move,
                 "other_reserve_moves": ~large_move}
        if split == "spike_day":
            masks.update(event_phases(test))
        for phase, mask in masks.items():
            selected = test.loc[mask]
            if selected.empty:
                continue
            for name in predictions:
                metrics.append({"split": split, "phase": phase, "model": name, "n_train": len(train),
                                **score(selected.actual.to_numpy(), selected[name].to_numpy())})
    pd.concat(estimates, ignore_index=True).to_csv(folder / "predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)


def historical_sheet(path):
    with ZipFile(path) as source:
        name, = [name for name in source.namelist() if name.endswith(".xlsx")]
        book = load_workbook(BytesIO(source.read(name)), read_only=True, data_only=True)
        try:
            rows = []
            for sheet in book.worksheets[1:]:
                data = sheet.iter_rows(min_row=8, values_only=True)
                columns = next(data)
                positions = [columns.index(name) for name in ["SCEDTimestamp", "RepeatedHourFlag", *CAPABILITIES]]
                for row in data:
                    if row[0] is not None:
                        rows.append(tuple(row[i] for i in positions))
        finally:
            book.close()
    fields = ["timestamp", "repeated", *CAPABILITIES.values()]
    archive = pd.DataFrame(rows, columns=fields)
    dates = pd.DatetimeIndex(archive.timestamp)
    archive["observed_at_utc"] = dates.tz_localize("America/Chicago", ambiguous=archive.repeated.eq("N")).tz_convert("UTC")
    for column in CAPABILITIES.values():
        # Some numeric cells have an Excel time style. Recover the raw serial.
        values = archive[column].map(lambda value: to_excel(value) if isinstance(value, time) else value)
        archive[column] = pd.to_numeric(values) / 1000.
    measurements = archive.drop(columns=["timestamp", "repeated"]).drop_duplicates()
    repeated = measurements.observed_at_utc.duplicated(keep=False)
    print(f"Historical reserve rows {len(archive)}, conflicting timestamp rows {repeated.sum()}", flush=True)
    return measurements.loc[~repeated].sort_values("observed_at_utc")


def postmortem(folder, ledger, prices, events):
    archive = historical_sheet(folder / "HistoricalASCapability_2026.zip")
    archive["sced_second"] = archive.observed_at_utc.dt.round("s")
    unique_runs = archive.loc[~archive.sced_second.duplicated(keep=False)]
    original = ledger.assign(sced_second=pd.to_datetime(ledger.reserve_sced_at, utc=True).dt.round("s"))
    same = original.merge(unique_runs, on="sced_second", suffixes=("_original", "_archive"),
                          validate="one_to_one")
    differences = {}
    for name in CAPABILITIES.values():
        absolute = (same[f"{name}_original"] - same[f"{name}_archive"]).abs()
        differences.update({f"{name}_median_abs": absolute.median(), f"{name}_max_abs": absolute.max()})
    pd.DataFrame([{"original_report_rows": len(original), "same_sced_run": len(same), **differences}]).to_csv(
        folder / "archive_overlap_audit.csv", index=False)
    raw = pd.read_parquet(prices).set_index("delivery_start_utc").sort_index().price
    releases = pd.read_json(folder / "historical_listing.json", typ="series")
    release = next(item["Document"]["PublishDate"] for item in releases["ListDocsByRptTypeRes"]["DocumentList"]
                   if item["Document"]["DocID"] == "1298954719")
    posted = pd.Timestamp(release).tz_convert("UTC")
    records, controls = [], []
    for event in pd.read_csv(events, parse_dates=["first", "last"]).itertuples(index=False):
        span = raw.loc[event.first:event.last]
        peak = span.idxmax()
        reversal = raw.loc[peak:peak+pd.Timedelta(hours=6)]
        after = reversal.loc[reversal.le(200.)]
        points = {"hour_before": event.first-pd.Timedelta(hours=1), "onset": event.first, "peak": peak}
        if not after.empty:
            points["below_200_after_peak"] = after.index[0]
        for phase, issue in points.items():
            idx = archive.observed_at_utc.searchsorted(issue, side="right")-1
            if idx < 0 or issue-archive.iloc[idx].observed_at_utc > pd.Timedelta(minutes=10):
                continue
            row = archive.iloc[idx].drop(labels="sced_second").to_dict()
            record = {"event_first_utc": event.first, "phase": phase, "quarter_start_utc": issue,
                      "price": raw.loc[issue], "archive_published_at_utc": posted,
                      "available_from_this_archive_by_issue": posted <= issue, **row}
            records.append(record)
            control_issue = (issue.tz_convert("America/Chicago") - pd.DateOffset(days=1)).tz_convert("UTC")
            control_idx = archive.observed_at_utc.searchsorted(control_issue, side="right") - 1
            if control_idx < 0 or control_issue not in raw.index:
                continue
            control = archive.iloc[control_idx]
            if control_issue - control.observed_at_utc > pd.Timedelta(minutes=10):
                continue
            controls.append({**record, "control_issue_utc": control_issue, "control_price": raw.loc[control_issue],
                             "control_observed_at_utc": control.observed_at_utc,
                             **{f"control_{key}": control[key] for key in CAPABILITIES.values()}})
    pd.DataFrame(records).to_csv(folder / "historical_event_phases.csv", index=False)
    pd.DataFrame(controls).to_csv(folder / "historical_matched_clock.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "panel", "prices", "events"):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    original = publication_ledger(a.folder)
    original.to_csv(a.folder / "original_reserve_reports.csv", index=False)
    evaluate(attach(pd.read_parquet(a.panel), original), a.folder)
    postmortem(a.folder, original, a.prices, a.events)
