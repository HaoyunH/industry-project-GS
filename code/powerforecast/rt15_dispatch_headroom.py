"""Replay original SCED dispatch headroom against next-quarter North Hub settlement."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_experiment import score
from .rt15_fundamentals import download, listing
from .rt15_production import timing
from .rt15_renewable_ramps import BASE_CURRENT
from .rt15_sequence_research import event_phases
from .rt_dispatch import FIVE, QUARTER, time_utc
from .rt_grid_signals import read_payload

REPORT_ID = 13081
BUFFER = ["upward_gw", "downward_gw"]
MOVES = ["upward_loss_gw", "dispatch_limit_loss_gw", "dispatch_requirement_rise_gw"]
PROXIES = ["online_headroom_proxy_gw", "online_hsl_change_gw"]


def document_run(doc):
    _, date, clock, _ = doc.FriendlyName.rsplit("_", 3)
    local = datetime.strptime(date + clock, "%Y%m%d%H%M%S")
    return pd.Timestamp(local.replace(tzinfo=datetime.fromisoformat(doc.PublishDate).tzinfo)).tz_convert("UTC")


def collect(folder, issues, workers):
    snapshots = listing(REPORT_ID, folder / "listing.json")
    raw_dir = folder / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    eligible = np.zeros(len(snapshots), dtype=bool)
    posting = pd.DatetimeIndex(snapshots.posted)
    for issue in issues:
        left = posting.searchsorted(issue - QUARTER)
        for cutoff in (issue, issue - FIVE):
            right = posting.searchsorted(cutoff, side="right")
            eligible[max(left, right-2):right] = True

    def decode(doc):
        run = document_run(doc)
        base = {"run": run, "posted": doc.posted, "doc_id": doc.DocID}
        cached = raw_dir / f"{doc.DocID}.zip"
        if not cached.exists() and pd.Timestamp(doc.ExpiredDate) <= pd.Timestamp.now(tz="UTC"):
            return base | {"status": "expired"}
        try:
            blob = download(doc.DocID, raw_dir)
        except requests.RequestException as exc:
            return base | {"status": f"download_failed:{type(exc).__name__}"}
        row, = read_payload(blob).itertuples(index=False)
        if time_utc(row.SCED_TimeStamp, row.Repeated_Hour_Flag) != run or run > doc.posted:
            raise ValueError(f"Dispatch timestamp disagrees with publication ledger for {doc.DocID}")
        upper, lower, requirement = float(row.SUM_HDL), float(row.SUM_LDL), float(row.GTBD)
        if not np.isfinite([upper, lower, requirement]).all() or upper < lower:
            raise ValueError(f"Invalid dispatch limits in {doc.DocID}")
        return base | {"status": "available", "upper_mw": upper, "lower_mw": lower,
                       "required_mw": requirement, "sha256": hashlib.sha256(blob).hexdigest()}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = pd.DataFrame(pool.map(decode, snapshots.loc[eligible].itertuples(index=False)))
    records.to_csv(folder / "report_ledger.csv", index=False)
    return records


def align(issues, records, delay):
    complete = records.loc[records.status.eq("available")].sort_values(["run", "posted"])
    if complete.empty:
        raise ValueError("No original dispatch-limit reports were recovered")
    rows = []
    for issue in issues:
        row = {"issue_at_utc": issue}
        for label, cutoff in (("current", issue), ("previous", issue-QUARTER)):
            visible = complete.loc[complete.posted.le(cutoff-delay) & complete.run.ge(cutoff-QUARTER)]
            if not visible.empty:
                picked = visible.iloc[-1]
                row.update({f"{label}_{key}": picked[key] for key in
                            ("run", "posted", "doc_id", "sha256", "upper_mw", "lower_mw", "required_mw")})
        rows.append(row)
    result = pd.DataFrame(rows)
    for label in ("current", "previous"):
        result[f"{label}_upward_mw"] = result[f"{label}_upper_mw"] - result[f"{label}_required_mw"]
    result["upward_gw"] = result.current_upward_mw / 1000
    result["downward_gw"] = (result.current_required_mw - result.current_lower_mw) / 1000
    result["upward_loss_gw"] = (result.previous_upward_mw - result.current_upward_mw) / 1000
    result["dispatch_limit_loss_gw"] = (result.previous_upper_mw - result.current_upper_mw) / 1000
    result["dispatch_requirement_rise_gw"] = (result.current_required_mw - result.previous_required_mw) / 1000
    return result


def evaluate(data, output, *, designs=None, feature_columns=None):
    boundary = pd.Timestamp("2026-11-11T06:00Z")
    quiet = boundary + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    if designs is None:
        designs = {"market": BASE_CURRENT, "sustained_limit_proxy": BASE_CURRENT + PROXIES,
                   "dispatch_headroom": BASE_CURRENT + BUFFER,
                   "dispatch_headroom_and_moves": BASE_CURRENT + BUFFER + MOVES}
    if feature_columns is None:
        feature_columns = BUFFER + MOVES
    metrics, predictions, fits = [], [], {}
    for split, start, end in (("spike_day", boundary, quiet), ("quiet", quiet, later),
                              ("later_no_refit", later, data.issue_at_utc.max() + QUARTER)):
        test = data.loc[data.issue_at_utc.between(start, end, inclusive="left")].copy()
        if split != "later_no_refit":
            train = data.loc[data.issue_at_utc.lt(start) & data.actual_published_at.le(start)]
        forecast = {"latest_dispatch": test.sced_last, "stress_rule": test.stress_guided_rtd_with_ramp}
        for variant, features in designs.items():
            models = {"median_regression": make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03)),
                      "lightgbm": LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                                num_leaves=7, min_child_samples=8, verbosity=-1,
                                                n_jobs=1, random_state=2026)}
            for family, model in models.items():
                name = f"{family}_{variant}"
                if split != "later_no_refit":
                    model.fit(train[features], train.actual - train.sced_last)
                    fits[name] = model
                    joblib.dump({"model": model, "features": features, "cutoff": start,
                                 "last_training_label_publication": train.actual_published_at.max()},
                                output / f"{split}_{name}.joblib.gz", compress=3)
                forecast[name] = test.sced_last + fits[name].predict(test[features])
        test = test.assign(split=split, **forecast)
        phases = {"all": pd.Series(True, index=test.index)}
        if split == "spike_day":
            phases.update(event_phases(test))
        for phase, subset in phases.items():
            for name in forecast:
                metrics.append({"split": split, "phase": phase, "model": name,
                                "n_train": len(train) if name in fits else 0,
                                **score(test.loc[subset, "actual"].to_numpy(), test.loc[subset, name].to_numpy())})
        predictions.append(test[["issue_at_utc", "split", "actual", *feature_columns, *forecast]])
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)


def run(panel, output, workers):
    base = pd.read_parquet(panel).sort_values("issue_at_utc")
    timing(base)
    for name in ("capacity_published_at_utc", "hubs_published_at_utc", "actual_load_posted"):
        if base[name].gt(base.issue_at_utc).any():
            raise ValueError(f"Baseline input {name} includes post-cutoff data")
    issues = pd.DatetimeIndex(base.issue_at_utc)
    records = collect(output, issues.union(issues-QUARTER), workers)
    coverage, cohorts = [], {}
    for minutes in (0, 5):
        delay = pd.Timedelta(minutes=minutes)
        folder = output / f"delay_{minutes}min"
        folder.mkdir(exist_ok=True)
        data = base.merge(align(issues, records, delay), on="issue_at_utc", validate="one_to_one")
        data.to_parquet(folder / "admitted_inputs.parquet", index=False)
        matched = data.dropna(subset=BASE_CURRENT + BUFFER + MOVES + PROXIES + ["actual", "actual_published_at"])
        cohorts[minutes] = matched.set_index("issue_at_utc", drop=False)
        coverage.append({"receipt_minutes": minutes, "base_rows": len(base), "matched_rows": len(matched),
                         "current_reports": data.current_run.count(), "previous_reports": data.previous_run.count()})
    common = cohorts[0].index.intersection(cohorts[5].index)
    for minutes, cohort in cohorts.items():
        evaluate(cohort.loc[common].reset_index(drop=True), output / f"delay_{minutes}min")
    pd.DataFrame(coverage).assign(both_clocks_rows=len(common)).to_csv(output / "coverage.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.panel, args.output, args.workers)
