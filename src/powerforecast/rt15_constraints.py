"""Test original hourly ERCOT constraint reports in the quarter-hour replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_experiment import score
from .rt_dispatch import time_utc
from .rt_grid_signals import read_payload

BASE = ["sced_last", "last_settlement", "sced_move", "rtd_mean", "rtd_ramp", "SystemLambda"]
GEOGRAPHY = ["hub_spread", "north_minus_others"]
CONSTRAINTS = ["max_shadow", "sum_shadow", "active_count", "violated_count", "max_violated_mw",
               "report_peak_shadow", "report_peak_violation", "constraint_age_minutes"]


def decode(folder):
    listing = json.loads((folder / "listing.json").read_text())["ListDocsByRptTypeRes"]["DocumentList"]
    docs = {str(item["Document"]["DocID"]): item["Document"] for item in listing}
    rows = []
    for file in sorted((folder / "raw").glob("*.zip")):
        doc = docs[file.stem]
        blob = file.read_bytes()
        raw = read_payload(blob)
        keys = ["SCEDTimeStamp", "RepeatedHourFlag"]
        times = raw[keys].drop_duplicates().copy()
        times["sced_time_utc"] = [time_utc(t, flag) for t, flag in times.itertuples(index=False, name=None)]
        posted = pd.Timestamp(doc["PublishDate"]).tz_convert("UTC")
        if times.empty or times.sced_time_utc.gt(posted).any():
            raise ValueError(f"Invalid SCED run timestamps in {file.name}")
        last = times.loc[times.sced_time_utc.idxmax()]
        current = raw.loc[raw.SCEDTimeStamp.eq(last.SCEDTimeStamp)
                          & raw.RepeatedHourFlag.eq(last.RepeatedHourFlag)]
        shadow = current.ShadowPrice.clip(lower=0)
        violates = current.ViolatedMW.fillna(0).clip(lower=0)
        dominant = current.loc[shadow.idxmax()]
        rows.append({"constraint_published_at": posted, "constraint_sced_time": last.sced_time_utc,
                     "document_id": file.stem, "sha256": hashlib.sha256(blob).hexdigest(),
                     "max_shadow": shadow.max(), "sum_shadow": shadow.sum(),
                     "active_count": shadow.gt(0).sum(), "violated_count": violates.gt(0).sum(),
                     "max_violated_mw": violates.max(),
                     "report_peak_shadow": raw.ShadowPrice.max(),
                     "report_peak_violation": raw.ViolatedMW.clip(lower=0).max(),
                     "dominant_constraint": dominant.ConstraintName})
    return pd.DataFrame(rows).sort_values("constraint_published_at")


def join(panel, reports):
    panel = panel.sort_values("issue_at_utc")
    result = pd.merge_asof(panel, reports.sort_values("constraint_published_at"),
                           left_on="issue_at_utc", right_on="constraint_published_at",
                           direction="backward", tolerance=pd.Timedelta(minutes=75))
    result["constraint_age_minutes"] = (
        result.issue_at_utc - result.constraint_sced_time).dt.total_seconds() / 60
    return result


def evaluate(folder, price_panel, out):
    ledger = decode(folder)
    ledger.to_csv(out / "report_ledger.csv", index=False)
    panel = pd.read_parquet(price_panel)
    for key in ("issue_at_utc", "actual_published_at"):
        panel[key] = pd.to_datetime(panel[key], utc=True).astype("datetime64[ns, UTC]")
    frame = join(panel, ledger)
    frame["sced_move"] = frame.sced_last - frame.sced_mean
    frame["has_constraint_report"] = frame.constraint_published_at.notna()
    frame.to_parquet(out / "admitted_reports.parquet", index=False)
    rows, predictions = [], []
    for split, day, days in [("spike_day", "2026-11-11", 1), ("quiet", "2026-11-12", 3)]:
        start = pd.Timestamp(day, tz="America/Chicago").tz_convert("UTC")
        end = start + pd.Timedelta(days=days)
        train = frame.loc[frame.issue_at_utc.lt(start) & frame.actual_published_at.le(start)]
        test = frame.loc[frame.issue_at_utc.ge(start) & frame.issue_at_utc.lt(end)].copy()
        required = BASE + GEOGRAPHY + CONSTRAINTS
        if pd.concat([train, test])[required].isna().any().any():
            raise ValueError(f"Incomplete replay inputs in {split}")
        variants = {"latest_dispatch": test.sced_last, "prior_stress_rule": test.stress_guided_rtd_with_ramp}
        for suffix, columns in (("market", BASE), ("markets_and_hubs", BASE + GEOGRAPHY),
                                ("markets_hubs_and_constraints", required)):
            for family, model in (
                ("median_linear", make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))),
                ("lightgbm", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                           num_leaves=7, min_child_samples=8, verbosity=-1,
                                           n_jobs=1, random_state=2026)),
            ):
                model.fit(train[columns], train.actual - train.sced_last)
                variants[f"{family}_{suffix}"] = test.sced_last + model.predict(test[columns])
        cols = ["issue_at_utc", "actual", "constraint_published_at", "constraint_sced_time",
                "dominant_constraint", "max_shadow", "max_violated_mw", *GEOGRAPHY]
        pred = test[cols].assign(split=split, **variants)
        predictions.append(pred)
        for name in variants:
            rows.append({"split": split, "model": name, "n_train": len(train), "n_test": len(test),
                         **score(test.actual.to_numpy(), pred[name].to_numpy())})
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "price-panel"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.folder, args.price_panel, args.folder)
