"""Test ERCOT's original projected system energy price and dispatch limits."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_capacity_outlook import features, parse
from .rt15_experiment import score
from .rt15_fundamentals import listing
from .rt15_renewable_ramps import BASE_CURRENT
from .rt15_sequence_research import event_phases

COLS = ("SystemLambda", "RTRDPA", "RTOLHSL", "RTOLLSL",
        "RTDNCLR", "RTDERS", "RTDCTIEIMPORT", "RTDCTIEEXPORT")
MARKET = ["outlook_gap_SystemLambda", "outlook_revision_SystemLambda", "outlook_outlook_RTRDPA",
          "outlook_revision_RTRDPA"]
PHYSICAL = ["projected_supply_margin_gw", "outlook_gap_RTOLHSL", "outlook_gap_RTOLLSL",
            "outlook_outlook_RTDNCLR", "outlook_outlook_RTDERS", "projected_net_import_mw"]


def load_outlooks(folder, data):
    docs = listing(13222, folder / "listing.json").set_index("DocID").posted
    snapshots = {}
    for file in sorted((folder / "raw").glob("*.zip")):
        blob = file.read_bytes()
        posted = docs.loc[file.stem]
        issued, values = parse(blob, posted, COLS, "IERepeatedHourFlag")
        if posted in snapshots:
            raise ValueError("Multiple documents have the same issue-time posting")
        snapshots[posted] = (issued, values, file.stem, hashlib.sha256(blob).hexdigest())
    covered = data.loc[data.issue_at_utc.ge(min(snapshots))].copy()
    matched = features(covered.issue_at_utc, snapshots)
    matched = matched.rename(columns=lambda key: "outlook_" + key.removeprefix("cap_") if key.startswith("cap_") else key)
    merged = covered.merge(matched, on="issue_at_utc", validate="one_to_one")
    for name in ("SystemLambda", "RTRDPA", "RTOLHSL", "RTOLLSL"):
        merged[f"outlook_gap_{name}"] = merged[f"outlook_outlook_{name}"] - merged[name]
    merged["projected_supply_margin_gw"] = (merged.outlook_outlook_RTOLHSL - merged.load_mw) / 1000
    merged["projected_net_import_mw"] = merged.outlook_outlook_RTDCTIEIMPORT - merged.outlook_outlook_RTDCTIEEXPORT
    return merged


def fixed_forecasts(data):
    energy_adder = data.outlook_outlook_RTRDPA
    effective_lambda = data[["SystemLambda", "outlook_outlook_SystemLambda"]].max(axis=1)
    early_stress = data.sced_last + np.where(
        effective_lambda.ge(200),
        .25 * (data.rtd_mean-data.sced_last) + .5*(data.sced_last-data.sced_mean).clip(lower=0),
        0.)
    return {
        "latest_dispatch": data.sced_last,
        "existing_stress_rule": data.stress_guided_rtd_with_ramp,
        "ercot_rtd_lmp": data.rtd_mean,
        "ercot_rtd_plus_forecast_adder": data.rtd_mean + energy_adder,
        "latest_dispatch_plus_forecast_adder": data.sced_last + energy_adder,
        "existing_stress_plus_forecast_adder": data.stress_guided_rtd_with_ramp + energy_adder,
        "projected_lambda_with_current_north_basis": data.sced_last + data.outlook_gap_SystemLambda + energy_adder,
        "forecast_lambda_stress_gate": early_stress,
    }


def evaluate(data, folder):
    boundary = pd.Timestamp("2026-11-12T06:00Z")
    later = boundary + pd.Timedelta(days=3)
    train = data.loc[data.issue_at_utc.lt(boundary) & data.actual_published_at.le(boundary)]
    records, metrics = [], []
    models = {}
    for split, mask in (("spike_day_fixed_only", data.issue_at_utc.lt(boundary)),
                        ("quiet", data.issue_at_utc.ge(boundary) & data.issue_at_utc.lt(later)),
                        ("later_no_refit", data.issue_at_utc.ge(later))):
        test = data.loc[mask].copy()
        forecast = fixed_forecasts(test)
        if split != "spike_day_fixed_only":
            for suffix, columns in (("baseline", BASE_CURRENT), ("system_prices", BASE_CURRENT+MARKET),
                                    ("prices_and_physical", BASE_CURRENT+MARKET+PHYSICAL)):
                for family, model in (
                    ("linear", make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))),
                    ("lightgbm", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                               num_leaves=7, min_child_samples=8, verbosity=-1,
                                               n_jobs=1, random_state=2026)),
                ):
                    name = f"{family}_{suffix}"
                    if split == "quiet":
                        model.fit(train[columns], train.actual-train.sced_last)
                        models[name] = model
                    forecast[name] = test.sced_last + models[name].predict(test[columns])
        test = test.assign(split=split, **forecast)
        periods = {"all": pd.Series(True, index=test.index)}
        if split == "spike_day_fixed_only":
            periods.update(event_phases(test))
        for period, period_mask in periods.items():
            for name in forecast:
                rows = test.loc[period_mask]
                metrics.append({"split": split, "phase": period, "model": name,
                                "n_train": len(train) if name in models else 0,
                                **score(rows.actual.to_numpy(), rows[name].to_numpy())})
        records.append(test[["issue_at_utc", "split", "actual", "SystemLambda", "outlook_outlook_SystemLambda",
                             "outlook_outlook_RTRDPA", "outlook_gap_SystemLambda", "outlook_posted_at", *forecast]])
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
    pd.concat(records, ignore_index=True).to_csv(folder / "predictions.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "panel"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    base = pd.read_parquet(a.panel)
    outlook = load_outlooks(a.folder, base)
    outlook.to_parquet(a.folder / "admitted_system_outlook.parquet", index=False)
    evaluate(outlook, a.folder)
