"""Matched research comparison on the current regional-load price model."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .capacity_buffer import BUFFER_FEATURES, attach_capacity
from .config import DATA, ROOT
from .forecast_engine import admissible_price_rows
from .price_regimes import inputs
from .storage import STORAGE_FEATURES, attach_battery_power, attach_dispatch, battery_ledger

OUT = ROOT / "reports/battery_outage"
MODELS = ["physical_ols_asinh", "physical_ridge_asinh", "physical_lightgbm",
          "physical_MLP", "physical_LSTM"]


def experiment_design(frame, target, variant):
    from .price_models import design

    if variant == "original":
        return design(frame, target)
    features = design(frame, target, buffer=True)
    threshold = 5.
    if variant.startswith("threshold_"):
        threshold = float(variant.split("_")[1])
        features[BUFFER_FEATURES[-1]] = (threshold - frame.supply_buffer_gw).clip(lower=0)
    if variant.startswith("battery_"):
        duration = float(variant.split("_")[1])
        enriched = attach_dispatch(frame, duration)
        for column in STORAGE_FEATURES:
            features[column] = enriched[column]
        features["battery_adjusted_shortfall_gw"] = (
            threshold - enriched.battery_adjusted_buffer_gw).clip(lower=0)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Battery experiment needs complete publication-admitted inputs")
    return features


def metrics(actual, prediction, local_hours):
    error = np.asarray(prediction) - np.asarray(actual)
    actual = np.asarray(actual)
    evening = np.isin(local_hours, [19, 20, 21])
    spike = actual > 200
    def mean_abs(mask):
        return float(np.abs(error[mask]).mean()) if mask.any() else np.nan
    return {
        "hours": len(error), "mae": float(np.abs(error).mean()), "bias": float(error.mean()),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "below_actual_share": float((error < 0).mean()),
        "evening_mae": mean_abs(evening), "evening_bias": float(error[evening].mean()),
        "above_200_hours": int(spike.sum()), "above_200_mae": mean_abs(spike),
        "above_200_called": int((spike & (prediction > 200)).sum()),
        "above_200_false_alarms": int((~spike & (prediction > 200)).sum()),
    }


def run(output, model_output=None):
    # Import LightGBM before torch through price_regimes' existing dependencies.
    from .price_models import neural, tabular

    output.mkdir(parents=True, exist_ok=True)
    historical, replay = inputs()
    ledger = battery_ledger()
    ledger.to_csv(output / "battery_fleet_ratings.csv", index=False)
    records = []
    prediction_rows = []
    coverage = []
    da_archive = json.loads((DATA / "raw/prices/manifest.json").read_text())
    rt_archive = json.loads((DATA / "raw/context/rt_archive_listing.json").read_text())
    rt_published = {d["Document"]["FriendlyName"]: pd.Timestamp(d["Document"]["PublishDate"])
                    for d in rt_archive["ListDocsByRptTypeRes"]["DocumentList"]}
    for target, year in [("DA", 2025), ("RT", 2025), ("DA", 2026)]:
        train_full = historical.loc[historical.year.lt(year)].copy()
        test_full = (replay if year == 2026 else historical.loc[historical.year.eq(year)]).copy()
        cutoff = test_full.issue_at_utc.min()
        if train_full.delivery_start_utc.max() >= cutoff:
            raise ValueError("Training delivery extends into evaluation")
        if target == "DA":
            if len(admissible_price_rows(train_full, da_archive, cutoff)) != len(train_full):
                raise ValueError("DA training labels unavailable")
        elif any(rt_published[f"RTMLZHBSPP_{y}"] > cutoff for y in train_full.year.unique()):
            raise ValueError("RT training labels unavailable")

        def eligible(frame):
            frame = attach_battery_power(attach_capacity(frame), ledger)
            # Keep native complete days for the shared neural controls.
            available = frame[BUFFER_FEATURES + ["battery_power_mw"]].notna().all(axis=1)
            complete = available.groupby(frame.delivery_date).transform("all")
            return frame.loc[complete].sort_values("delivery_start_utc").reset_index(drop=True)

        train, test = eligible(train_full), eligible(test_full)
        label = "da_actual" if target == "DA" else "rt_price_usd_mwh"
        y, actual = train[label].to_numpy(), test[label].to_numpy()
        coverage.append({"target": target, "year": year,
                         "train_hours": len(train), "original_train_hours": len(train_full),
                         "test_hours": len(test), "original_test_hours": len(test_full)})
        local_hours = test.delivery_start_utc.dt.tz_convert("America/Chicago").dt.hour
        member = np.ones(len(train), dtype=bool)
        variants = ["original", "buffer", "threshold_2.5", "threshold_7.5",
                    "threshold_10", "battery_1", "battery_2", "battery_4"]
        for variant in variants:
            x, xt = experiment_design(train, target, variant), experiment_design(test, target, variant)
            # Train all five families on the main battery comparison, and use
            # regression and trees for the wider duration/threshold sensitivity.
            models = MODELS if variant in {"original", "buffer", "battery_2"} else MODELS[:3]
            for model in models:
                if model in MODELS[-2:]:
                    fitted, bundles = neural(x, y, xt, train.delivery_date, test.delivery_date,
                                       target, model.split("_")[-1], {"all": member}, threads=1)
                    predictions = fitted["all"]
                    bundle = bundles["all"]
                else:
                    predictions, bundle = tabular(x, y, xt, model, member, threads=1)
                if not np.isfinite(predictions).all():
                    raise ValueError(f"Nonfinite predictions for {model}")
                if model_output is not None:
                    model_output.mkdir(parents=True, exist_ok=True)
                    joblib.dump({"estimator": bundle, "features": list(x),
                                 "target": target, "variant": variant, "model": model,
                                 "train_end": str(train.delivery_date.max().date()),
                                 "train_hours": len(train)},
                                model_output / f"{target}_{year}_{variant}_{model}.joblib.gz",
                                compress=3)
                records.append({"target": target, "year": year, "variant": variant, "model": model,
                                **metrics(actual, predictions, local_hours)})
                prediction_rows.append(test[["delivery_start_utc", "issue_at_utc"]].assign(
                    target=target, year=year, variant=variant, model=model,
                    actual=actual, prediction=predictions))
            print(target, year, variant, len(train), len(test), flush=True)
            pd.DataFrame(records).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_parquet(output / "predictions.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--model-output", type=Path)
    args = parser.parse_args()
    run(args.output, args.model_output)
