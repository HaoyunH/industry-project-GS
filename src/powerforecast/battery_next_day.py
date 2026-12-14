"""Build a next-day North Hub RT research forecast and a battery schedule."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .battery_experiment import OUT, experiment_design
from .capacity_buffer import BUFFER_FEATURES, attach_capacity
from .config import DATA, ROOT
from .outages import attach_outages
from .price_regimes import inputs
from .storage import attach_battery_power, attach_dispatch, battery_ledger, schedule


def collect_weather(day, output):
    from . import hrrr, renewable_weather
    from .physical_price import daylight

    # Keep forecast capture and caches separate from historical model inputs.
    weather_directory = output / "weather"
    hrrr.DATA = weather_directory
    renewable_weather.DATA = weather_directory
    temperature = hrrr.collect_day(day, hrrr.grid_for(day))
    renewable_weather.collect_day(day, renewable_weather.make_grid())
    regional = pd.read_parquet(weather_directory / "processed/renewable_weather_daily" /
                               f"{day.date()}.parquet")
    for records in (temperature, regional):
        if not pd.to_datetime(records.available_at_utc, utc=True).le(
                pd.to_datetime(records.issue_at_utc, utc=True)).all():
            raise ValueError("Weather forecast was unavailable at issue")
    temperature = temperature.assign(column="temperature_" + temperature.location)
    regional = regional.assign(column=regional.feature + "_" + regional.location)
    keys = ["issue_at_utc", "delivery_start_utc"]
    frame = temperature.pivot(index=keys, columns="column", values="value").reset_index()
    frame = frame.merge(regional.pivot(index=keys, columns="column", values="value").reset_index(),
                        on=keys, validate="one_to_one")
    frame["delivery_date"] = day
    frame["hour_ending"] = frame.delivery_start_utc.dt.tz_convert("America/Chicago").dt.hour + 1
    for name, (lat, lon) in renewable_weather.SITES.items():
        solar_angle = daylight(frame.delivery_start_utc, lat, lon)
        frame[f"daylight_{name}"] = solar_angle
        frame[f"cloud_daylight_{name}"] = solar_angle * (
            1 - frame[f"total_cloud_cover_forecast_pct_{name}"] / 100)
    return frame


def component_forecasts(frame, renewable_dir):
    from .physical_price import component_x
    from .regional_history import ZONES, attach_regions
    from .regional_load import OUT as REGIONAL_MODELS

    frame = attach_regions(frame)
    features = component_x(frame)
    year = frame.delivery_date.dt.year.iloc[0]
    issue = frame.issue_at_utc.min()
    local_issue = issue.tz_convert("America/Chicago").tz_localize(None)
    publications = json.loads((DATA / "raw/load_archive/publication_manifest.json").read_text())
    available = {row["year"]: pd.Timestamp(row["available_at_utc"]) for row in publications}
    for zone in ZONES:
        bundle = joblib.load(REGIONAL_MODELS / f"{year}_{zone}.joblib")
        train_end = pd.Timestamp(bundle["train_end"])
        if train_end >= local_issue or available[train_end.year] > issue:
            raise ValueError("Regional training labels unavailable at issue")
        frame[f"forecast_{zone}_mw"] = np.maximum(0, bundle["model"].predict(
            features[bundle["features"]], num_threads=1) * bundle["level_mw"])
    frame["forecast_load_mw"] = frame[[f"forecast_{zone}_mw" for zone in ZONES]].sum(axis=1)
    from lightgbm import Booster

    manifest = json.loads((renewable_dir / "manifest.json").read_text())
    for name in ("wind", "solar"):
        bundle = manifest[f"{year}_{name}"]
        model_path = renewable_dir / bundle["file"]
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != bundle["sha256"]:
            raise ValueError("Renewable model checksum mismatch")
        if (pd.Timestamp(bundle["train_end"]) >= local_issue
                or pd.Timestamp(bundle["labels_available_at_utc"]) > issue):
            raise ValueError("Renewable training labels unavailable at issue")
        model = Booster(model_file=str(model_path))
        frame[f"forecast_{name}_mw"] = np.maximum(0, model.predict(
            features[bundle["features"]], num_threads=1) * bundle["level_mw"])
    frame["forecast_net_load_mw"] = frame.forecast_load_mw - frame.forecast_wind_mw - frame.forecast_solar_mw
    return frame


def run(day, renewable_dir, outage_path, output, model_output=None):
    from .price_models import tabular

    output.mkdir(parents=True, exist_ok=True)
    ledger = battery_ledger()
    frame = component_forecasts(collect_weather(day, output), renewable_dir)
    frame = attach_battery_power(attach_capacity(frame), ledger)
    historical, _ = inputs()
    train = historical.loc[historical.delivery_date.lt(day) & historical.year.lt(day.year)].copy()
    cutoff = frame.issue_at_utc.min()
    listing = json.loads((DATA / "raw/context/rt_archive_listing.json").read_text())
    published = {d["Document"]["FriendlyName"]: pd.Timestamp(d["Document"]["PublishDate"])
                 for d in listing["ListDocsByRptTypeRes"]["DocumentList"]}
    if train.empty or any(published[f"RTMLZHBSPP_{y}"] > cutoff for y in train.year.unique()):
        raise ValueError("RT training labels unavailable at issue")
    train = attach_battery_power(attach_capacity(train), ledger)
    train = train.dropna(subset=["battery_power_mw", "supply_buffer_gw"]).reset_index(drop=True)
    y = train.rt_price_usd_mwh.to_numpy()
    for variant, name in [("original", "physical_ols_asinh"),
                          ("buffer", "physical_lightgbm"),
                          ("battery_2", "physical_lightgbm")]:
        x = experiment_design(train, "RT", variant)
        xt = experiment_design(frame, "RT", variant)
        frame[f"rt_{variant}_usd_mwh"], fitted = tabular(x, y, xt, name, np.ones(len(y), dtype=bool), threads=1)
        if model_output is not None:
            model_output.mkdir(parents=True, exist_ok=True)
            joblib.dump({"estimator": fitted, "features": list(x), "variant": variant,
                         "model": name, "target": "RT",
                         "train_end": str(train.delivery_date.max().date()), "train_hours": len(train)},
                        model_output / f"{day.date()}_RT_{variant}_{name}.joblib.gz", compress=3)
        if variant == "battery_2":
            # Apply an incremental conventional-capacity shock to the existing
            # planning estimate. Scheduler totals are a different quantity.
            for delta in (-5., 5.):
                stress = frame.copy()
                supply = (stress.dispatchable_capacity_mw + stress.forecast_wind_mw
                          + stress.forecast_solar_mw) / 1000 + delta
                stress[BUFFER_FEATURES[0]] = supply - stress.forecast_load_mw / 1000
                stress[BUFFER_FEATURES[1]] = stress.supply_buffer_gw / supply
                stress[BUFFER_FEATURES[2]] = (5 - stress.supply_buffer_gw).clip(lower=0)
                label = "minus" if delta < 0 else "plus"
                frame[f"rt_{label}_5gw_usd_mwh"] = fitted.predict(
                    experiment_design(stress, "RT", variant), num_threads=1)
    frame = attach_dispatch(frame, 2)
    hours = frame.delivery_start_utc.dt.tz_convert("America/Chicago").dt.hour
    charge, discharge, energy = schedule(frame.rt_battery_2_usd_mwh, hours, 200, 400)
    frame["example_charge_mw"], frame["example_discharge_mw"], frame["example_start_mwh"] = charge, discharge, energy
    if outage_path:
        frame = attach_outages(frame, pd.read_parquet(outage_path))
    columns = ["delivery_start_utc", "issue_at_utc", "delivery_date", "hour_ending", "battery_source",
               "supply_buffer_gw", "forecast_load_mw", "forecast_wind_mw", "forecast_solar_mw"]
    columns += [c for c in frame if c.startswith(("rt_", "battery_", "outage_", "example_")) and c not in columns]
    frame[columns].to_csv(output / "next_day_rt.csv", index=False)
    (output / "forecast_metadata.json").write_text(json.dumps({
        "delivery_date": str(day.date()), "issue": cutoff.isoformat(), "hours": len(frame),
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "target": "HB_NORTH hourly real-time settlement price forecast from the prior day",
        "train_hours": len(train), "training_end": str(train.delivery_date.max().date()),
        "outage_use": "Matched scheduled outage MW shown separately from fitted model and planning buffer.",
        "capacity_stress": "Recompute the battery model with conventional supply shifted by plus or minus 5 GW.",
        "battery_scenario": "Two-hour fleet duration assumed, equal charge/discharge ratings, 90% round-trip efficiency.",
        "example_schedule": "200 MW / 400 MWh battery scheduled using the battery-model forecast. "
                            "Operating assumptions exclude fees, degradation and dispatch restrictions.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("date", type=pd.Timestamp)
    parser.add_argument("--renewable-model-dir", default=OUT / "renewable_models", type=Path)
    parser.add_argument("--outages", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-output", type=Path)
    args = parser.parse_args()
    run(args.date.normalize(), args.renewable_model_dir, args.outages, args.output, args.model_output)
