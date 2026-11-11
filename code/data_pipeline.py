"""Local hourly history and data-generation entry points."""
from pathlib import Path
import argparse
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
PRESERVED = ["coast", "east", "far_west", "north", "north_central", "southern", "south_central", "west", "storage_charging_mw"]


def build_hourly(output=None):
    preserved = pd.read_parquet(DATA / "preserved/regional_load_and_storage.parquet")
    preserved_columns = PRESERVED
    base = pd.read_parquet(DATA / "processed/ercot_hourly_research.parquet")
    base["delivery_start_utc"] = pd.to_datetime(base.delivery_start_utc, utc=True)
    base["issue_at_utc"] = pd.to_datetime(base.issue_at_utc, utc=True)
    assert base.delivery_start_utc.is_unique and len(base) == 43824
    hourly = base.copy()
    aliases = {"delivery_date": "operating_date", "repeat": "dst", "delivery_start_utc": "interval_start_utc",
               "issue_at_utc": "issue_time_utc", "actual_load_mw": "system_load_mw",
               "actual_wind_mw": "wind_mw", "actual_solar_mw": "solar_mw",
               "actual_net_load_mw": "net_load_mw", "target_da_price_usd_mwh": "da_price",
               "actual_rt_price_usd_mwh": "rt_price"}
    for source, destination in aliases.items():
        hourly[destination] = hourly[source]
    hourly["interval_end_utc"] = hourly.interval_start_utc + pd.Timedelta(hours=1)
    hourly["interval_start"] = hourly.interval_start_utc.dt.tz_convert("America/Chicago").dt.tz_localize(None)
    hourly["year"] = hourly.operating_date.dt.year
    hourly["weekend"] = hourly.operating_date.dt.dayofweek.ge(5)
    hourly["season"] = hourly.operating_date.dt.month.map({12:"Winter",1:"Winter",2:"Winter",3:"Spring",4:"Spring",5:"Spring",6:"Summer",7:"Summer",8:"Summer",9:"Autumn",10:"Autumn",11:"Autumn"})
    hourly = hourly.merge(preserved[["interval_start_utc"] + preserved_columns], on="interval_start_utc",
                          how="left", validate="one_to_one")
    keys = ["delivery_start_utc", "issue_at_utc"]
    for filename, temperature in [("hrrr_temperature_vintages.parquet", True),
                                  ("renewable_weather_vintages.parquet", False)]:
        ledger = pd.read_parquet(DATA / "feature_store" / filename)
        for key in keys:
            ledger[key] = pd.to_datetime(ledger[key], utc=True)
        assert (pd.to_datetime(ledger.available_at_utc, utc=True) <= ledger.issue_at_utc).all()
        ledger["column"] = ("temperature_" + ledger.location) if temperature else ledger.feature + "_" + ledger.location
        assert not ledger.duplicated(keys + ["column"]).any()
        wide = ledger.pivot(index=keys, columns="column", values="value").reset_index()
        hourly = hourly.merge(wide, on=keys, how="left", validate="one_to_one")

    gas = pd.read_parquet(DATA / "feature_store/henry_hub_weekly_asof.parquet")
    hourly["week_start"] = (hourly.operating_date - pd.to_timedelta(hourly.operating_date.dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")
    gas = gas.rename(columns={"vintage_date":"gas_vintage_date", "observation_date":"gas_observation_date",
                              "available_at_utc":"gas_available_time_utc", "source":"gas_source",
                              "version":"gas_version", "retrieved_at_utc":"gas_retrieved_time_utc"})
    hourly = hourly.merge(gas, on="week_start", how="left", validate="many_to_one")
    hourly["gas_age_days"] = (hourly.operating_date - pd.to_datetime(hourly.gas_observation_date)).dt.days
    known = hourly.gas_usd_mmbtu.notna()
    assert (pd.to_datetime(hourly.loc[known, "gas_available_time_utc"], utc=True) <= hourly.loc[known, "issue_at_utc"]).all()

    own = pd.read_parquet(DATA / "feature_store/own_physical_forecasts.parquet")
    fields = [c for c in own if c.startswith(("forecast_", "daylight_", "cloud_daylight_", "component_"))]
    hourly = hourly.merge(own[keys + fields], on=keys, how="left", validate="one_to_one")
    hourly = hourly.sort_values("interval_start_utc").reset_index(drop=True)
    from powerforecast.regional_history import PROFILES,attach_regions
    if PROFILES.exists():
        hourly = attach_regions(hourly,allow_missing=True)
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        hourly.to_csv(output, index=False, encoding="utf-8-sig")
    return hourly


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        print("Specify --output to write a rebuilt hourly table; existing data are not overwritten by default.")
    else:
        frame = build_hourly(args.output)
        print(f"Saved {len(frame):,} hours to {args.output}")
