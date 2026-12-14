"""Gas and temperature inputs used by the physical models."""
import json
import pandas as pd
from .config import ROOT,DATA,PROCESSED
from .benchmark import canonical_load
from .weather_experiments import prepare_weather_frame,TEMPS

def add_gas(frame,ledger):
    frame=frame.copy()
    frame["week_start"]=(frame.delivery_date-pd.to_timedelta(frame.delivery_date.dt.dayofweek,unit="D")).dt.strftime("%Y-%m-%d")
    f=frame.merge(ledger,on="week_start",validate="many_to_one",how="inner",suffixes=("","_gas"))
    available=pd.to_datetime(f.available_at_utc,utc=True)
    if (available>pd.to_datetime(f.issue_at_utc,utc=True)).any(): raise ValueError("Gas vintage unavailable before issue")
    observed=pd.to_datetime(f.observation_date)
    vintage=pd.to_datetime(f.vintage_date)
    if (observed>vintage).any(): raise ValueError("Future gas observation")
    f["gas_age_days"]=(f.delivery_date-observed).dt.days
    return f

def prepare():
    base=canonical_load().merge(pd.read_parquet(PROCESSED/"north_hub_prices.parquet"),on=["delivery_date","hour_ending","repeat"],validate="one_to_one")
    base["target"]=base.price_usd_mwh
    frame,weather_audit=prepare_weather_frame(base,pd.read_parquet(DATA/"feature_store/hrrr_temperature_vintages.parquet"))
    source=DATA/"feature_store/henry_hub_weekly_asof.parquet"
    state=json.loads((ROOT/"reports/gas_vintages/collection.json").read_text())
    if state["status"]=="running": raise ValueError("Gas collection is not finished")
    gas=pd.read_parquet(source)
    frame=add_gas(frame,gas).sort_values("delivery_start_utc").reset_index(drop=True)
    return base,frame
