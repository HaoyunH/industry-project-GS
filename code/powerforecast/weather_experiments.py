"""Four-site weather input alignment; no standalone weather models."""
import numpy as np
import pandas as pd
from .availability import select_vintages
SITES=["DFW","Houston","Austin","SanAntonio"]
TEMPS=["temperature_"+site for site in SITES]

def prepare_weather_frame(base,vintages):
    """Every admitted delivery day must have all physical hours and four sites."""
    dates=pd.to_datetime(vintages.delivery_date).dt.normalize().unique()
    base=base[base.delivery_date.isin(dates)].copy()
    if base.empty:
        raise ValueError("No historical weather delivery days")
    requests=[]
    for site in SITES:
        part=base[["delivery_start_utc","issue_at_utc"]].copy()
        part["location"],part["feature"]=site,"temperature_forecast_c"
        requests.append(part)
    source=vintages.drop(columns=["issue_at_utc"],errors="ignore")
    selected=select_vintages(pd.concat(requests,ignore_index=True),source)
    wide=selected.pivot(index=["delivery_start_utc","issue_at_utc"],columns="location",values="value").rename(columns=lambda site:"temperature_"+site).reset_index()
    frame=base.merge(wide,on=["delivery_start_utc","issue_at_utc"],validate="one_to_one")
    if not np.isfinite(frame[TEMPS].to_numpy()).all():
        raise ValueError("Incomplete selected weather forecast inputs")
    return frame,selected
