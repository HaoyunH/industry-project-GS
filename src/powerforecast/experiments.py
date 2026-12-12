"""Native operating-hour validation."""
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

def validate_calendar(frame):
    required = {"delivery_date", "hour_ending", "hour_ending_label", "ercot_load_mw", "source"}
    if not required.issubset(frame.columns):
        raise ValueError("Missing candidate load fields")
    data = frame.copy()
    data["delivery_date"] = pd.to_datetime(data.delivery_date, format="%Y-%m-%d", errors="raise")
    if data.empty or not np.isfinite(data.ercot_load_mw).all() or (data.ercot_load_mw <= 0).any():
        raise ValueError("Empty or invalid load values")
    if data.duplicated(["delivery_date", "hour_ending_label"]).any():
        raise ValueError("Duplicate operating-day/hour label")
    if not data.hour_ending.between(1, 24).all():
        raise ValueError("Invalid hour ending")
    calendar = pd.date_range(data.delivery_date.min(), data.delivery_date.max(), freq="D")
    if len(calendar.difference(data.delivery_date.unique())):
        raise ValueError("Missing operating days")
    for day, group in data.groupby("delivery_date"):
        start = day.tz_localize(ZoneInfo("America/Chicago"))
        end = (day + pd.Timedelta(days=1)).tz_localize(ZoneInfo("America/Chicago"))
        expected = int((end.tz_convert("UTC") - start.tz_convert("UTC")).total_seconds() / 3600)
        if len(group) != expected or group.hour_ending.nunique() != min(expected, 24):
            raise ValueError(f"Unexpected hourly coverage for {day.date()}")
    data["month"] = data.delivery_date.dt.month.astype(str)
    data["weekday"] = data.delivery_date.dt.dayofweek.astype(str)
    data["hour"] = data.hour_ending.astype(str)
    return data.sort_values(["delivery_date", "hour_ending", "hour_ending_label"])
