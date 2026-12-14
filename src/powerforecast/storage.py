"""Battery dispatch scenarios from forecast curves and published fleet power ratings."""
import hashlib
import json
import re

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .config import DATA

STORAGE_FEATURES = ["battery_power_gw", "battery_charge_gw", "battery_discharge_gw",
                    "battery_start_energy_gwh", "battery_adjusted_buffer_gw"]


def fleet_power_mw(path):
    """Read the operational fleet's installed power rating, in MW, from MORA."""
    with path.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            rows = iter(book["Capacity by Resource Category"].values)
            header = next(row for row in rows if any(
                isinstance(value, str) and value.startswith("Operational Resources, MW")
                for value in row))
            label = next(i for i, value in enumerate(header) if isinstance(value, str)
                         and value.startswith("Operational Resources, MW"))
            power = next(i for i, value in enumerate(header) if isinstance(value, str)
                         and value.startswith("Installed Capacity Rating"))
            for row in rows:
                name = str(row[label]).strip().lower()
                if name.startswith("planned"):
                    break
                if re.fullmatch(r"energy storage(?:, (?:net discharge|available state of charge))?(?: \[\d+\])?", name):
                    mw = float(row[power])
                    if not np.isfinite(mw) or mw <= 0:
                        raise ValueError(f"Invalid battery power rating in {path.name}")
                    return mw
        finally:
            book.close()
    raise ValueError(f"Operational storage rating not found in {path.name}")


def battery_ledger(root=DATA / "raw/mora"):
    """Use the same publication and source-object checks as the planning buffer."""
    manifest = json.loads((root / "manifest.json").read_text())
    rows = []
    for report in manifest["reports"]:
        path = root / report["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["sha256"]:
            raise ValueError(f"MORA checksum mismatch: {path.name}")
        rows.append({
            "month": pd.Timestamp(report["report_month"]),
            "battery_available_at_utc": pd.Timestamp(report["available_at_utc"]).tz_convert("UTC"),
            "battery_power_mw": fleet_power_mw(path),
            "battery_source": path.name,
        })
    return pd.DataFrame(rows)


def attach_battery_power(frame, ledger):
    result = frame.copy()
    result["battery_power_mw"] = np.nan
    result["battery_available_at_utc"] = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns, UTC]")
    result["battery_source"] = ""
    issue = pd.to_datetime(result.issue_at_utc, utc=True)
    months = pd.to_datetime(result.delivery_date).dt.to_period("M").dt.to_timestamp()
    for report in ledger.sort_values(["battery_available_at_utc", "battery_source"]).itertuples():
        eligible = months.eq(report.month) & issue.ge(report.battery_available_at_utc)
        result.loc[eligible, "battery_power_mw"] = report.battery_power_mw
        result.loc[eligible, "battery_available_at_utc"] = report.battery_available_at_utc
        result.loc[eligible, "battery_source"] = report.battery_source
    return result


def schedule(signal, hours, power_mw, energy_mwh, efficiency=.9,
             charge_power_mw=None):
    """Schedule one afternoon/evening cycle using forecast net load or forecast prices.

    Choose the cheapest afternoon hours and the most valuable later evening hours.
    The battery starts empty and uses all stored energy by the end of the schedule.
    One-hour UTC intervals make MW and MWh numerically equal for an interval.
    """
    signal = np.asarray(signal, dtype=float)
    hours = np.asarray(hours)
    charge_power_mw = power_mw if charge_power_mw is None else charge_power_mw
    limits = [power_mw, energy_mwh, charge_power_mw, efficiency]
    if (signal.ndim != 1 or hours.shape != signal.shape or not np.isfinite(signal).all()
            or not np.isfinite(limits).all() or min(limits[:3]) < 0 or not 0 < efficiency <= 1):
        raise ValueError("Invalid storage schedule inputs")
    afternoon = sorted(np.flatnonzero((hours >= 12) & (hours < 17)), key=lambda i: signal[i])
    evening = sorted(np.flatnonzero(hours >= 17), key=lambda i: -signal[i])
    charge = np.zeros(len(signal))
    discharge = np.zeros(len(signal))
    remaining = min(energy_mwh, len(evening) * power_mw)
    for i in afternoon:
        for j in evening:
            if remaining <= 0 or signal[j] <= signal[i] / efficiency:
                break
            amount = min(remaining, (charge_power_mw - charge[i]) * efficiency,
                         power_mw - discharge[j])
            charge[i] += amount / efficiency
            discharge[j] += amount
            remaining -= amount
    end_energy = (charge * efficiency - discharge).cumsum()
    start_energy = np.r_[0., end_energy[:-1]] if len(signal) else end_energy
    return charge, discharge, start_energy


def attach_dispatch(frame, duration_hours):
    """Compute battery forecasts from each issue's full next-day net-load curve."""
    if not np.isfinite(duration_hours) or duration_hours <= 0:
        raise ValueError("Battery duration must be positive")
    result = frame.copy()
    result["battery_power_gw"] = result.battery_power_mw / 1000
    for column in STORAGE_FEATURES[1:]:
        result[column] = np.nan
    for _, day in result.groupby(["issue_at_utc", "delivery_date"], sort=False):
        if day.battery_power_mw.isna().any():
            continue
        day = day.sort_values("delivery_start_utc")
        delivery = pd.DatetimeIndex(pd.to_datetime(day.delivery_start_utc, utc=True))
        local = delivery.tz_convert("America/Chicago")
        start = pd.Timestamp(day.delivery_date.iloc[0]).tz_localize("America/Chicago")
        end = start + pd.DateOffset(days=1)
        expected = pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")
        issue = pd.Timestamp(day.issue_at_utc.iloc[0])
        if (not delivery.equals(expected) or issue >= delivery[0]
                or not pd.to_datetime(day.battery_available_at_utc, utc=True).le(issue).all()):
            raise ValueError("Dispatch requires a complete future day and an admitted fleet rating")
        if day.battery_power_mw.nunique() != 1:
            raise ValueError("Multiple battery fleet ratings within an issue curve")
        power = day.battery_power_mw.iloc[0]
        charge, discharge, energy = schedule(day.forecast_net_load_mw, local.hour, power,
                                             power * duration_hours)
        result.loc[day.index, STORAGE_FEATURES[1:]] = np.column_stack([
            charge / 1000, discharge / 1000, energy / 1000,
            day.supply_buffer_gw.to_numpy() + (discharge - charge) / 1000,
        ])
    return result
