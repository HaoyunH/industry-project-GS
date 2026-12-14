"""Expose the latest battery measurement only after the dashboard snapshot was seen."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = ["battery_charge_mw", "battery_discharge_mw", "battery_net_mw"]
RAMPS = [("battery_net_mw", minutes) for minutes in (5, 15, 60)] + [
    ("battery_charge_mw", 15), ("battery_discharge_mw", 15)]
DAY_AGO = "battery_net_24h_earlier_mw"


def snapshot(path):
    source = json.loads((path / "source.json").read_text())
    raw = (path / "dashboard.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("Battery dashboard checksum mismatch")
    payload = json.loads(raw)
    seen = pd.Timestamp(source["captured_at_utc"]).tz_convert("UTC")
    posted = pd.Timestamp(payload["lastUpdated"]).tz_convert("UTC")
    data = pd.DataFrame(payload.get("previousDay", {}).get("data", []) + payload["currentDay"]["data"])
    time = pd.to_datetime(data.timestamp, utc=True)
    if not time.equals(pd.to_datetime(data.epoch, unit="ms", utc=True)):
        raise ValueError("Dashboard timestamps disagree")
    charge = -pd.to_numeric(data.totalCharging)
    discharge = pd.to_numeric(data.totalDischarging)
    net = pd.to_numeric(data.netOutput)
    valid = ((time <= posted) & charge.ge(0) & discharge.ge(0)
             & np.isclose(discharge - charge, net, atol=.01, rtol=0))
    if posted > seen or not valid.any():
        raise ValueError("Invalid battery dashboard availability")
    df = pd.DataFrame({"battery_measurement_at": time, "battery_charge_mw": charge,
                       "battery_discharge_mw": discharge, "battery_net_mw": net})
    history = df.loc[valid].set_index("battery_measurement_at", verify_integrity=True).sort_index()
    latest = history.iloc[-1:]
    origin = latest.index[0]
    changes = {f"{field[:-3]}_change_{minutes}m_mw": latest.iloc[0][field] - history[field].get(
        origin - pd.Timedelta(minutes=minutes), np.nan) for field, minutes in RAMPS}
    day_ago = history.battery_net_mw.get(origin - pd.Timedelta(hours=24), np.nan)
    return latest.reset_index().assign(battery_seen_at=seen, battery_sha256=source["sha256"],
                                       **changes, **{DAY_AGO: day_ago})


def attach(issues, ledger, max_age=pd.Timedelta(minutes=15)):
    x = pd.DataFrame({"issue_at_utc": pd.to_datetime(issues, utc=True).astype("datetime64[ns, UTC]")})
    led = ledger.copy()
    for col in ("battery_seen_at", "battery_measurement_at"):
        led[col] = pd.to_datetime(led[col], utc=True).astype("datetime64[ns, UTC]")
    if led.battery_measurement_at.gt(led.battery_seen_at).any():
        raise ValueError("Battery observation after its capture")
    result = pd.merge_asof(x.sort_values("issue_at_utc"), led.sort_values("battery_seen_at"),
                           left_on="issue_at_utc", right_on="battery_seen_at", direction="backward")
    age = result.issue_at_utc - result.battery_measurement_at
    stale = age > max_age
    columns = LEVELS + [c for c in result if c == DAY_AGO or (c.endswith("m_mw") and c.startswith("battery_"))]
    result.loc[stale, columns] = np.nan
    result["battery_age_seconds"] = age.dt.total_seconds().where(~stale)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    ledger = pd.concat([snapshot(f.parent) for f in a.captures.glob("**/source.json")],
                       ignore_index=True)
    aligned = attach(pd.read_parquet(a.panel).issue_at_utc, ledger)
    ledger.to_csv(a.output / "battery_telemetry_capture.csv", index=False)
    aligned.to_csv(a.output / "battery_admission.csv", index=False)
    print(f"{aligned.battery_net_mw.notna().sum()} eligible battery rows across {len(aligned)} quarters")
