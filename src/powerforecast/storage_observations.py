"""Capture actual previous-day ERCOT battery telemetry with a first-seen timestamp."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .http import session

SOURCE = "https://www.ercot.com/api/1/services/read/dashboards/energy-storage-resources.json"


def previous_day(payload, captured_at):
    captured_at = pd.Timestamp(captured_at).tz_convert("UTC")
    updated = pd.Timestamp(payload["lastUpdated"]).tz_convert("UTC")
    day = payload["previousDay"]
    frame = pd.DataFrame(day["data"])
    timestamp = pd.to_datetime(frame.timestamp, utc=True)
    if not timestamp.equals(pd.to_datetime(frame.epoch, unit="ms", utc=True)):
        raise ValueError("Dashboard time fields disagree")
    local = timestamp.dt.tz_convert("America/Chicago")
    date = pd.Timestamp(day["dayDate"]).tz_convert("America/Chicago").normalize()
    grid = pd.date_range(date, date + pd.DateOffset(days=1), freq="5min", inclusive="left")
    if not pd.DatetimeIndex(local).equals(grid) or updated > captured_at:
        raise ValueError("Incomplete prior day or invalid dashboard timestamp")
    charge = pd.to_numeric(frame.totalCharging)
    discharge = pd.to_numeric(frame.totalDischarging)
    net = pd.to_numeric(frame.netOutput)
    if (not np.isfinite(np.column_stack([charge, discharge, net])).all()
            or (charge > 0).any() or (discharge < 0).any()
            or not np.allclose(charge + discharge, net, rtol=0, atol=.01)):
        raise ValueError("Unexpected battery telemetry signs or balance")
    return pd.DataFrame({
        "dashboard_timestamp_utc": timestamp,
        "capture_available_at_utc": captured_at,
        "charging_mw": -charge,
        "discharging_mw": discharge,
        "net_injection_mw": net,
    })


def capture(output):
    response = session().get(SOURCE, timeout=30)
    response.raise_for_status()
    observed = pd.Timestamp.now(tz="UTC")
    payload = response.json()
    previous = previous_day(payload, observed)
    date = previous.dashboard_timestamp_utc.iloc[0].tz_convert("America/Chicago").date()
    folder = output / str(date) / observed.strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "dashboard.json").write_bytes(response.content)
    previous.to_csv(folder / "previous_day.csv", index=False)
    (folder / "source.json").write_text(json.dumps({
        "source": SOURCE, "captured_at_utc": observed.isoformat(),
        "dashboard_last_updated": payload["lastUpdated"], "delivery_date_central": str(date),
        "sha256": hashlib.sha256(response.content).hexdigest(),
        "rows": len(previous),
        "availability": "First seen in this capture. Does not certify older revisions.",
        "signs": "Positive charging is consumption; positive discharging is injection.",
    }, indent=2) + "\n")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(capture(parser.parse_args().output))
