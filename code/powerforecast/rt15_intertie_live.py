"""Capture ERCOT's rolling intertie dashboard with local first-seen timestamps."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

from .http import session

SOURCE = "https://www.ercot.com/api/1/services/read/dashboards/dc-tie-flows.json"
FIELDS = {"dcE": "east", "dcL": "laredo", "dcN": "north", "dcR": "railroad"}


def decode(blob, observed_at):
    body = json.loads(blob)
    updated = pd.Timestamp(body["lastUpdated"]).tz_convert("UTC")
    raw = pd.DataFrame(body["data"])
    measured = pd.to_datetime(raw.updateTs, unit="s", utc=True)
    values = raw[list(FIELDS)].apply(pd.to_numeric, errors="coerce")
    if (updated > observed_at or measured.empty or not measured.is_monotonic_increasing
            or measured.duplicated().any() or measured.max() > updated or raw.updateTs.isna().any()
            or not np.isfinite(values.to_numpy()).all()):
        raise ValueError("Invalid dashboard clock or flow measurements")
    # The dashboard uses negative for imports. Store positive imports consistently.
    return updated, (-values.rename(columns=FIELDS)).set_index(pd.DatetimeIndex(measured, name="measured_at_utc"))


def capture(root, client):
    response = client.get(SOURCE, timeout=15)
    response.raise_for_status()
    observed = pd.Timestamp.now(tz="UTC")
    updated, readings = decode(response.content, observed)
    return save_snapshot(root, SOURCE, response.content, observed, updated, len(readings))


def save_snapshot(root, source, blob, observed, updated, rows):
    folder = root / "captures" / observed.strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "dashboard.json").write_bytes(blob)
    meta = {"source": source, "observed_at_utc": observed.isoformat(), "updated_at_utc": updated.isoformat(),
            "sha256": hashlib.sha256(blob).hexdigest(), "rows": rows}
    pending = folder / "source.partial"
    pending.write_text(json.dumps(meta, indent=2) + "\n")
    pending.replace(folder / "source.json")
    return folder


def features(root, issues, receipt_minutes=0):
    snapshots = []
    delay = pd.Timedelta(minutes=receipt_minutes)
    if delay < pd.Timedelta(0):
        raise ValueError("Receipt delay must be nonnegative")
    for stamp in sorted((root / "captures").glob("*/source.json")):
        meta = json.loads(stamp.read_text())
        observed = pd.Timestamp(meta["observed_at_utc"])
        blob = stamp.with_name("dashboard.json").read_bytes()
        if meta["source"] != SOURCE or hashlib.sha256(blob).hexdigest() != meta["sha256"]:
            raise ValueError(f"Unexpected intertie capture contents for {stamp}")
        updated, readings = decode(blob, observed)
        if updated != pd.Timestamp(meta["updated_at_utc"]):
            raise ValueError(f"Changed intertie timestamp for {stamp}")
        snapshots.append((observed, updated, meta["sha256"], readings))
    rows = []
    for issue in pd.to_datetime(issues, utc=True):
        row = {"issue_at_utc": issue}
        eligible = [snapshot for snapshot in snapshots if snapshot[0] + delay <= issue]
        if eligible:
            observed, updated, checksum, readings = max(eligible, key=lambda snapshot: snapshot[0])
            measured = readings.index[-1]
            if measured >= issue - pd.Timedelta(minutes=15):
                latest = readings.iloc[-1]
                row.update({"observed_at_utc": observed, "updated_at_utc": updated,
                            "measured_at_utc": measured, "sha256": checksum,
                            "net_import_mw": latest.sum(), **latest.add_suffix("_import_mw").to_dict()})
                for minutes in (5, 15):
                    prior = measured - pd.Timedelta(minutes=minutes)
                    if prior in readings.index:
                        changes = latest - readings.loc[prior]
                        row[f"net_import_change_{minutes}min_mw"] = changes.sum()
                        row[f"north_import_change_{minutes}min_mw"] = changes.north
        rows.append(row)
    return pd.DataFrame(rows)


def record(root, through, capture_snapshot=capture):
    with session() as client:
        next_capture = pd.Timestamp.now(tz="UTC")
        while next_capture <= through:
            delay = (next_capture - pd.Timestamp.now(tz="UTC")).total_seconds()
            if delay > 0:
                time.sleep(delay)
            try:
                print(capture_snapshot(root, client), flush=True)
            except (requests.RequestException, OSError, ValueError) as error:
                print(f"{next_capture.isoformat()} capture failed: {error}", flush=True)
            now = pd.Timestamp.now(tz="UTC")
            next_capture = (now + pd.Timedelta(seconds=15)).floor("5min") + pd.Timedelta(minutes=4, seconds=45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--through")
    mode.add_argument("--cutoffs", nargs="+")
    parser.add_argument("--receipt-minutes", type=int, default=0)
    args = parser.parse_args()
    if args.through:
        record(args.output, pd.Timestamp(args.through).tz_convert("UTC"))
    else:
        features(args.output, args.cutoffs, args.receipt_minutes).to_csv(
            args.output / f"inputs_delay_{args.receipt_minutes}min.csv", index=False)
