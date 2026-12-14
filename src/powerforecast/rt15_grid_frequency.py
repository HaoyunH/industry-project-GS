"""Record cutoff-safe ERCOT frequency, reserve deployments and inertia observations."""
import argparse
from html import unescape
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import requests

from .rt15_geography_shadow import sha
from .rt15_intertie_live import record, save_snapshot

FREQUENCY = "https://www.ercot.com/api/1/services/read/dashboards/ancillary-services.json"
CONDITIONS = "https://www.ercot.com/content/cdr/html/real_time_system_conditions.html"
TZ = "America/Chicago"
COLUMNS = {"Actual System Demand": "demand_mw", "Average Net Load": "net_load_mw",
           "Total System Capacity (not including Ancillary Services)": "capacity_mw",
           "Total Wind Output": "wind_mw", "Total PVGR Output": "solar_mw",
           "Current System Inertia": "inertia_mw_seconds", "Current Frequency": "conditions_frequency_hz"}


def frequency(blob, seen):
    data = json.loads(blob)
    updated = pd.Timestamp(data["lastUpdated"]).tz_convert("UTC")
    hz = pd.DataFrame(data["data"])
    millisecond = pd.to_datetime(hz.interval, unit="ms", utc=True)
    if not millisecond.equals(pd.to_datetime(hz.timestamp, utc=True)):
        raise ValueError("Dashboard frequency epoch disagrees with timestamp")
    service = pd.DataFrame(data["ascapmon"])
    service_stamp = pd.to_datetime(service.interval, unit="ms", utc=True)
    if not service_stamp.dt.tz_convert(TZ).dt.tz_localize(None).equals(pd.to_datetime(service.timestamp)):
        raise ValueError("Ancillary deployment epoch disagrees with timestamp")
    if any(index.empty or index.duplicated().any() or not index.is_monotonic_increasing
           or index.max() > seen for index in (millisecond, service_stamp)) or updated > seen:
        raise ValueError("Invalid frequency snapshot clock")
    columns = ["deployedRegUp", "deployedRegDown", "undeployedRegUp", "undeployedRegDown", "rrs", "ecrs", "nsrs"]
    values = service[columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy()).all() or not hz.currentFrequency.between(55, 65).all():
        raise ValueError("Invalid public frequency or reserve data")
    return updated, hz.currentFrequency.set_axis(millisecond), values.set_axis(service_stamp)


def conditions(blob, seen):
    html = blob.decode("utf-8")
    report = re.search(r"Last Updated:\s*([^<]+)", html)
    if not report:
        raise ValueError("Missing real-time system conditions timestamp")
    local = pd.to_datetime(report.group(1).strip(), format="%b %d, %Y %H:%M:%S")
    options = [local.tz_localize(TZ, ambiguous=dst).tz_convert("UTC") for dst in (True, False)]
    possible = [value for value in options if value <= seen]
    if not possible:
        raise ValueError("System conditions occurred after local receipt")
    pairs = re.findall(r"<td[^>]*>([^<]+)</td>\s*<td[^>]*>([^<]+)</td>", html)
    values = {COLUMNS[key]: float(value.replace(",", "")) for label, value in pairs
              if (key := unescape(label).strip()) in COLUMNS}
    if len(values) != len(COLUMNS) or not np.isfinite(list(values.values())).all():
        raise ValueError("Missing expected ERCOT operating data")
    return max(possible), values


def capture(root, client):
    for group, source, parse in (("frequency", FREQUENCY, frequency), ("conditions", CONDITIONS, conditions)):
        try:
            response = client.get(source, timeout=12)
            response.raise_for_status()
            received = pd.Timestamp.now(tz="UTC")
            parsed = parse(response.content, received)
            save_snapshot(root/group, source, response.content, received, parsed[0], len(parsed[1]))
        except (OSError, ValueError, KeyError, requests.RequestException) as exc:
            print(f"{group} unavailable: {exc}", flush=True)
    return root


def snapshots(root, group, source, parse):
    for file in sorted((root/group/"captures").glob("*/source.json")):
        meta = json.loads(file.read_text())
        data = file.with_name("dashboard.json").read_bytes()
        if meta["source"] != source or sha(data) != meta["sha256"]:
            raise ValueError(f"Changed original ERCOT snapshot {file}")
        seen = pd.Timestamp(meta["observed_at_utc"])
        parsed = parse(data, seen)
        if parsed[0] != pd.Timestamp(meta["updated_at_utc"]):
            raise ValueError(f"Changed ERCOT timestamp {file}")
        yield seen, meta["sha256"], parsed


def summarize(root, issues, receipt_minutes):
    if receipt_minutes < 0:
        raise ValueError("Receipt delay must be nonnegative")
    series = list(snapshots(root, "frequency", FREQUENCY, frequency))
    state = list(snapshots(root, "conditions", CONDITIONS, conditions))
    result = []
    for issue in pd.to_datetime(issues, utc=True):
        row = {"issue_at_utc": issue}
        limit = issue-pd.Timedelta(minutes=receipt_minutes)
        allowed = [entry for entry in series if entry[0] <= limit]
        if allowed:
            enc, digest, (updated, hz, services) = allowed[-1]
            if hz.index[-1] >= limit-pd.Timedelta(minutes=6):
                row.update(frequency_received_utc=enc, frequency_last_sample_utc=hz.index[-1],
                           frequency_sha256=digest, frequency_hz=hz.iloc[-1])
                for minutes in (5, 15):
                    block = hz.loc[hz.index > limit-pd.Timedelta(minutes=minutes)]
                    row[f"frequency_count_{minutes}min"] = len(block)
                    if len(block) >= minutes*3:
                        row[f"frequency_min_{minutes}min_hz"] = block.min()
                        row[f"frequency_max_abs_deviation_{minutes}min_hz"] = block.sub(60).abs().max()
                        row[f"frequency_std_{minutes}min_hz"] = block.std(ddof=0)
            if services.index[-1] >= limit-pd.Timedelta(minutes=6):
                row.update(services_last_sample_utc=services.index[-1], services_received_utc=enc,
                           services_sha256=digest, **services.iloc[-1].to_dict())
        allowed = [entry for entry in state if entry[0] <= limit and entry[2][0] >= limit-pd.Timedelta(minutes=6)]
        if allowed:
            received, digest, (updated, measures) = allowed[-1]
            row.update(conditions_received_utc=received, conditions_updated_utc=updated,
                       conditions_sha256=digest, **measures)
        result.append(row)
    return pd.DataFrame(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--through")
    mode.add_argument("--cutoffs", nargs="+")
    p.add_argument("--receipt-minutes", type=int, default=0)
    args = p.parse_args()
    if args.through:
        record(args.output, pd.Timestamp(args.through).tz_convert("UTC"), capture)
    else:
        summary = summarize(args.output, args.cutoffs, args.receipt_minutes)
        summary.to_csv(args.output/f"inputs_delay_{args.receipt_minutes}min.csv", index=False)
