"""Capture ERCOT's duration-adjusted storage capacity available to dispatch."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from .rt15_intertie_live import record, save_snapshot

SOURCE = "https://www.ercot.com/api/1/services/read/dashboards/ancillary-service-capacity-monitor.json"
GROUPS = {
    "systemAvailableCapacityGroup": {
        "esrCapWEoIncreaseBp": "esr_with_offer_increase_mw",
        "esrCapWEoDecreaseBp": "esr_with_offer_decrease_mw",
        "esrCapWoEoIncreaseBp": "esr_without_offer_increase_mw",
        "esrCapWoEoDecreaseBp": "esr_without_offer_decrease_mw",
        "capIncreaseGenBp": "generation_5min_increase_mw",
    },
    "ercotContingencyReserveCapabilityGroup": {"ecrsCapEsr": "esr_ecrs_capability_mw"},
    "ercotContingencyReserveAwardsGroup": {"ecrsAwdEsr": "esr_ecrs_award_mw"},
    "nonSpinReserveCapabilityGroup": {"nsrCapEsr": "esr_nonspin_capability_mw"},
    "ercotWidePhysicalResponsiveCapabilityGroup": {"prc": "system_responsive_capability_mw"},
}


def decode(blob, observed):
    payload = json.loads(blob)
    updated = pd.Timestamp(payload["lastUpdated"]).tz_convert("UTC")
    timestamp = pd.Timestamp(int(payload["epoch"]), unit="s", tz="UTC")
    if updated != timestamp or updated > observed:
        raise ValueError("Invalid ERCOT capacity monitor time")
    values = {}
    for group, columns in GROUPS.items():
        entries = payload["data"][group]
        rows = entries[1:]
        if entries[0] != ["key", "value"] or len(dict(rows)) != len(rows):
            raise ValueError(f"Invalid ERCOT monitor readings in {group}")
        raw = dict(rows)
        for name, feature in columns.items():
            values[feature] = float(raw[name])
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Invalid capacity measurement")
    return updated, values


def capture(root, client):
    response = client.get(SOURCE, timeout=15)
    response.raise_for_status()
    observed = pd.Timestamp.now(tz="UTC")
    updated, values = decode(response.content, observed)
    return save_snapshot(root, SOURCE, response.content, observed, updated, len(values))


def ledger(root):
    rows = []
    for stamp in sorted((root / "captures").glob("*/source.json")):
        meta = json.loads(stamp.read_text())
        observed = pd.Timestamp(meta["observed_at_utc"])
        blob = stamp.with_name("dashboard.json").read_bytes()
        if meta["source"] != SOURCE or hashlib.sha256(blob).hexdigest() != meta["sha256"]:
            raise ValueError(f"Unexpected capacity capture at {stamp}")
        updated, values = decode(blob, observed)
        if updated != pd.Timestamp(meta["updated_at_utc"]):
            raise ValueError(f"Changed capacity capture time at {stamp}")
        rows.append({"observed_at_utc": observed, "updated_at_utc": updated, "sha256": meta["sha256"], **values})
    if not rows:
        raise ValueError("No captured battery capacity observations")
    return pd.DataFrame(rows).sort_values("observed_at_utc", ignore_index=True)


def align(observations, issues, receipt_minutes=0):
    delay = pd.Timedelta(minutes=receipt_minutes)
    if delay < pd.Timedelta(0):
        raise ValueError("Receipt delay must be nonnegative")
    rows = []
    for issue in pd.to_datetime(issues, utc=True):
        row = {"issue_at_utc": issue}
        known = observations.loc[observations.observed_at_utc.le(issue - delay)
                                 & observations.updated_at_utc.ge(issue - pd.Timedelta(minutes=15))]
        if not known.empty:
            latest = known.iloc[-1]
            row.update(latest.to_dict())
            prior_cutoff = issue - pd.Timedelta(minutes=15)
            prior = observations.loc[observations.observed_at_utc.le(prior_cutoff - delay)
                                     & observations.updated_at_utc.ge(prior_cutoff - pd.Timedelta(minutes=15))]
            if not prior.empty:
                previous = prior.iloc[-1]
                row["esr_with_offer_increase_change_15min_mw"] = (
                    latest.esr_with_offer_increase_mw - previous.esr_with_offer_increase_mw
                )
                row["previous_observed_at_utc"] = previous.observed_at_utc
                row["previous_sha256"] = previous.sha256
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--through")
    mode.add_argument("--cutoffs", nargs="+")
    parser.add_argument("--receipt-minutes", type=int, default=0)
    args = parser.parse_args()
    if args.through:
        record(args.output, pd.Timestamp(args.through).tz_convert("UTC"), capture)
    else:
        captures = ledger(args.output)
        captures.to_csv(args.output / "ledger.csv", index=False)
        align(captures, args.cutoffs, args.receipt_minutes).to_csv(
            args.output / f"inputs_delay_{args.receipt_minutes}min.csv", index=False,
        )
