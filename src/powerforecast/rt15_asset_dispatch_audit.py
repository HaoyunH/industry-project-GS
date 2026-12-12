"""Compare ERCOT battery base-point instructions with telemetry and meter coverage."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .rt_dispatch import QUARTER, TZ

RUN = "SCED Time Stamp"
RESOURCE = "Resource Name"
REPEAT = "Repeated Hour Flag"
BASE = "Base Point"
TELEMETRY = "Telemetered Net Output"
KEY = ["issue_at_utc", RESOURCE]


def integrate(telemetry):
    runs = telemetry["run_at_utc"].drop_duplicates().sort_values()
    durations = pd.DataFrame({"run_at_utc": runs.to_numpy()})
    durations.run_at_utc = pd.to_datetime(durations.run_at_utc, utc=True)
    durations["end"] = durations.run_at_utc.shift(-1)
    end = (durations.run_at_utc.iloc[-1].tz_convert(TZ).normalize()+pd.DateOffset(days=1)).tz_convert("UTC")
    durations.loc[durations.index[-1], "end"] = end
    durations = durations.loc[durations.end-durations.run_at_utc <= pd.Timedelta(minutes=8)]
    timed = telemetry.merge(durations, on="run_at_utc", validate="many_to_one").dropna(subset=[BASE, TELEMETRY])
    pieces = []
    for offset in (0, 1):
        quarter = timed.run_at_utc.dt.floor("15min")+offset*QUARTER
        start = pd.concat([quarter, timed.run_at_utc], axis=1).max(axis=1)
        end = pd.concat([quarter+QUARTER, timed.end], axis=1).min(axis=1)
        hours = (end-start).dt.total_seconds().clip(lower=0)/3600.
        pieces.append(timed.assign(issue_at_utc=quarter, duration_hours=hours,
                                   base_point_mwh=timed[BASE]*hours, telemetry_mwh=timed[TELEMETRY]*hours))
    paired = pd.concat(pieces).loc[lambda data: data.duration_hours.gt(0)]
    result = paired.groupby(KEY, as_index=False)[["duration_hours", "base_point_mwh", "telemetry_mwh"]].sum()
    return result.loc[np.isclose(result.duration_hours, .25)]


def extract(path, published):
    with ZipFile(path) as arc:
        esr, = [name for name in arc.namelist() if "ESR_Data_in_SCED" in name]
        meter, = [name for name in arc.namelist() if "SMNE_GEN_RES" in name]
        dispatch = pd.read_csv(arc.open(esr), usecols=[RUN, REPEAT, RESOURCE, BASE, TELEMETRY])
        settled = pd.read_csv(arc.open(meter), usecols=["Interval Time", "Resource Code", "Interval Value"])
    if not dispatch[REPEAT].isin(["N", "Y"]).all():
        raise ValueError("Unrecognized SCED repeated-hour markers")
    dispatch["run_at_utc"] = (pd.to_datetime(dispatch[RUN], format="%m/%d/%Y %H:%M:%S")
                              .dt.tz_localize(TZ, ambiguous=dispatch[REPEAT].eq("N").to_numpy()).dt.tz_convert("UTC"))
    if dispatch.duplicated([RESOURCE, "run_at_utc"]).any() or dispatch.run_at_utc.ge(published).any():
        raise ValueError("Invalid delayed disclosure clocks or repeated resource run")
    meters = settled.rename(columns={"Resource Code": RESOURCE, "Interval Value": "metered_mwh"})
    meters = meters.loc[meters[RESOURCE].isin(dispatch[RESOURCE].unique())].copy()
    meters["issue_at_utc"] = (pd.to_datetime(meters["Interval Time"], format="%m/%d/%Y %H:%M:%S")
                               .dt.tz_localize(TZ).dt.tz_convert("UTC").dt.floor("15min"))
    audit = integrate(dispatch).merge(meters[[*KEY, "metered_mwh"]], on=KEY, how="left", validate="one_to_one")
    return audit.assign(disclosure_published_at_utc=published, document_id=path.stem)


def run(listing, sources, policy, output):
    entries = json.loads(listing.read_text())["ListDocsByRptTypeRes"]["DocumentList"]
    documents = {item["Document"]["DocID"]: item["Document"] for item in entries}
    sources_seen, extracted = [], []
    for path in sources:
        metadata = documents[path.stem]
        published = pd.Timestamp(metadata["PublishDate"]).tz_convert("UTC")
        if path.stat().st_size != int(metadata["ContentSize"]):
            raise ValueError(f"Unexpected original download size for {path.name}")
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        extracted.append(extract(path, published))
        sources_seen.append({"document_id": path.stem, "reported_publication": published, "sha256": digest})
    battery = pd.concat(extracted, ignore_index=True)
    if battery.duplicated(KEY).any():
        raise ValueError("Overlapping resource quarters across original archives")
    rows = pd.read_parquet(policy).reset_index().query(
        "delay_minutes == 1 and cost_per_mwh == 2 and model == 'older_settlement' and policy == 'da_informed'")
    rows = rows[["issue_at_utc", "charge_mwh", "discharge_mwh", "forecast", "settlement"]]
    audit = battery.merge(rows, on="issue_at_utc", validate="many_to_one", how="inner")
    if not audit.disclosure_published_at_utc.gt(audit.issue_at_utc).all():
        raise ValueError("Delayed disclosure was treated as available at the policy cutoff")
    audit["base_point_minus_meter_mwh"] = audit.base_point_mwh-audit.metered_mwh
    audit["telemetry_minus_meter_mwh"] = audit.telemetry_mwh-audit.metered_mwh
    audit["base_point_minus_telemetry_mwh"] = audit.base_point_mwh-audit.telemetry_mwh
    audit["date"] = audit.issue_at_utc.dt.tz_convert(TZ).dt.date
    aggregate = []
    for date, data in audit.groupby("date"):
        matched = data.dropna(subset=["metered_mwh"])
        active = data.loc[data.base_point_mwh.abs().ge(.25)]
        aggregate.append({"operating_date": date, "available_policy_quarters": data.issue_at_utc.nunique(),
                          "resources_with_basepoints": data[RESOURCE].nunique(),
                          "resources_with_meter_matches": matched[RESOURCE].nunique(),
                          "resource_quarters": len(data), "meter_matches": len(matched),
                          "base_point_mae_mwh": matched.base_point_minus_meter_mwh.abs().mean(),
                          "telemetry_mae_mwh": matched.telemetry_minus_meter_mwh.abs().mean(),
                          "base_point_vs_telemetry_mae_mwh": data.base_point_minus_telemetry_mwh.abs().mean(),
                          "active_basepoint_quarters": len(active),
                          "base_point_telemetry_same_sign": np.sign(active.base_point_mwh).eq(
                              np.sign(active.telemetry_mwh)).mean()})
    if not aggregate:
        raise ValueError("The public disclosures and saved policy did not overlap")
    audit["policy_action"] = np.select([audit.charge_mwh.gt(0), audit.discharge_mwh.gt(0)],
                                       ["charge", "discharge"], default="hold")
    audit["telemetry_action"] = np.select([audit.telemetry_mwh.le(-.25), audit.telemetry_mwh.ge(.25)],
                                         ["charge", "discharge"], default="hold")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sources_seen).to_csv(output/"sources.csv", index=False)
    pd.DataFrame(aggregate).to_csv(output/"summary.csv", index=False)
    audit.groupby(["date", "policy_action", "telemetry_action"]).size().rename("resource_quarters").to_csv(
        output/"policy_vs_observed_direction.csv")
    audit.to_parquet(output/"resource_quarter_audit.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("listing", "policy", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    run(**vars(parser.parse_args()))
