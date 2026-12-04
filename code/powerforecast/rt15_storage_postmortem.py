"""Aggregate delayed ERCOT ESR disclosures for event diagnosis only."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .rt15_data import normalize
from .rt_dispatch import time_utc

FIELDS = ["SCED Time Stamp", "Repeated Hour Flag", "Resource Name", "Resource Type",
          "Telemetered Resource Status", "Telemetered Net Output", "Base Point",
          "State of Charge", "Minimum SOC", "Maximum SOC", "HDL"]


def aggregate(path, published):
    with ZipFile(path) as archive:
        member, = [name for name in archive.namelist() if "ESR_Data_in_SCED" in name]
        with archive.open(member) as stream:
            data = pd.read_csv(stream, usecols=FIELDS, low_memory=False)
    data = data.loc[data["Resource Type"].eq("ESR")].copy()
    keys = ["SCED Time Stamp", "Repeated Hour Flag"]
    if data.duplicated(keys + ["Resource Name"]).any():
        raise ValueError("Duplicate storage resource in SCED disclosure")
    if not data["Repeated Hour Flag"].isin(["Y", "N"]).all():
        raise ValueError("Unknown repeated-hour value")
    power = pd.to_numeric(data["Telemetered Net Output"], errors="coerce")
    soc, minimum, maximum, hdl = [pd.to_numeric(data[col], errors="coerce")
                                  for col in ("State of Charge", "Minimum SOC", "Maximum SOC", "HDL")]
    valid = soc.notna() & minimum.notna() & maximum.gt(minimum)
    usable = (soc.clip(lower=minimum, upper=maximum)-minimum).where(valid)
    # Measure incremental upward room relative to current injection, capped by
    # simple energy and dispatch limit estimates. Stopping charge can contribute.
    # This proxy omits reserve obligations, ramp limits and location.
    deliverable = np.minimum(hdl.clip(lower=0), 4 * usable)
    room = (deliverable-power).clip(lower=0).where(valid & hdl.notna() & power.notna())
    data = data.assign(net_mw=power, charging_mw=-power.clip(upper=0), discharging_mw=power.clip(lower=0),
                       energy_above_min_mwh=usable, soc_range_mwh=(maximum-minimum).where(valid),
                       upward_15m_proxy_mw=room, soc_covered=valid.astype(int))
    cols = ["net_mw", "charging_mw", "discharging_mw", "energy_above_min_mwh",
            "soc_range_mwh", "upward_15m_proxy_mw", "soc_covered"]
    grouped = data.groupby(keys, sort=True)
    outcome = grouped[cols].sum(min_count=1)
    outcome["resources"] = grouped.size()
    outcome = outcome.reset_index()
    outcome["measurement_at_utc"] = pd.to_datetime(
        [time_utc(t, f) for t, f in outcome[keys].itertuples(index=False, name=None)], utc=True)
    if outcome.measurement_at_utc.ge(published).any():
        raise ValueError("Expected delayed disclosure to be published after event")
    outcome["soc_above_min_fraction"] = outcome.energy_above_min_mwh / outcome.soc_range_mwh
    return outcome.drop(columns=keys).assign(
        disclosure_published_at_utc=published, source_file=path.name,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()).sort_values("measurement_at_utc")


def event_audit(prices, events, telemetry, margin=pd.Timedelta(hours=1)):
    records, summaries = [], []
    for event in events.itertuples(index=False):
        first, last = event.first, event.last
        panel = prices.loc[prices.delivery_start_utc.between(first-margin, last+margin)].copy()
        panel["delivery_start_utc"] = panel.delivery_start_utc.astype("datetime64[ns, UTC]")
        panel = pd.merge_asof(panel.sort_values("delivery_start_utc"),
                              telemetry.sort_values("measurement_at_utc"),
                              left_on="delivery_start_utc", right_on="measurement_at_utc",
                              direction="backward", tolerance=pd.Timedelta(minutes=10))
        panel["event_start_utc"] = first
        panel["available_at_forecast_issue"] = (
            panel.disclosure_published_at_utc <= panel.delivery_start_utc)
        if panel.available_at_forecast_issue.any():
            raise ValueError("Unexpected original publication in a delayed disclosure audit")
        records.append(panel)
        peak = panel.loc[panel.price.idxmax()]
        under = panel.loc[panel.delivery_start_utc.gt(peak.delivery_start_utc) & panel.price.le(200)]
        for phase, row in [("one_hour_before", panel.iloc[0]),
                           ("onset", panel.loc[panel.delivery_start_utc.eq(first)].iloc[0]),
                           ("peak", peak), ("after_peak_below_200", under.iloc[0] if len(under) else None)]:
            if row is not None:
                summaries.append(row.to_dict() | {"phase": phase})
    return pd.concat(records, ignore_index=True), pd.DataFrame(summaries)


def compare_hubs(path, dates):
    """Read historical settled prices around the events for geographic diagnosis."""
    points = ("HB_NORTH", "HB_SOUTH", "HB_WEST", "HB_HOUSTON")
    records = {point: [] for point in points}
    with ZipFile(path) as source:
        member, = [name for name in source.namelist() if name.endswith(".xlsx")]
        book = load_workbook(BytesIO(source.read(member)), read_only=True, data_only=True)
        try:
            for month in sorted({day.strftime("%b") for day in dates}):
                sheet = book[month]
                sheet.reset_dimensions()
                rows = sheet.values
                columns = next(rows)
                point_col = columns.index("Settlement Point Name" if "Settlement Point Name" in columns
                                          else "Settlement Point")
                positions = [columns.index(c) for c in ("Delivery Date", "Delivery Hour",
                                                         "Delivery Interval", "Repeated Hour Flag",
                                                         "Settlement Point Price")]
                date_col = positions[0]
                wanted = {d.strftime("%m/%d/%Y") for d in dates if d.strftime("%b") == month}
                for row in rows:
                    point = row[point_col]
                    if point in records and row[date_col] in wanted:
                        records[point].append(tuple(row[pos] for pos in positions))
        finally:
            book.close()
    result = pd.concat([normalize(rows).set_index("delivery_start_utc").price.rename(point)
                        for point, rows in records.items()], axis=1)
    if result.isna().any().any():
        raise ValueError("Unmatched annual archive settlement hours across hubs")
    result["four_hub_range"] = result.max(axis=1) - result.min(axis=1)
    return result.reset_index()


def run(folder, prices_path, events_path):
    listing = json.loads((folder / "listing.json").read_text())["ListDocsByRptTypeRes"]["DocumentList"]
    docs = {item["Document"]["PublishDate"][:10]: item["Document"] for item in listing}
    revisions = []
    for path in sorted(folder.glob("????-??-??.zip")):
        release_day = (pd.Timestamp(path.stem) + pd.Timedelta(days=60)).strftime("%Y-%m-%d")
        doc = docs[release_day]
        result = aggregate(path, pd.Timestamp(doc["PublishDate"]).tz_convert("UTC"))
        if not result.measurement_at_utc.dt.tz_convert("America/Chicago").dt.strftime("%Y-%m-%d").eq(path.stem).all():
            raise ValueError("Download did not cover the expected operating day")
        revisions.append(result.assign(disclosure_document_id=doc["DocID"]))
    telemetry = pd.concat(revisions, ignore_index=True)
    telemetry.measurement_at_utc = telemetry.measurement_at_utc.astype("datetime64[ns, UTC]")
    telemetry.to_parquet(folder / "decoded_fleet.parquet", index=False)
    events = pd.read_csv(events_path, parse_dates=["first", "last"])
    wanted = ["2026-01-27T23:45:00Z", "2026-09-16T21:00:00Z"]
    events = events.loc[events["first"].isin(pd.to_datetime(wanted, utc=True))]
    bounds, selected = event_audit(pd.read_parquet(prices_path), events, telemetry)
    bounds.to_csv(folder / "event_intervals.csv", index=False)
    selected.to_csv(folder / "event_phases.csv", index=False)
    annual_zip = prices_path.with_name("RTMLZHBSPP_2026.zip")
    if annual_zip.exists():
        operating_days = set(bounds.delivery_start_utc.dt.tz_convert("America/Chicago").dt.date)
        hub = compare_hubs(annual_zip, operating_days)
        cols = ["phase", "event_start_utc", "delivery_start_utc"]
        selected[cols].merge(hub, on="delivery_start_utc", validate="one_to_one").to_csv(
            folder / "event_hub_spreads.csv", index=False)
    print(selected[["event_start_utc", "phase", "price", "net_mw", "energy_above_min_mwh",
                    "soc_above_min_fraction", "upward_15m_proxy_mw", "soc_covered", "resources"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "prices-path", "events-path"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
