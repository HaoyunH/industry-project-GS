"""Measure capability above ERCOT's original hourly reserve plan and test its value."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from .prospective import interval_map
from .rt15_fundamentals import listing
from .rt15_reserve_capability import BASE_CURRENT, attach, evaluate, publication_ledger
from .rt_grid_signals import read_payload
from .rt_dispatch import QUARTER

SERVICES = ("REGUP", "RRS", "ECRS", "NSPIN", "REGDN")
CAPABILITY_PLAN = {
    "regup_or_rrs_gw": ("REGUP", "RRS"), "regup_rrs_or_ecrs_gw": ("REGUP", "RRS", "ECRS"),
    "upward_combo_gw": ("REGUP", "RRS", "ECRS", "NSPIN"), "regdown_gw": ("REGDN",),
}
MARGINS = [name.replace("_gw", "_plan_margin_gw") for name in CAPABILITY_PLAN]
DELTAS = [name.replace("_plan_margin_", "_plan_margin_change_") for name in MARGINS]


def delivery_hours(raw, flag):
    keys = raw[["DeliveryDate", "HourEnding", flag]].drop_duplicates().copy()
    if not keys[flag].isin(["N", "Y"]).all():
        raise ValueError("Missing repeated-hour marker in ancillary report")
    dates = pd.to_datetime(keys.DeliveryDate, format="%m/%d/%Y")
    hour = keys.HourEnding.str.extract(r"^(\d{1,2}):00$", expand=False).astype(int)
    maps = {day: interval_map(day) for day in dates.unique()}
    keys["delivery_hour"] = [maps[day].get((he, repeat == "Y"), pd.NaT)
                             for day, he, repeat in zip(dates, hour, keys[flag])]
    if keys.delivery_hour.isna().any():
        raise ValueError("Unknown delivery hour in ancillary report")
    return raw.merge(keys, on=["DeliveryDate", "HourEnding", flag], validate="many_to_one")


def ledger(folder, curve=False):
    code, name, files = (24893, "listing.json", "raw") if curve else (12316, "plan_listing.json", "plan")
    dates = listing(code, folder / name).set_index("DocID").posted
    rows = []
    for path in sorted((folder / files).glob("*.zip")):
        blob = path.read_bytes()
        if curve:
            raw = delivery_hours(read_payload(blob), "RepeatedHourFlag")
            grouped = raw.groupby(["delivery_hour", "ASType"])
            ends = grouped.Quantity.max().unstack()[list(SERVICES)].add_prefix("curve_end_")
            low_price = raw.loc[raw.Price.le(100)].groupby(["delivery_hour", "ASType"]).Quantity.min().unstack()
            low_price = low_price.reindex(columns=["NSPIN"]).rename(columns={"NSPIN": "nspin_curve_below_100_mw"})
            result = ends.join(low_price)
        else:
            raw = delivery_hours(read_payload(blob), "DSTFlag")
            result = raw.pivot(index="delivery_hour", columns="AncillaryType",
                               values="Quantity")[list(SERVICES)].add_prefix("plan_")
        prefix = "curve" if curve else "plan"
        rows.append(result.reset_index().assign(
            **{f"{prefix}_posted_at": dates.loc[path.stem], f"{prefix}_doc_id": path.stem,
               f"{prefix}_sha256": hashlib.sha256(blob).hexdigest()}))
    return pd.concat(rows, ignore_index=True)


def align(frame, vintages, prefix):
    stamp = f"{prefix}_posted_at"
    vintages[stamp] = pd.to_datetime(vintages[stamp], utc=True).astype("datetime64[ns, UTC]")
    vintages.delivery_hour = vintages.delivery_hour.astype("datetime64[ns, UTC]")
    result = pd.merge_asof(frame.sort_values("issue_at_utc"), vintages.sort_values(stamp),
                           left_on="issue_at_utc", right_on=stamp, by="delivery_hour",
                           direction="backward", tolerance=pd.Timedelta(days=7))
    if not result[stamp].le(result.issue_at_utc).all():
        raise ValueError(f"Missing pre-issue {prefix} vintage")
    return result


def margin(frame):
    out = frame.sort_values("issue_at_utc").set_index("issue_at_utc", drop=False)
    for (capability, services), name in zip(CAPABILITY_PLAN.items(), MARGINS):
        out[name] = out[capability] - out[[f"plan_{typ}" for typ in services]].sum(axis=1, min_count=len(services)) / 1000
    lagged = out.reindex(out.index - QUARTER).set_axis(out.index)
    for level, difference in zip(MARGINS, DELTAS):
        out[difference] = out[level] - lagged[level]
    # Curve horizon and plan are identical for most services. Non-Spin can have
    # a much larger curve beyond its plan quantity. Keep that published extra visible.
    out["nspin_curve_extra_gw"] = (out.curve_end_NSPIN - out.plan_NSPIN) / 1000
    out["nspin_curve_below_100_gw"] = out.nspin_curve_below_100_mw / 1000
    return out.reset_index(drop=True)


def run(folder, panel, reserve_folder):
    data = attach(pd.read_parquet(panel), publication_ledger(reserve_folder))
    data["delivery_hour"] = data.issue_at_utc.dt.floor("h")
    data = align(align(data, ledger(folder), "plan"), ledger(folder, curve=True), "curve")
    data = margin(data)
    data.to_parquet(folder / "admitted_margins.parquet", index=False)
    variants = {"margins": BASE_CURRENT + MARGINS,
                "margins_and_changes": BASE_CURRENT + MARGINS + DELTAS,
                "margins_and_curve": BASE_CURRENT + MARGINS + DELTAS +
                ["nspin_curve_extra_gw", "nspin_curve_below_100_gw"]}
    evaluate(data, folder, variants, DELTAS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "panel", "reserve-folder"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
