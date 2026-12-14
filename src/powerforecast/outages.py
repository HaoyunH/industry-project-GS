"""Read original ERCOT outage reports and align schedules to issue times."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .http import session
from .prospective import interval_map

LISTING = "https://www.ercot.com/misapp/servlets/IceDocListJsonWS?reportTypeId=13103"
DOCUMENT = "https://www.ercot.com/misdownload/servlets/mirDownload"
CATEGORIES = {"resource": "TotalResourceMWZone", "renewable": "TotalIRRMWZone",
              "new_equipment": "TotalNewEquipResourceMWZone"}
ZONES = ("South", "North", "West", "Houston")


def normalize(payload, published, document_id):
    published = pd.Timestamp(published).tz_convert("UTC")
    with ZipFile(io.BytesIO(payload)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError("Expected one outage CSV")
        raw = pd.read_csv(io.BytesIO(archive.read(names[0])))
    result = pd.DataFrame(index=raw.index)
    dates = pd.to_datetime(raw.Date, format="%m/%d/%Y")
    hour = pd.to_numeric(raw.HourEnding)
    if not hour.isin(range(1, 25)).all():
        raise ValueError("Unexpected ERCOT hour ending")
    mappings = {day: interval_map(day) for day in dates.unique()}
    # The source CSV supplies no repeated-hour flag. Exclude both copies of
    # an ambiguous fall-back hour rather than guessing by row order.
    result["delivery_start_utc"] = pd.to_datetime([
        pd.NaT if (int(he), True) in mappings[day] else mappings[day].get((int(he), False), pd.NaT)
        for day, he in zip(dates, hour)
    ], utc=True)
    for category, prefix in CATEGORIES.items():
        columns = [prefix + zone for zone in ZONES]
        values = raw[columns].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(values.to_numpy()).all() or (values < 0).any().any():
            raise ValueError("Invalid outage MW")
        for zone, column in zip(ZONES, columns):
            result[f"outage_{category}_{zone.lower()}_mw"] = values[column]
        result[f"outage_{category}_mw"] = values.sum(axis=1)
    result = result.dropna(subset=["delivery_start_utc"])
    if result.delivery_start_utc.duplicated().any():
        raise ValueError("Duplicate nonambiguous outage delivery hour")
    return result.assign(outage_published_at_utc=published, outage_document_id=str(document_id))


def attach_outages(frame, ledger):
    left = frame.copy()
    left["delivery_start_utc"] = pd.to_datetime(left.delivery_start_utc, utc=True).astype("datetime64[ns, UTC]")
    left["issue_at_utc"] = pd.to_datetime(left.issue_at_utc, utc=True).astype("datetime64[ns, UTC]")
    right = ledger.copy()
    for column in ("delivery_start_utc", "outage_published_at_utc"):
        right[column] = pd.to_datetime(right[column], utc=True).astype("datetime64[ns, UTC]")
    if right.duplicated(["delivery_start_utc", "outage_published_at_utc"]).any():
        raise ValueError("Ambiguous outage report vintage")
    return pd.merge_asof(
        left.sort_values("issue_at_utc"), right.sort_values("outage_published_at_utc"),
        left_on="issue_at_utc", right_on="outage_published_at_utc",
        by="delivery_start_utc", direction="backward", tolerance=pd.Timedelta(hours=3),
    ).sort_values(["issue_at_utc", "delivery_start_utc"]).reset_index(drop=True)


def collect(start, end, output):
    output.mkdir(parents=True, exist_ok=True)
    client = session()
    response = client.get(LISTING, timeout=30)
    response.raise_for_status()
    docs = response.json()["ListDocsByRptTypeRes"]["DocumentList"]
    csv_docs = sorted(
        (row["Document"] for row in docs if row["Document"]["FriendlyName"].endswith("_csv")),
        key=lambda doc: (pd.Timestamp(doc["PublishDate"]), doc["DocID"]),
    )
    reports, days, frames = {}, [], []
    for date in pd.date_range(start, end):
        issue = (date - pd.Timedelta(days=1) + pd.Timedelta(hours=9)).tz_localize("America/Chicago")
        eligible = [d for d in csv_docs if issue - pd.Timedelta(hours=3) <= pd.Timestamp(d["PublishDate"]) <= issue]
        if not eligible:
            days.append({"delivery_date": str(date.date()), "matched_hours": 0})
            continue
        doc = eligible[-1]
        key = doc["DocID"]
        if key not in reports:
            blob = client.get(DOCUMENT, params={"doclookupId": key}, timeout=35)
            blob.raise_for_status()
            frames.append(normalize(blob.content, doc["PublishDate"], key))
            (output / f"{key}.zip").write_bytes(blob.content)
            reports[key] = {"published_at": doc["PublishDate"], "url": blob.url,
                            "sha256": hashlib.sha256(blob.content).hexdigest(),
                            "captured_at": pd.Timestamp.now(tz="UTC").isoformat()}
        expected = pd.DataFrame({"delivery_start_utc": list(interval_map(date).values()),
                                 "issue_at_utc": issue})
        matched = attach_outages(expected, pd.concat(frames, ignore_index=True))
        days.append({"delivery_date": str(date.date()),
                     "matched_hours": int(matched.outage_resource_mw.notna().sum()),
                     "document_id": key, "published_at": doc["PublishDate"]})
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(output / "outage_vintages.parquet", index=False)
    (output / "outage_coverage.json").write_text(json.dumps({
        "listing": LISTING, "reports": reports, "delivery_days": days,
        "timing": "Historical reconstruction from MIS publication stamps. Retrieval occurs later.",
        "interpretation": "Scheduler totals include outages and derates. Categories are separate. "
                          "Do not subtract them from a buffer already reduced for typical thermal outages.",
    }, indent=2) + "\n")
    return days


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start")
    parser.add_argument("end")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.start, args.end, args.output), indent=2))
