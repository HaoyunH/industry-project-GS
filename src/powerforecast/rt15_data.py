"""Normalize historic and original-publication ERCOT North Hub quarter-hour prices."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .config import DATA
from .http import session
from .outages import DOCUMENT
from .prospective import interval_map

LISTING = "https://www.ercot.com/misapp/servlets/IceDocListJsonWS?reportTypeId=12301"
INTERVAL = pd.Timedelta("15min")


def normalize(rows):
    result = []
    maps = {}
    for date, hour_ending, quarter, repeated, price in rows:
        day = pd.Timestamp(date).normalize()
        if day not in maps:
            maps[day] = interval_map(day)
        if repeated not in ["Y", "N"] or int(quarter) not in range(1, 5):
            raise ValueError("Invalid quarter hour or repeated-hour flag")
        hour_start = maps[day][(int(hour_ending), repeated == "Y")]
        result.append((hour_start + (int(quarter) - 1) * INTERVAL, float(price)))
    frame = pd.DataFrame(result, columns=["delivery_start_utc", "price"])
    if frame.empty or frame.delivery_start_utc.duplicated().any() or not np.isfinite(frame.price).all():
        raise ValueError("Missing, duplicate or invalid North Hub price")
    return frame.sort_values("delivery_start_utc", ignore_index=True)


def historical(year, output):
    root = DATA / "raw/context"
    source = root / f"RTMLZHBSPP_{year}.zip"
    manifest = json.loads((root / "manifest.json").read_text())
    record = next(row for row in manifest if row["file"] == source.name)
    if hashlib.sha256(source.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Archive checksum mismatch: {source}")
    read_annual_prices(source).to_parquet(output / f"prices_{year}.parquet", index=False)


def read_annual_prices(source, point_name="HB_NORTH"):
    rows = []
    with ZipFile(source) as archive:
        member, = [n for n in archive.namelist() if n.endswith(".xlsx")]
        book = load_workbook(BytesIO(archive.read(member)), read_only=True, data_only=True)
        try:
            for sheet in book.worksheets:
                sheet.reset_dimensions()
                cells = sheet.values
                header = next(cells)
                point = header.index("Settlement Point Name" if "Settlement Point Name" in header else "Settlement Point")
                fields = [header.index(name) for name in ["Delivery Date", "Delivery Hour",
                          "Delivery Interval", "Repeated Hour Flag", "Settlement Point Price"]]
                for row in cells:
                    if row[point] == point_name:
                        rows.append(tuple(row[i] for i in fields))
        finally:
            book.close()
    return normalize(rows)


def collect(start, end, output, *, as_of=None):
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "raw"
    cache.mkdir(exist_ok=True)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is None:
        start = start.tz_localize("America/Chicago")
    if end.tzinfo is None:
        end = end.tz_localize("America/Chicago")
    raw = session().get(LISTING, timeout=30)
    raw.raise_for_status()
    documents = raw.json()["ListDocsByRptTypeRes"]["DocumentList"]
    documents = [row["Document"] for row in documents
                 if row["Document"]["FriendlyName"].endswith("_csv")]
    documents = [d for d in documents if start <= pd.Timestamp(d["PublishDate"]) < end + INTERVAL]
    if as_of is not None:
        documents = [d for d in documents if pd.Timestamp(d["PublishDate"]) <= as_of]
    if not documents:
        raise ValueError("No retained interval reports for this capture window")

    def fetch(doc):
        path = cache / f"{doc['DocID']}.zip"
        if not path.exists():
            response = session().get(DOCUMENT, params={"doclookupId": doc["DocID"]}, timeout=30)
            response.raise_for_status()
            path.write_bytes(response.content)
        content = path.read_bytes()
        with ZipFile(BytesIO(content)) as archive:
            name, = [n for n in archive.namelist() if n.endswith(".csv")]
            records = csv.DictReader(StringIO(archive.read(name).decode("utf-8-sig")))
            rows = [tuple(row[c] for c in ["DeliveryDate", "DeliveryHour", "DeliveryInterval",
                     "DSTFlag", "SettlementPointPrice"]) for row in records
                    if row["SettlementPointName"] == "HB_NORTH"]
        row, = normalize(rows).to_dict("records")
        stamp = pd.Timestamp(doc["PublishDate"]).tz_convert("UTC")
        if stamp < row["delivery_start_utc"] + INTERVAL:
            raise ValueError("Settlement report published before interval end")
        return row | {"published_at_utc": stamp, "document_id": doc["DocID"],
                      "sha256": hashlib.sha256(content).hexdigest()}

    with ThreadPoolExecutor(max_workers=8) as pool:
        data = pd.DataFrame(pool.map(fetch, documents))
    data.sort_values(["delivery_start_utc", "published_at_utc"]).to_csv(
        output / "original_publications.csv", index=False)
    print(f"Captured {len(data)} North Hub documents", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int)
    parser.add_argument("--capture", nargs=2, metavar=("START", "END"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.year is not None:
        historical(args.year, args.output)
    else:
        collect(*args.capture, args.output)
