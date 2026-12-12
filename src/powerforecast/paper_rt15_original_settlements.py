"""Import all settlement points from original ERCOT quarter-hour reports with source timestamps."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .rt15_data import INTERVAL, normalize
from .rt_grid_signals import read_payload

DELIVERY = ["DeliveryDate", "DeliveryHour", "DeliveryInterval", "DSTFlag"]
POINT = ["SettlementPointName", "SettlementPointType"]
PRICE = "SettlementPointPrice"
KEY = ["delivery_start_utc", "point", "type"]


def releases(path):
    ledger = pd.read_csv(path, dtype={"document_id": str, "file": str})
    if (ledger.document_id.isna().any() or ledger.document_id.duplicated().any()
            or not ledger.sha256.str.fullmatch(r"[0-9a-f]{64}").fillna(False).all()):
        raise ValueError("Missing or repeated report IDs and source checksums")
    observed = ledger.published_at_utc.map(pd.Timestamp)
    if not all(pd.notna(timestamp) and timestamp.tzinfo is not None for timestamp in observed):
        raise ValueError("Original publication times must include UTC offsets")
    ledger["published_at_utc"] = pd.to_datetime(observed, utc=True)
    if "file" not in ledger:
        ledger["file"] = ledger.document_id + ".zip"
    return ledger.sort_values(["published_at_utc", "document_id"])


def import_report(row, root, points):
    path = root / row.file
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Report path is outside the raw archive: {path}")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != row.sha256:
        raise ValueError(f"Price report checksum changed: {path}")
    names = read_payload(blob)
    stamps = names[DELIVERY].drop_duplicates()
    if len(stamps) != 1:
        raise ValueError(f"Report covers more than one quarter or has no delivery timestamp: {path}")
    quarter = normalize(stamps.assign(price=0).itertuples(index=False, name=None)).delivery_start_utc.iloc[0]
    if row.published_at_utc < quarter + INTERVAL:
        raise ValueError(f"Report publication precedes end of settlement quarter: {path}")
    if points:
        names = names.loc[names.SettlementPointName.isin(points)]
    table = names[POINT + [PRICE]].rename(columns={POINT[0]: "point", POINT[1]: "type", PRICE: "price"})
    if (table[["point", "type"]].isna().any().any() or table.duplicated(["point", "type"]).any()
            or not np.isfinite(table.price).all()):
        raise ValueError(f"Missing, duplicate or invalid price keys in {path}")
    return table.assign(delivery_start_utc=quarter, published_at_utc=row.published_at_utc,
                        document_id=row.document_id, source_sha256=row.sha256)


def run(manifest, root, output, points, start=None, end=None):
    output.mkdir(parents=True, exist_ok=True)
    ledger = releases(manifest)
    if start is not None:
        ledger = ledger.loc[ledger.published_at_utc.ge(start + INTERVAL)]
    if start is not None and end is not None and end <= start:
        raise ValueError("End of delivery scope must be after the start")
    if ledger.empty:
        raise ValueError("The manifest contains no eligible publication times")
    with ThreadPoolExecutor(max_workers=6) as pool:
        table = pd.concat(pool.map(lambda row: import_report(row, root, points), ledger.itertuples(index=False)),
                          ignore_index=True)
    if start is not None:
        table = table.loc[table.delivery_start_utc.ge(start)]
    if end is not None:
        table = table.loc[table.delivery_start_utc.lt(end)]
    if table.empty:
        raise ValueError("No original prices in the requested delivery scope")
    # Conflicting prices posted at the same time have no observable first version.
    conflict = table.groupby([*KEY, "published_at_utc"]).price.nunique()
    if conflict.gt(1).any():
        raise ValueError("Conflicting same-time publications in the settlement archive")
    table = table.sort_values([*KEY, "published_at_utc", "document_id"])
    first = table.drop_duplicates(KEY)
    first.to_parquet(output / "first_retained_prices.parquet", index=False)
    table.to_parquet(output / "all_publications.parquet", index=False)
    series = first.groupby(["point", "type"]).price.agg(["size", "mean", "std", "max"]).reset_index()
    series["has_paper_peak"] = series["max"].round(2).eq(5040.40)
    series.to_csv(output / "point_statistics.csv", index=False)
    first.loc[first.price.round(2).eq(5040.40)].to_csv(output / "paper_peak_candidates.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "raw", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--points", nargs="+")
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    start = pd.Timestamp(args.start).tz_convert("UTC") if args.start else None
    end = pd.Timestamp(args.end).tz_convert("UTC") if args.end else None
    run(args.manifest, args.raw, args.output, args.points, start, end)
