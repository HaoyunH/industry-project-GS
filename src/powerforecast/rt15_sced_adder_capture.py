"""Recover energy adders for the exact original SCED runs in a forecast replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
from pathlib import Path

import pandas as pd
import requests

from .rt15_fundamentals import download, listing
from .rt15_prior_quarter import dispatch_history
from .rt_dispatch import time_utc
from .rt_grid_signals import read_payload


def complete_dispatch(dispatch, listings, output):
    reports = pd.concat([listing(12300, path) for path in listings],
                        ignore_index=True).drop_duplicates("DocID")
    now = pd.Timestamp.now(tz="UTC")
    raw = output / "sced_supplement"
    cached = {path.stem for path in raw.glob("*.zip")}
    needed = reports.loc[
        reports.posted.between(dispatch.run.min(), dispatch.published.max())
        & ~reports.DocID.isin(dispatch.doc_id)
        & (pd.to_datetime(reports.ExpiredDate, utc=True).gt(now) | reports.DocID.isin(cached))
    ].sort_values("posted")
    if needed.empty:
        return dispatch
    raw.mkdir(parents=True, exist_ok=True)

    def decode(doc):
        blob = download(doc.DocID, raw)
        report = read_payload(blob)
        north, = report.loc[report.SettlementPoint.eq("HB_NORTH")].itertuples(index=False)
        run = time_utc(north.SCEDTimestamp, north.RepeatedHourFlag)
        if run > doc.posted:
            raise ValueError(f"SCED run after publication in {doc.DocID}")
        return {"run": run, "published": doc.posted, "ending": run, "lmp": north.LMP,
                "doc_id": doc.DocID, "sha256": hashlib.sha256(blob).hexdigest()}

    with ThreadPoolExecutor(max_workers=4) as pool:
        supplements = pd.DataFrame(pool.map(decode, needed.itertuples(index=False)))
    if supplements.run.isin(dispatch.run).any():
        raise ValueError("Supplement changes a previously recorded SCED run")
    supplements.to_csv(output / "supplemental_dispatch.csv", index=False)
    return pd.concat([dispatch, supplements], ignore_index=True).sort_values("run")


def collect(dispatch, sources, output):
    reports = pd.concat([listing(13221, source / "adders.json") for source in sources],
                        ignore_index=True).drop_duplicates("DocID").sort_values("posted")
    runs = set(dispatch.run)
    paths = [source / "adders" for source in sources]
    paths.append(output / "raw")
    paths[-1].mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    records = []
    for doc in reports.itertuples(index=False):
        _, date, clock, _ = doc.FriendlyName.rsplit("_", 3)
        when = datetime.strptime(date + clock, "%Y%m%d%H%M%S")
        run = pd.Timestamp(when.replace(tzinfo=datetime.fromisoformat(doc.PublishDate).tzinfo)).tz_convert("UTC")
        if run in runs:
            existing = next((folder / f"{doc.DocID}.zip" for folder in paths
                             if (folder / f"{doc.DocID}.zip").exists()), None)
            records.append((doc, run, existing))

    def decode(item):
        doc, expected, cached = item
        base = {"run": expected, "adder_posted": doc.posted, "adder_doc": doc.DocID}
        if cached is None and pd.Timestamp(doc.ExpiredDate) <= now:
            return base | {"status": "expired"}
        try:
            blob = cached.read_bytes() if cached else download(doc.DocID, paths[-1])
        except requests.RequestException as exc:
            return base | {"status": str(exc)}
        row = read_payload(blob).iloc[0]
        run = time_utc(row.SCEDTimestamp, row.RepeatedHourFlag)
        if run != expected or run > doc.posted:
            raise ValueError(f"SCED adder run disagrees with listing for {doc.DocID}")
        return base | {"adder": float(row.RTRDPA), "adder_sha256": hashlib.sha256(blob).hexdigest(),
                       "status": "available", "raw_path": str(cached or paths[-1] / f"{doc.DocID}.zip")}

    with ThreadPoolExecutor(max_workers=6) as pool:
        all_results = pd.DataFrame(pool.map(decode, records))
    all_results.to_csv(output / "availability.csv", index=False)
    result = all_results.loc[all_results.status.eq("available")].drop_duplicates("run")
    result.to_csv(output / "sced_adder_ledger.csv", index=False)
    print(f"Recovered {len(result)} of {len(runs)} dispatch runs from {len(records)} listing entries", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dispatch", "sources"):
        parser.add_argument("--" + arg, type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dispatch-listings", type=Path, nargs="+")
    args = parser.parse_args()
    dispatch = dispatch_history(args.dispatch)
    if args.dispatch_listings:
        dispatch = complete_dispatch(dispatch, args.dispatch_listings, args.output)
        dispatch.to_parquet(args.output / "dispatch_complete.parquet", index=False)
    collect(dispatch, args.sources, args.output)
