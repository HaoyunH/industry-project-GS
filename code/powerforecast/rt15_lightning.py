"""Audit GOES-East lightning observations available before selected North Hub issues."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import hashlib
from io import BytesIO
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from .http import session
from .rt15_hrrr_weather import REGIONS

BUCKET = "https://noaa-goes19.s3.amazonaws.com/"
FILENAME = re.compile(r"_s(\d{14})_e(\d{14})_c(\d{14})\.nc$")


def file_times(key):
    match = FILENAME.search(key)
    if match is None:
        raise ValueError(f"Unexpected GOES archive object {key}")
    stamps = match.groups()
    return [pd.to_datetime(stamp[:-1], format="%Y%j%H%M%S", utc=True)
            + pd.Timedelta(milliseconds=int(stamp[-1]) * 100) for stamp in stamps]


def hour_objects(hour):
    with session() as client:
        response = client.get(BUCKET, params={"list-type": 2, "prefix": f"GLM-L2-LCFA/{hour:%Y/%j/%H}/"},
                              timeout=20)
        response.raise_for_status()
    root = ElementTree.fromstring(response.content)
    if root.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete GOES archive listing")
    for item in root.findall("{*}Contents"):
        key = item.findtext("{*}Key")
        started, ended, created = file_times(key)
        posted = pd.Timestamp(item.findtext("{*}LastModified"))
        if started < ended <= created <= posted:
            yield {"key": key, "start": started, "end": ended, "created": created, "posted": posted}


def summarize(record):
    import h5py

    with session() as client:
        response = client.get(BUCKET + record["key"], timeout=20)
        response.raise_for_status()
    if pd.Timestamp(parsedate_to_datetime(response.headers["Last-Modified"])) != record["posted"]:
        raise ValueError(f"GOES archive timestamp changed for {record['key']}")
    with h5py.File(BytesIO(response.content)) as file:
        for name, field in {"start": "time_coverage_start", "end": "time_coverage_end"}.items():
            if pd.Timestamp(file.attrs[field].decode()) != record[name]:
                raise ValueError(f"Unexpected observation time in {record['key']}")
        lat = file["flash_lat"][:]
        lon = file["flash_lon"][:]
        good = file["flash_quality_flag"][:] == 0
    return record | {"sha256": hashlib.sha256(response.content).hexdigest()} | {
        region: np.count_nonzero(good & (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east))
        for region, (south, north, west, east) in REGIONS.items()
    }


def run(cutoffs, output, workers):
    issues = pd.DatetimeIndex(pd.to_datetime(cutoffs, utc=True)).unique().sort_values()
    hours = set()
    for issue in issues:
        hours.update(pd.date_range((issue - pd.Timedelta(minutes=35)).floor("h"), issue.floor("h"), freq="h"))
    records = pd.DataFrame(record for hour in sorted(hours) for record in hour_objects(hour))
    windows = {}
    for issue in issues:
        deadline = issue - pd.Timedelta(minutes=5)
        first = deadline - pd.Timedelta(minutes=30)
        eligible = records.loc[records.start.ge(first) & records.posted.le(deadline), "key"]
        if eligible.empty:
            raise ValueError(f"No lightning records available for {issue}")
        windows[issue] = eligible
    chosen = pd.Index(pd.concat(windows.values())).unique()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ledger = pd.DataFrame(pool.map(summarize, records.loc[records.key.isin(chosen)].to_dict("records")))
    if ledger.empty or ledger.duplicated("start").any():
        raise ValueError("No unique GOES archive objects for the selected windows")
    output.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(output / "object_ledger.csv", index=False)
    rows = []
    for issue, keys in windows.items():
        sample = ledger.loc[ledger.key.isin(keys)]
        coverage_seconds = (sample.end - sample.start).dt.total_seconds().sum()
        for region in REGIONS:
            rows.append({"issue_at_utc": issue, "region": region, "observed_seconds": coverage_seconds,
                         "first_observation_utc": sample.start.min(), "last_observation_utc": sample.end.max(),
                         "last_publication_utc": sample.posted.max(), "observed_flashes": sample[region].sum()})
    pd.DataFrame(rows).to_csv(output / "lightning_at_cutoffs.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoffs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.cutoffs, args.output, args.workers)
