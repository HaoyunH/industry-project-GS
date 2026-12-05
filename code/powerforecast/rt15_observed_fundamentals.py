"""Collect actual demand and wind from the most recent public pre-issue reports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import pandas as pd

from .rt15_fundamentals import download, listing
from .rt_dispatch import time_utc
from .rt_grid_signals import read_payload

PRODUCTS = {"actual_load": 12340, "actual_wind": 13071}


def ending_time(date, label, flag):
    if label.strip() == "24:00":
        return time_utc(str(pd.Timestamp(date) + pd.Timedelta(days=1)), flag)
    return time_utc(f"{date} {label}", flag)


def observation(product, blob, doc):
    frame = read_payload(blob)
    posted = doc["posted"]
    if product == "actual_load":
        times = [ending_time(date, hour, flag)
                 for date, hour, flag in zip(frame.DeliveryDate, frame.TimeEnding, frame.DSTFlag)]
        values = frame.Demand
    else:
        times = [time_utc(t, flag) for t, flag in zip(frame.INTERVAL_ENDING, frame.DSTFlag)]
        values = frame.SYSTEM_WIDE_GEN
    data = pd.Series(pd.to_numeric(values).to_numpy(), index=pd.DatetimeIndex(times)).sort_index()
    data = data.loc[data.index <= posted]
    if data.empty or not data.index.is_unique:
        raise ValueError("Expected actual measurements with unique ends no later than publication")
    end = data.index[-1]
    difference = data.iloc[-1] - data.get(end - pd.Timedelta(minutes=15), float("nan"))
    return {"posted": posted, f"{product}_end": end, f"{product}_gw": data.iloc[-1] / 1000,
            f"{product}_change_gw": difference / 1000, f"{product}_doc_id": doc["DocID"],
            f"{product}_sha256": hashlib.sha256(blob).hexdigest()}


def collect(data, cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame({"issue_at_utc": pd.to_datetime(data, utc=True).astype("datetime64[ns, UTC]")})
    for product, report in PRODUCTS.items():
        docs = listing(report, cache / f"{product}.json")
        issues = pd.DatetimeIndex(result.issue_at_utc)
        nearest = pd.DatetimeIndex(docs.posted).searchsorted(issues, side="right") - 1
        if nearest.min() < 0:
            raise ValueError(f"Missing initial publication for {product}")
        candidates = docs.iloc[sorted(set(nearest))].to_dict("records")
        raw = cache / product
        raw.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=5) as executor:
            rows = list(executor.map(
                lambda doc: observation(product, download(doc["DocID"], raw), doc), candidates))
        led = pd.DataFrame(rows).rename(columns={"posted": f"{product}_posted"})
        posted = f"{product}_posted"
        led[posted] = led[posted].astype("datetime64[ns, UTC]")
        result = pd.merge_asof(result.sort_values("issue_at_utc"), led.sort_values(posted),
                               left_on="issue_at_utc", right_on=posted, direction="backward",
                               tolerance=pd.Timedelta(minutes=75))
        print(product, len(candidates), result[f"{product}_gw"].notna().sum(), flush=True)
    result.to_parquet(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("panel", "cache", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    collect(pd.read_parquet(args.panel).issue_at_utc, args.cache, args.output)
