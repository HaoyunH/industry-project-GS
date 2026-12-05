"""Published hourly physical forecasts aligned to quarter-hour issue timestamps."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .http import session
from .outages import DOCUMENT
from .prospective import interval_map
from .rt_grid_signals import read_payload

LIST = "https://www.ercot.com/misapp/servlets/IceDocListJsonWS"
PRODUCTS = {"load": (14837, "DeliveryDate", "HourEnding", "SystemTotal"),
            "wind": (13028, "DELIVERY_DATE", "HOUR_ENDING", "STWPF_SYSTEM_WIDE"),
            "solar": (13483, "DELIVERY_DATE", "HOUR_ENDING", "STPPF_SYSTEM_WIDE"),
            "adequacy": (12315, "DeliveryDate", "HourEnding", "AvailCapReserve")}


def listing(report, path=None):
    if path is not None and path.exists():
        payload = json.loads(path.read_text())
    else:
        with session() as client:
            response = client.get(LIST, params={"reportTypeId": report}, timeout=12)
            response.raise_for_status()
            payload = response.json()
    docs = pd.DataFrame([item["Document"] for item in payload["ListDocsByRptTypeRes"]["DocumentList"]
                         if item["Document"]["FriendlyName"].endswith("_csv")])
    if docs.empty:
        return pd.DataFrame(columns=["DocID", "posted"])
    docs["posted"] = pd.to_datetime(docs.PublishDate, utc=True)
    return docs.sort_values("posted")


def download(doc_id, folder=None):
    path = None if folder is None else folder / f"{doc_id}.zip"
    if path is not None and path.exists():
        return path.read_bytes()
    attempts = 3 if folder is not None else 1
    for attempt in range(attempts):
        try:
            with session() as client:
                response = client.get(DOCUMENT, params={"doclookupId": doc_id}, timeout=12)
                response.raise_for_status()
                blob = response.content
            break
        except requests.RequestException:
            if attempt == attempts - 1:
                raise
    if path is not None:
        path.write_bytes(blob)
    return blob


def normalize(product, blob, doc, extra_columns=None):
    _, dates, hours, value = PRODUCTS[product]
    raw = read_payload(blob)
    if product == "load":
        raw = raw.loc[raw.InUseFlag.eq("Y")]
    day = pd.to_datetime(raw[dates], format="%m/%d/%Y")
    he = raw[hours].astype(str).str.extract(r"^(\d{1,2})(?::00)?$", expand=False).astype(int)
    flag = raw["RepeatedHourFlag" if product == "adequacy" else "DSTFlag"]
    if not (flag.isin(["Y", "N"]) & he.between(1, 24)).all():
        raise ValueError(f"Unrecognized hour in {product}")
    maps = {date: interval_map(date) for date in day.unique()}
    times = pd.to_datetime([maps[d].get((h, p == "Y"), pd.NaT)
                            for d, h, p in zip(day, he, flag)], utc=True)
    posted = doc["posted"]
    panel = pd.DataFrame({"delivery_hour": times, "posted": posted, "doc_id": doc["DocID"],
                          "sha256": hashlib.sha256(blob).hexdigest(),
                          "value": pd.to_numeric(raw[value]).to_numpy()})
    for name, column in (extra_columns or {}).items():
        panel[name] = pd.to_numeric(raw[column], errors="coerce").to_numpy()
    # Retain same-hour and future forecasts. Actual generation columns in
    # renewable reports are deliberately unread.
    panel = panel.loc[panel.delivery_hour.ge(posted.floor("h")) & np.isfinite(panel.value)]
    if panel.delivery_hour.duplicated().any():
        raise ValueError(f"Multiple in-use values for one forecast hour in {product}")
    return panel


def align(frame, records, product, *, max_age=pd.Timedelta(hours=3)):
    x = frame.copy()
    x["delivery_hour"] = x.issue_at_utc.dt.floor("h")
    x["issue_at_utc"] = x.issue_at_utc.astype("datetime64[ns, UTC]")
    right = records.rename(columns={"posted": f"{product}_posted_at",
                                    "doc_id": f"{product}_doc_id",
                                    "sha256": f"{product}_sha256", "value": f"{product}_mw"})
    name = f"{product}_posted_at"
    right[name] = right[name].astype("datetime64[ns, UTC]")
    right["delivery_hour"] = right.delivery_hour.astype(x.delivery_hour.dtype)
    result = pd.merge_asof(x.sort_values("issue_at_utc"), right.sort_values(name),
                           left_on="issue_at_utc", right_on=name, by="delivery_hour",
                           direction="backward", tolerance=max_age)
    return result.drop(columns="delivery_hour")


def collect(cache, issue, output):
    output.mkdir(parents=True, exist_ok=True)
    physical = pd.DataFrame({"issue_at_utc": pd.to_datetime(issue, utc=True)})
    lower, upper = physical.issue_at_utc.min(), physical.issue_at_utc.max()
    for name, (report, *_) in PRODUCTS.items():
        docs = listing(report, cache / (f"{name}_forecast.json" if name != "adequacy" else "adequacy.json"))
        selected = docs.loc[docs.posted.ge(lower - pd.Timedelta(hours=3)) & docs.posted.le(upper)]
        path = cache / f"{name}_fundamentals"
        path.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            frames = list(pool.map(lambda doc: normalize(name, download(doc["DocID"], path), doc),
                                   selected.to_dict("records")))
        records = pd.concat(frames, ignore_index=True)
        hours = physical.issue_at_utc.dt.floor("h").unique()
        records = records.loc[records.delivery_hour.isin(hours)]
        records.to_parquet(output / f"{name}_vintages.parquet", index=False)
        physical = align(physical, records, name)
        print(name, len(selected), "documents, coverage", physical[f"{name}_mw"].notna().sum(), flush=True)
    physical.to_parquet(output / "admitted_inputs.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--quarter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.cache, pd.read_parquet(args.quarter).issue_at_utc, args.output)
