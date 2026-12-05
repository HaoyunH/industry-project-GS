"""Measure original ERCOT listing visibility and first usable ZIP receipt."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests

from .http import session
from .outages import DOCUMENT
from .rt15_battery_shadow import sleep_until
from .rt15_fundamentals import LIST
from .rt_grid_signals import read_payload

REPORTS = {"dispatch": 12300, "outlook": 13073, "energy_adder": 13221}
SECONDS = (12, 20, 28, 36, 44, 52, 60)


def now():
    return pd.Timestamp.now(tz="UTC")


def query(client, feed, folder, issue, poll, seen):
    started = now()
    response = client.get(LIST, params={"reportTypeId": REPORTS[feed]}, timeout=7)
    response.raise_for_status()
    received = now()
    docs = response.json()["ListDocsByRptTypeRes"]["DocumentList"]
    recent = []
    for item in docs:
        doc = item["Document"]
        posted = pd.Timestamp(doc["PublishDate"]).tz_convert("UTC")
        if doc["FriendlyName"].endswith("_csv") and issue <= posted <= received:
            recent.append({"document_id": str(doc["DocID"]), "published": str(posted),
                           "name": doc["FriendlyName"]})
    snapshot = {"feed": feed, "issue_at_utc": str(issue), "poll": poll,
                "request_at": str(started), "listing_received_at": str(received),
                "listing_sha256": hashlib.sha256(response.content).hexdigest(),
                "http_date": response.headers.get("Date"), "http_age": response.headers.get("Age"),
                "new_quarter_documents": recent}
    # Persist visibility before the extra ZIP download can add latency.
    (folder/f"{feed}_{poll:02d}.json").write_text(json.dumps(snapshot, indent=2))
    for item in recent:
        doc = item["document_id"]
        if doc in seen:
            continue
        requested = now()
        original = client.get(DOCUMENT, params={"doclookupId": doc}, timeout=7)
        original.raise_for_status()
        loaded = now()
        table = read_payload(original.content)
        points = table.loc[table.SettlementPoint.isin(("HB_NORTH", "AMISTAD_ALL"))] if feed != "energy_adder" else table
        if points.empty:
            raise ValueError(f"Original {feed} file is missing the observed points")
        parsed = now()
        (folder/f"{feed}_{doc}.zip").write_bytes(original.content)
        entry = item | {"feed": feed, "issue_at_utc": str(issue), "listed_at": str(received),
                        "zip_requested_at": str(requested), "zip_received_at": str(loaded), "parsed_at": str(parsed),
                        "zip_sha256": hashlib.sha256(original.content).hexdigest(), "parsed_rows": len(points)}
        (folder/f"{feed}_{doc}_receipt.json").write_text(json.dumps(entry, indent=2))
        seen.add(doc)


def observe(folder, issue, feed):
    seen = set()
    with session() as client:
        for poll in SECONDS:
            target = issue+pd.Timedelta(seconds=poll)
            sleep_until(target)
            if now() > target+pd.Timedelta(seconds=5):
                continue
            try:
                query(client, feed, folder, issue, poll, seen)
            except (requests.RequestException, ValueError, KeyError) as exc:
                (folder/f"{feed}_{poll:02d}_error.txt").write_text(str(exc))
            if seen:
                break


def follow(output, issues):
    output.mkdir(parents=True, exist_ok=True)
    for issue in issues:
        if issue != issue.floor("15min"):
            raise ValueError("Only whole quarter boundaries can be monitored")
        folder = output/issue.strftime("%Y%m%dT%H%MZ")
        if folder.exists() or now() > issue+pd.Timedelta(seconds=max(SECONDS)):
            print(f"{issue} skipped or already observed", flush=True)
            continue
        folder.mkdir()
        with ThreadPoolExecutor(max_workers=len(REPORTS)) as pool:
            tasks = [pool.submit(observe, folder, issue, feed) for feed in REPORTS]
            for task in tasks:
                task.result()
        summarize(output)
        print(f"{issue}: recorded {len(list(folder.glob('*_receipt.json')))} raw receipts", flush=True)


def summarize(output):
    rows = []
    for path in sorted(output.glob("2*/*_receipt.json")):
        item = json.loads(path.read_text())
        raw = path.parent/f"{item['feed']}_{item['document_id']}.zip"
        if hashlib.sha256(raw.read_bytes()).hexdigest() != item["zip_sha256"]:
            raise ValueError("Original report has changed after receipt")
        names = ("published", "listed_at", "zip_requested_at", "zip_received_at", "parsed_at")
        published, listed, requested, received, parsed = (pd.Timestamp(item[name]) for name in names)
        if not published <= listed <= requested <= received <= parsed:
            raise ValueError("Report receipt timestamps are out of order")
        polls = []
        for snapshot_path in path.parent.glob(f"{item['feed']}_??.json"):
            snapshot = json.loads(snapshot_path.read_text())
            stamp = pd.Timestamp(snapshot["listing_received_at"])
            ids = {doc["document_id"] for doc in snapshot["new_quarter_documents"]}
            if stamp <= listed:
                polls.append((stamp, item["document_id"] in ids))
        first = min(stamp for stamp, found in polls if found)
        absent = max((stamp for stamp, found in polls if stamp < first and not found), default=pd.NaT)
        rows.append(item | {"first_listing_seen_at": first, "last_absent_poll_at": absent,
                            "publication_to_first_seen_seconds": (first-published).total_seconds(),
                            "publication_to_first_parse_seconds": (parsed-published).total_seconds(),
                            "quarter_to_first_parse_seconds": (parsed-pd.Timestamp(item["issue_at_utc"])).total_seconds()})
    pd.DataFrame(rows).to_csv(output/"observed_report_latency.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--issues", nargs="+")
    args = parser.parse_args()
    if args.issues:
        follow(args.output, [pd.Timestamp(value).tz_convert("UTC") for value in args.issues])
    else:
        summarize(args.output)
