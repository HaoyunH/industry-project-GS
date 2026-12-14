"""Collect original-release metadata from a public mirror of ERCOT reports."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from .http import session
from .paper_rt15_historical_hubs import event_cohorts
from .rt_dispatch import QUARTER, TZ

BASE = "https://api.dryos.ai/v1/datasets"
START = pd.Timestamp("2026-08-30T00:00Z")
DEVELOPMENT = pd.Timestamp("2026-11-12T02:30Z")
FEEDS = {"outlook": "ercot-indicative-lmp", "dispatch": "ercot-realtime-lmp",
         "settlement": "ercot-rt-spp", "adders": "ercot-rt-price-adders"}


def windows(hubs):
    source = event_cohorts(hubs.HB_NORTH)
    source = source.loc[source.event_start.ge(START)]
    for first, group in source.groupby("event_start"):
        final, = group.loc[group.phase.eq("first_sub_200"), "quarter"]
        yield first, first - 2*QUARTER, final + 3*QUARTER, first == DEVELOPMENT


def evening_windows(start, end):
    for date in pd.date_range(start, end, inclusive="left"):
        issue = (date + pd.Timedelta(hours=18)).tz_localize(TZ).tz_convert("UTC")
        # Include prior dispatch and all delivery times needed for 30-minute onset warnings.
        yield issue, issue-2*QUARTER, issue+pd.Timedelta(hours=5), False


def fetch(hub_archive, folder, *, nodes=("HB_NORTH",), feeds=tuple(FEEDS), evenings=None):
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = []
    requested = evening_windows(*evenings) if evenings else windows(pd.read_parquet(hub_archive))
    with session() as client:
        adapter = client.get_adapter(BASE)
        retry = adapter.max_retries
        adapter.max_retries = retry.new(status_forcelist=set(retry.status_forcelist)-{429},
                                        respect_retry_after_header=False)
        api_key = os.environ.get("DRYOS_API_KEY")
        if api_key:
            client.headers["Authorization"] = f"Bearer {api_key}"
        for event, start, end, development in requested:
            stamp = event.strftime("%Y%m%dT%H%MZ")
            for kind in feeds:
                feed = FEEDS[kind]
                locations = (None,) if kind == "adders" else nodes
                for node in locations:
                    path = raw / f"{stamp}_{kind}_{node or 'system'}.json"
                    params = {"start": start.isoformat(), "end": end.isoformat(), "limit": 5000,
                              "vintages": "all"}
                    if node:
                        params["node"] = node
                    url = f"{BASE}/{feed}/query"
                    if path.exists():
                        content = path.read_bytes()
                    else:
                        response = client.get(url, params=params, timeout=45)
                        if response.status_code == 429:
                            pd.DataFrame(manifest).to_csv(folder / "source_manifest.csv", index=False)
                            print(f"Public archive quota reached at {stamp}; kept prior responses.", flush=True)
                            return
                        response.raise_for_status()
                        content = response.content
                    payload = json.loads(content)
                    rows = payload["rows"]
                    if (payload["dataset"] != feed or payload["count"] != len(rows)
                            or len(rows) >= params["limit"]):
                        raise ValueError(f"Wrong or truncated archive response for {event} {kind} {node}")
                    if not path.exists():
                        path.write_bytes(content)
                    manifest.append({"event": event, "start": start, "end": end, "development": development,
                                     "kind": kind, "node": node, "source": url, "file": str(path.relative_to(folder)),
                                     "count": len(rows), "sha256": hashlib.sha256(content).hexdigest()})
            print(f"Archived {event}", flush=True)
    pd.DataFrame(manifest).to_csv(folder / "source_manifest.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-archive", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--nodes", nargs="+", default=["HB_NORTH"])
    parser.add_argument("--feeds", nargs="+", choices=FEEDS, default=list(FEEDS))
    parser.add_argument("--evenings", nargs=2, metavar=("FIRST_DATE", "EXCLUSIVE_END_DATE"))
    params = parser.parse_args()
    fetch(params.hub_archive, params.folder, nodes=params.nodes, feeds=params.feeds, evenings=params.evenings)
