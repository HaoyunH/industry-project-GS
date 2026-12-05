"""Capture ERCOT's public adjusted dispatch display with actual receipt timestamps."""

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re

import pandas as pd
import requests

from .http import session
from .rt15_battery_shadow import sleep_until
from .rt15_geography_shadow import sha
from .rt_dispatch import TZ

DISPLAY = "https://www.ercot.com/content/cdr/html/current_np6788.html"
POINTS = ("AMISTAD_ALL", "HB_NORTH")
OFFSETS = (12, 20, 28, 36, 44, 52, 60)


class DisplayParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.text = []
        self.rows = {}
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif self.row is not None and tag in ("td", "th"):
            self.cell = []

    def handle_data(self, data):
        self.text.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(" ".join(self.cell).strip())
            self.cell = None
        if tag == "tr" and self.row is not None:
            if self.row and self.row[0] in POINTS:
                if self.row[0] in self.rows:
                    raise ValueError("Display contains duplicate settlement-point rows")
                self.rows[self.row[0]] = self.row
            self.row = None
            self.cell = None


def decode(content, received):
    parser = DisplayParser()
    parser.feed(content.decode("utf-8-sig", errors="replace"))
    text = " ".join(parser.text)
    stamp = re.search(r"Last Updated:\s*([A-Za-z]{3}\s+\d{1,2},\s+\d{4}\s+\d{2}:\d{2}:\d{2})", text)
    adder = re.search(r"RTRDPA:\s*\$\s*([-0-9,.]+)", text)
    if not stamp or not adder or set(parser.rows) != set(POINTS):
        raise ValueError("Missing original dispatch display timestamp, adder, or settlement point")
    local = pd.Timestamp(stamp.group(1))
    # The site provides Central local time with no repeated-hour flag.
    choices = sorted({local.tz_localize(TZ, ambiguous=value).tz_convert("UTC") for value in (True, False)})
    choices = [choice for choice in choices if choice <= received]
    if not choices:
        raise ValueError("Original display timestamp is later than receipt")
    run = choices[-1]
    if any(received-choice < pd.Timedelta(hours=2) for choice in choices[:-1]):
        raise ValueError("Original display cannot disambiguate the repeated hour")
    extra = float(adder.group(1).replace(",", ""))
    prices = {}
    for name, row in parser.rows.items():
        raw, with_adder = (float(row[i].replace(",", "")) for i in (1, 3))
        if abs(with_adder-raw-extra) > .015:
            raise ValueError("Displayed adjusted price disagrees with price plus adder")
        prices[name] = {"lmp": raw, "adjusted_lmp": with_adder}
    return {"display_time_utc": str(run), "adder": extra, "settlement_points": prices}


def sample(client, output, key, issue=None):
    now = lambda: pd.Timestamp.now(tz="UTC")
    started = now()
    response = client.get(DISPLAY, timeout=7)
    response.raise_for_status()
    received = now()
    record = decode(response.content, received)
    finished = now()
    output.mkdir(parents=True, exist_ok=True)
    path = output/f"{key}.html"
    path.write_bytes(response.content)
    record.update(requested_at=str(started), received_at=str(received), parsed_at=str(finished),
                  path=path.name, sha256=sha(response.content), http_date=response.headers.get("Date"),
                  cache_control=response.headers.get("Cache-Control"))
    if issue is not None:
        record.update(issue_at_utc=str(issue), post_boundary=pd.Timestamp(record["display_time_utc"]) >= issue,
                      elapsed_seconds=(finished-issue).total_seconds())
    (output/f"{key}.json").write_text(json.dumps(record, indent=2))
    return record


def run(output, issues):
    with session() as client:
        if not issues:
            print(json.dumps(sample(client, output, "smoke"), indent=2), flush=True)
        for issue in issues:
            if issue != issue.floor("15min"):
                raise ValueError("Use full quarter-hour boundaries")
            root = output/issue.strftime("%Y%m%dT%H%MZ")
            root.mkdir(parents=True, exist_ok=True)
            for offset in OFFSETS:
                deadline = issue+pd.Timedelta(seconds=offset)
                sleep_until(deadline)
                if pd.Timestamp.now(tz="UTC") > deadline+pd.Timedelta(seconds=5):
                    continue
                try:
                    report = sample(client, root, str(offset), issue)
                except (ValueError, requests.RequestException) as exc:
                    (root/f"{offset}_error.txt").write_text(str(exc))
                    continue
                if report["post_boundary"]:
                    print(f"{issue}: new displayed run parsed in {report['elapsed_seconds']:.2f}s", flush=True)
                    break
            else:
                print(f"{issue}: no new displayed run in the observation window", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--issues", nargs="*")
    args = parser.parse_args()
    run(args.output, [pd.Timestamp(item).tz_convert("UTC") for item in (args.issues or [])])
