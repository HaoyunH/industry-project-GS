"""Convert timestamped ERCOT intertie notices into cutoff-safe outage features."""
from html.parser import HTMLParser
import re

import pandas as pd

PATTERN = re.compile(
    r"The (DC_\w+) .*? DC Tie will be unavailable from "
    r"(\d\d/\d\d/\d{4} \d\d:\d\d) through "
    r"(\d\d/\d\d/\d{4} \d\d:\d\d) due to a (forced|planned) outage", re.I)
COLUMNS = ["ties_unavailable", "ties_forced_out"]


class NoticeHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.field = None
        self.current = {}
        self.items = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.current = {}
        if tag == "td":
            key = dict(attrs).get("class")
            if key in ("datetime", "summary", "priority"):
                self.field = key
                self.current[key] = ""

    def handle_data(self, data):
        if self.field:
            self.current[self.field] += data

    def handle_endtag(self, tag):
        if tag == "td":
            self.field = None
        if tag == "tr" and {"datetime", "summary", "priority"} <= self.current.keys():
            self.items.append(self.current)


def local(value):
    return pd.Timestamp(value).tz_localize("America/Chicago", ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")


def catalog(paths):
    rows = []
    for path in paths:
        parser = NoticeHTML()
        parser.feed(path.read_text())
        for entry in parser.items:
            text = " ".join(entry["summary"].split())
            match = PATTERN.search(text)
            if not match:
                continue
            asset, start, end, cause = match.groups()
            rows.append({"asset": asset, "start": local(start), "end": local(end),
                         "posted": local(entry["datetime"].strip()), "cause": cause.lower(),
                         "cancelled": entry["priority"].strip().lower() == "cancelled",
                         "source_archive": path.name})
    if not rows:
        raise ValueError("Expected dated intertie notices")
    return pd.DataFrame(rows).dropna().drop_duplicates().sort_values("posted")


def features(frame, notices):
    keys = ["asset", "start", "end", "cause"]
    values = []
    for row in frame.itertuples():
        allowed = notices.loc[notices.posted.le(row.issue_at_utc)].drop_duplicates(keys, keep="last")
        window = allowed.loc[~allowed.cancelled & allowed.start.le(row.delivery_start_utc)
                             & allowed.end.gt(row.delivery_start_utc)]
        values.append((window.asset.nunique(), window.loc[window.cause.eq("forced"), "asset"].nunique()))
    return pd.DataFrame(values, index=frame.index, columns=COLUMNS)
