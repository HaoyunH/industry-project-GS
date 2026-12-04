"""Compare later-disclosed ERCOT frequency disturbances with North Hub prices retrospectively."""
import argparse
import hashlib
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from openpyxl import load_workbook

from .grid_notices import NoticeHTML, local
from .rt_dispatch import QUARTER, TZ


def read_events(path):
    with ZipFile(path) as archive:
        member, = archive.namelist()
        book = load_workbook(BytesIO(archive.read(member)), read_only=True, data_only=True)
        try:
            cells = list(book["2026"].values)
        finally:
            book.close()
    columns = ["id", "event_central", "prior_hz", "post_hz", "extreme_hz", "mw_loss", "date_posted"]
    header = next(i for i, row in enumerate(cells) if row[0] == "ID" and row[1] == "Time of FME (t(0))")
    events = pd.DataFrame(cells[header+1:], columns=columns).dropna(subset=["id", "event_central", "date_posted"])
    events["event_utc"] = pd.to_datetime(events.event_central).dt.tz_localize(
        TZ, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    if events.event_utc.isna().any() or events.event_utc.duplicated().any():
        raise ValueError("Ambiguous or duplicate event timestamp")
    return events


LOSS = re.compile(r"On (\w+ \d+, 2026), a sudden loss of generation occurred at "
                  r"(\d{1,2}:\d{2}) totaling ([\d,.]+) MW", re.I)
LOW = re.compile(r"Frequency declined to (\d+(?:\.\d+)?) Hz", re.I)


def notice_events(folder):
    records, coverage = [], []
    for file in sorted(folder.glob("*.html")):
        content = file.read_bytes()
        parser = NoticeHTML()
        parser.feed(content.decode("utf-8"))
        retained = 0
        for entry in parser.items:
            text = " ".join(entry["summary"].split())
            match = LOSS.search(text)
            if not match or "cancelled the following notice" in text.lower():
                continue
            when, clock, loss = match.groups()
            published = local(entry["datetime"].strip())
            event = local(f"{when} {clock}")
            if pd.isna(published) or pd.isna(event) or published < event:
                continue
            nadir = LOW.search(text)
            records.append({"event_utc": event, "notice_published_at_utc": published,
                            "mw_loss": float(loss.replace(",", "")),
                            "extreme_hz": float(nadir[1]) if nadir else float("nan"),
                            "source_file": file.name, "source_sha256": hashlib.sha256(content).hexdigest()})
            retained += 1
        coverage.append({"file": file.name, "table_rows": len(parser.items), "retained_mentions": retained})
    frame = pd.DataFrame(records).sort_values("notice_published_at_utc").drop_duplicates("event_utc")
    return frame.assign(id=range(1, len(frame)+1)), pd.DataFrame(coverage)


def prices_around(events, prices):
    points = []
    for row in events.itertuples(index=False):
        now = row.event_utc.floor("15min")
        time = pd.date_range(now-4*QUARTER, now+4*QUARTER, freq=QUARTER)
        observations = prices.reindex(time)
        if observations.isna().any():
            raise ValueError(f"Incomplete settlement data around event {row.id}")
        points.append(pd.DataFrame({"id": row.id, "delivery_at_utc": time, "actual": observations.to_numpy(),
                                    "quarter_offset": range(-4, 5)}))
    matched = pd.concat(points, ignore_index=True)
    indexes = matched.pivot(index="id", columns="quarter_offset", values="actual")
    summary = events.set_index("id").assign(
        prior_quarter_price=indexes[-1], event_quarter_price=indexes[0], next_full_quarter_price=indexes[1],
        high_price_event_to_next_hour=indexes[[0, 1, 2, 3, 4]].max(axis=1),
    )
    return summary, matched


def run(catalog, hub, output, notices=None):
    prices = pd.read_parquet(hub).HB_NORTH
    summary, matched = prices_around(read_events(catalog), prices)
    matched.to_csv(output/"event_prices.csv", index=False)
    summary["catalog_sha256"] = hashlib.sha256(catalog.read_bytes()).hexdigest()
    summary.to_csv(output/"event_summary.csv")
    if notices:
        events, coverage = notice_events(notices)
        summary, matches = prices_around(events, prices)
        summary["notice_delay_minutes"] = (summary.notice_published_at_utc-summary.event_utc).dt.total_seconds()/60
        summary["notice_available_for_next_quarter"] = summary.notice_published_at_utc.le(
            summary.event_utc.dt.ceil("15min"),
        )
        summary.to_csv(output/"generation_loss_notice_events.csv")
        matches.to_csv(output/"generation_loss_notice_prices.csv", index=False)
        coverage.to_csv(output/"generation_loss_notice_coverage.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("catalog", "hub", "output"):
        p.add_argument("--"+arg, required=True, type=Path)
    p.add_argument("--notices", type=Path)
    run(**vars(p.parse_args()))
