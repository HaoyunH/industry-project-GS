"""Original regional-load and storage parsers, kept independently of model code."""
from datetime import datetime
from pathlib import Path
from io import BytesIO
import zipfile
import pandas as pd
from openpyxl import load_workbook

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

ZONE_MAP = {
    "COAST": "coast",
    "EAST": "east",
    "FWEST": "far_west",
    "NORTH": "north",
    "NCENT": "north_central",
    "SOUTH": "southern",
    "SCENT": "south_central",
    "WEST": "west",
    "ERCOT": "system_load_mw",
}

ZONE_COLS = ["coast", "east", "far_west", "north",
             "north_central", "southern", "south_central", "west"]

def parse_hour_ending(label):
    # Most cells are "MM/DD/YYYY HH:MM". The repeated autumn hour is marked DST.
    # A few cells are real Excel datetimes, for example 2022-12-01 01:00.
    if isinstance(label, datetime):
        operating_date = pd.Timestamp(label.year, label.month, label.day)
        hour = label.hour or 24
        if label.hour == 0:
            operating_date -= pd.Timedelta(days=1)
        dst = False
    else:
        text = str(label).strip()
        dst = text.upper().endswith("DST")
        if dst:
            text = text[:-3].strip()
        day_s, time_s = text.split()
        month, day, year = (int(part) for part in day_s.split("/"))
        hour = int(time_s.split(":")[0])
        operating_date = pd.Timestamp(year=year, month=month, day=day)
    interval_end = operating_date + pd.Timedelta(hours=hour)
    return pd.Series({
        "operating_date": operating_date,
        "hour_ending": hour,
        "interval_start": interval_end - pd.Timedelta(hours=1),
        "dst": dst,
    })

def read_native_load(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.lower().endswith(".xlsx"))
        payload = archive.read(member)
    workbook = load_workbook(BytesIO(payload), read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    rows = list(sheet.iter_rows(values_only=True))
    workbook.close()
    frame = pd.DataFrame(rows[1:], columns=rows[0]).dropna(subset=["Hour Ending"])
    clocks = frame["Hour Ending"].apply(parse_hour_ending)
    values = frame.drop(columns=["Hour Ending"]).rename(columns=ZONE_MAP)
    out = pd.concat([clocks, values], axis=1)
    for column in ZONE_COLS + ["system_load_mw"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out

def hour_groups(header):
    # The regular 96 quarter-hour columns are HE1-HE24. In November the row ends with four extra columns for the repeated HE2.
    names = [("" if name is None else str(name)) for name in header]
    groups = []
    cursor = 4
    for hour_ending in range(1, 25):
        labels = names[cursor:cursor + 4]
        if len(labels) < 4 or any("DST" in label for label in labels):
            break
        groups.append((hour_ending, False, list(range(cursor, cursor + 4))))
        cursor += 4
    dst_idx = [i for i, label in enumerate(names) if "DST" in label]
    if dst_idx:
        groups.append((2, True, dst_idx))
    if [hour for hour, dst, _ in groups if not dst] != list(range(1, 25)):
        raise ValueError(f"could not find 24 hour columns: {names[4:12]} ... {names[-8:]}")
    return groups

def fuel_workbook_to_hourly(payload, label):
    workbook = load_workbook(BytesIO(payload), read_only=True, data_only=True)
    pieces = []
    for month in MONTHS:
        if month not in workbook.sheetnames:
            continue
        sheet = workbook[month]
        rows = list(sheet.iter_rows(values_only=True))
        if len(rows) < 2 or rows[0][0] != "Date":
            continue
        groups = hour_groups(rows[0])
        kept = []
        for row in rows[1:]:
            if not row or row[0] is None or row[1] not in ("Wind", "Solar", "WSL"):
                continue
            kept.append(row)
        if not kept:
            continue
        order = pd.DataFrame({
            "Date": [row[0] for row in kept],
            "Fuel": [row[1] for row in kept],
            "Settlement Type": [row[2] for row in kept],
        })
        order["rank"] = order["Settlement Type"].map({"FINAL": 0, "INITIAL": 1}).fillna(2)
        chosen = order.sort_values("rank").drop_duplicates(["Date", "Fuel"], keep="first").index
        for idx in chosen:
            row = kept[idx]
            for hour_ending, dst, columns in groups:
                values = []
                for column in columns:
                    raw = row[column] if column < len(row) else None
                    values.append(pd.to_numeric(raw, errors="coerce"))
                total = pd.Series(values, dtype="float64").sum(min_count=4)
                if pd.isna(total):
                    continue
                pieces.append({
                    "operating_date": pd.Timestamp(row[0]).normalize(),
                    "hour_ending": hour_ending,
                    "dst": dst,
                    "fuel": row[1],
                    "mw": float(total),
                })
    workbook.close()
    if not pieces:
        return pd.DataFrame(columns=["operating_date", "hour_ending", "Wind", "Solar", "WSL"])
    long = pd.DataFrame(pieces)
    wide = long.pivot_table(
        index=["operating_date", "hour_ending", "dst"],
        columns="fuel",
        values="mw",
        aggfunc="first",
    ).reset_index()
    wide.columns.name = None
    print(f"{label}: {wide['operating_date'].min().date()} to {wide['operating_date'].max().date()}, {len(wide):,} hours")
    return wide
