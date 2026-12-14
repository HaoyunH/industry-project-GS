"""Conservative normalization of ERCOT Native Load archival Excel/CSV sheets.

Only labeled date/hour and system-total/zone values are accepted. Unrecognized
sheets go into a reject report rather than being silently misunderstood.
"""
import io
import logging
import re
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from .config import PROCESSED, RAW_LOAD, REPORTS

LOG = logging.getLogger(__name__)


def _clean_col(col: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col).lower()).strip("_")


def detect_columns(df: pd.DataFrame):
    columns = {_clean_col(c): c for c in df.columns}
    date = next((columns[k] for k in ("date", "operating_date", "delivery_date", "market_day", "operatingday") if k in columns), None)
    hour = next((columns[k] for k in ("hour_ending", "hourending", "he", "hour", "hour_ending_dst") if k in columns), None)
    total = next((columns[k] for k in ("ercot", "ercot_total", "total", "total_ercot", "system_total", "total_load", "ercot_load") if k in columns), None)
    return date, hour, total


def normalize_frame(df: pd.DataFrame, source: str) -> pd.DataFrame:
    date_col, hour_col, total_col = detect_columns(df)
    if hour_col is None or total_col is None:
        raise ValueError(f"Cannot identify date/hour/ERCOT total fields: {[str(c) for c in df.columns]}")
    # The 2025 native-load workbook combines operating date and hour ending.
    # Parse HE24 as an operating-day label, not as a datetime on the next day.
    # Preserve the DST suffix; this candidate table does not infer UTC offsets.
    raw_hours = df[hour_col].astype("string")
    if date_col is None:
        # Some 2022 cells are actual Excel datetimes among string HE labels.
        from datetime import datetime
        parse_labels = df[hour_col].map(
            lambda value: value.strftime("%m/%d/%Y %H:%M")
            if isinstance(value, (datetime, pd.Timestamp)) else value
        ).astype("string")
        parts = parse_labels.str.extract(
            r"^(?P<day>\d{2}/\d{2}/\d{4}) (?P<hour>\d{2}):00(?: DST)?$"
        )
        if parts.isna().any().any():
            raise ValueError("Unrecognized combined date/hour-ending label")
        dates = pd.to_datetime(parts["day"], format="%m/%d/%Y", errors="raise")
        numerics = parts["hour"]
    else:
        dates = pd.to_datetime(df[date_col], errors="coerce")
        numerics = raw_hours.str.extract(r"(\d{1,2})", expand=False)
    hours = pd.to_numeric(numerics, errors="coerce")
    total = pd.to_numeric(df[total_col], errors="coerce")
    output = pd.DataFrame({"delivery_date": dates.dt.strftime("%Y-%m-%d"),
                           "hour_ending_label": raw_hours, "hour_ending": hours,
                           "ercot_load_mw": total, "source": source})
    output = output[output["delivery_date"].notna() & output["hour_ending"].between(1, 24) & output["ercot_load_mw"].notna()]
    output["hour_ending"] = output["hour_ending"].astype("int64")
    return output


def _members(path: Path):
    with ZipFile(path) as z:
        for m in z.namelist():
            if m.lower().endswith((".csv", ".xlsx", ".xlsm", ".xls")) and not m.startswith("__MACOSX"):
                yield m, z.read(m)


def normalize_archives(strict: bool = False) -> dict:
    results = []
    rejected = []
    for file in sorted(RAW_LOAD.glob("*.zip")):
        for name, payload in _members(file):
            key = f"{file.name}::{name}"
            try:
                if name.lower().endswith(".csv"):
                    df = pd.read_csv(io.BytesIO(payload), low_memory=False)
                    parsed = normalize_frame(df, key)
                    if parsed.empty:
                        raise ValueError("0 valid records")
                    results.append(parsed)
                else:
                    book = pd.ExcelFile(io.BytesIO(payload))
                    for sheet in book.sheet_names:
                        frame = pd.read_excel(book, sheet_name=sheet)
                        try:
                            part = normalize_frame(frame, key + "::" + sheet)
                            if part.empty:
                                raise ValueError("0 valid rows")
                            results.append(part)
                        except Exception as e:
                            rejected.append({"source": key + "::" + sheet, "reason": str(e)})
            except Exception as e:
                rejected.append({"source": key, "reason": str(e)})
    pd.DataFrame(rejected,columns=["source","reason"]).to_csv(REPORTS / "load_rejected_sheets.csv", index=False)
    if not results:
        raise RuntimeError("No sheets matched expected date/hour/ERCOT total schema. See data/reports/load_rejected_sheets.csv and run `powerforecast inventory`. Don't guess header rows/units.")
    combined = pd.concat(results, ignore_index=True)
    # Keep duplicate observations for review; they may represent DST fallback or repeated monthly exports.
    combined = combined.sort_values(["delivery_date", "hour_ending", "source"])
    output = PROCESSED / "ercot_load_hourly_candidate.parquet"
    combined.to_parquet(output, index=False)
    summary = {"rows": len(combined), "file": str(output), "rejected": len(rejected),
               "start": combined["delivery_date"].min(), "end": combined["delivery_date"].max()}
    LOG.info("Candidate dataset: %s", summary)
    if strict and rejected:
        raise RuntimeError(f"{len(rejected)} sheet(s) rejected: review data/reports/load_rejected_sheets.csv")
    return summary
