"""Data diagnostics; explicitly no automatic DST deduplication or interpolation."""
import json
import pandas as pd
from .config import PROCESSED, REPORTS


def report_load() -> dict:
    file = PROCESSED / "ercot_load_hourly_candidate.parquet"
    if not file.exists():
        raise FileNotFoundError(f"Missing {file}; first run `powerforecast normalize-load`.")
    frame = pd.read_parquet(file)
    groups = frame.groupby("delivery_date", dropna=False).agg(
        records=("ercot_load_mw", "size"),
        unique_hour_labels=("hour_ending_label", "nunique"),
        minimum_mw=("ercot_load_mw", "min"),
        maximum_mw=("ercot_load_mw", "max"),
    )
    groups.to_csv(REPORTS / "load_daily_quality.csv")
    duplicates = frame.duplicated(subset=["delivery_date", "hour_ending_label"], keep=False).sum()
    alerts = groups[(groups.records < 23) | (groups.records > 25) |
                    (groups.minimum_mw < 10000) | (groups.maximum_mw > 150000)]
    alerts.to_csv(REPORTS / "load_daily_alerts.csv")
    summary = {"n_rows": int(len(frame)), "start": str(frame.delivery_date.min()),
               "end": str(frame.delivery_date.max()), "duplicate_date_hour_labels": int(duplicates),
               "alert_days": int(len(alerts)), "units": "MW (requires raw source verification)",
               "interpretation": "Non-DST days normally have 24 hours; 23/25 possible on DST transitions."}
    (REPORTS / "load_quality_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
