import pandas as pd

from powerforecast.rt15_outage import OUTAGES, attach


def test_outage_revision_compares_same_delivery_hour_using_only_available_reports():
    frame = pd.DataFrame({"issue_at_utc": pd.to_datetime(
        ["2026-11-12T03:00Z", "2026-11-12T03:15Z"], utc=True)})
    records = [
        ("2026-11-12T03:00Z", "2026-11-12T01:01Z", 100),
        ("2026-11-12T03:00Z", "2026-11-12T02:01Z", 150),
        ("2026-11-12T04:00Z", "2026-11-12T02:01Z", 10_000),
        ("2026-11-12T03:00Z", "2026-11-12T03:01Z", 110),
        ("2026-11-12T03:00Z", "2026-11-12T03:16Z", 500),
    ]
    ledger = pd.DataFrame([
        {"delivery_start_utc": pd.Timestamp(delivery),
         "outage_published_at_utc": pd.Timestamp(posted),
         **dict.fromkeys(OUTAGES, mw)}
        for delivery, posted, mw in records
    ])
    result = attach(frame, ledger)
    assert result.outage_resource_mw.to_list() == [150, 110]
    assert result.outage_resource_mw_revision.to_list() == [50, -40]
    assert result.previous_outage_at.to_list() == [
        pd.Timestamp("2026-11-12T01:01Z"), pd.Timestamp("2026-11-12T02:01Z")]
