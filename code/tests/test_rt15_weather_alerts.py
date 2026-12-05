"""Verify alert revisions are not visible before their original issuance."""
import pandas as pd

from powerforecast.rt15_weather_alerts import at_issue


def test_flood_alert_changes_at_original_update_and_cancellation():
    issue_times = pd.date_range("2026-11-12T03:00Z", periods=4, freq="15min")
    original, update, cancel = pd.to_datetime(
        ["2026-11-12T03:05Z", "2026-11-12T03:16Z", "2026-11-12T03:31Z"], utc=True)
    stop = pd.Timestamp("2026-11-12T05:00Z")
    rows = [
        {"id": "initial", "hazard": "flood", "type": "Alert", "sent_at_utc": original,
         "stop_at_utc": stop, "references": [], "texas_zones": ("TXC01",), "areas": "A"},
        {"id": "update", "hazard": "flood", "type": "Update", "sent_at_utc": update,
         "stop_at_utc": stop, "references": ["initial"], "texas_zones": ("TXC02", "TXC03"), "areas": "B"},
        {"id": "cancel", "hazard": "flood", "type": "Cancel", "sent_at_utc": cancel,
         "stop_at_utc": stop, "references": ["update"], "texas_zones": ("TXC02", "TXC03"), "areas": "B"},
    ]
    result = at_issue(issue_times, rows)
    assert result.flood_zones.tolist() == [0, 1, 2, 0]
    assert result.flood_latest_notice.dropna().tolist() == [original, update]
