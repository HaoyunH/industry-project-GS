import pandas as pd

from powerforecast.rt15_amistad_physical import admit


def test_physical_report_matches_delivery_hour_and_buffered_cutoff():
    issue = pd.Timestamp("2026-11-16T05:00Z")
    frame = pd.DataFrame({"cutoff": [issue-pd.Timedelta(minutes=5)]},
                         index=pd.DatetimeIndex([issue], name="issue_at_utc"))
    vintage = pd.DataFrame({
        "delivery_hour": [issue, issue, issue-pd.Timedelta(hours=1)],
        "posted": [issue-pd.Timedelta(minutes=m) for m in (9, 3, 10)],
        "doc_id": ["correct", "late", "different hour"], "sha256": ["hash"]*3,
        "value": [55_000., 57_000., 59_000.], "south_load_value": [4_000., 4_900., 4_800.],
    })
    chosen = admit(frame, vintage, "load").iloc[0]
    assert chosen.load_doc_id == "correct"
    assert chosen.load_value == 55_000.
    assert chosen.south_load_value == 4_000.
