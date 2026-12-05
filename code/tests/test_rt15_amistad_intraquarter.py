import pandas as pd

from powerforecast.rt15_amistad_intraquarter import audit


def test_intraquarter_price_is_used_only_after_its_publication():
    issue = pd.Timestamp("2026-11-16T17:15Z")
    runs = pd.DataFrame({
        "run": [issue-pd.Timedelta(minutes=4, seconds=40), issue+pd.Timedelta(seconds=18)],
        "published": [issue-pd.Timedelta(minutes=4, seconds=38), issue+pd.Timedelta(seconds=21)],
        "lmp": [360., 90.], "doc_id": ["first", "update"], "sha256": ["one", "two"],
    })
    panel = pd.DataFrame({
        "issue_at_utc": [issue], "actual": [132.], "actual_posted": [issue+pd.Timedelta(minutes=17)],
        "actual_doc": ["settlement"], "actual_hash": ["three"], "realized_change": [-193.],
        "whole_event": [False], "window": ["november_16"], "local_dispatch": [360.], "west_hub_split_moves": [350.],
    })
    updates = audit(panel, runs, runs).set_index("seconds_elapsed")
    assert updates.loc[15, "with_adder_update"] == 360.
    assert updates.loc[30, "with_adder_update"] == 95.4
    assert updates.loc[30, "adjusted_dispatch_docs"] == "first|update"
