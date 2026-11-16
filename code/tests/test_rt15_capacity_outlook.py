"""Verify both capacity outlook vintages cover the same target intervals."""
import pandas as pd

from powerforecast.rt15_capacity_outlook import SERVICES, features


def test_capacity_revision_uses_only_complete_reports_at_cutoff():
    issue = pd.Timestamp("2026-11-12T04:15Z")
    ends = pd.date_range(issue + pd.Timedelta(minutes=5), periods=3, freq="5min")

    def report(value, minutes_before, name, full=True):
        posted = issue - pd.Timedelta(minutes=minutes_before)
        targets = ends if full else ends[:-1]
        table = pd.DataFrame({key: value for key in SERVICES}, index=targets)
        return posted, (posted - pd.Timedelta(seconds=5), table, name, "example")

    snapshots = dict([report(12, 10, "old"), report(8, 5, "current"),
                      report(2, 2, "incomplete", full=False), report(99, -1, "future")])
    result = features([issue], snapshots).iloc[0]
    assert result.cap_doc_id == "current"
    assert result.cap_prior_doc_id == "old"
    assert result.cap_outlook_ECRS == 8
    assert result.cap_revision_ECRS == -4
