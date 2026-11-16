"""Check original reserve publications and exact-quarter comparisons."""
import pandas as pd

from powerforecast.rt15_reserve_capability import CAPABILITIES, attach


def test_reserve_changes_use_constraints_known_before_issue():
    start = pd.Timestamp("2026-11-12T03:45Z")
    issues = pd.DatetimeIndex([start, start + pd.Timedelta(minutes=15),
                               start + pd.Timedelta(minutes=45)])
    posted = start + pd.to_timedelta([-3, 2, 12, 42], unit="min")
    ledger = pd.DataFrame({"reserve_posted_at": posted,
                           "reserve_sced_at": posted - pd.Timedelta(seconds=3),
                           **{name: [20.0, 10.0, 19.0, 24.0] for name in CAPABILITIES.values()}})
    result = attach(pd.DataFrame({"issue_at_utc": issues}), ledger)
    assert result.upward_combo_gw.tolist() == [20.0, 19.0, 24.0]
    assert result.upward_combo_change_gw.dropna().tolist() == [-1.0]
    assert result.reserve_posted_at.le(result.issue_at_utc).all()
