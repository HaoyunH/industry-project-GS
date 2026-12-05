"""Verify the original report timestamp controls the constraint join."""
import pandas as pd

from powerforecast.rt15_constraints import join


def test_constraint_join_uses_posting_time_and_expires_stale_reports():
    times = pd.to_datetime(["2026-11-12 03:00", "2026-11-12 03:15",
                            "2026-11-12 03:45", "2026-11-12 05:30"], utc=True)
    reports = pd.DataFrame({
        "constraint_published_at": pd.to_datetime(["2026-11-12 03:05", "2026-11-12 04:05"], utc=True),
        "constraint_sced_time": pd.to_datetime(["2026-11-12 02:55", "2026-11-12 03:55"], utc=True),
        "max_shadow": [100.0, 200.0],
    })
    joined = join(pd.DataFrame({"issue_at_utc": times}), reports)
    assert joined.max_shadow.isna().tolist() == [True, False, False, True]
    assert joined.max_shadow.dropna().tolist() == [100.0, 100.0]
    assert joined.constraint_age_minutes.dropna().tolist() == [20.0, 50.0]
