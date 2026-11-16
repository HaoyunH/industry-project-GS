import pandas as pd

from powerforecast.rt15_system_archive import latest


def test_archive_lag_controls_which_system_run_is_eligible():
    issues = pd.to_datetime(["2026-07-01T10:00Z", "2026-07-01T10:30Z"], utc=True)
    runs = pd.DataFrame({
        "run": pd.to_datetime(["2026-07-01T09:53Z", "2026-07-01T09:58Z", "2026-07-01T10:01Z"], utc=True),
        "system_lambda": [10., 20., 30.],
    })
    close = latest(issues, runs, 1)
    delayed = latest(issues, runs, 5)
    assert close.iloc[0].system_lambda == 20.
    assert delayed.iloc[0].system_lambda == 10.
    assert pd.isna(close.iloc[1].system_lambda)
    assert pd.isna(delayed.iloc[1].system_lambda)
