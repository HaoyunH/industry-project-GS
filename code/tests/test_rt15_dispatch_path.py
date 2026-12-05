import pandas as pd

from powerforecast.rt15_dispatch_path import recent_runs


def test_recent_runs_orders_visible_runs_by_execution_and_enforces_buffer():
    run = pd.date_range("2026-11-12 04:00", periods=4, freq="5min", tz="UTC")
    published = run + pd.to_timedelta([1, 13, 2, 1], unit="min")
    reports = pd.DataFrame({"run": run, "published": published})
    cutoffs = pd.DatetimeIndex(pd.to_datetime(["2026-11-12T04:15Z", "2026-11-12T04:18Z",
                                               "2026-11-12T04:20Z"], utc=True))
    newest, prior, earlier = recent_runs(cutoffs, reports, 5)

    assert newest.run.tolist() == [run[2], run[2], run[3]]
    assert prior.run.tolist() == [run[0], run[1], run[2]]
    assert pd.isna(earlier.run.iloc[0])
    assert earlier.run.iloc[1:].tolist() == [run[0], run[1]]
