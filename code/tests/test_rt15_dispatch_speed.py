import pandas as pd
import pytest

from powerforecast.rt15_dispatch_speed import path_features


def test_run_path_ignores_late_reports_and_uses_real_elapsed_time():
    issue = pd.Timestamp("2026-11-12T04:15Z")
    report = pd.DataFrame({
        "run": pd.to_datetime(["2026-11-12T04:00Z", "2026-11-12T04:04Z",
                               "2026-11-12T04:10Z", "2026-11-12T04:12Z"], utc=True),
        "published": pd.to_datetime(["2026-11-12T04:00:10Z", "2026-11-12T04:04:10Z",
                                     "2026-11-12T04:10:30Z", "2026-11-12T04:16:00Z"], utc=True),
        "system_lambda": [300., 260., 140., -999.],
        "energy_adder": [0., 10., 20., 1000.],
    })
    x = path_features([issue], report, 5).iloc[0]
    assert x.path_0_run == report.run.iloc[2]
    assert x.lambda_last_rate == pytest.approx(-20.)
    assert x.lambda_prior_rate == pytest.approx(-10.)
    assert x.lambda_rate_change == pytest.approx(-10.)
    assert x.both_lambda_moves_down == 1.
    assert path_features([issue-pd.Timedelta(seconds=1)], report, 5).lambda_last_rate.isna().all()
