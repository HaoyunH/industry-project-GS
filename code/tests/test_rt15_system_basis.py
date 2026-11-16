import pandas as pd
import pytest

from powerforecast.rt15_system_basis import system_quarter


def test_system_quarter_weights_only_the_duration_inside_delivery():
    reports = pd.DataFrame({
        "run": pd.to_datetime(["2026-11-12T03:59Z", "2026-11-12T04:04Z",
                              "2026-11-12T04:09Z", "2026-11-12T04:16Z"], utc=True),
        "system_lambda": [10., 20., 30., 1000.],
        "energy_adder": [0., 1., 2., 0.],
    })
    issues = pd.to_datetime(["2026-11-12T04:00Z", "2026-11-12T04:15Z"], utc=True)
    value = system_quarter(issues, reports)
    assert value.iloc[0] == pytest.approx((4*10 + 5*21 + 6*32)/15)
    assert pd.isna(value.iloc[1])
    starts = pd.date_range(issues[0], periods=3, freq="5min")
    five_minutes = system_quarter(starts, reports, duration=pd.Timedelta(minutes=5))
    assert five_minutes.tolist() == pytest.approx([(4*10 + 21)/5, (4*21 + 32)/5, 32])
    assert five_minutes.mean() == pytest.approx(value.iloc[0])
