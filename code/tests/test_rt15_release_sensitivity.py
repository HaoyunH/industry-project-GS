"""Ensure the timing sensitivity is isolated to the explicit oracle lag."""
import pandas as pd
import pytest

from powerforecast.rt15_release_sensitivity import panel


def test_released_lags_reject_reports_published_after_cutoff():
    periods = pd.date_range("2026-11-09T00:00Z", periods=125, freq="15min")
    prices = pd.DataFrame({"delivery_start_utc": periods,
                           "published_at_utc": periods + pd.Timedelta(minutes=17),
                           "price": range(len(periods))})
    issues = periods[-1:]
    assert panel(prices, issues, 1).lag_1.iloc[0] == 123
    assert panel(prices, issues, 2).lag_2.iloc[0] == 122
    prices.loc[prices.delivery_start_utc.eq(periods[-3]), "published_at_utc"] = (
        issues[0] + pd.Timedelta(seconds=1))
    with pytest.raises(ValueError, match="lag_2 lacks an original price"):
        panel(prices, issues, 2)
