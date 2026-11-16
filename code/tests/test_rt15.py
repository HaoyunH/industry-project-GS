import numpy as np
import pandas as pd

from powerforecast.rt15_data import normalize
from powerforecast.rt15_experiment import design


def test_repeat_hour_has_distinct_quarter_hour_keys():
    prices = normalize([("2025-11-02", 2, 2, "N", 12.), ("2025-11-02", 2, 2, "Y", 26.)])
    assert prices.delivery_start_utc.diff().iloc[1] == pd.Timedelta("1h")


def test_price_features_exclude_late_publications_and_same_interval():
    issue = pd.date_range("2025-02-01T06:00Z", periods=120, freq="15min")
    prices = pd.DataFrame({"delivery_start_utc": issue, "price": np.arange(120, dtype=float),
                           "published_at_utc": issue + pd.Timedelta("17min")})
    optimistic, _ = design(prices, minimum_lag=1)
    assert optimistic.empty
    available, features = design(prices, minimum_lag=2)
    assert available.iloc[-1].price_lag_2 == 117.
    changed = prices.copy()
    changed.loc[changed.index[-1], "price"] = 100_000.
    new, _ = design(changed, minimum_lag=2)
    pd.testing.assert_frame_equal(available[features], new[features])
