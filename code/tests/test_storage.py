"""Power, energy and timestamp contracts for battery and outage inputs."""
import numpy as np
import pandas as pd
import pytest

from powerforecast.outages import attach_outages
from powerforecast.storage import attach_battery_power, attach_dispatch, schedule


def test_mw_and_mwh_separately_limit_dispatch():
    hours = np.arange(24)
    prices = np.full(24, 30.)
    prices[12:16] = [10, 12, 14, 16]
    prices[17:21] = [100, 90, 80, 70]
    charge, discharge, start = schedule(prices, hours, 200, 400, charge_power_mw=150)
    assert np.max(charge) == 150
    assert np.max(discharge) == 200
    assert discharge.sum() == pytest.approx(400)
    assert start.max() == pytest.approx(400)
    assert charge.sum() * .9 == pytest.approx(discharge.sum())
    assert not np.any((charge > 0) & (discharge > 0))


def test_no_dispatch_for_flat_positive_prices():
    charge, discharge, _ = schedule(np.full(24, 30.), np.arange(24), 200, 400)
    assert charge.sum() == discharge.sum() == 0


def test_future_battery_rating_cannot_replace_admitted_rating():
    frame = pd.DataFrame({"delivery_date": [pd.Timestamp("2025-06-02")],
                          "issue_at_utc": [pd.Timestamp("2025-06-01T14:00Z")]})
    ledger = pd.DataFrame({"month": [pd.Timestamp("2025-06-01")] * 2,
                           "battery_available_at_utc": pd.to_datetime(
                               ["2025-05-01T00:00Z", "2025-06-01T15:00Z"]),
                           "battery_power_mw": [100, 900], "battery_source": ["early", "late"]})
    assert attach_battery_power(frame, ledger).battery_power_mw.iloc[0] == 100


def test_outage_join_uses_latest_publication_before_issue_for_that_hour():
    delivery = pd.Timestamp("2025-06-02T05:00Z")
    frame = pd.DataFrame({"delivery_start_utc": [delivery],
                          "issue_at_utc": [pd.Timestamp("2025-06-01T14:00Z")]})
    ledger = pd.DataFrame({"delivery_start_utc": [delivery] * 3,
                          "outage_published_at_utc": pd.to_datetime(
                              ["2025-06-01T13:00Z", "2025-06-01T13:30Z", "2025-06-01T15:00Z"]),
                          "outage_resource_mw": [10, 20, 900]})
    assert attach_outages(frame, ledger).outage_resource_mw.iloc[0] == 20


def test_forecast_dispatch_preserves_native_fall_back_day_and_ignores_actuals():
    timestamps = pd.date_range("2025-11-02", periods=25, freq="h",
                               tz="America/Chicago").tz_convert("UTC")
    f = pd.DataFrame({"delivery_start_utc": timestamps, "delivery_date": pd.Timestamp("2025-11-02"),
                      "issue_at_utc": pd.Timestamp("2025-11-01T14:00Z"),
                      "battery_available_at_utc": pd.Timestamp("2025-10-01T00:00Z"),
                      "battery_power_mw": 200., "forecast_net_load_mw": np.arange(25) * 500.,
                      "supply_buffer_gw": 5.})
    a = attach_dispatch(f, 2)
    b = attach_dispatch(f.assign(actual=-9999, storage_charging_mw=1e9), 2)
    np.testing.assert_array_equal(a.battery_adjusted_buffer_gw, b.battery_adjusted_buffer_gw)
    assert len(b) == 25
    assert (a.battery_start_energy_gwh >= -1e-9).all()
