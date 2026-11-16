import pandas as pd

from powerforecast.grid_notices import features
from powerforecast.price_stress import matched_alert_count


def test_cancellation_takes_effect_only_after_publication():
    times = pd.date_range("2026-11-11T06:00:00Z", periods=6, freq="h")
    event = {"asset": "DC_E", "start": times[0], "end": times[5], "cause": "forced"}
    notices = pd.DataFrame([event | {"posted": times[1], "cancelled": False},
                            event | {"posted": times[3], "cancelled": True}])
    forecast = pd.DataFrame({"issue_at_utc": times[:4], "delivery_start_utc": times[4]})
    assert features(forecast, notices).ties_forced_out.tolist() == [0, 1, 1, 0]


def test_comparison_stops_after_false_alert_budget():
    actual = [201, 5, 210, 20, 240]
    assert matched_alert_count(actual, [10, 9, 8, 7, 6], 1) == 2
