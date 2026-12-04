import pandas as pd
import pytest

from powerforecast.rt15_station_weather import station_weather_history


def test_station_history_uses_only_observations_in_the_cutoff_window():
    measured = pd.to_datetime([
        "2026-09-01T17:00Z", "2026-09-01T18:00Z", "2026-09-01T22:45Z", "2026-09-01T23:00Z",
        "2026-09-01T23:45Z", "2026-09-02T00:00Z",
    ], utc=True)
    obs = pd.DataFrame({
        "rain_mm": [20.0, 10.0, float("nan"), 0.0, 2.0, 100.0],
        "gust_or_wind_kt": [4, 5, 6, 7, 14, 100],
        "cloud_eighths": [0, 0, 0, 1, 6, 8],
        "thunder": [False, False, False, False, True, True],
        "temperature_f": [66, 69, 70, 72, 71, 90],
        "dewpoint_f": [50, 53, 60, 62, 69, 90],
    }, index=measured)
    cutoffs = pd.to_datetime(["2026-09-01T23:55Z", "2026-09-02T00:05Z"], utc=True)
    before, after = station_weather_history(obs, cutoffs).to_dict("records")
    assert before["rain_6h_peak_mm"] == 10
    assert before["rain_24h_peak_mm"] == 20
    assert before["wet_report_fraction_6h"] == pytest.approx(2 / 3)
    assert before["dewpoint_gap_f"] == 2
    assert before["cloud_increase_1h"] == 6
    assert after["rain_6h_peak_mm"] == 100
    assert after["wet_report_fraction_6h"] == pytest.approx(2 / 3)
    assert after["dewpoint_gap_f"] == 0
    assert after["gust_rise_1h_kt"] == 93
