import pandas as pd
import pytest

from powerforecast.rt15_battery_prospective import inputs


def test_frozen_battery_forecast_ignores_missing_values_and_rejects_late_capture():
    issue = pd.Timestamp("2026-11-16T18:00Z")
    market = {"market": {"north_sced": 40, "north_rtd": 45, "basis_sced": 2, "SystemLambda": 35},
              "source_metadata": {"sced_published": "2026-11-16T17:55:07Z"}}
    features, _ = inputs(market, issue)
    assert features == {"lookahead_gap": 5, "basis_sced": 2, "system_gap": -5}
    market["battery_observation"] = {"battery_measurement_at": "2026-11-16T17:55Z",
                                     "battery_seen_at": "2026-11-16T17:59Z", "battery_net_mw": -3600,
                                     "battery_net_24h_earlier_mw": float("nan")}
    features, _ = inputs(market, issue)
    assert features["battery_net_mw"] == -3600
    assert "battery_net_24h_earlier_mw" not in features
    market["battery_observation"]["battery_seen_at"] = "2026-11-16T18:00:01Z"
    with pytest.raises(ValueError, match="battery"):
        inputs(market, issue)
