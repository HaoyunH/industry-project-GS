import pandas as pd

from powerforecast.rt15_magnitude_calibration import MODELS, corrections


def test_magnitude_corrections_use_only_calibration_labels_and_leave_quiet_prices_unchanged(tmp_path):
    cal = pd.DataFrame({"last_system_price": [150, 181, 38], "system_lambda_change": [10, -40, 1],
                        "older_north_basis": [1, 2, -1], "lag_2": [152, 180, 39],
                        "target_system": [220, 150, 40], "target_basis": [5, -5, 2]})
    points = pd.DataFrame({"system": [170, 175, 39], "basis": [8, 5, 1]})
    test = cal.drop(columns=["target_system", "target_basis"]).assign(actual=[1000., -1000., 70.], system_run=None)
    test = test.set_axis(pd.date_range("2026-07-01", periods=3, freq="15min", tz="UTC"))
    cal = cal.set_axis(pd.date_range("2026-06-01", periods=3, freq="15min", tz="UTC"))
    fitted = corrections(cal, points.set_axis(cal.index), test, points.set_axis(test.index), tmp_path)
    changed = corrections(cal, points.set_axis(cal.index), test.assign(actual=0), points.set_axis(test.index), tmp_path)
    pd.testing.assert_frame_equal(fitted[MODELS], changed[MODELS])
    assert fitted.iloc[-1][MODELS].eq(40.).all()
