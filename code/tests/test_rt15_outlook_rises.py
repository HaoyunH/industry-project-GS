import pandas as pd
import pytest

from powerforecast.rt15_outlook_rises import fit, raise_forecast, rising_features


def test_rising_curve_can_warn_before_dispatch_reaches_threshold():
    frame = pd.DataFrame({
        "dispatch": [160., 160., 160.], "latest_mean": [255., 255., 180.], "revision": [-6., 6., 10.],
        "latest_1_quote": [190., 180., 160.], "latest_2_quote": [230., 300., 180.],
        "latest_3_quote": [345., 285., 200.], "curve_move": [155., 105., 40.],
        "capped_agreement": [180., 180., 180.],
    })
    frame = rising_features(frame)
    assert frame.rise_revision.tolist() == [False, False, True]
    assert frame.rise_level.tolist() == [True, False, True]
    assert raise_forecast(frame.capped_agreement, frame, 1., "rise_level").tolist() == [280., 180., 220.]


def test_upward_weight_rejects_labels_after_calibration():
    cutoff = pd.Timestamp("2026-09-18T02:00Z")
    with pytest.raises(ValueError, match="late fitting labels"):
        fit(pd.DataFrame({"actual_posted": [cutoff+pd.Timedelta(seconds=1)]}), cutoff)
