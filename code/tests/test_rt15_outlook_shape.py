import pandas as pd

from powerforecast.rt15_forward_holdout import PUBLISHED
from powerforecast.rt15_outlook_shape import blend, inputs


def test_falling_curve_warns_even_when_its_mean_exceeds_dispatch():
    issue = pd.Timestamp("2026-09-17T01:30Z")
    source = pd.DataFrame({
        "issue_at_utc": [issue, issue],
        "actual_posted": [issue + pd.Timedelta(minutes=17)] * 2,
        "dispatch_available": [issue - pd.Timedelta(minutes=6)] * 2,
        "dispatch": [417.42, 417.42], "capped_agreement": [417.42, 417.42],
        "outlook_versions": [2, 2], "latest_mean": [465.81, 465.81], "previous_mean": [542.17, 542.17],
        "latest_run": [issue - pd.Timedelta(minutes=9)] * 2,
        "previous_run": [issue - pd.Timedelta(minutes=14)] * 2,
        "latest_posted": [issue - pd.Timedelta(minutes=8)] * 2,
        "previous_posted": [issue - pd.Timedelta(minutes=13)] * 2,
        "latest_1_quote": [552.44, 552.44], "latest_2_quote": [440.22, 404.77],
        "latest_3_quote": [404.77, 440.22],
    })
    frame = inputs(source, PUBLISHED, 5)
    assert frame.downward.tolist() == [False, False]
    assert frame.curve_declines.tolist() == [True, False]
    assert frame.revision_confirms.tolist() == [True, False]
    assert blend(frame, .5, frame.revision_confirms).round(2).tolist() == [343.58, 417.42]
    assert blend(frame, 1., frame.revision_confirms).round(2).tolist() == [317.42, 417.42]
