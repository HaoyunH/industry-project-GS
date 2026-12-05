import pandas as pd
import pytest

from powerforecast.rt15_forward_holdout import PUBLISHED
from powerforecast.rt15_revision_extrapolation import apply, predict, prepare, select_weight


def test_downward_revision_falls_back_without_agreement_and_caps_correction():
    frame = pd.DataFrame({"downward": [True, False, True], "revision": [-400., -200., -200.],
                          "latest_on_agreement": [450., 500., 400.], "actual": [300., 800., 350.]})
    assert predict(frame, 1.).tolist() == [300., 500., 250.]
    assert select_weight(frame) == .25


def test_previous_outlook_must_be_available_at_buffered_cutoff():
    issue = pd.Timestamp("2026-09-03T01:00Z")
    frame = pd.DataFrame({
        "issue_at_utc": [issue], "actual_posted": [issue + pd.Timedelta(minutes=17)],
        "dispatch_available": [issue - pd.Timedelta(minutes=6)], "outlook_versions": [2],
        "latest_posted": [issue - pd.Timedelta(minutes=6)],
        "previous_posted": [issue - pd.Timedelta(minutes=4)],
        "previous_run": [issue - pd.Timedelta(minutes=13)],
        "latest_run": [issue - pd.Timedelta(minutes=8)],
        "previous_mean": [500.], "latest_mean": [450.],
    })
    with pytest.raises(ValueError, match="paired outlook"):
        prepare(frame, PUBLISHED, 5)


def test_unpublished_training_settlement_is_rejected():
    fit_at = pd.Timestamp("2026-09-03T01:00Z")
    train = pd.DataFrame({"issue_at_utc": [fit_at - pd.Timedelta(minutes=15)],
                          "actual_posted": [fit_at + pd.Timedelta(minutes=2)]})
    with pytest.raises(ValueError, match="fit cutoff"):
        apply(pd.DataFrame(), train, "walk_forward", fit_at, PUBLISHED, 0)
