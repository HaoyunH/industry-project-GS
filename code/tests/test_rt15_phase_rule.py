"""Check direction and timing for the frozen phase rule."""
import pandas as pd
import pytest

from powerforecast.rt15_phase_rule import predict


def test_two_sided_rule_moves_only_with_stress_and_aligned_revision():
    issue = pd.Timestamp("2026-11-12T04:15Z")
    latest = issue - pd.Timedelta(minutes=5)
    prior = issue - pd.Timedelta(minutes=10)
    frame = pd.DataFrame({
        "issue_at_utc": [issue] * 3, "rtd_published": [latest] * 3,
        "rtd_latest_posted": [latest] * 3, "rtd_earlier_posted": [prior] * 3,
        "rtd_latest_mean": [300., 100., 300.], "rtd_mean": [300., 100., 300.],
        "SystemLambda": [220., 220., 30.], "rtd_update": [60., -60., 60.],
        "sced_last": [200.] * 3, "prior_stress_rule": [220., 180., 200.],
    })
    result = predict(frame)
    assert result.down_only.tolist() == [220., 150., 200.]
    assert result.two_sided.tolist() == [260., 150., 200.]
    frame.loc[0, ["rtd_latest_posted", "rtd_published"]] = issue + pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="pre-issue"):
        predict(frame)
