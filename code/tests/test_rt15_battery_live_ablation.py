import pandas as pd
import pytest

from powerforecast.rt15_battery_live_ablation import validate


def test_battery_replay_rejects_a_snapshot_first_seen_after_the_cutoff():
    before = {
        "mode": "live", "issue_at_utc": "2026-11-16T12:15:00Z", "generated_at_utc": "2026-11-16T12:15:05Z",
        "actual_posted_at": "2026-11-16T12:32:00Z", "battery_eligible": True,
        "battery_seen_at": "2026-11-16T12:14:59Z", "battery_measurement_at": "2026-11-16T12:10:00Z",
    }
    assert len(validate(pd.DataFrame([before]))) == 1
    with pytest.raises(ValueError, match="Battery capture"):
        validate(pd.DataFrame([before | {"battery_seen_at": "2026-11-16T12:15:01Z"}]))
