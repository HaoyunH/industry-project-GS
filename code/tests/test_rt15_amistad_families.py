import pandas as pd

from powerforecast.rt15_amistad_families import add_history
from powerforecast.rt15_amistad import NODE


def test_settlement_sequence_uses_each_original_release_clock():
    issue = pd.Timestamp("2026-11-16T10:00Z")
    grid = pd.date_range(end=issue-pd.Timedelta(minutes=15), periods=18, freq="15min")
    labels = pd.DataFrame({NODE: list(range(18)), "label_posted": grid+pd.Timedelta(minutes=17)}, index=grid)
    frame = pd.DataFrame({"cutoff": [issue-pd.Timedelta(minutes=5)]}, index=[issue])
    result = add_history(frame.copy(), labels)
    assert result.lag_2.item() == 16
    assert result.lag_17.item() == 1
    labels.loc[grid[-2], "label_posted"] = issue-pd.Timedelta(minutes=2)
    result = add_history(frame, labels)
    assert pd.isna(result.lag_2.item())
    assert result.lag_3.item() == 15
