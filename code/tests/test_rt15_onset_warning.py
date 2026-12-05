import pandas as pd

from powerforecast.rt15_onset_warning import outcomes, warning_leads


def test_onset_window_counts_pre_event_warnings_once_per_episode():
    index = pd.date_range("2025-05-01", periods=8, freq="15min", tz="UTC")
    price = pd.Series([20, 20, 20, 20, 300, 280, 20, 20], index=index)
    event = pd.DataFrame({"phase": ["onset", "peak"], "quarter": [index[4], index[4]]})
    labels = outcomes(index, event, price)
    assert list(labels.index[labels.onset_next_30min]) == list(index[2:5])
    assert list(labels.index[labels.onset_15_to_30min_ahead]) == list(index[2:4])
    assert list(labels.index[labels.spike_now]) == list(index[4:6])
    alerts = warning_leads(labels.onset_next_30min, pd.DatetimeIndex([index[4]]))
    assert len(alerts) == 1
    assert alerts.iloc[0, 1:].all()
