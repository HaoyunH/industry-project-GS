import pandas as pd

from powerforecast.rt15_early_warning_windows import signals
from powerforecast.rt15_forward_holdout import COLLECTED, INTERVAL, PUBLISHED, RUN


def test_warning_uses_only_received_reports_for_the_requested_future_quarter():
    issue = pd.Timestamp("2026-09-16T22:30Z")
    dispatch = {"kind": "dispatch", INTERVAL: issue - pd.Timedelta(minutes=10),
                PUBLISHED: issue - pd.Timedelta(minutes=9), COLLECTED: issue - pd.Timedelta(minutes=8),
                "lmp_total": 150, "batch_sha256": "dispatch"}
    target_15 = issue + pd.Timedelta(minutes=15)
    target_30 = issue + pd.Timedelta(minutes=30)
    rows = [dispatch]
    for run_minutes, receipt_minutes, quotes in ((-12, -10, (220, 30)), (-7, -5, (240, 60)), (-2, 1, (10, 500))):
        for start, price in zip((target_15, target_30), quotes):
            for delivery in pd.date_range(start, periods=3, freq="5min"):
                rows.append({"kind": "outlook", INTERVAL: delivery, "node": "HB_NORTH", "lmp": price,
                             RUN: issue + pd.Timedelta(minutes=run_minutes),
                             PUBLISHED: issue + pd.Timedelta(minutes=run_minutes+1),
                             COLLECTED: issue + pd.Timedelta(minutes=receipt_minutes), "batch_sha256": "outlook"})
    prices = pd.Series([300, 70], index=[target_15, target_30])
    first, second = signals(pd.DataFrame(rows), [issue], COLLECTED, pd.Timedelta(minutes=5), prices, [target_15])
    assert first["two_reports_before_spike"] and first["onset"] and first["latest_price"] == 240
    assert not second["outlook"] and not second["onset"] and second["latest_price"] == 60
