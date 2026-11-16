import pandas as pd

from powerforecast.rt15_amistad import HUB, NODE, design


def test_amistad_replay_only_admits_market_sources_before_buffer():
    issue = pd.Timestamp("2026-11-16T15:00Z")
    quarter_starts = pd.date_range(end=issue, periods=4, freq="15min")
    actual = pd.DataFrame({NODE: [110., 120., 130., 900.], HUB: [20., 21., 22., 23.],
                           "label_posted": quarter_starts+pd.Timedelta(minutes=17),
                           "label_doc": ["p1", "p2", "p3", "target"], "label_hash": ["hash"]*4},
                          index=quarter_starts)
    dispatch = pd.DataFrame({NODE: [220., 320., 800.], HUB: [20., 22., 23.],
                             "published": [issue-pd.Timedelta(minutes=m) for m in (12, 6, 4)],
                             "run": [issue-pd.Timedelta(minutes=m) for m in (13, 7, 5)],
                             "doc_id": ["s1", "s2", "s3"], "sha256": ["hash"]*3})
    outlook = pd.DataFrame([{"run": issue-pd.Timedelta(minutes=m+1), "published": issue-pd.Timedelta(minutes=m),
                             "ending": issue+pd.Timedelta(minutes=i*5), "doc_id": str(m), "sha256": "hash",
                             NODE: price, HUB: 25.}
                            for m, prices in [(7, [330., 335., 340.]), (4, [750., 800., 850.])]
                            for i, price in enumerate(prices, start=1)])
    row = design(actual, dispatch, outlook, 5).loc[issue]
    assert row.local_settlement == 120.
    assert row.local_dispatch == 320.
    assert row.local_change == 100.
    assert row.local_outlook == 335.
    assert row.previous_dispatch_doc == "s1"
    assert row.actual == 900.
