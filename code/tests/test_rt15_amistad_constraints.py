import pandas as pd

from powerforecast.rt15_amistad_constraints import LINE, align, predict


def test_constraint_decay_uses_publication_time_even_for_past_dispatch_runs():
    cutoff = pd.Timestamp("2026-11-16T17:10Z")
    releases = pd.to_datetime(["2026-11-16T16:05Z", "2026-11-16T17:05Z", "2026-11-16T18:05Z"])
    dispatch_runs = pd.to_datetime(["2026-11-16T15:55Z", "2026-11-16T16:55Z", "2026-11-16T17:06Z"])
    sources = pd.DataFrame({"posted": releases, "run": dispatch_runs, "doc": ["a", "b", "c"],
                            "sha256": ["digest"]*3, LINE: [300., 300., 20.]})
    market = pd.DataFrame({"cutoff": [cutoff, cutoff+pd.Timedelta(hours=1)], "local_dispatch": [350., 350.],
                           "west_hub_dispatch": [50., 50.], "west_hub_split_moves": [345., 345.]})
    frame = predict(align(market, sources))
    assert frame.doc.tolist() == ["b", "c"]
    assert frame.confirmed_decay.tolist() == [False, True]
    assert frame.line_decay.tolist() == [350., 250.]
