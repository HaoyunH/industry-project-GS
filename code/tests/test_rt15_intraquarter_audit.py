import pandas as pd

from powerforecast.rt15_intraquarter_audit import observed_area


def test_a_dispatch_run_enters_the_area_only_after_publication():
    start = pd.Timestamp("2026-11-12T04:15Z")
    data = pd.DataFrame({
        "run": [start - pd.Timedelta(minutes=5), start + pd.Timedelta(seconds=23)],
        "published": [start - pd.Timedelta(minutes=4), start + pd.Timedelta(seconds=26)],
        "lmp": [600., 250.], "doc_id": ["earlier", "new"], "sha256": ["hash1", "hash2"],
    })
    early = observed_area(start, start + pd.Timedelta(seconds=24), data)
    later = observed_area(start, start + pd.Timedelta(seconds=30), data)
    assert early["past_price_seconds"] == 24*600
    assert early["dispatch_docs"] == "earlier"
    assert later["past_price_seconds"] == 23*600 + 7*250
    assert later["dispatch_docs"] == "earlier|new"
