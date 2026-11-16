import pandas as pd

from powerforecast.rt15_prior_quarter import estimate


def test_prior_average_uses_carry_in_and_excludes_dispatch_released_after_issue():
    data = pd.DataFrame({
        "run": pd.to_datetime(
            ["2026-11-12T11:59Z", "2026-11-12T12:04Z", "2026-11-12T12:09Z", "2026-11-12T12:14Z"],
            utc=True),
        "published": pd.to_datetime(
            ["2026-11-12T11:59:20Z", "2026-11-12T12:04:20Z", "2026-11-12T12:09:20Z",
             "2026-11-12T12:15:01Z"], utc=True),
        "lmp": [10., 20., 30., 1000.],
        "doc_id": ["a", "b", "c", "too_late"],
        "sha256": ["aa", "bb", "cc", "dd"],
    })
    row = estimate([pd.Timestamp("2026-11-12T12:15Z")], data).iloc[0]
    assert row.previous_dispatch_proxy == (4*10 + 5*20 + 6*30) / 15
    assert row.proxy_run_docs == "a,b,c"
    assert row.proxy_latest_post == pd.Timestamp("2026-11-12T12:09:20Z")
