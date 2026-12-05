import pandas as pd
import pytest

from powerforecast.rt15_dispatch_headroom import align


def test_headroom_moves_use_separate_publication_cutoffs():
    issue = pd.Timestamp("2026-11-12T04:15Z")
    records = pd.DataFrame({
        "run": pd.to_datetime(["2026-11-12T03:50Z", "2026-11-12T03:55Z", "2026-11-12T04:05Z",
                               "2026-11-12T04:10Z", "2026-11-12T04:14Z"], utc=True),
        "posted": pd.to_datetime(["2026-11-12T03:51Z", "2026-11-12T03:56Z", "2026-11-12T04:06Z",
                                  "2026-11-12T04:11Z", "2026-11-12T04:16Z"], utc=True),
        "upper_mw": [70_000, 69_000, 68_000, 67_000, 1_000_000],
        "required_mw": [50_000, 50_100, 50_300, 51_000, 1_000_000],
        "lower_mw": [30_000] * 5, "status": ["available"] * 5,
        "doc_id": list("abcde"), "sha256": ["fixture"] * 5,
    })
    immediate = align([issue], records, pd.Timedelta(0)).iloc[0]
    delayed = align([issue], records, pd.Timedelta(minutes=5)).iloc[0]
    assert (immediate.previous_doc_id, immediate.current_doc_id) == ("b", "d")
    assert (delayed.previous_doc_id, delayed.current_doc_id) == ("a", "c")
    assert immediate.upward_gw == 16
    assert immediate.downward_gw == 21
    assert delayed.upward_loss_gw == pytest.approx(2.3)
    assert delayed.dispatch_limit_loss_gw == pytest.approx(2.0)
    assert delayed.dispatch_requirement_rise_gw == pytest.approx(0.3)
