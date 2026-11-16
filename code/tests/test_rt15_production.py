import numpy as np
import pandas as pd
import pytest

from powerforecast.rt15_fundamentals import PRODUCTS, align
from powerforecast.rt15_production import forecast


def sample():
    time = pd.Timestamp("2026-11-12 02:30Z")
    return {"issue_at_utc": time, "sced_last": 42., "last_settlement": 36.,
            "sced_published": time - pd.Timedelta(minutes=3),
            "rtd_published": pd.NaT, "last_settlement_published": time - pd.Timedelta(minutes=13),
            "adders_published_at_utc": pd.NaT, **{p + "_posted_at": pd.NaT for p in PRODUCTS}}


def test_fallback_prefers_sced_then_last_eligible_settlement():
    row = sample()
    assert forecast(row) == (42., "last_sced")
    row["sced_last"] = np.nan
    assert forecast(row) == (36., "last_settlement_fallback")
    row["last_settlement"] = np.nan
    with pytest.raises(ValueError, match="No fresh"):
        forecast(row)


def test_future_report_is_rejected_at_issue():
    row = sample()
    row["load_posted_at"] = row["issue_at_utc"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="load_posted_at"):
        forecast(row)


def test_same_hour_join_uses_latest_eligible_vintage():
    issue = pd.Timestamp("2026-11-12 02:30Z")
    frame = pd.DataFrame({"issue_at_utc": [issue]})
    hour = issue.floor("h")
    ledger = pd.DataFrame({"delivery_hour": [hour, hour, hour + pd.Timedelta(hours=1)],
                           "posted": [issue - pd.Timedelta(minutes=1),
                                      issue + pd.Timedelta(minutes=1), issue],
                           "doc_id": ["old", "future", "other hour"],
                           "sha256": ["fixture"] * 3, "value": [55000., 85000., 70000.]})
    result = align(frame, ledger, "load")
    assert result.loc[0, "load_mw"] == 55000.
    assert result.loc[0, "load_doc_id"] == "old"
