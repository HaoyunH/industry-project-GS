import pandas as pd
import pytest

from powerforecast.evening_availability import ADEQUACY, combine_forecasts, revisions


def test_overlay_routes_central_evening_and_falls_back_for_missing_reports():
    # November standard time: 01:00 UTC is 19:00 on the previous Central day.
    delivery = pd.Series(pd.to_datetime(["2026-11-12T00:00Z", "2026-11-12T01:00Z",
                                         "2026-11-12T02:00Z", "2026-11-12T04:00Z"]))
    actual = combine_forecasts(delivery, pd.Series([True, True, False, True]),
                               pd.Series([31] * 4), pd.Series([44] * 4), pd.Series([25] * 4))
    assert actual.tolist() == [31, 44, 25, 31]


def test_revision_requires_publication_before_previous_local_cutoff():
    frame = pd.DataFrame({"issue_at_utc": pd.to_datetime(["2026-11-01T15:00Z"]),
                          "delivery_start_utc": pd.to_datetime(["2026-11-03T01:00Z"]),
                          **dict.fromkeys(ADEQUACY, [18000.])})
    # On the prior day Central was still on daylight time, so 09:00 was 14:00 UTC.
    ledger = pd.DataFrame({"delivery_start_utc": frame.delivery_start_utc,
                           "vintage_issue_at_utc": pd.to_datetime(["2026-10-31T14:00Z"]),
                           "vintage_posted_at_utc": pd.to_datetime(["2026-10-31T13:30Z"]),
                           "vintage_docid": ["1"], "vintage_sha256": ["fixture"],
                           **dict.fromkeys(ADEQUACY, [17000.])})
    change, _ = revisions(frame, ledger)
    assert change.revision_gw_AvailCapReserve.iloc[0] == 1
    ledger["vintage_posted_at_utc"] = pd.to_datetime(["2026-10-31T14:01Z"])
    with pytest.raises(ValueError, match="earlier cutoff"):
        revisions(frame, ledger)
