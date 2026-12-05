import json

import pandas as pd
import pytest

from powerforecast.rt15_storage_headroom import GROUPS, align, decode


def test_capacity_snapshot_verifies_clock_and_retains_dispatch_sign():
    observed = pd.Timestamp("2026-11-16T18:05:19Z")
    measured = pd.Timestamp("2026-11-16T12:05:05-06:00")
    data = {group: [["key", "value"], *[[name, -2 if "Decrease" in name else 3] for name in names]]
            for group, names in GROUPS.items()}
    raw = json.dumps({"lastUpdated": measured.isoformat(), "epoch": str(int(measured.timestamp())), "data": data})
    timestamp, values = decode(raw, observed)
    assert timestamp == measured
    assert values["esr_with_offer_increase_mw"] == 3
    assert values["esr_with_offer_decrease_mw"] == -2
    with pytest.raises(ValueError, match="monitor time"):
        decode(raw, measured - pd.Timedelta(seconds=1))


def test_capacity_change_uses_the_two_original_cutoffs():
    issue = pd.Timestamp("2026-11-16T18:30Z")
    raw = pd.DataFrame([
        {"observed_at_utc": issue - pd.Timedelta(minutes=lag), "sha256": str(lag),
         "updated_at_utc": issue - pd.Timedelta(minutes=lag, seconds=10),
         "esr_with_offer_increase_mw": mw}
        for lag, mw in [(17, 6000), (14, 3000), (2, 4500), (-1, 1000)]
    ])
    frame = align(raw, [issue, issue + pd.Timedelta(minutes=30)])
    assert frame.loc[0, "esr_with_offer_increase_mw"] == 4500
    assert frame.loc[0, "esr_with_offer_increase_change_15min_mw"] == -1500
    assert frame.loc[0, "previous_sha256"] == "17"
    assert pd.isna(frame.loc[1, "esr_with_offer_increase_mw"])
