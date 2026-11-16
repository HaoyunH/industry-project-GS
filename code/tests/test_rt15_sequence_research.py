import numpy as np
import pandas as pd

from powerforecast.rt15_battery import attach
from powerforecast.rt15_sequence_research import sequences
from powerforecast.rt15_tree_ablation import settlement_lags


def test_sequence_has_no_future_rows_and_rejects_gaps():
    ts = pd.to_datetime(["2026-11-10T01:00Z", "2026-11-10T01:15Z", "2026-11-10T01:45Z"])
    cube, admitted = sequences(pd.DataFrame({"price": [12, 18, 50]}, index=ts), ["price"], 2)
    assert admitted.tolist() == [False, True, False]
    np.testing.assert_array_equal(cube[1, :, 0], [12, 18])


def test_battery_measurement_requires_available_snapshot_and_freshness():
    issues = pd.date_range("2026-11-10T01:00Z", periods=3, freq="15min")
    ledger = pd.DataFrame({"battery_measurement_at": [issues[0]],
                           "battery_seen_at": [issues[0] + pd.Timedelta(minutes=2)],
                           "battery_charge_mw": [5], "battery_discharge_mw": [15], "battery_net_mw": [10]})
    values = attach(issues, ledger).battery_net_mw
    assert values.isna().tolist() == [True, False, True]
    assert values.iloc[1] == 10


def test_settlement_lag_requires_publication_by_issue(tmp_path):
    issue = pd.Timestamp("2026-11-10T02:00Z")
    ledger = pd.DataFrame({"delivery_start_utc": [issue - pd.Timedelta(minutes=30),
                                                   issue - pd.Timedelta(minutes=45)],
                           "published_at_utc": [issue + pd.Timedelta(seconds=1),
                                                issue - pd.Timedelta(minutes=10)],
                           "price": [200, 30]})
    file = tmp_path / "sp.csv"
    ledger.to_csv(file, index=False)
    lag, stamp = settlement_lags(pd.DataFrame({"issue_at_utc": [issue]}), file)
    assert lag.settled_lag2.isna().all()
    assert lag.settled_lag3.iloc[0] == 30
    assert stamp.iloc[0] == ledger.published_at_utc.iloc[1]


def test_lookahead_revision_compares_same_quarter_before_issue():
    from powerforecast.rt15_frozen_replay import revisions
    issue = pd.Timestamp("2026-11-12T04:15Z")
    minutes = pd.Timedelta(minutes=5)
    earlier, latest, late = issue - 2 * minutes, issue - minutes, issue + pd.Timedelta(seconds=1)
    ledger = pd.DataFrame([
        dict(published=published, ending=issue + j * minutes, lmp=price)
        for published, price in [(earlier, 850), (latest, 580), (late, 250)]
        for j in (1, 2, 3)
    ] + [dict(published=latest, ending=issue + 4 * minutes, lmp=1)])
    revision, = revisions([issue], ledger).itertuples(index=False)
    assert revision.rtd_latest_posted == latest
    assert revision.rtd_earlier_posted == earlier
    assert revision.rtd_update == -270


def test_observed_fundamentals_ignore_measurements_ending_after_publication():
    from io import BytesIO
    from zipfile import ZipFile
    from powerforecast.rt15_observed_fundamentals import observation

    rows = ("INTERVAL_ENDING,SYSTEM_WIDE_GEN,DSTFlag\n"
            "11/11/2026 22:00,9000,N\n11/11/2026 22:15,10000,N\n11/11/2026 22:20,30000,N\n")
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("wind.csv", rows)
    result = observation("actual_wind", buf.getvalue(),
                         {"posted": pd.Timestamp("2026-11-12T04:17Z"), "DocID": "test"})
    assert result["actual_wind_gw"] == 10
    assert result["actual_wind_change_gw"] == 1
