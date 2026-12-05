import pandas as pd

from powerforecast.rt15_peer_decomposition import PEERS, peer_design


def test_peer_features_only_use_older_settlements():
    times = pd.date_range("2026-11-12T03:30Z", periods=4, freq="15min")
    hubs = pd.DataFrame({PEERS[0]: [11, 18, 29, 250],
                         PEERS[1]: [12, 20, 36, 900],
                         PEERS[2]: [13, 24, 56, 5100]}, index=times)
    base = pd.DataFrame({"actual": [340], "target_system": [240], "older_system_price": [11],
                         "lag_2": [26]}, index=times[-1:])
    expanded, features = peer_design(base, hubs)
    row = expanded.iloc[0]
    assert row.older_peer_system == 9
    assert row.older_north_peer == 6
    assert row.hb_west_deviation_change == 3
    assert row.target_system + row.target_peer_system + row.target_north_peer == row.actual
    revised = hubs.copy()
    revised.loc[times[2]:, PEERS] *= 2
    pd.testing.assert_frame_equal(expanded[features], peer_design(base, revised)[0][features])
