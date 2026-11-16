import hashlib
import json

import numpy as np
import pandas as pd

from powerforecast.rt15_battery import attach, snapshot
from powerforecast.rt15_battery_shadow import BATTERY, MARKET, evaluate


def test_battery_ramp_uses_only_history_in_an_already_seen_snapshot(tmp_path):
    def observation(at, net):
        time = pd.Timestamp(at, tz="UTC")
        return {"timestamp": time.isoformat(), "epoch": time.value // 1_000_000,
                "totalCharging": min(net, 0), "totalDischarging": max(net, 0), "netOutput": net}

    data = {"lastUpdated": "2026-11-16T06:13Z",
            "previousDay": {"data": [observation("2026-11-16 05:55", -400)]},
            "currentDay": {"data": [observation("2026-11-16 06:10", 100),
                                    observation("2026-11-16 06:15", 900)]}}
    raw = json.dumps(data).encode()
    (tmp_path / "dashboard.json").write_bytes(raw)
    (tmp_path / "source.json").write_text(json.dumps({"captured_at_utc": "2026-11-16T06:14Z",
                                                      "sha256": hashlib.sha256(raw).hexdigest()}))
    rows = attach(["2026-11-16T06:13Z", "2026-11-16T06:15Z", "2026-11-16T06:30Z"], snapshot(tmp_path))
    assert rows.battery_net_mw.isna().tolist() == [True, False, True]
    assert rows.battery_net_mw.iloc[1] == 100
    assert rows.battery_net_change_15m_mw.iloc[1] == 500
    assert rows.battery_net_change_60m_mw.isna().all()
    assert rows.battery_net_change_15m_mw.isna().tolist() == [True, False, True]


def test_battery_ablation_matches_rows_and_gates_training_labels(tmp_path):
    time = pd.date_range("2026-11-16T00:00Z", periods=40, freq="15min")
    x = np.arange(len(time), dtype=float)
    features = {name: np.sin(x / (i+2)) for i, name in enumerate(MARKET + BATTERY)}
    data = pd.DataFrame({"issue_at_utc": time, "actual_posted_at": time + pd.Timedelta(minutes=18),
                         "actual": 40 + x/6, "latest_dispatch": 35 + x/7, **features})
    data.loc[21, BATTERY[0]] = np.nan
    source = tmp_path / "matched.csv"
    data.to_csv(source, index=False)
    evaluate(source, time[20], tmp_path)
    metrics = pd.read_csv(tmp_path / "battery_model_metrics.csv")
    assert metrics.n_train.eq(19).all()
    assert metrics.n.eq(19).all()
