import hashlib
import json

import pandas as pd

from powerforecast.rt15_grid_frequency import FREQUENCY, summarize


def test_frequency_summary_uses_only_original_vintage(tmp_path):
    issue = pd.Timestamp("2026-11-16T19:15Z")
    latest = issue-pd.Timedelta(minutes=1)
    points = pd.date_range(latest-pd.Timedelta(minutes=15), latest, freq="10s")

    def add_capture(name, received, final_hz):
        folder = tmp_path/"frequency"/"captures"/name
        folder.mkdir(parents=True)
        data = []
        services = []
        for stamp in points:
            local = stamp.tz_convert("America/Chicago")
            epoch = stamp.value // 1_000_000
            data.append({"timestamp": local.isoformat(), "interval": epoch,
                         "currentFrequency": final_hz if stamp == latest else 60.})
            services.append({"timestamp": str(local.tz_localize(None)), "interval": epoch,
                             "deployedRegUp": 4, "deployedRegDown": 0, "undeployedRegUp": 500,
                             "undeployedRegDown": 600, "rrs": 200, "ecrs": 100, "nsrs": 100})
        updated = latest-pd.Timedelta(seconds=7)
        blob = json.dumps({"lastUpdated": updated.isoformat(), "data": data, "ascapmon": services}).encode()
        (folder/"dashboard.json").write_bytes(blob)
        (folder/"source.json").write_text(json.dumps({"source": FREQUENCY, "observed_at_utc": received.isoformat(),
                                                      "updated_at_utc": updated.isoformat(),
                                                      "sha256": hashlib.sha256(blob).hexdigest()}))

    add_capture("001", issue-pd.Timedelta(seconds=10), 59.93)
    add_capture("002", issue+pd.Timedelta(seconds=10), 59.8)
    data = summarize(tmp_path, [issue], 0).iloc[0]
    assert data.frequency_min_5min_hz == 59.93
    assert data.frequency_hz == 59.93
    assert data.frequency_last_sample_utc == latest
    assert "frequency_hz" not in summarize(tmp_path, [issue], 5)
