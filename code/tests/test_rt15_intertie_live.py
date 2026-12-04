import hashlib
import json

import pandas as pd

from powerforecast.rt15_intertie_live import SOURCE, features


def test_use_only_captured_dashboard_vintage(tmp_path):
    issue = pd.Timestamp("2026-11-16T18:15Z")
    latest = pd.Timestamp("2026-11-16T18:10Z")
    for tag, observed, new_north in [
        ("original", issue - pd.Timedelta(seconds=10), -120),
        ("revised", issue + pd.Timedelta(seconds=10), -180),
    ]:
        folder = tmp_path / "captures" / tag
        folder.mkdir(parents=True)
        body = {"lastUpdated": latest.isoformat(), "data": [
            {"updateTs": int((latest - pd.Timedelta(minutes=lag)).timestamp()),
             "dcE": 0, "dcL": 70, "dcN": north, "dcR": 0}
            for lag, north in [(15, -80), (5, -100), (0, new_north)]
        ]}
        blob = json.dumps(body).encode()
        (folder / "dashboard.json").write_bytes(blob)
        (folder / "source.json").write_text(json.dumps({
            "source": SOURCE, "observed_at_utc": observed.isoformat(),
            "updated_at_utc": latest.isoformat(), "sha256": hashlib.sha256(blob).hexdigest(),
        }))
    row = features(tmp_path, [issue]).iloc[0]
    assert row.north_import_mw == 120
    assert row.net_import_mw == 50
    assert row.north_import_change_5min_mw == 20
    assert row.north_import_change_15min_mw == 40
    assert "north_import_mw" not in features(tmp_path, [issue], receipt_minutes=5)
