import hashlib
import json
from pathlib import Path

import pandas as pd

from data_pipeline import DATA, ROOT, PRESERVED, build_hourly


def test_hourly_rebuild_preserves_targets_and_protected_columns():
    rebuilt = build_hourly()
    stored = pd.read_csv(DATA / "hourly_net_load.csv", low_memory=False)
    columns = rebuilt.select_dtypes("number").columns
    pd.testing.assert_frame_equal(rebuilt[columns], stored[columns], check_dtype=False)
    assert rebuilt.interval_start_utc.is_unique
    assert rebuilt.interval_start_utc.diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert rebuilt[["system_load_mw", "wind_mw", "solar_mw", "da_price", "rt_price"]].notna().all().all()
    protected = pd.read_parquet(DATA / "preserved/regional_load_and_storage.parquet")
    expected = protected.set_index("interval_start_utc").reindex(rebuilt.interval_start_utc)
    for column in PRESERVED:
        pd.testing.assert_series_equal(rebuilt[column].reset_index(drop=True), expected[column].reset_index(drop=True), check_names=False)


def test_raw_sources_and_protected_history_match_recorded_hashes():
    records = json.loads((DATA / "source_integrity.json").read_text())["files"]
    for entry in records:
        path = ROOT.parent / entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
