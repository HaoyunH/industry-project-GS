from types import SimpleNamespace

import pandas as pd

from powerforecast import rt15_interties as ties


def test_intertie_signs_and_missing_schedule(monkeypatch):
    raw = pd.DataFrame({
        "DC_Tie": ["DC_L", "DC_N"],
        "GMT_Interval_Ending": ["11/12/2026 04:30"] * 2,
        "MW": [70, 220],
        "Import_Export": ["EXPORT", "IMPORT"],
    })
    monkeypatch.setattr(ties, "read_payload", lambda blob: raw)
    doc = SimpleNamespace(DocID="schedule", posted=pd.Timestamp("2026-11-12T04:05Z"))
    plan = ties.normalize(b"fixture", "schedule", doc).iloc[0]
    assert plan.DC_L == -70
    assert plan.DC_N == 220
    assert pd.isna(plan.DC_E)


def test_intertie_schedule_uses_delivery_end_and_publication_cutoff():
    issue = pd.Timestamp("2026-11-12T04:15Z")
    actual = pd.DataFrame([
        {"stamp": issue - pd.Timedelta(minutes=6), "posted": issue - pd.Timedelta(minutes=5),
         "doc_id": "actual", "sha256": "fixture", **dict(zip(ties.TIES, [0, -70, 218, -30]))},
    ])
    rows = []
    for key, publication, ending, laredo in [
        ("old", "03:05", "04:30", -70),
        ("available", "04:05", "04:30", -70),
        ("wrong_delivery", "04:05", "04:15", -10),
        ("too_late", "04:16", "04:30", 0),
    ]:
        rows.append({"stamp": pd.Timestamp(f"2026-11-12T{ending}Z"),
                     "posted": pd.Timestamp(f"2026-11-12T{publication}Z"),
                     "doc_id": key, "sha256": "fixture", "DC_E": float("nan"),
                     "DC_L": laredo, "DC_N": 220, "DC_R": -30})
    result = ties.align([issue], actual, pd.DataFrame(rows), 5).iloc[0]
    assert result.actual_doc_id == "actual"
    assert result.schedule_doc_id == "available"
    assert result.schedule_previous_doc_id == "old"
    assert result.schedule_reported_net_import_mw == 120
    assert result.schedule_reported_net_revision_mw == 0
    assert result.schedule_reported_ties == 3
