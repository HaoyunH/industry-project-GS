"""Check replay identity and preservation of the original generated forecast."""
import json

import pandas as pd
import pytest

from powerforecast.rt15_geography_shadow import record, settlement_audit
from powerforecast.rt15_geography_blend import weights


def test_record_will_not_overwrite_an_existing_issue(tmp_path):
    issue = "2026-11-12T04:15Z"
    folder = tmp_path / "replays" / "20261112T0415Z"
    folder.mkdir(parents=True)
    forecast = folder / "forecast.json"
    forecast.write_text("earlier record")
    with pytest.raises(FileExistsError):
        record(tmp_path, replay_issue=issue)
    assert forecast.read_text() == "earlier record"


def test_settlement_audit_rejects_a_future_market_publication(tmp_path):
    record_path = tmp_path / "replays" / "20261112T0415Z"
    record_path.mkdir(parents=True)
    (record_path / "forecast.json").write_text(json.dumps({
        "mode": "original_publication_replay", "issue_at_utc": "2026-11-12T04:15:00Z",
        "delivery_end_utc": "2026-11-12T04:30:00Z", "generated_at_utc": "2026-11-12T04:50:00Z",
        "source_metadata": {"rtd_published": "2026-11-12T04:15:01Z"},
    }))
    actuals = tmp_path / "original_publications.csv"
    pd.DataFrame([{"delivery_start_utc": "2026-11-12T04:15:00Z", "price": 35.5,
                   "published_at_utc": "2026-11-12T04:32:00Z", "document_id": "93",
                   "sha256": "unknown"}]).to_csv(actuals, index=False)
    with pytest.raises(ValueError, match="Post-cutoff source"):
        settlement_audit(tmp_path, actuals)


def test_calibrated_blend_keeps_weights_on_candidate_prices():
    fitting = [[10., 14.], [20., 28.], [30., 42.]]
    fitted = weights(fitting, [11., 22., 33.])
    assert fitted.tolist() == pytest.approx([.75, .25])
