import hashlib
import json

import pandas as pd
import pytest

from powerforecast.rt15_release_latency import summarize


def test_publication_and_receipt_measurements_are_distinct(tmp_path):
    folder = tmp_path/"20261116T2100Z"
    folder.mkdir()
    content = b"original report"
    zip_path = folder/"dispatch_123.zip"
    zip_path.write_bytes(content)
    issue = pd.Timestamp("2026-11-16T21:00Z")

    def stamp(seconds):
        return str(issue+pd.Timedelta(seconds=seconds))

    item = {"feed": "dispatch", "document_id": "123", "issue_at_utc": str(issue),
            "published": stamp(21), "listed_at": stamp(28.5), "zip_requested_at": stamp(28.6),
            "zip_received_at": stamp(29.2), "parsed_at": stamp(29.4),
            "zip_sha256": hashlib.sha256(content).hexdigest()}
    (folder/"dispatch_123_receipt.json").write_text(json.dumps(item))
    for poll, time, docs in [(20, 20.4, []), (28, 28.5, [{"document_id": "123"}])]:
        (folder/f"dispatch_{poll}.json").write_text(json.dumps(
            {"listing_received_at": stamp(time), "new_quarter_documents": docs}
        ))
    summarize(tmp_path)
    result = pd.read_csv(tmp_path/"observed_report_latency.csv").iloc[0]
    assert result.publication_to_first_seen_seconds == pytest.approx(7.5)
    assert result.publication_to_first_parse_seconds == pytest.approx(8.4)
    assert result.quarter_to_first_parse_seconds == pytest.approx(29.4)
    zip_path.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="changed after receipt"):
        summarize(tmp_path)
