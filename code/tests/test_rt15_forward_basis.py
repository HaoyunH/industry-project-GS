import pandas as pd
import pytest

from powerforecast.rt15_forward_basis import as_of, component_candidates


def test_paired_source_selection_respects_buffer_and_delivery_grid():
    issue = pd.Timestamp("2026-11-12T04:15Z")
    delivery = pd.date_range(issue + pd.Timedelta(minutes=5), periods=3, freq="5min")
    rows = []
    for age, price, incomplete in [(12, 100, False), (7, 200, False), (2, 300, False), (1, 400, True), (-1, 500, False)]:
        posted = issue - pd.Timedelta(minutes=age)
        report = pd.DataFrame({"lmp": price}, index=delivery[:-1] if incomplete else delivery)
        rows.append((posted, posted - pd.Timedelta(seconds=1), report,
                     (posted, "system", "system_hash"), (posted, "north", "north_hash")))
    issue_frame = pd.DataFrame({"issue_at_utc": [issue]})
    unbuffered = as_of(issue_frame, rows).iloc[0]
    assert unbuffered.current_lmp == 300
    assert unbuffered.previous_lmp == 200
    buffered = as_of(issue_frame, rows, receipt_delay=pd.Timedelta(minutes=5)).iloc[0]
    assert buffered.current_lmp == 200
    assert buffered.previous_lmp == 100


def test_combined_forecast_falls_back_until_both_components_fall():
    data = pd.DataFrame({"paired_revision": [True, False, True], "SystemLambda": 300.,
                         "current_SystemLambda": 310., "previous_SystemLambda": 410.,
                         "current_north_minus_projected_system": [0., 0., 120.],
                         "previous_north_minus_projected_system": 80.,
                         "current_lmp": 400., "previous_lmp": 560.,
                         "current_RTRDPA": 90., "RTRDPA": 25.,
                         "prior_stress_rule": 450.})
    prediction = component_candidates(data)["combined_decay_and_adder"]
    assert list(prediction) == pytest.approx([245., 450., 450.])


def test_matched_pair_waits_for_the_later_report(tmp_path, monkeypatch):
    from powerforecast import rt15_forward_basis as basis

    run = pd.Timestamp("2026-11-12T04:05Z")
    issue = pd.Timestamp("2026-11-12T04:15Z")
    endings = pd.date_range(issue+pd.Timedelta(minutes=5), periods=3, freq="5min")
    early = issue-pd.Timedelta(minutes=2)
    late = issue+pd.Timedelta(seconds=1)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "system.zip").write_bytes(b"original")
    north = pd.DataFrame({"ending": endings, "lmp": 300., "run": run,
                          "published": early, "doc_id": "north", "sha256": "north_hash"})
    monkeypatch.setattr(basis, "listing", lambda *_: pd.DataFrame({"DocID": ["system"], "posted": [late]}))
    monkeypatch.setattr(basis, "parse", lambda *_: (
        run, pd.DataFrame({"SystemLambda": 200., "RTRDPA": 10.}, index=endings),
    ))
    monkeypatch.setattr(pd, "read_parquet", lambda *_: north)
    pairs = basis.combine(tmp_path, [tmp_path / "north.parquet"])
    assert pairs[0][0] == late
    assert basis.as_of(pd.DataFrame({"issue_at_utc": [issue]}), pairs).empty
