import pandas as pd

from powerforecast.rt15_feed_readiness import paired_receipts


def test_usable_dispatch_and_adder_require_the_same_dispatch_run():
    issue = pd.Timestamp("2026-11-16T21:00Z")
    different = pd.DataFrame({
        "issue_at_utc": [issue]*3,
        "run": [issue+pd.Timedelta(seconds=17), issue+pd.Timedelta(seconds=18), issue+pd.Timedelta(seconds=17)],
        "feed": ["dispatch", "energy_adder", "energy_adder"],
        "parsed_at": [issue+pd.Timedelta(seconds=s) for s in (25, 27, 32)],
    })
    assert paired_receipts(different).item() == issue+pd.Timedelta(seconds=32)


def test_display_comparison_uses_parse_time_not_market_run(tmp_path):
    import json

    from powerforecast.rt15_dispatch_display import decode
    from powerforecast.rt15_feed_readiness import compare_display
    from powerforecast.rt15_geography_shadow import sha

    issue = pd.Timestamp("2026-11-16T21:15Z")
    folder = tmp_path/"dispatch_display"/"20261116T2115Z"
    folder.mkdir(parents=True)
    content = b"""Last Updated: Nov 16, 2026 15:15:21
    Price Adders RTRDPA: $0.00
    <table><tr><td>AMISTAD_ALL</td><td>100</td><td>-</td><td>100</td></tr>
    <tr><td>HB_NORTH</td><td>20</td><td>-</td><td>20</td></tr></table>"""
    (folder/"36.html").write_bytes(content)
    received = issue+pd.Timedelta(seconds=36)
    record = decode(content, received) | {
        "issue_at_utc": str(issue), "received_at": str(received), "parsed_at": str(received+pd.Timedelta(seconds=.2)),
        "sha256": sha(content), "path": "36.html",
    }
    (folder/"36.json").write_text(json.dumps(record))
    compare_display(tmp_path, [issue], pd.Series([issue+pd.Timedelta(seconds=28)], index=[issue]))
    score = pd.read_csv(tmp_path/"display_and_zip_deadlines.csv").iloc[0]
    assert not score.display_ready_by_30s
    assert score.zip_pair_ready_by_30s
    assert score.display_new_run_seconds == 36.2
