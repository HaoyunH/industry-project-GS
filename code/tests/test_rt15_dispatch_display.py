import pandas as pd
import pytest

from powerforecast.rt15_dispatch_display import decode


def test_dispatch_display_parses_report_timing_and_prices():
    content = b"""<b>Last Updated:</b>&nbsp; Nov 16, 2026 15:00:21
    <p>Price Adders RTRDPA: $3.17</p>
    <table><tr><td>AMISTAD_ALL</td><td>300.00</td><td>-</td><td>303.17</td><td>-</td></tr>
    <tr><td>HB_NORTH</td><td>-10.00</td><td>-</td><td>-6.83</td><td>-</td></tr></table>"""
    read_at = pd.Timestamp("2026-11-16T21:00:29Z")
    row = decode(content, read_at)
    assert row["display_time_utc"] == "2026-11-16 21:00:21+00:00"
    assert row["settlement_points"]["HB_NORTH"]["adjusted_lmp"] == -6.83
    with pytest.raises(ValueError, match="later than receipt"):
        decode(content, read_at-pd.Timedelta(seconds=10))
    with pytest.raises(ValueError, match="disagrees"):
        decode(content.replace(b"303.17", b"301.17"), read_at)
