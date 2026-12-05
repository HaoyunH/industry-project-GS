import pandas as pd

from powerforecast import rt15_amistad_live as live


def test_live_buffer_selects_two_matching_older_delivery_vintages(monkeypatch):
    issue = pd.Timestamp("2026-11-16T17:15Z")
    node, west, north = live.market.NODE, live.geography.WEST, live.market.HUB
    sky, eclipse = live.geography.PEERS

    def raw(feed, reports):
        rows = []
        for doc, minutes, price in reports:
            stamp = issue-pd.Timedelta(minutes=minutes)
            endings = [stamp] if feed == "sced" else pd.date_range(issue+live.rt_dispatch.FIVE, periods=3, freq="5min")
            rows.extend({"published": stamp, "run": stamp-pd.Timedelta(seconds=5), "doc_id": doc, "sha256": doc,
                         "ending": end, node: price, west: 50., north: 30., sky: 20., eclipse: 10.}
                        for end in endings)
        return pd.DataFrame(rows).sort_values("published")

    def mock_read(_, feed, __):
        if feed == "sced":
            return raw(feed, [("sced1", 9, 370.), ("sced2", 4, 340.)])
        return raw(feed, [("outlook1", 14, 180.), ("outlook2", 9, 150.), ("outlook3", 4, 325.)])

    monkeypatch.setattr(live.market, "read_clocked", mock_read)
    output = live.market_inputs(None, issue)
    assert output["0"]["forecasts"]["west_hub_split_moves"] == 340.
    assert output["5"]["forecasts"] == {"local_dispatch": 370., "two_large_gaps": 260., "west_hub_split_moves": 260.}
    assert output["5"]["reports"]["previous"]["doc"] == "outlook1"
    assert output["5"]["reports"]["latest"]["doc"] == "outlook2"
