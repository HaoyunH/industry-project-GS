import json

import pandas as pd
import pytest

from powerforecast.rt15_outlook_shape_live import market_inputs, results, rule_hashes, sha


def test_live_forecast_audits_source_cutoffs_and_rejects_modified_predictions(tmp_path):
    issue = pd.Timestamp("2026-09-17T01:30Z")
    key = issue.strftime("%Y%m%dT%H%MZ")
    market, output = tmp_path/"market", tmp_path/"predictions"
    folder = market/"live"/key
    folder.mkdir(parents=True)
    output.mkdir()

    def source(feed, doc, run, posted, values):
        root = folder/feed
        root.mkdir(exist_ok=True)
        content = doc.encode()
        (root/f"{doc}.zip").write_bytes(content)
        return [{"run": issue-pd.Timedelta(minutes=run), "published": issue-pd.Timedelta(minutes=posted),
                 "ending": issue+pd.Timedelta(minutes=5*i), "lmp": price, "doc_id": doc, "sha256": sha(content)}
                for i, price in enumerate(values, start=1)]

    mark = issue+pd.Timedelta(seconds=8)
    parent = folder/"forecast.json"
    parent.write_text(json.dumps({"mode": "live", "issue_at_utc": str(issue), "generated_at_utc": str(mark)}))
    dispatch = source("sced", "d", 7, 6, [417.42])
    outlook = (source("rtd", "a", 13, 12, [560., 540., 520.])
               + source("rtd", "b", 8, 7, [552.44, 440.22, 404.77])
               + source("rtd", "c", 4, 3, [500., 510., 520.]))
    pd.DataFrame(dispatch).to_parquet(folder/"sced_north.parquet")
    pd.DataFrame(outlook).to_parquet(folder/"rtd_north.parquet")
    clocks, generated = market_inputs(folder, issue)
    assert generated == mark
    assert [x["docs"] for x in clocks["0"]["versions"]] == [["b"], ["c"]]
    assert [x["docs"] for x in clocks["5"]["versions"]] == [["a"], ["b"]]
    assert clocks["5"]["confirmed"]
    assert clocks["5"]["forecasts"]["full_confirmed_curve"] == pytest.approx(317.42)

    manifest = output/"manifest.json"
    manifest.write_text(json.dumps({"sha256": rule_hashes(), "frozen_at": str(issue-pd.Timedelta(minutes=20))}))
    path = output/f"{key}.json"
    record = {"issue_at_utc": str(issue), "generated_at_utc": str(mark+pd.Timedelta(seconds=2)),
              "manifest_sha256": sha(manifest.read_bytes()), "market_sha256": sha(parent.read_bytes()),
              "clocks": clocks}
    path.write_text(json.dumps(record))
    labels = market/"settlements"
    (labels/"raw").mkdir(parents=True)
    (labels/"raw"/"label.zip").write_bytes(b"settlement")
    pd.DataFrame([{"delivery_start_utc": issue, "published_at_utc": issue+pd.Timedelta(minutes=17),
                   "price": 298.75, "document_id": "label", "sha256": sha(b"settlement")}]).to_csv(
        labels/"original_publications.csv", index=False
    )
    results(market, output)
    scored = pd.read_csv(output/"prospective_metrics.csv")
    result = scored.loc[scored.buffer.eq(5) & scored.model.eq("full_confirmed_curve")]
    assert result.mae.item() == pytest.approx(18.67)
    record["clocks"]["5"]["forecasts"]["full_confirmed_curve"] = 298.75
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="failed its audit"):
        results(market, output)
