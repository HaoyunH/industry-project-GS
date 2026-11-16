import json

import pandas as pd

from powerforecast.paper_rt15_reserve_tail import complete_events
from powerforecast.rt15_curve_results import closed_episodes, run
from powerforecast.rt15_curve_shadow import VARIANTS
from powerforecast.rt15_geography_shadow import MODELS, sha


def test_live_event_scoring_requires_a_closed_settlement_window_and_all_forecasts():
    times = pd.date_range("2026-11-16T15:00Z", periods=12, freq="15min")
    prices = pd.Series(30., index=times)
    prices.iloc[[4, 6]] = [260., 420.]

    assert closed_episodes(prices.iloc[:10]).empty
    assert closed_episodes(prices.drop(times[2])).empty
    event = closed_episodes(prices)
    assert event.phase.tolist() == ["onset", "peak", "first_sub_200"]
    assert event.quarter.tolist() == [times[4], times[6], times[7]]
    assert complete_events(event, times.delete(5)).empty
    assert len(complete_events(event, times[4:8])) == 3


def test_prospective_scores_compare_on_common_settled_rows_and_exclude_replays(tmp_path):
    manifest = b"{}"
    (tmp_path/"frozen_models.json").write_bytes(manifest)
    cutoffs = pd.date_range("2026-11-16T16:00Z", periods=3, freq="15min")
    records = []
    for idx, issue in enumerate(cutoffs):
        mode = "live" if idx < 2 else "replay"
        amount = 30. + 10 * idx
        forecasts = dict.fromkeys(MODELS, 28.)
        for delay in ((1, 5) if idx != 1 else (1,)):
            forecasts.update({f"curve_{delay}min_{name}": 29. for name in VARIANTS})
        record = {"mode": mode, "issue_at_utc": issue.isoformat(), "predictions": forecasts,
                  "curve_provenance": {"manifest_sha256": sha(manifest)}}
        blob = json.dumps(record).encode()
        folder = tmp_path/mode/issue.strftime("%Y%m%dT%H%MZ")
        folder.mkdir(parents=True)
        (folder/"forecast.json").write_bytes(blob)
        records.append({"issue_at_utc": issue, "mode": mode, "forecast_sha256": sha(blob),
                        "generated_at_utc": issue+pd.Timedelta(seconds=15),
                        "actual_posted_at": issue+pd.Timedelta(minutes=17), "actual": amount,
                        "settlement_status": "settled", **forecasts})
    pd.DataFrame(records).to_csv(tmp_path/"settlement_audit.csv", index=False)
    original = tmp_path/"first_settlements.csv"
    pd.DataFrame({"delivery_start_utc": cutoffs, "published_at_utc": cutoffs+pd.Timedelta(minutes=17),
                  "price": [30., 40., 50.]}).to_csv(original, index=False)
    output = tmp_path/"scores"

    run(tmp_path, original, output)

    coverage = pd.read_csv(output/"coverage.csv").set_index("dispatch_buffer")
    assert coverage.matched_records.to_dict() == {"1": 2, "5": 1, "both": 1}
    results = pd.read_csv(output/"metrics.csv")
    baseline = results.loc[results.model.eq("latest_dispatch")].set_index("dispatch_buffer")
    assert baseline.mae.to_dict() == {"1": 7., "5": 2., "both": 2.}
