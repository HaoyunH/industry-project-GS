import pandas as pd

from powerforecast.rt15_outlook_shape_events import ISSUE, MODELS, score_panel


def test_whole_event_comparison_requires_all_quarters_and_counts_high_price_drops(tmp_path):
    stamps = pd.date_range("2026-09-17T00:00Z", periods=11, freq="15min")
    prices = pd.Series([30., 30., 30., 30., 250., 480., 300., 150., 35., 32., 30.], index=stamps)
    rows = [{ISSUE: stamp, "actual": prices[stamp], "buffer": buffer,
             **dict.fromkeys(MODELS, prices[stamp]+8.)}
            for buffer in (0, 5) for stamp in stamps[4:8]
            if buffer == 0 or stamp != stamps[5]]
    score_panel(pd.DataFrame(rows), prices, tmp_path)

    coverage = pd.read_csv(tmp_path/"event_coverage.csv").set_index(["scope", "buffer"])
    assert coverage.eligible_whole_events.to_dict() == {
        ("per_buffer", 0): 1, ("both_buffers", 0): 0, ("per_buffer", 5): 0, ("both_buffers", 5): 0,
    }
    assert coverage.loc[("per_buffer", 0), "large_drop_quarters"] == 2
    detail = pd.read_csv(tmp_path/"whole_events.csv")
    assert len(detail) == 4
    assert ((detail.actual > 200) & (detail.realized_change <= -100)).sum() == 1
    metrics = pd.read_csv(tmp_path/"event_metrics.csv")
    drop = metrics.loc[metrics.cohort.eq("realized_drop_at_least_100")]
    assert set(drop.n) == {2}
    assert set(drop.mae) == {8.}
