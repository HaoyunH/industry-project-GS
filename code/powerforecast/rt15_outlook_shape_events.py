"""Score frozen live outlook variants on complete North Hub price episodes."""

import argparse
from pathlib import Path

import pandas as pd

from .paper_rt15_reserve_tail import complete_events
from .rt15_curve_results import closed_episodes
from .rt15_experiment import score
from .rt15_geography_shadow import sha
from .rt15_outlook_shape_live import BUFFERS, MODELS, results
from .rt_dispatch import QUARTER

ISSUE = "issue_at_utc"
SETTLEMENT = "delivery_start_utc"
DROP = -100


def settled_prices(root):
    labels = pd.read_csv(root/"original_publications.csv", dtype={"document_id": str},
                         parse_dates=[SETTLEMENT, "published_at_utc"])
    labels = labels.sort_values("published_at_utc").drop_duplicates(SETTLEMENT).set_index(SETTLEMENT).sort_index()
    if not (labels.published_at_utc.ge(labels.index+QUARTER)
            & labels.published_at_utc.le(pd.Timestamp.now(tz="UTC"))).all():
        raise ValueError("An event settlement fails release-time validation")
    for doc, digest in labels[["document_id", "sha256"]].drop_duplicates().itertuples(index=False):
        if sha((root/"raw"/f"{doc}.zip").read_bytes()) != digest:
            raise ValueError("An event settlement fails original-source validation")
    return labels.price


def event_detail(frame, prices, phases):
    if frame.index.has_duplicates or not prices.reindex(frame.index).eq(frame.actual).all():
        raise ValueError("Forecast issue or settlement does not match the official episode data")
    accepted = complete_events(phases, frame.index)
    event_stamps = {}
    for event, points in accepted.groupby("event_start"):
        for stamp in pd.date_range(event, points.quarter.max(), freq=QUARTER):
            event_stamps[stamp] = event
    detail = frame.loc[frame.index.isin(event_stamps)].copy()
    detail["event_start"] = detail.index.map(event_stamps)
    prior = prices.reindex(detail.index-QUARTER)
    detail["realized_change"] = detail.actual-prior.to_numpy()
    return detail, accepted


def score_panel(panel, prices, output):
    output.mkdir(parents=True, exist_ok=True)
    phases = closed_episodes(prices)
    metrics, coverage, details = [], [], []
    models = [*MODELS]
    settled = panel.dropna(subset=["actual", *models])
    both = set.intersection(*(set(settled.loc[settled.buffer.eq(buffer), ISSUE]) for buffer in BUFFERS))
    for buffer in BUFFERS:
        live = panel.loc[panel.buffer.eq(buffer)]
        matched = settled.loc[settled.buffer.eq(buffer)].set_index(ISSUE).sort_index()
        for scope, frame in (("per_buffer", matched), ("both_buffers", matched.loc[matched.index.isin(both)])):
            detail, accepted = event_detail(frame, prices, phases)
            details.append(detail.assign(scope=scope).reset_index())
            drops = detail.loc[detail.realized_change.le(DROP)]
            groups = {"all": frame, "whole_events": detail, "realized_drop_at_least_100": drops,
                      **{phase: detail.loc[points.quarter] for phase, points in accepted.groupby("phase")}}
            coverage.append({"scope": scope, "buffer": buffer, "live_quarters": len(live),
                             "settled_quarters": len(frame), "eligible_whole_events": detail.event_start.nunique(),
                             "whole_event_quarters": len(detail), "large_drop_quarters": len(drops)})
            for cohort, sample in groups.items():
                if not sample.empty:
                    metrics.extend({"scope": scope, "buffer": buffer, "cohort": cohort, "model": model,
                                    **score(sample.actual.to_numpy(), sample[model].to_numpy())} for model in models)
    pd.DataFrame(coverage).to_csv(output/"event_coverage.csv", index=False)
    pd.DataFrame(metrics, columns=["scope", "buffer", "cohort", "model", "n", "mae", "bias", "rmse",
                                   "above_200_count", "above_200_mae", "above_200_detected",
                                   "above_200_false_alerts"]).to_csv(output/"event_metrics.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(output/"whole_events.csv", index=False)


def run(market_root, output):
    results(market_root, output)
    panel = pd.read_csv(output/"prospective_coverage.csv")
    panel[ISSUE] = pd.to_datetime(panel[ISSUE], utc=True)
    score_panel(panel, settled_prices(market_root/"settlements"), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("market-root", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
