"""Measure how the cutoff buffer affects the prior Amistad settlement proxy."""

import argparse
from pathlib import Path

import pandas as pd

from .rt15_amistad import NODE, read_clocked
from .rt15_amistad_intraquarter import carry
from .rt15_experiment import score
from .rt15_geography_shadow import sha
from .rt15_intraquarter_audit import observed_area
from .rt15_prior_quarter import combine_sced_adders
from .rt_dispatch import QUARTER

BUFFERS = range(6)
MODELS = ("local_dispatch", "previous_proxy", "half_proxy_half_dispatch")


def replay(quarters, dispatch, adjusted):
    records = []
    for row in quarters.itertuples(index=False):
        issue = row.issue_at_utc
        start = issue - QUARTER
        if row.previous_exact_posted <= issue or row.actual_posted <= issue:
            raise ValueError("Post-issue settlement diagnostic is not post-issue")
        for minutes in BUFFERS:
            cutoff = issue - pd.Timedelta(minutes=minutes)
            eligible = dispatch.loc[dispatch.published.le(cutoff) & dispatch.run.ge(start)]
            observation = observed_area(start, cutoff, adjusted)
            if eligible.empty or observation is None:
                continue
            latest = eligible.iloc[-1]
            proxy = carry(observation, (cutoff - start).total_seconds())
            records.append({
                "issue_at_utc": issue, "cutoff": cutoff, "window": row.window,
                "buffer_minutes": minutes, "whole_event": row.whole_event,
                "actual": row.actual, "actual_posted": row.actual_posted,
                "previous_actual": row.previous_exact_diagnostic,
                "previous_actual_posted": row.previous_exact_posted,
                "realized_change": row.realized_change,
                "dispatch_posted": latest.published, "dispatch_doc": latest.doc_id,
                "dispatch_hash": latest.sha256, "local_dispatch": latest.lmp,
                "previous_proxy": proxy, "half_proxy_half_dispatch": .5 * (proxy + latest.lmp),
                **observation,
            })
    result = pd.DataFrame(records)
    if result.empty:
        raise ValueError("No eligible proxy forecasts")
    if not result.last_dispatch_publication.le(result.cutoff).all():
        raise ValueError("Proxy used a late original release")
    return result


def summarize(quarters, predictions):
    counts = predictions.groupby("issue_at_utc").buffer_minutes.nunique()
    common = predictions.loc[predictions.issue_at_utc.isin(counts.index[counts.eq(len(BUFFERS))])]
    coverage, metrics = [], []
    for window, original in quarters.groupby("window"):
        rows = common.loc[common.window.eq(window)]
        expected_event = int(original.whole_event.sum())
        event = rows.loc[rows.whole_event]
        complete = expected_event > 0 and event.issue_at_utc.nunique() == expected_event
        coverage.append({"window": window, "quarters": len(original),
                         "matched_quarters": rows.issue_at_utc.nunique(),
                         "matched_event_quarters": event.issue_at_utc.nunique(),
                         "whole_event_complete": complete})
        cohorts = {"all_matched": rows,
                   "large_drop": rows.loc[rows.realized_change.le(-100)],
                   "large_rise": rows.loc[rows.realized_change.ge(100)]}
        if complete:
            cohorts["whole_event"] = event
        for cohort, selected in cohorts.items():
            for buffer, sample in selected.groupby("buffer_minutes"):
                reconstruction = sample.previous_proxy.sub(sample.previous_actual).abs().mean()
                for model in MODELS:
                    metrics.append({"window": window, "cohort": cohort, "buffer_minutes": buffer,
                                    "model": model, "prior_reconstruction_mae": reconstruction,
                                    **score(sample.actual.to_numpy(), sample[model].to_numpy())})
    return common, pd.DataFrame(coverage), pd.DataFrame(metrics)


def run(panel, market, adders, output):
    quarters = pd.read_parquet(panel).loc[lambda frame: frame.buffer.eq(0)]
    dispatch = read_clocked(market, "sced").rename(columns={NODE: "lmp"})
    dispatch = dispatch.dropna(subset=["lmp"]).sort_values("published").drop_duplicates("run").sort_values("run")
    ledger = pd.read_csv(adders, parse_dates=["run", "adder_posted"], dtype={"adder_doc": str})
    for path, digest in ledger[["raw_path", "adder_sha256"]].itertuples(index=False):
        if sha(Path(path).read_bytes()) != digest:
            raise ValueError("Original adder checksum mismatch")
    adjusted = combine_sced_adders(dispatch, ledger)
    forecasts = replay(quarters, dispatch, adjusted)
    matched, coverage, metrics = summarize(quarters, forecasts)
    output.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(output / "forecasts.parquet", index=False)
    matched.to_parquet(output / "matched_forecasts.parquet", index=False)
    coverage.to_csv(output / "coverage.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("panel", "adders", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--market", required=True, nargs="+", type=Path)
    run(**vars(parser.parse_args()))
