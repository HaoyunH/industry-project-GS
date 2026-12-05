"""Score immutable quarter-hour models on a later original-publication window."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .rt_dispatch import FIVE, QUARTER, features
from .rt_grid_signals import join_signals
from .rt15_experiment import score
from .rt15_production import design, timing


def revisions(issues, rtd):
    snapshots = {stamp: f.set_index("ending").lmp for stamp, f in rtd.groupby("published")}
    postings = pd.DatetimeIndex(list(snapshots)).sort_values()
    result = []
    for issue in pd.DatetimeIndex(issues):
        ending = [issue + offset * FIVE for offset in (1, 2, 3)]
        index = postings.searchsorted(issue, side="right")
        complete = []
        for stamp in reversed(postings[:index]):
            if issue-stamp > QUARTER:
                break
            values = snapshots[stamp].reindex(ending)
            if values.notna().all():
                complete.append((stamp, float(values.mean())))
            if len(complete) == 2:
                break
        if len(complete) < 2:
            continue
        (latest_time, latest), (old_time, old) = complete
        result.append({"issue_at_utc": issue, "rtd_latest_posted": latest_time,
                       "rtd_earlier_posted": old_time, "rtd_latest_mean": latest,
                       "rtd_earlier_mean": old, "rtd_update": latest - old})
    return pd.DataFrame(result, columns=["issue_at_utc", "rtd_latest_posted", "rtd_earlier_posted",
                                        "rtd_latest_mean", "rtd_earlier_mean", "rtd_update"])


def reversal_candidate(frame):
    gate = (frame.SystemLambda.ge(200) & frame.rtd_latest_mean.lt(frame.sced_last)
            & frame.rtd_update.lt(0))
    return frame.prior_stress_rule + np.where(gate, .5 * frame.rtd_update, 0.)


def run(cache, bundle, output, start, end):
    output.mkdir(parents=True, exist_ok=True)
    settlements = pd.read_csv(cache / "original_publications.csv",
                              parse_dates=["delivery_start_utc", "published_at_utc"])
    sced = pd.read_parquet(cache / "sced_north.parquet")
    rtd = pd.read_parquet(cache / "rtd_north.parquet")
    rows = features(settlements, sced, rtd, start=start, end=end)
    rows.issue_at_utc = rows.issue_at_utc.astype("datetime64[ns, UTC]")
    rows, _ = join_signals(rows, pd.read_parquet(cache / "adders_signals.parquet"), "adders")
    for field in ("load", "wind", "solar", "adequacy"):
        rows[f"{field}_mw"] = np.nan
        rows[f"{field}_posted_at"] = pd.NaT
    timing(rows)
    frame = design(rows)
    frozen = joblib.load(bundle)
    if rows.issue_at_utc.min() <= pd.Timestamp(frozen["training_max_publication"]):
        raise ValueError("Frozen bundle uses future training labels")
    names = frozen["features"]
    valid = frame[names].notna().all(axis=1)
    rows = rows.loc[valid].copy()
    rows["frozen_change"] = rows[frozen["anchor"]] + frozen["estimator"].predict(frame.loc[valid, names])
    points = ["last_settlement", "sced_last", "rtd_mean", "frozen_change"]
    # Same fixed, previously documented stress rule.
    rows["prior_stress_rule"] = rows.sced_last + np.where(
        rows.SystemLambda.ge(200),
        .25 * (rows.rtd_mean - rows.sced_last) + .5 * (rows.sced_last-rows.sced_mean).clip(lower=0), 0)
    points.append("prior_stress_rule")
    vintage = revisions(rows.issue_at_utc, rtd)
    if not vintage.empty:
        rows = rows.merge(vintage, on="issue_at_utc", how="left", validate="one_to_one")
        rows["reversal_candidate"] = reversal_candidate(rows)
        points.append("reversal_candidate")
    rows.to_csv(output / "predictions.csv", index=False)
    result = [{"model": name, **score(rows.actual.to_numpy(), rows[name].to_numpy())} for name in points]
    pd.DataFrame(result).to_csv(output / "metrics.csv", index=False)
    print(pd.DataFrame(result).round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "bundle", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("start", "end"):
        parser.add_argument("--" + key, type=pd.Timestamp, required=True)
    run(**vars(parser.parse_args()))
