"""Freeze and evaluate direction-aware look-ahead rules for North Hub."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .rt15_experiment import score
from .rt15_frozen_replay import reversal_candidate
from .rt15_sequence_research import event_phases

TIMESTAMPS = ("issue_at_utc", "rtd_published", "rtd_earlier_posted", "rtd_latest_posted")


def predict(frame):
    fresh = frame.rtd_latest_posted.notna()
    valid = (frame.rtd_earlier_posted.lt(frame.rtd_latest_posted)
             & frame.rtd_latest_posted.eq(frame.rtd_published)
             & frame.rtd_latest_posted.le(frame.issue_at_utc)
             & (frame.issue_at_utc-frame.rtd_earlier_posted).le(pd.Timedelta(minutes=15)))
    if (fresh & ~valid).any():
        raise ValueError("Look-ahead revisions must reference two fresh pre-issue reports")
    if not np.allclose(frame.loc[fresh, "rtd_latest_mean"], frame.loc[fresh, "rtd_mean"]):
        raise ValueError("Latest look-ahead price does not match the original report")
    stress_up = (fresh & frame.SystemLambda.ge(200) & frame.rtd_update.gt(0)
                 & frame.rtd_latest_mean.gt(frame.sced_last))
    down_only = reversal_candidate(frame.assign(rtd_update=frame.rtd_update.where(fresh)))
    return frame.assign(
        latest_dispatch=frame.sced_last, lookahead_only=frame.rtd_mean, down_only=down_only,
        two_sided=down_only + np.where(stress_up, .5*(frame.rtd_mean-frame.prior_stress_rule), 0.))


def run(development_prices, development_revisions, forward_prices, output):
    original = pd.read_parquet(development_prices).rename(
        columns={"stress_guided_rtd_with_ramp": "prior_stress_rule"})
    original = original.merge(pd.read_csv(development_revisions, parse_dates=["issue_at_utc"]),
                              on="issue_at_utc", validate="one_to_one")
    frozen = pd.read_csv(forward_prices)
    if pd.to_datetime(frozen.issue_at_utc, utc=True).min() <= original.issue_at_utc.max():
        raise ValueError("Later sample must follow the original replay")
    results, predictions = [], []
    models = ("latest_dispatch", "lookahead_only", "prior_stress_rule", "down_only", "two_sided")
    for sample, source in (("development", original), ("forward", frozen)):
        for stamp in TIMESTAMPS:
            source[stamp] = pd.to_datetime(source[stamp], utc=True)
        if source.issue_at_utc.duplicated().any():
            raise ValueError("Duplicate quarter in replay")
        panel = predict(source.sort_values("issue_at_utc"))
        if sample == "development":
            panel = panel.loc[panel.issue_at_utc.ge(pd.Timestamp("2026-11-11T06:00Z"))
                              & panel.issue_at_utc.lt(pd.Timestamp("2026-11-12T06:00Z"))]
            if len(panel) != 96:
                raise ValueError("Development event day coverage is incomplete")
        windows = {"all_quarters": pd.Series(True, index=panel.index)}
        if sample == "development":
            windows.update(event_phases(panel))
        for label, mask in windows.items():
            selected = panel.loc[mask]
            for model in models:
                results.append({"sample": sample, "phase": label, "model": model,
                                **score(selected.actual.to_numpy(), selected[model].to_numpy())})
        cols = ["issue_at_utc", "actual", "SystemLambda", *TIMESTAMPS[1:],
                "rtd_update", *models]
        predictions.append(panel[cols].assign(sample=sample))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("development-prices", "development-revisions", "forward-prices", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
