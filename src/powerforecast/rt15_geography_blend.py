"""Calibrate simple forecast combinations before the later North Hub replay."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .rt15_experiment import score
from .rt_dispatch import QUARTER

MEMBERS = ["latest_dispatch", "linear_north", "lightgbm_direct"]


def weights(candidates, actual):
    """Fit nonnegative weights summing to one under mean absolute error."""
    forecasts = np.asarray(candidates, dtype=float)
    observed = np.asarray(actual, dtype=float)
    n, width = forecasts.shape
    if n == 0 or not np.isfinite(forecasts).all() or not np.isfinite(observed).all():
        raise ValueError("Blend calibration requires finite, matched inputs")
    identity = np.eye(n)
    constraints = np.vstack([np.column_stack((forecasts, -identity)),
                             np.column_stack((-forecasts, -identity))])
    result = linprog(np.r_[np.zeros(width), np.ones(n)/n], A_ub=constraints,
                     b_ub=np.r_[observed, -observed], A_eq=[np.r_[np.ones(width), np.zeros(n)]],
                     b_eq=[1], bounds=(0, None), method="highs")
    if not result.success:
        raise ValueError(result.message)
    return result.x[:width]


def run(original, extension, output):
    source = pd.read_csv(original, parse_dates=["issue_at_utc", "actual_published_at"]).rename(
        columns={"linear_north_only": "linear_north", "lightgbm_geography_direct": "lightgbm_direct"})
    extra = pd.read_csv(extension, parse_dates=["issue_at_utc", "actual_published_at"])
    later = pd.concat([source.loc[source.split.eq("later_no_refit")], extra], ignore_index=True)
    if later.issue_at_utc.duplicated().any():
        raise ValueError("Duplicate quarter in expanded replay")
    cutoff = later.issue_at_utc.min()
    calibration = source.loc[source.split.eq("quiet") & source.actual_published_at.le(cutoff)].copy()
    if (calibration.issue_at_utc >= cutoff).any():
        raise ValueError("Later issues are present in blend calibration")
    times = pd.concat([calibration, later])[["actual_published_at", "issue_at_utc"]]
    if (times.actual_published_at < times.issue_at_utc + QUARTER).any():
        raise ValueError("A settlement label precedes its delivery")
    threshold = calibration.north_rtd_gap.abs().quantile(.8)
    high = calibration.north_rtd_gap.abs().ge(threshold)
    coef = {"global": weights(calibration[MEMBERS], calibration.actual)}
    for name, rows in (("lower_gap", calibration.loc[~high]), ("higher_gap", calibration.loc[high])):
        coef[name] = weights(rows[MEMBERS], rows.actual)
    results = []
    for sample, frame in (("calibration", calibration), ("expanded_later", later)):
        gap = frame.north_rtd_gap.abs().ge(threshold)
        frame["half_dispatch_half_tree"] = .5*(frame.latest_dispatch + frame.lightgbm_direct)
        frame["calibrated_blend"] = frame[MEMBERS] @ coef["global"]
        frame["gap_conditioned_blend"] = np.where(gap, frame[MEMBERS] @ coef["higher_gap"],
                                                  frame[MEMBERS] @ coef["lower_gap"])
        frame["sample"] = sample
        frame["higher_gap"] = gap
        results.append(frame)
    predictions = pd.concat(results, ignore_index=True)
    models = MEMBERS + ["half_dispatch_half_tree", "calibrated_blend", "gap_conditioned_blend"]
    scored = []
    for sample, frame in predictions.groupby("sample"):
        for cohort, selected in (("all", frame), ("higher_gap", frame.loc[frame.higher_gap]),
                                 ("lower_gap", frame.loc[~frame.higher_gap])):
            if selected.empty:
                continue
            for model in models:
                scored.append({"sample": sample, "cohort": cohort, "model": model,
                               **score(selected.actual.to_numpy(), selected[model].to_numpy())})
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scored).to_csv(output / "metrics.csv", index=False)
    predictions[["issue_at_utc", "actual", "actual_published_at", "sample", "higher_gap", *models]].to_csv(
        output / "predictions.csv", index=False)
    pd.DataFrame.from_dict(coef, orient="index", columns=MEMBERS).assign(
        calibration_quarters=len(calibration), cutoff_utc=cutoff, high_gap_threshold=threshold
    ).rename_axis("fit").to_csv(output / "weights.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "extension", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
