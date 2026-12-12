"""Evaluate calibrated Amistad price-drop warnings on a later event."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .rt15_experiment import score
from .rt_dispatch import QUARTER

SPLIT = pd.Timestamp("2026-11-16T05:00Z")
KEY = "issue_at_utc"
POINT_MODELS = ("local_dispatch", "west_hub_split_moves", "previous_proxy",
                "confirmed_lower_level", "calibrated_outlook_blend")


def windows(source):
    data = source.sort_values(["buffer", KEY]).copy()
    if data.duplicated(["buffer", KEY]).any():
        raise ValueError("Duplicate issue")
    data["large_drop"] = data.realized_change.le(-100)
    data["drop_label_available"] = data[["actual_posted", "previous_exact_posted"]].max(axis=1)
    later = data[["buffer", KEY, "large_drop", "drop_label_available"]].copy()
    later[KEY] = later[KEY] - QUARTER
    data = data.merge(later.rename(columns={"large_drop": "next_large_drop",
                                            "drop_label_available": "next_label_available"}),
                      on=["buffer", KEY], how="left", validate="one_to_one")
    # Both horizons see the same issue rows; a missing next quarter has no binary label.
    return data.dropna(subset=["next_label_available"]).assign(
        drop_within_two=lambda x: x.large_drop | x.next_large_drop.eq(True),
        two_label_available=lambda x: x[["drop_label_available", "next_label_available"]].max(axis=1),
    )


def evaluate(source):
    ledger, predictions, probability, point = [], [], [], []
    for buffer, data in windows(source).groupby("buffer"):
        held_out = data.loc[data[KEY].ge(SPLIT)].copy()
        if held_out.empty:
            raise ValueError("No later issues with consecutive labels")
        fit_deadline = held_out.cutoff.min()
        original_event = source.loc[source.buffer.eq(buffer) & source[KEY].ge(SPLIT) & source.whole_event]
        for target, availability in (("large_drop", "drop_label_available"),
                                     ("drop_within_two", "two_label_available")):
            training = data.loc[data[KEY].lt(SPLIT) & data[availability].le(fit_deadline)]
            if training.empty:
                raise ValueError("No earlier labels had been published before the first test cutoff")
            rates = {}
            for condition, selected in (("constant", training),
                                        ("alert", training.loc[training.level_alert]),
                                        ("no_alert", training.loc[~training.level_alert])):
                # Beta(1,1) smoothing fixed in advance for sparse binary outcomes.
                rate = (selected[target].sum()+1)/(len(selected)+2)
                rates[condition] = rate
                ledger.append({"buffer": buffer, "target": target, "condition": condition,
                               "train_quarters": len(selected), "train_drops": int(selected[target].sum()),
                               "last_training_label": selected[availability].max(),
                               "first_test_cutoff": fit_deadline, "probability": rate})
            points = held_out.assign(target=target, outcome=held_out[target],
                                     constant_probability=rates["constant"],
                                     conditional_probability=np.where(held_out.level_alert,
                                                                      rates["alert"], rates["no_alert"]))
            for name in ("constant_probability", "conditional_probability"):
                pred = points[name]
                error = pred - points.outcome
                log_loss = np.where(points.outcome, -np.log(pred), -np.log1p(-pred))
                probability.append({"buffer": buffer, "target": target, "model": name,
                                    "n": len(points), "events": int(points.outcome.sum()),
                                    "brier": (error**2).mean(), "log_loss": log_loss.mean()})
            predictions.append(points)
            if target == "large_drop":
                base = points.previous_proxy
                points["calibrated_outlook_blend"] = base + points.conditional_probability * (
                    points.confirmed_lower_level - base)
                cohorts = {"all_matched": points, "large_drop": points.loc[points.large_drop]}
                event = points.loc[points.whole_event]
                if len(event) == len(original_event):
                    cohorts["whole_event"] = event
                for cohort, frame in cohorts.items():
                    if frame.empty:
                        continue
                    for model in POINT_MODELS:
                        point.append({"buffer": buffer, "cohort": cohort, "model": model,
                                      **score(frame.actual.to_numpy(), frame[model].to_numpy())})
    return tuple(pd.DataFrame(rows) for rows in (ledger, probability, point)) + (pd.concat(predictions),)


def run(panel, output):
    ledger, probability, point, predictions = evaluate(pd.read_parquet(panel))
    output.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(output / "calibration_ledger.csv", index=False)
    probability.to_csv(output / "warning_scores.csv", index=False)
    point.to_csv(output / "point_scores.csv", index=False)
    predictions[[KEY, "cutoff", "buffer", "target", "outcome", "level_alert",
                 "constant_probability", "conditional_probability"]].to_csv(
        output / "held_out_warnings.csv", index=False)
    predictions.loc[predictions.target.eq("large_drop"),
                    [KEY, "cutoff", "buffer", "whole_event", "actual", "actual_posted", *POINT_MODELS]].to_csv(
        output / "held_out_price_forecasts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(**vars(parser.parse_args()))
