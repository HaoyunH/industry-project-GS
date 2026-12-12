"""Compare component-level tree and LSTM blending with rolling calibration."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_reserve_tail import complete_events
from .rt15_experiment import score
from .rt_dispatch import QUARTER, TZ

WEIGHTS = (0., .25, .5, .75, 1.)
MODELS = ("two_part_lightgbm", "two_part_lstm", "equal_blend", "joint_weight", "component_weights",
          "separate_component_errors")


def blend(frame, system_weight, basis_weight):
    system = frame.lightgbm_system + system_weight*(frame.lstm_system-frame.lightgbm_system)
    basis = frame.lightgbm_basis + basis_weight*(frame.lstm_basis-frame.lightgbm_basis)
    return system, basis


def fit(calibration):
    candidates = []
    for system_weight, basis_weight in product(WEIGHTS, repeat=2):
        system, basis = blend(calibration, system_weight, basis_weight)
        system_mae = system.sub(calibration.target_system).abs().mean()
        basis_mae = basis.sub(calibration.target_basis).abs().mean()
        candidates.append({"system_weight": system_weight, "basis_weight": basis_weight,
                           "total_mae": (system+basis-calibration.actual).abs().mean(),
                           "system_mae": system_mae, "basis_mae": basis_mae,
                           "component_mae_sum": system_mae+basis_mae,
                           "distance_to_equal": abs(system_weight-.5)+abs(basis_weight-.5)})
    candidates = pd.DataFrame(candidates)
    joint = candidates.loc[candidates.system_weight.eq(candidates.basis_weight)]
    def choose(table, metric):
        return table.sort_values([metric, "distance_to_equal"]).iloc[0]
    return {"joint_weight": choose(joint, "total_mae"),
            "component_weights": choose(candidates, "total_mae"),
            "separate_component_errors": choose(candidates, "component_mae_sum")}


def rolling(frame):
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Issue records must be sorted and unique")
    for name in ("lightgbm", "lstm"):
        if not np.allclose(frame[f"{name}_system"]+frame[f"{name}_basis"], frame[f"two_part_{name}"]):
            raise ValueError("Components disagree with their saved totals")
    cohorts, choices = [], []
    calendar = frame.index.tz_convert(TZ).strftime("%Y-%m")
    for month in calendar.unique()[1:]:
        test = frame.loc[calendar == month].copy()
        cutoff = test.index.min()
        calibration = frame.loc[frame.index+2*QUARTER <= cutoff]
        rules = fit(calibration)
        weights = {"equal_blend": (.5, .5)}
        for model, rule in rules.items():
            choices.append({"month": month, "model": model, "calibration_n": len(calibration),
                            "calibration_last_delivery": calibration.index.max(),
                            "first_test_issue": cutoff, **rule.to_dict()})
            weights[model] = (rule.system_weight, rule.basis_weight)
        for name, (system_weight, basis_weight) in weights.items():
            system, basis = blend(test, system_weight, basis_weight)
            test[name+"_system"] = system
            test[name+"_basis"] = basis
            test[name] = system+basis
        cohorts.append(test)
    return pd.concat(cohorts), pd.DataFrame(choices)


def summarize(test, events, delay):
    phases = complete_events(events.loc[events.event_start.ge(test.index.min())], test.index)
    whole = pd.DatetimeIndex(sorted({quarter for start, sample in phases.groupby("event_start")
                                     for quarter in pd.date_range(start, sample.quarter.max(), freq=QUARTER)}))
    groups = {"all": test, "above_200": test.loc[test.actual.gt(200)]}
    if not phases.empty:
        groups["whole_events"] = test.loc[whole]
        groups.update({name: test.loc[group.quarter] for name, group in phases.groupby("phase")})
    rows = []
    for phase, rows_in_phase in groups.items():
        for model in MODELS:
            prefix = model.removeprefix("two_part_")
            rows.append({"delay": delay, "phase": phase, "model": model,
                         "system_mae": rows_in_phase[prefix+"_system"].sub(rows_in_phase.target_system).abs().mean(),
                         "basis_mae": rows_in_phase[prefix+"_basis"].sub(rows_in_phase.target_basis).abs().mean(),
                         **score(rows_in_phase.actual.to_numpy(), rows_in_phase[model].to_numpy())})
    return pd.DataFrame(rows), phases


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    choices, scores = [], []
    for delay in (1, 5):
        frame = pd.read_parquet(source/f"lag{delay}_predictions.parquet")
        events = pd.read_csv(source/f"lag{delay}_events.csv", parse_dates=["event_start", "quarter"])
        test, fit_rows = rolling(frame)
        metrics, phases = summarize(test, events, delay)
        scores.append(metrics)
        choices.append(fit_rows.assign(delay=delay))
        test.to_parquet(output/f"lag{delay}_predictions.parquet")
        phases[["quarter", "event_start", "phase"]].merge(
            test.reset_index(names="quarter"), on="quarter", validate="many_to_one"
        ).to_csv(output/f"lag{delay}_event_forecasts.csv", index=False)
    pd.concat(choices).to_csv(output/"weights.csv", index=False)
    pd.concat(scores).to_csv(output/"metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
