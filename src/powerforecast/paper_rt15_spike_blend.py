"""Calibrate guarded upward adjustments to the historical North Hub reserve forecast."""

import argparse
from itertools import product
from pathlib import Path

import joblib
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts, threshold_at_budget
from .paper_rt15_reserve_tail import CALIBRATION_START, LEGACY, complete_events, legacy_inputs
from .paper_rt15_system_proxy import BOUNDARY
from .rt15_experiment import score
from .rt15_system_archive import archive
from .rt15_system_basis import system_quarter
from .rt_dispatch import QUARTER


def calibration_prediction(path, table):
    bundle = joblib.load(path)
    if pd.Timestamp(bundle["last_training_delivery"])+2*QUARTER > CALIBRATION_START:
        raise ValueError("Calibration model uses labels that were unavailable at the split")
    return table[bundle["anchor"]]+bundle["estimator"].predict(table[bundle["features"]])


def masks(data):
    stressed = data.last_system_price.ge(150) | data.lag_2.ge(150)
    move = data.system_lambda_change
    return {"stressed_rising": stressed & move.ge(0),
            "rising_50": move.ge(50),
            "stressed_rising_25": stressed & move.ge(25),
            "stress_or_ramp": (stressed & move.ge(0)) | move.ge(50)}


def adjustment(data, gate, weight, cap):
    rise = (data.two_part_base-data.direct).clip(lower=0, upper=cap)
    return data.direct+(weight*rise).where(masks(data)[gate], 0.)


def select(data, event_phases):
    high = data.actual.gt(200)
    reversals = event_phases.loc[event_phases.phase.eq("first_sub_200"), "quarter"]
    if not high.any() or reversals.empty:
        raise ValueError("The calibration window must contain spikes and complete reversals")
    baseline_error = data.direct.sub(data.actual).abs()
    rows = []
    for gate, weight, cap in product(masks(data), (0., .25, .5, 1.), (50., 100., 200.)):
        error = adjustment(data, gate, weight, cap).sub(data.actual).abs()
        overall, reversal = error.mean(), error.loc[reversals].mean()
        rows.append({"gate": gate, "weight": weight, "cap": cap, "mae": overall,
                     "spike_mae": error.loc[high].mean(), "reversal_mae": reversal,
                     "passes_budget": (overall <= 1.025*baseline_error.mean()
                                       and reversal <= baseline_error.loc[reversals].mean()+5)})
    summary = pd.DataFrame(rows)
    overall = summary.sort_values(["mae", "weight", "cap"]).iloc[0]
    tail = summary.loc[summary.passes_budget].sort_values(["spike_mae", "mae", "weight"]).iloc[0]
    return summary, {"lowest_calibration_mae": overall, "spike_with_error_budget": tail}


def measure(data, events, models, delay):
    groups = {"all": data, "above_200": data.loc[data.actual.gt(200)]}
    if not events.empty:
        whole = pd.DatetimeIndex(sorted({q for start, group in events.groupby("event_start")
                                         for q in pd.date_range(start, group.quarter.max(), freq=QUARTER)}))
        groups["whole_events"] = data.loc[whole]
        groups.update({name: data.loc[rows.quarter] for name, rows in events.groupby("phase")})
    return [{"delay_minutes": delay, "phase": name, "model": model,
             **score(group.actual.to_numpy(), group[model].to_numpy())}
            for name, group in groups.items() for model in models]


def run(panel, sources, previous, output):
    base = pd.read_parquet(panel).sort_index()
    reports = pd.concat([archive(path, extra_fields=LEGACY) for path in sources]).sort_values("run")
    if reports.run.duplicated().any():
        raise ValueError("Duplicate archive execution timestamps")
    components = system_quarter(base.index, reports)
    phases = event_cohorts(base.actual)
    output.mkdir(parents=True, exist_ok=True)
    metrics, choices, ranking = [], [], []
    for delay in (1, 5):
        panel_data = legacy_inputs(base, reports, components, delay)
        model_dir = previous/f"lag{delay}_models"/"blend_calibration"
        fields = joblib.load(model_dir/"direct.joblib.gz")["features"]
        validation = panel_data.loc[(panel_data.index >= CALIBRATION_START)
                                    & (panel_data.index+2*QUARTER <= BOUNDARY)].dropna(subset=fields).copy()
        validation["direct"] = calibration_prediction(model_dir/"direct.joblib.gz", validation)
        validation["two_part_base"] = sum(calibration_prediction(model_dir/f"{name}.joblib.gz", validation)
                                          for name in ("system", "basis"))
        calibration_events = complete_events(phases.loc[phases.event_start.ge(CALIBRATION_START)],
                                             validation.index)
        summary, selected = select(validation, calibration_events)
        summary.to_csv(output/f"lag{delay}_calibration.csv", index=False)
        test = pd.read_parquet(previous/f"lag{delay}_predictions.parquet").rename(
            columns={"direct_plus_reserves_and_basis": "direct"})
        if not test.actual.eq(panel_data.actual.reindex(test.index)).all():
            raise ValueError("Saved incumbents do not match the test target")
        for name, rule in selected.items():
            test[name] = adjustment(test, rule.gate, rule.weight, rule.cap)
            choices.append({"delay_minutes": delay, "comparison": name, **rule.to_dict(),
                            "calibration_rows": len(validation), "earliest_test": test.index.min()})
        models = ["direct", "older_settlement", "two_part_base", "calibrated_rising_blend", *selected]
        events = complete_events(phases.loc[phases.event_start.ge(BOUNDARY)], test.index)
        metrics.extend(measure(test, events, models, delay))
        high = test.actual.gt(200)
        for model in models:
            threshold = threshold_at_budget(test[model], high, 15)
            alert = test[model].ge(threshold)
            ranking.append({"delay_minutes": delay, "model": model, "threshold": threshold,
                            "false_alarms": int((alert & ~high).sum()),
                            "spikes_detected": int((alert & high).sum())})
        test[["actual", *models]].to_parquet(output/f"lag{delay}_predictions.parquet")
    pd.DataFrame(metrics).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(choices).to_csv(output/"selected_rules.csv", index=False)
    pd.DataFrame(ranking).to_csv(output/"matched_alarm_comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("panel", "previous", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    parser.add_argument("--sources", required=True, nargs="+", type=Path)
    run(**vars(parser.parse_args()))
