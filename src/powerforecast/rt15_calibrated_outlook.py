"""Compare learned magnitude corrections and forecast revisions on original-release inputs."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .paper_rt15_reserve_tail import complete_events
from .rt15_dispatch_reference import NORTH_FEATURES
from .rt15_experiment import score
from .rt15_forward_archive import DEVELOPMENT, START
from .rt15_forward_holdout import COLLECTED, PUBLISHED, outlook_runs, visible
from .rt15_magnitude_calibration import active, calibration_design, north_fields
from .rt_dispatch import QUARTER
from .rt15_reversal_confirmation import direct_outlook, mirrored_outlook

MODELS = ["north_components", "learned_correction", "revision_correction", "learned_with_agreement", "dominant_agreed_move"]


def compare(base, learned, outlook, revision, gate):
    agrees = gate & revision.mul(outlook-base).gt(0)
    size = (.5*revision).clip(-150., 150.).where(agrees, 0.)
    same_direction = agrees & learned.mul(revision).gt(0)
    choice = size.where(~same_direction | size.abs().ge(learned.abs()), learned)
    return pd.DataFrame({"north_components": base, "learned_correction": base+learned,
                         "revision_correction": base+size,
                         "learned_with_agreement": base+learned.where(same_direction, 0.),
                         "dominant_agreed_move": base+choice})


def check_cutoff(raw, clock):
    fields = ["older_settlement_posted", "older_component_available_at", "outlook_published",
              *(f"sced{k}_posted" for k in range(4))]
    if clock == COLLECTED:
        fields.append("outlook_received")
    for name in fields:
        stamps = raw[name].dropna()
        if not stamps.le(stamps.index).all():
            raise ValueError(f"Original report arrives after issue in {name}")
    if not raw.label_posted.ge(raw.index+QUARTER).all():
        raise ValueError("A scored label was available before delivery ended")


def later_receipt(raw, source, clock, minutes):
    rows = []
    for issue in raw.index:
        cut = issue - pd.Timedelta(minutes=minutes)
        vintages = outlook_runs(visible(source, cut, clock), issue, clock, ["HB_NORTH"])
        info = {"outlook": np.nan, "outlook_revision": np.nan, "outlook_published": pd.NaT,
                "outlook_received": pd.NaT, "previous_outlook_published": pd.NaT,
                "previous_outlook_received": pd.NaT}
        if vintages:
            _, posted, collected, values, _ = vintages[-1]
            info.update(outlook=values.HB_NORTH.mean(), outlook_published=posted, outlook_received=collected)
        if len(vintages) == 2:
            _, posted, collected, values, _ = vintages[0]
            info.update(outlook_revision=info["outlook"]-values.HB_NORTH.mean(),
                        previous_outlook_published=posted, previous_outlook_received=collected)
        rows.append(info)
    replace = pd.DataFrame(rows, index=raw.index)
    return raw.drop(columns=list(replace), errors="ignore").join(replace)


def original_control(views, model_dir):
    values = {}
    for component, model in (("system", "system_quarter"), ("basis", "north_basis")):
        payload = joblib.load(model_dir / f"{model}.joblib.gz")
        if (payload["features"] != NORTH_FEATURES
                or pd.Timestamp(payload["last_training_delivery"]) >= views.index.min()):
            raise ValueError("Baseline and original release inputs are incompatible")
        values[component] = views[payload["anchor"]] + payload["estimator"].predict(views[NORTH_FEATURES])
    return pd.DataFrame(values)


def forecast(raw, clock, models_root, correction_root):
    check_cutoff(raw, clock)
    point = original_control(raw, models_root)
    public = north_fields(raw)
    in_gate = active(public)
    design = calibration_design(public, point)
    changes = []
    for component in ("system", "basis"):
        payload = joblib.load(correction_root / f"{component}_calibration.joblib.gz")
        if pd.Timestamp(payload["training_labels_through_assumed_utc"]) > raw.index.min():
            raise ValueError("Correction training reaches the original-release evaluation")
        change = payload["model"].predict(design[payload["features"]])
        changes.append(pd.Series(change, index=point.index).clip(-payload["limit"], payload["limit"]).where(in_gate, 0.))
    combined = compare(point.sum(axis=1), sum(changes), raw.outlook, raw.outlook_revision, in_gate)
    markers = ["actual", "outlook", "outlook_revision", "outlook_published", "outlook_received", "label_posted"]
    markers += [name for name in ("previous_outlook_published", "previous_outlook_received") if name in raw]
    controls = ["quarter_components", "gated_drop_curve", "veto_unconfirmed_high", "forward_rule", "latest_north"]
    return raw[[*markers, *(c for c in controls if c in raw)]].join(combined).assign(stressed=in_gate)


def evaluate(data, events, delay, scope, folder):
    phases = complete_events(events, data.index)
    cases = phases.merge(data.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    cases.to_csv(folder / f"{scope}_event_phases.csv", index=False)
    parts = [data.loc[start:group.quarter.max()] for start, group in phases.groupby("event_start")]
    windows = {"all": data, "above_200": data.loc[data.actual.gt(200)],
               "whole_events": pd.concat(parts) if parts else data.iloc[:0], **dict(list(cases.groupby("phase")))}
    if scope.startswith("november_direct"):
        windows["quiet_later"] = data.loc[data.index >= pd.Timestamp("2026-11-12T06:00Z")]
    models = MODELS + [name for name in ("quarter_components", "gated_drop_curve", "veto_unconfirmed_high",
                                       "forward_rule", "latest_north") if name in data]
    return [{"dispatch_buffer": delay, "sample": scope, "cohort": label, "model": model,
             **score(sample.actual.to_numpy(), sample[model].to_numpy())}
            for label, sample in windows.items() if not sample.empty for model in models]


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    events = event_cohorts(pd.read_parquet(args.hubs).HB_NORTH)
    before = events.loc[events.event_start.ge(START) & events.event_start.lt(DEVELOPMENT)]
    november = events.loc[events.event_start.eq(DEVELOPMENT)]
    metrics = []
    if args.mirror and args.originals:
        mirrored = mirrored_outlook(args.mirror, args.supplement)
        direct = direct_outlook(args.originals)
    for delay in (1, 5):
        name = f"delay_{delay}min"
        target = args.output / name
        target.mkdir(exist_ok=True)
        for scope in (PUBLISHED, COLLECTED, f"{PUBLISHED}_matched_clocks", "november_direct"):
            file = args.confirmation / name / f"{scope}_predictions.parquet"
            raw = pd.read_parquet(file).sort_index()
            data = forecast(raw, scope, args.curve / name,
                            args.calibration / f"release_{name}" / PUBLISHED)
            data.to_parquet(target / f"{scope}_predictions.parquet")
            metrics.extend(evaluate(data, november if scope == "november_direct" else before, delay, scope, target))
            if args.mirror and args.originals:
                clock = COLLECTED if scope == COLLECTED else PUBLISHED
                source = direct if scope == "november_direct" else mirrored
                buffered = later_receipt(raw, source, clock, delay)
                buffered = buffered.drop(columns=["forward_rule", "veto_unconfirmed_high", "latest_north"], errors="ignore")
                changed = forecast(buffered, clock, args.curve / name,
                                   args.calibration / f"release_{name}" / PUBLISHED)
                version = f"{scope}_both_buffered"
                changed.to_parquet(target / f"{version}_predictions.parquet")
                metrics.extend(evaluate(changed, november if scope == "november_direct" else before, delay, version, target))
    pd.DataFrame(metrics).to_csv(args.output / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("hubs", "confirmation", "curve", "calibration", "output"):
        parser.add_argument("--"+item, type=Path, required=True)
    parser.add_argument("--mirror", type=Path)
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--originals", type=Path, nargs="+")
    args = parser.parse_args()
    if bool(args.mirror) != bool(args.originals):
        parser.error("--mirror and --originals are required together for the additional outlook buffer")
    run(args)
