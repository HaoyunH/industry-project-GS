"""Test ERCOT look-ahead revisions as corrections to the two-part North Hub models."""

import argparse
from pathlib import Path

import pandas as pd

from .paper_rt15_reserve_tail import complete_events
from .rt15_experiment import score
from .rt15_forward_basis import as_of, combine
from .rt_dispatch import QUARTER

COMPETITORS = ("lightgbm", "lstm")


def revise(data, cutoff):
    pair = data.paired_revision
    if (not data.current_eligible_at.le(cutoff).all()
            or (pair & ~data.previous_eligible_at.lt(data.current_eligible_at)).any()):
        raise ValueError("Unexpected look-ahead release order or late input")
    system_move = data.current_SystemLambda-data.previous_SystemLambda
    # If the North report includes the adder, subtract system energy plus the adder.
    # If it excludes the adder, the energy-only change is the corresponding reference.
    inclusive_basis_move = data.current_north_minus_projected_system-data.previous_north_minus_projected_system
    exclusive_basis_move = data.current_lmp-data.previous_lmp-system_move
    estimates = {}
    for model in COMPETITORS:
        base = data[f"two_part_{model}"]
        system = data[f"{model}_system"]
        local = data[f"{model}_basis"]
        system_gap = data.current_system_projected-system
        for convention, spread_move, projected_spread in (
            ("inclusive", inclusive_basis_move, data.current_north_minus_projected_system),
            ("exclusive", exclusive_basis_move, data.current_lmp-data.current_SystemLambda),
        ):
            gate = pair & system.ge(200) & system_move.lt(0) & spread_move.lt(0)
            revision = base + (.5*(system_move+spread_move)).where(gate, 0.)
            estimates[f"{model}_{convention}_revision"] = revision
            estimates[f"{model}_{convention}_applied"] = gate
            spread_gap = projected_spread-local
            single = ~pair & system.ge(200) & system_gap.lt(0) & spread_gap.lt(0)
            estimates[f"{model}_{convention}_single_fallback_revision"] = (
                revision + (.5*(system_gap+spread_gap)).where(single, 0.))
            estimates[f"{model}_{convention}_single_fallback_applied"] = gate | single
    return data.assign(system_move=system_move, inclusive_basis_move=inclusive_basis_move,
                       exclusive_basis_move=exclusive_basis_move, **estimates)


def scores(data, events, baseline_delay, outlook_buffer):
    complete = complete_events(events, pd.DatetimeIndex(data.issue_at_utc))
    event_quarters = [q for start, group in complete.groupby("event_start")
                      for q in pd.date_range(start, group.quarter.max(), freq=QUARTER)]
    indexed = data.set_index("issue_at_utc")
    groups = {"all_matched": indexed, "quiet": indexed.loc[indexed.actual.le(200)],
              "above_200": indexed.loc[indexed.actual.gt(200)], "whole_event": indexed.loc[event_quarters]}
    groups.update({phase: indexed.loc[rows.quarter] for phase, rows in complete.groupby("phase")})
    models = [f"two_part_{m}" for m in COMPETITORS] + [c for c in data if c.endswith("_revision") and c != "paired_revision"]
    results = []
    for cohort, frame in groups.items():
        if frame.empty:
            continue
        for model in models:
            flag = model.removesuffix("_revision")+"_applied"
            results.append({"baseline_delay": baseline_delay, "outlook_buffer": outlook_buffer,
                            "cohort": cohort, "model": model, "whole_events": complete.event_start.nunique(),
                            "rule_changes": int(frame[flag].sum()) if flag in frame else 0,
                            **score(frame.actual.to_numpy(), frame[model].to_numpy())})
    return results


def run(baselines, admitted, system, north, output):
    originals = pd.read_parquet(admitted, columns=["issue_at_utc", "actual", "actual_published_at",
                                                   "settlement_doc_id", "settlement_sha256"])
    pairs = combine(system, north)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for delay in (1, 5):
        archive = pd.read_parquet(baselines/f"lag{delay}_predictions.parquet").reset_index(names="issue_at_utc")
        archive = archive.rename(columns={"actual": "archived_actual"})
        matched = archive.merge(originals, on="issue_at_utc", validate="one_to_one").sort_values("issue_at_utc")
        if not (matched.actual.eq(matched.archived_actual)
                & matched.actual_published_at.ge(matched.issue_at_utc+QUARTER)).all():
            raise ValueError("Archive and original settlements disagree")
        events = pd.read_csv(baselines/f"lag{delay}_events.csv", parse_dates=["event_start", "quarter"])
        vintages = {minutes: as_of(matched, pairs, receipt_delay=pd.Timedelta(minutes=minutes))
                    for minutes in (0, 4, 5)}
        common = set.intersection(*(set(v.issue_at_utc) for v in vintages.values()))
        for minutes, data in vintages.items():
            data = data.loc[data.issue_at_utc.isin(common)].copy()
            result = revise(data, data.issue_at_utc-pd.Timedelta(minutes=minutes))
            rows.extend(scores(result, events, delay, minutes))
            result.to_parquet(output/f"delay{delay}_outlook{minutes}_forecasts.parquet", index=False)
    pd.DataFrame(rows).to_csv(output/"metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("baselines", "admitted", "system", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    parser.add_argument("--north", required=True, type=Path, nargs="+")
    run(**vars(parser.parse_args()))
