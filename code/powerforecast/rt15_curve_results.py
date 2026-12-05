"""Score the frozen shadow forecasts on matching, settled prospective intervals."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .paper_rt15_reserve_tail import complete_events
from .rt15_curve_shadow import DELAYS, VARIANTS
from .rt15_experiment import score
from .rt15_geography_shadow import MODELS, sha
from .rt_dispatch import QUARTER


def verified_live(root, audit):
    records = audit.loc[audit["mode"].eq("live")].sort_values("issue_at_utc")
    if records.issue_at_utc.duplicated().any():
        raise ValueError("Duplicate prospective cutoffs")
    manifest = sha((root/"frozen_models.json").read_bytes())
    for row in records.itertuples(index=False):
        path = root/"live"/row.issue_at_utc.strftime("%Y%m%dT%H%MZ")/"forecast.json"
        blob = path.read_bytes()
        if sha(blob) != row.forecast_sha256:
            raise ValueError(f"Forecast differs from its settlement audit: {path}")
        source = json.loads(blob)
        metadata = source.get("curve_provenance")
        if metadata and metadata["manifest_sha256"] != manifest:
            raise ValueError(f"Mixed frozen model cohort: {path}")
        if source["mode"] != "live" or pd.Timestamp(source["issue_at_utc"]) != row.issue_at_utc:
            raise ValueError(f"Record does not match prospective issue: {path}")
        for name, forecast in source["predictions"].items():
            if not math.isclose(getattr(row, name), forecast, rel_tol=1e-12, abs_tol=1e-10):
                raise ValueError(f"Audit forecast value differs for {name}: {path}")
    return records


def closed_episodes(prices):
    """Require known prices on both sides of the event-clustering window."""
    phases = event_cohorts(prices)
    if phases.empty:
        return pd.DataFrame({"event_start": pd.Series(dtype=prices.index.dtype),
                             "quarter": pd.Series(dtype=prices.index.dtype), "phase": pd.Series(dtype="str")})
    closed = []
    for first, group in phases.groupby("event_start"):
        reversal = group.loc[group.phase.eq("first_sub_200"), "quarter"]
        if reversal.empty:
            continue
        # Spikes separated by at most an hour belong to the same event.
        left = first - 4*QUARTER
        right = reversal.iloc[0] + 3*QUARTER
        window = pd.date_range(left, right, freq=QUARTER)
        if window.isin(prices.index).all():
            closed.append(first)
    return phases.loc[phases.event_start.isin(closed)]


def run(root, settlements, output):
    output.mkdir(parents=True, exist_ok=True)
    audit = pd.read_csv(root/"settlement_audit.csv", parse_dates=["issue_at_utc", "generated_at_utc"])
    if "actual_posted_at" in audit:
        audit["actual_posted_at"] = pd.to_datetime(audit.actual_posted_at, utc=True)
    else:
        audit["actual_posted_at"] = pd.Series(pd.NaT, index=audit.index, dtype="datetime64[ns, UTC]")
    if "actual" not in audit:
        audit["actual"] = float("nan")
    live = verified_live(root, audit)
    settled = live.loc[live.settlement_status.eq("settled")].set_index("issue_at_utc")
    if not (settled.generated_at_utc.lt(settled.actual_posted_at)
            & settled.actual_posted_at.ge(settled.index+QUARTER)).all():
        raise ValueError("Prospective label timing is invalid")
    original = pd.read_csv(settlements, parse_dates=["delivery_start_utc", "published_at_utc"])
    original = original.sort_values("published_at_utc").drop_duplicates("delivery_start_utc")
    original = original.set_index("delivery_start_utc").sort_index()
    if not original.price.reindex(settled.index).eq(settled.actual).all():
        raise ValueError("Forecast audit and first published settlements disagree")
    phases = closed_episodes(original.price)
    rows, events, all_coverage = [], [], []
    bundles = {str(delay): [f"curve_{delay}min_{name}" for name in VARIANTS] for delay in DELAYS}
    bundles["both"] = [name for names in bundles.values() for name in names]
    for label, names in bundles.items():
        forecasts = MODELS + names
        same = settled.reindex(columns=["actual", *forecasts]).dropna()
        complete = complete_events(phases, same.index)
        cases = complete.merge(same.reset_index(), left_on="quarter", right_on="issue_at_utc",
                               validate="many_to_one")
        events.append(cases.assign(dispatch_buffer=label))
        all_coverage.append({"dispatch_buffer": label, "live_records": len(live), "settled_records": len(settled),
                             "matched_records": len(same), "complete_episodes": complete.event_start.nunique()})
        groups = {"all": same, "above_200": same.loc[same.actual.gt(200)],
                  **dict(list(cases.groupby("phase")))}
        for group, eligible in groups.items():
            if not eligible.empty:
                rows.extend({"dispatch_buffer": label, "phase": group, "model": name,
                             **score(eligible.actual.to_numpy(), eligible[name].to_numpy())} for name in forecasts)
    pd.DataFrame(all_coverage).to_csv(output/"coverage.csv", index=False)
    pd.DataFrame(rows, columns=["dispatch_buffer", "phase", "model", "n", "mae", "bias", "rmse",
                                "above_200_count", "above_200_mae", "above_200_detected",
                                "above_200_false_alerts"]).to_csv(output/"metrics.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(output/"whole_events.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "settlements", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    run(**vars(parser.parse_args()))
