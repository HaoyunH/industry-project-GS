"""Evaluate the speed and consistency of statewide price movements between original dispatch runs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .rt15_dispatch_reference import FEATURES, inputs, original_sced
from .rt15_experiment import score
from .rt15_five_minute_curve import make_targets
from .rt15_geography import settlement_ledger
from .rt15_peer_decomposition import event_quarters, paired
from .rt15_system_basis import CUTOFF, fit
from .rt_dispatch import QUARTER

MOVES = ["lambda_last_move", "lambda_prior_move", "adder_last_move", "adder_prior_move"]
TIMING = ["current_run_age_minutes", "last_gap_minutes", "prior_gap_minutes"]
SPEED = ["lambda_last_rate", "lambda_prior_rate", "lambda_rate_change", "both_lambda_moves_down"]


def path_features(issues, reports, delay):
    """Use at most three distinct eligible runs ordered by execution, even if postings arrive out of order."""
    ordered = reports.sort_values("run").reset_index(drop=True)
    clock = pd.DatetimeIndex(ordered.run).as_unit("ns")
    if not clock.is_unique or (ordered.published < ordered.run).any():
        raise ValueError("Invalid SCED run or posting chronology")
    run_ns = clock.asi8
    posted_ns = pd.DatetimeIndex(ordered.published).as_unit("ns").asi8
    minute = pd.Timedelta(minutes=1).value
    ready_ns = np.maximum(run_ns+delay*minute, posted_ns)
    observations = ordered[["system_lambda", "energy_adder"]].to_numpy()
    rows = []
    for issue, issue_ns in zip(issues, pd.DatetimeIndex(issues).as_unit("ns").asi8):
        row = {"quarter": issue}
        lower, upper = np.searchsorted(run_ns, [issue_ns-20*minute, issue_ns], side="right")
        known = np.flatnonzero(ready_ns[lower:upper] <= issue_ns)+lower
        if len(known) < 3:
            rows.append(row)
            continue
        chosen = known[-3:]
        gaps = np.diff(run_ns[chosen])/minute
        age = (issue_ns-run_ns[chosen[-1]])/minute
        if age > 10 or (gaps < 1).any() or (gaps > 10).any():
            rows.append(row)
            continue
        prior, last = np.diff(observations[chosen], axis=0)
        prior_rate, last_rate = prior[0]/gaps[0], last[0]/gaps[1]
        row.update(dict(zip(MOVES, [last[0], prior[0], last[1], prior[1]])))
        row.update(dict(zip(TIMING, [age, gaps[1], gaps[0]])))
        row.update(dict(zip(SPEED, [last_rate, prior_rate, last_rate-prior_rate, float(last[0]<0 and prior[0]<0)])))
        for j, at in enumerate(reversed(chosen)):
            row[f"path_{j}_run"] = ordered.run.iat[at]
            row[f"path_{j}_published"] = ordered.published.iat[at]
        rows.append(row)
    fields = MOVES+TIMING+SPEED+[f"path_{j}_{name}" for j in range(3) for name in ("run", "published")]
    return pd.DataFrame(rows).set_index("quarter").reindex(columns=fields)


def run(hubs, dispatch, releases, settlements, market, output):
    archive = pd.read_parquet(hubs)
    modeled = archive.assign(settlement_posted=archive.index+2*QUARTER)
    reports = pd.read_parquet(dispatch).assign(published=lambda frame: frame.run)
    original = original_sced(releases)
    archive_target = make_targets(archive.index, reports)
    original_prices = pd.concat([settlement_ledger(p) for p in settlements]).sort_values("settlement_posted")
    original_prices = original_prices.drop_duplicates("issue_at_utc").set_index("issue_at_utc").sort_index()
    market_panel = pd.read_parquet(market).set_index("issue_at_utc").sort_index()
    events = event_cohorts(archive.HB_NORTH)
    all_metrics, audits, cover = [], [], []
    names = ("two_part", "distinct_moves", "moves_and_speed")
    for delay in (1, 5):
        folder = output/f"lag{delay}"
        folder.mkdir(parents=True, exist_ok=True)
        x = inputs(archive.index, reports, modeled, delay).join(archive_target)
        x = x.join(path_features(x.index, reports, delay))
        x["basis_actual"] = x.actual-x.system_actual
        train = x.loc[x.label_posted.le(CUTOFF)].dropna(subset=["system_actual", "basis_actual"])
        test = x.loc[x.index >= CUTOFF].copy()
        released = inputs(market_panel.index, original, original_prices, delay)
        released = released.join(path_features(released.index, original, delay))
        if not np.allclose(released.actual, market_panel.actual.reindex(released.index), rtol=0, atol=.00001):
            raise ValueError("First original settlement prices differ")
        joint = pd.concat([test.assign(source="archive"), released.assign(source="original")])
        local = fit(train, joint, FEATURES, "basis_actual", "old_system_basis", folder/"local.joblib.gz")
        joint["local_forecast"] = local.to_numpy()
        for name, fields in zip(names, (FEATURES, FEATURES+MOVES, FEATURES+MOVES+TIMING+SPEED)):
            result = fit(train, joint, fields, "system_actual", "current", folder/f"{name}.joblib.gz")
            joint[name+"_system"] = result.to_numpy()
            joint[name] = joint[name+"_system"]+joint.local_forecast
        for source, frame in joint.groupby("source"):
            whole = event_quarters(frame, events).merge(frame.reset_index(names="quarter"),
                                                         on="quarter", validate="many_to_one")
            phases = events.loc[events.event_start.isin(whole.event_start)].merge(whole, on=["event_start", "quarter"])
            periods = {"all": frame, "whole_events": whole, "spikes": frame.loc[frame.actual.gt(200)]}
            periods.update(dict(list(phases.groupby("phase"))))
            for segment, sample in periods.items():
                if sample.empty:
                    continue
                for model in names:
                    all_metrics.append({"minutes": delay, "source": source, "cohort": segment, "model": model,
                                        **score(sample.actual.to_numpy(), sample[model].to_numpy())})
                    if model != "two_part":
                        audits.append(paired(sample, model, delay, segment) | {"source": source})
            frame.to_parquet(folder/f"{source}_predictions.parquet")
            phases.to_csv(folder/f"{source}_event_phases.csv", index=False)
            cover.append({"minutes": delay, "source": source, "train_n": len(train),
                          "last_training_label": train.label_posted.max(), "test_n": len(frame),
                          "distinct_path_n": frame.lambda_last_rate.count(), "complete_events": whole.event_start.nunique()})
    pd.DataFrame(cover).to_csv(output/"coverage.csv", index=False)
    pd.DataFrame(all_metrics).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(audits).to_csv(output/"paired_errors.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hubs", "dispatch", "releases", "market", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--settlements", nargs="+", type=Path, required=True)
    run(**vars(parser.parse_args()))
