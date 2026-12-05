"""Measure resource-node price breadth from original, cutoff-valid ERCOT reports."""
import argparse
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_experiment import score
from .rt15_geography import CORE, SHARED, BASIS, read_checked
from .rt15_sequence_research import event_phases
from .rt_dispatch import FIVE, QUARTER, time_utc

LEVELS = ["dispatch_middle_vs_north", "dispatch_node_span", "lookahead_middle_change",
          "lookahead_fraction_rising", "lookahead_fraction_falling", "lookahead_node_span"]
REVISIONS = ["revision_middle", "revision_span", "revision_fraction_falling",
             "revision_fraction_rising", "revision_available"]
MIN_NODES = 500


def breadth(values):
    low, middle, high = np.quantile(values, [.10, .50, .90])
    return middle, high - low, np.mean(values > 20), np.mean(values < -20)


def decoder(sources):
    @lru_cache(maxsize=8)
    def decode(kind, doc_id, digest):
        paths = [source / kind / f"{doc_id}.zip" for source in sources]
        path = next((path for path in paths if path.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Missing original {kind} {doc_id}")
        table = read_checked(path, digest)
        if kind == "sced":
            stamp, flag = table[["SCEDTimestamp", "RepeatedHourFlag"]].drop_duplicates().iloc[0]
            return time_utc(stamp, flag), table.set_index("SettlementPoint").LMP
        issue, flag = table[["RTDTimestamp", "RepeatedHourFlag"]].drop_duplicates().iloc[0]
        table = table.loc[table.SettlementPointType.eq("RN")]
        stamps = table[["IntervalEnding", "IntervalRepeatedHourFlag"]].drop_duplicates().copy()
        stamps["ends"] = [time_utc(t, f) for t, f in stamps.itertuples(index=False, name=None)]
        table = table.merge(stamps, validate="many_to_one").pivot(index="ends", columns="SettlementPoint", values="LMP")
        return time_utc(issue, flag), table
    return decode


def mean_at_quarter(table, issue):
    three = table.reindex([issue + i * FIVE for i in (1, 2, 3)]).dropna(axis=1)
    if three.shape[1] < MIN_NODES or not np.isfinite(three.to_numpy()).all():
        raise ValueError(f"Inadequate resource-node forecast coverage for {issue}")
    return three.mean(axis=0)


def features(panel, sources):
    decode = decoder(sources)
    records = []
    for row in panel.itertuples(index=False):
        issue = row.issue_at_utc
        sced_run, dispatch = decode("sced", row.sced_doc_id, row.sced_sha256)
        rtd_run, outlook = decode("rtd", row.rtd_doc_id, row.rtd_sha256)
        if not (sced_run <= row.sced_published <= issue and rtd_run <= row.rtd_published <= issue):
            raise ValueError(f"Unavailable original report at {issue}")
        forward = mean_at_quarter(outlook, issue)
        current = dispatch.reindex(forward.index).dropna()
        if len(current) < MIN_NODES or not np.isfinite(current.to_numpy()).all():
            raise ValueError(f"Inadequate resource-node dispatch coverage for {issue}")
        dispatch_middle, dispatch_span, *_ = breadth(current)
        change, _, rising, falling = breadth(forward.loc[current.index] - current)
        _, rtd_span, *_ = breadth(forward)
        data = dict(issue_at_utc=issue, node_count=len(current), forecast_node_count=len(forward),
                    dispatch_middle_vs_north=dispatch_middle-row.sced_last, dispatch_node_span=dispatch_span,
                    lookahead_middle_change=change, lookahead_fraction_rising=rising,
                    lookahead_fraction_falling=falling, lookahead_node_span=rtd_span)
        if row.revision_available:
            previous_run, former = decode("rtd", row.earlier_rtd_doc_id, row.earlier_rtd_sha256)
            if not previous_run <= row.earlier_rtd_posted < row.rtd_published <= issue:
                raise ValueError(f"Unavailable earlier original forecast at {issue}")
            common = (forward - mean_at_quarter(former, issue)).dropna()
            if len(common) < MIN_NODES:
                raise ValueError(f"Inadequate matched forecast revision coverage for {issue}")
            middle, span, up, down = breadth(common)
            data.update(revision_middle=middle, revision_span=span, revision_fraction_rising=up,
                        revision_fraction_falling=down, revision_node_count=len(common))
        records.append(data)
    return panel.merge(pd.DataFrame(records), on="issue_at_utc", validate="one_to_one")


def evaluate(frame, folder):
    event = pd.Timestamp("2026-11-11T06:00Z")
    quiet = event + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    core = list(dict.fromkeys(CORE + SHARED + BASIS))
    models, metrics, all_predictions = {}, [], []
    for split, cutoff, start, stop in (
        ("spike_day", event, event, quiet), ("quiet", quiet, quiet, later),
        ("later_no_refit", quiet, later, frame.issue_at_utc.max() + QUARTER),
    ):
        train = frame.loc[frame.issue_at_utc.lt(cutoff) & frame.actual_published_at.le(cutoff)]
        test = frame.loc[frame.issue_at_utc.ge(start) & frame.issue_at_utc.lt(stop)].copy()
        forecast = {"latest_dispatch": test.sced_last, "stress_rule": test.prior_stress_rule}
        for group, columns in (("four_hubs", core), ("resource_nodes", core + LEVELS),
                               ("resource_nodes_and_revisions", list(dict.fromkeys(core + LEVELS + REVISIONS)))):
            for family, estimator in (
                ("median_linear", make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))),
                ("lightgbm", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                           num_leaves=7, min_child_samples=8, verbosity=-1,
                                           n_jobs=1, random_state=2026)),
            ):
                if family == "median_linear" and group.endswith("revisions"):
                    continue
                name = f"{family}_{group}"
                bundle = {"estimator": estimator, "features": columns, "anchor": "sced_last",
                          "train_max_publication": str(train.actual_published_at.max())}
                if split == "later_no_refit":
                    estimator = models[name]["estimator"]
                else:
                    estimator.fit(train[columns], train.actual-train.sced_last)
                if split == "quiet":
                    models[name] = bundle
                    joblib.dump(bundle, folder / f"{name}.joblib.gz", compress=3)
                forecast[name] = test.sced_last + estimator.predict(test[columns])
        test = test.assign(split=split, **forecast)
        periods = {"all": pd.Series(True, index=test.index)}
        if split == "spike_day":
            periods.update(event_phases(test))
        for phase, keep in periods.items():
            for name in forecast:
                metrics.append({"split": split, "phase": phase, "model": name, "n_train": len(train),
                                **score(test.loc[keep, "actual"].to_numpy(), test.loc[keep, name].to_numpy())})
        all_predictions.append(test[["issue_at_utc", "split", "actual", "sced_published",
                                     "rtd_published", "earlier_rtd_posted", "node_count",
                                     "forecast_node_count", "revision_node_count",
                                     *LEVELS, *REVISIONS, *forecast]])
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(folder / "predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = features(pd.read_parquet(args.panel), args.sources)
    inputs.to_parquet(args.output / "admitted_inputs.parquet", index=False)
    evaluate(inputs, args.output)
