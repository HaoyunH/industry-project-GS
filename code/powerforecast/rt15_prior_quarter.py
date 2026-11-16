"""Estimate the preceding quarter's settlement before ERCOT publishes it."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .paper_rt15 import recurrent
from .rt15_experiment import score
from .rt15_geography import CORE, SHARED, BASIS
from .rt15_sequence_research import event_phases
from .rt_dispatch import QUARTER

FEATURES = ["previous_dispatch_proxy", "previous_dispatch_vs_latest", "previous_dispatch_range"]
MAX_GAP = pd.Timedelta(minutes=8)


def dispatch_history(paths):
    frames = [pd.read_parquet(path) for path in paths]
    rows = pd.concat(frames, ignore_index=True).sort_values("published")
    if rows.run.gt(rows.published).any() or rows.groupby("run").lmp.nunique().gt(1).any():
        raise ValueError("Inconsistent SCED originals across retained reports")
    return rows.drop_duplicates("run").sort_values("run").reset_index(drop=True)


def estimate(issues, dispatch):
    records = []
    seek = pd.DatetimeIndex(dispatch.run)
    for issue in issues:
        start = issue - QUARTER
        # Include the last possible carry-in and only originals already published.
        candidates = dispatch.iloc[seek.searchsorted(start-MAX_GAP):seek.searchsorted(issue)]
        rows = candidates.loc[candidates.published.le(issue)]
        begin = rows.run.searchsorted(start, side="right") - 1
        if begin < 0:
            continue
        rows = rows.iloc[begin:]
        changes = rows.run.tolist()
        starts = [start, *changes[1:]]
        ends = [*changes[1:], issue]
        if max(end - change for end, change in zip(ends, changes)) > MAX_GAP:
            continue
        weights = np.array([(end-beg).total_seconds() for beg, end in zip(starts, ends)])
        previous = np.average(rows.lmp, weights=weights)
        records.append({"issue_at_utc": issue, "previous_dispatch_proxy": previous,
                        "previous_dispatch_vs_latest": previous-rows.lmp.iloc[-1],
                        "previous_dispatch_range": rows.lmp.max()-rows.lmp.min(),
                        "previous_dispatch_last": rows.lmp.iloc[-1],
                        "proxy_latest_post": rows.published.max(),
                        "proxy_runs": len(rows),
                        "proxy_run_docs": ",".join(rows.doc_id.astype(str)),
                        "proxy_run_hashes": ",".join(rows.sha256)})
    return pd.DataFrame(records)


def combine_sced_adders(dispatch, ledger):
    joined = dispatch.merge(ledger, on="run", validate="one_to_one").sort_values("run")
    joined["published"] = joined[["published", "adder_posted"]].max(axis=1)
    joined["lmp"] = joined.lmp + joined.adder
    joined["doc_id"] = joined.doc_id.astype(str) + "+" + joined.adder_doc
    joined["sha256"] = joined.sha256 + "+" + joined.adder_sha256
    return joined


def reconstruct_with_adders(panel, dispatch, ledger_path, issues, output):
    ledger = pd.read_csv(ledger_path, parse_dates=["run", "adder_posted"], dtype={"adder_doc": str})
    revised = estimate(issues, combine_sced_adders(dispatch, ledger))
    diagnostic = panel[["issue_at_utc", "previous_first_published_price", "proxy_estimation_error"]]
    revised = revised.merge(diagnostic, on="issue_at_utc", validate="one_to_one")
    revised["full_proxy_error"] = revised.previous_dispatch_proxy - revised.previous_first_published_price
    revised.to_csv(output / "sced_adder_reconstruction.csv", index=False)


def compare_paper_families(panel, paths, output):
    inputs = pd.concat([pd.read_csv(p, parse_dates=["delivery_start_utc", "published_at_utc"])
                        for p in paths], ignore_index=True)
    inputs = inputs.sort_values("published_at_utc").drop_duplicates("delivery_start_utc").set_index("delivery_start_utc")
    issues = panel.issue_at_utc
    data = panel.set_index("issue_at_utc").copy()
    history = []
    for offset in range(2, 18):
        older = inputs.reindex(issues - offset * QUARTER)
        name = f"lag_{offset}"
        data[name] = np.where(older.published_at_utc.le(pd.DatetimeIndex(issues)), older.price, np.nan)
        history.append(name)
    cal = ["hour_fraction", "weekday_fraction", "month_fraction"]
    local = data.index.tz_convert("America/Chicago")
    data[cal[0]] = (local.hour * 60 + local.minute) / 1440
    data[cal[1]] = local.dayofweek / 7
    data[cal[2]] = (local.month - 1) / 12
    data["lag_1_proxy"] = data.previous_dispatch_proxy
    available = data.dropna(subset=history + ["lag_1_proxy"])
    event = pd.Timestamp("2026-11-11T06:00Z")
    quiet = event + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    predictions, metrics = [], []
    for fit_split, cutoff, stop in (("spike_day", event, quiet), ("post_spike", quiet, data.index.max()+QUARTER)):
        train = available.loc[(available.index < cutoff) & available.actual_published_at.le(cutoff)]
        test = available.loc[(available.index >= cutoff) & (available.index < stop)].copy()
        forecasts = {"older_settlement": test.lag_2, "previous_proxy_persistence": test.lag_1_proxy,
                     "latest_dispatch": test.sced_last}
        for variant, columns in (("settlement_only", history + cal),
                                 ("with_proxy", history + cal + ["lag_1_proxy"])):
            forest = RandomForestRegressor(n_estimators=60, max_features=1., n_jobs=1, random_state=17)
            forest.fit(train[columns], train.actual)
            forecasts[f"bagged_60_{variant}"] = forest.predict(test[columns])
            pred, rnn = recurrent(train, test, columns)
            forecasts[f"rnn_{variant}"] = pred
            joblib.dump({"estimator": forest, "features": columns,
                         "last_training_publication": str(train.actual_published_at.max())},
                        output / f"{fit_split}_bagged_60_{variant}.joblib.gz", compress=3)
            torch.save(rnn | {"last_training_publication": str(train.actual_published_at.max())},
                       output / f"{fit_split}_rnn_{variant}.pt")
        test = test.assign(**forecasts)
        labels = ["spike_day"] if fit_split == "spike_day" else ["quiet", "later_no_refit"]
        test["split"] = labels[0] if len(labels) == 1 else np.where(test.index < later, *labels)
        predictions.append(test[["split", "actual", *forecasts]])
        for split, rows in test.groupby("split"):
            for variant in forecasts:
                metrics.append({"split": split, "model": variant, "n_train": len(train),
                                **score(rows.actual.to_numpy(), rows[variant].to_numpy())})
    pd.DataFrame(metrics).to_csv(output / "paper_family_metrics.csv", index=False)
    pd.concat(predictions).to_csv(output / "paper_family_predictions.csv")


def run(panel, dispatch, output):
    output.mkdir(parents=True, exist_ok=True)
    issue = panel.issue_at_utc
    merged = panel.merge(estimate(issue, dispatch), on="issue_at_utc", how="left", validate="one_to_one")
    valid = merged.proxy_latest_post.notna()
    if not merged.loc[valid, "proxy_latest_post"].le(merged.loc[valid, "issue_at_utc"]).all():
        raise ValueError("Unpublished dispatch included in prior quarter reconstruction")
    # Retain the first publication as a diagnostic, outside the feature list.
    merged["previous_first_published_price"] = panel.set_index("issue_at_utc").actual.reindex(issue-QUARTER).to_numpy()
    merged["previous_first_published_at"] = panel.set_index("issue_at_utc").actual_published_at.reindex(issue-QUARTER).to_numpy()
    merged["proxy_estimation_error"] = merged.previous_dispatch_proxy - merged.previous_first_published_price
    merged[["issue_at_utc", "actual", "previous_first_published_price", "previous_first_published_at",
            "proxy_estimation_error", "proxy_latest_post", "proxy_runs", "proxy_run_docs",
            "proxy_run_hashes", *FEATURES]].to_csv(output / "proxy_ledger.csv", index=False)
    event = pd.Timestamp("2026-11-11T06:00Z")
    quiet = event + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    market = list(dict.fromkeys(CORE + SHARED + BASIS))
    variants = {"market": market, "with_previous_dispatch_proxy": market + FEATURES}
    frozen, metrics, series = {}, [], []
    for split, cutoff, start, stop in (
        ("spike_day", event, event, quiet), ("quiet", quiet, quiet, later),
        ("later_no_refit", quiet, later, issue.max()+QUARTER),
    ):
        window = merged.issue_at_utc.ge(start) & merged.issue_at_utc.lt(stop)
        train = merged.loc[valid & merged.issue_at_utc.lt(cutoff) & merged.actual_published_at.le(cutoff)]
        test = merged.loc[valid & window].copy()
        predictions = {"latest_dispatch": test.sced_last, "previous_proxy_persistence": test.previous_dispatch_proxy,
                       "older_settlement": test.last_settlement, "stress_rule": test.prior_stress_rule}
        for variant, columns in variants.items():
            for name, estimator in (
                ("median_linear", make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))),
                ("lightgbm", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                           num_leaves=7, min_child_samples=8, verbosity=-1,
                                           n_jobs=1, random_state=2026)),
            ):
                key = f"{name}_{variant}"
                if split == "later_no_refit":
                    estimator = frozen[key]
                else:
                    estimator.fit(train[columns], train.actual-train.sced_last)
                    if split == "quiet":
                        frozen[key] = estimator
                        joblib.dump({"estimator": estimator, "features": columns, "anchor": "sced_last",
                                     "last_training_publication": str(train.actual_published_at.max())},
                                    output / f"{key}.joblib.gz", compress=3)
                predictions[key] = test.sced_last + estimator.predict(test[columns])
        test = test.assign(split=split, **predictions)
        series.append(test[["split", "issue_at_utc", "actual", "proxy_estimation_error", *predictions]])
        phases = {"all": pd.Series(True, index=test.index)}
        if split == "spike_day":
            # Use the full settled event to assign phases before applying the matched-input mask.
            phases.update({key: mask.reindex(test.index)
                           for key, mask in event_phases(merged.loc[window]).items()})
        for phase, select in phases.items():
            for name in predictions:
                sample = test.loc[select]
                if sample.empty:
                    continue
                metrics.append({"split": split, "phase": phase, "model": name, "train_n": len(train),
                                "target_n": int(window.sum()),
                                **score(sample.actual.to_numpy(), sample[name].to_numpy())})
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.concat(series, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    return merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--dispatch", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--settlements", type=Path, nargs="+")
    parser.add_argument("--adder-ledger", type=Path)
    parser.add_argument("--adder-issues", nargs="+")
    args = parser.parse_args()
    if bool(args.adder_ledger) != bool(args.adder_issues):
        parser.error("Supply both --adder-ledger and --adder-issues for the diagnostic")
    dispatch = dispatch_history(args.dispatch)
    panel = run(pd.read_parquet(args.panel), dispatch, args.output)
    if args.settlements:
        compare_paper_families(panel, args.settlements, args.output)
    if args.adder_ledger:
        reconstruct_with_adders(panel, dispatch, args.adder_ledger,
                                pd.to_datetime(args.adder_issues, utc=True), args.output)
