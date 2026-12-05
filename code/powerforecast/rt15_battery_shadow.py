"""Collect pre-cutoff battery data and matched original-release market forecasts locally."""
import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from .rt15_battery import attach, snapshot
from .rt15_data import collect
from .rt15_experiment import score
from .rt15_geography_shadow import capture_battery, record, settlement_audit, sha
from .rt_dispatch import QUARTER

MARKET = ["SystemLambda", "north_sced", "north_rtd", "peer_sced", "peer_rtd", "basis_rtd_revision"]
BATTERY = ["battery_net_mw", "battery_net_change_15m_mw", "battery_net_change_60m_mw",
           "battery_net_24h_earlier_mw"]


def matched(root, battery_roots, output):
    captures = sorted({p.parent for folder in battery_roots for p in folder.glob("**/source.json")})
    if not captures:
        raise ValueError("No timestamped battery captures")
    observations = pd.concat([snapshot(path) for path in captures], ignore_index=True)
    market = pd.read_csv(root / "settlement_audit.csv", parse_dates=["issue_at_utc", "generated_at_utc"])
    kept = market.loc[market.settlement_status.eq("settled") & market["mode"].eq("live")].copy()
    if kept.empty:
        raise ValueError("No settled live forecasts")
    market_features = []
    for row in kept.itertuples(index=False):
        path = root / "live" / row.issue_at_utc.strftime("%Y%m%dT%H%MZ") / "forecast.json"
        raw = path.read_bytes()
        if sha(raw) != row.forecast_sha256:
            raise ValueError(f"Shadow forecast hash mismatch: {path}")
        market_features.append({"issue_at_utc": row.issue_at_utc, **json.loads(raw)["market"]})
    aligned = attach(kept.issue_at_utc, observations)
    kept = kept.drop(columns="battery_net_mw").merge(aligned, on="issue_at_utc", validate="one_to_one")
    kept = kept.merge(pd.DataFrame(market_features), on="issue_at_utc", validate="one_to_one")
    kept["dispatch_forecast_error"] = kept.actual - kept.latest_dispatch
    kept["battery_eligible"] = kept.battery_net_mw.notna()
    output.mkdir(parents=True, exist_ok=True)
    kept.to_csv(output / "matched_prospective.csv", index=False)
    observations.to_csv(output / "verified_battery_captures.csv", index=False)
    print(f"{kept.battery_eligible.sum()} battery observations matched to {len(kept)} settled live forecasts", flush=True)


def evaluate(path, boundary, output):
    columns = ["issue_at_utc", "actual_posted_at"]
    eligible = pd.read_csv(path, parse_dates=columns).dropna(subset=MARKET + BATTERY)
    train = eligible.loc[eligible.issue_at_utc.lt(boundary) & eligible.actual_posted_at.le(boundary)]
    test = eligible.loc[eligible.issue_at_utc.ge(boundary)].copy()
    if train.empty or test.empty:
        raise ValueError("The selected boundary has no matched training or test quarters")
    output.mkdir(parents=True, exist_ok=True)
    comparisons = {"latest_dispatch": test.latest_dispatch}
    for name, features in (("market_change", MARKET), ("market_and_battery_change", MARKET + BATTERY)):
        model = make_pipeline(RobustScaler(), HuberRegressor(max_iter=500))
        model.fit(train[features], train.actual - train.latest_dispatch)
        comparisons[name] = test.latest_dispatch + model.predict(test[features])
        joblib.dump({"model": model, "features": features, "cutoff": boundary,
                     "last_training_label_posted_at": train.actual_posted_at.max()},
                    output / f"{name}.joblib.gz", compress=3)
    predictions = test.assign(**comparisons)
    metrics = []
    for label, rows in (("all", predictions), ("above_200", predictions.loc[test.actual.gt(200)])):
        if not rows.empty:
            metrics.extend({"window": label, "model": name, "n_train": len(train),
                            **score(rows.actual.to_numpy(), rows[name].to_numpy())} for name in comparisons)
    predictions.to_csv(output / "battery_model_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "battery_model_metrics.csv", index=False)


def sleep_until(timestamp):
    while (delay := (timestamp - pd.Timestamp.now(tz="UTC")).total_seconds()) > 0:
        time.sleep(min(delay, 45))


def refresh_settlements(root, first, through):
    if first > through or not any((root / "live").glob("*/forecast.json")):
        return
    folder = root / "settlements"
    collect(first, through + QUARTER, folder)
    settlement_audit(root, folder / "original_publications.csv")
    matched(root, [root / "battery"], root / "battery_evaluation")


def run(root, quarters, curve_manifest=None, start_at=None):
    now = pd.Timestamp.now(tz="UTC")
    first_possible = (now + pd.Timedelta(seconds=90)).ceil("15min")
    next_issue = first_possible if start_at is None else start_at
    if next_issue < first_possible or next_issue != next_issue.floor("15min"):
        raise ValueError("Start time must allow a pre-cutoff capture at a later quarter boundary")
    last_issue = next_issue + (quarters-1)*QUARTER
    print(f"Scheduled {quarters} live quarters from {next_issue} through {last_issue}", flush=True)
    # Reuse the local shadow ledger, including earlier live records if present.
    old = (pd.Timestamp(json.loads(path.read_text())["issue_at_utc"])
           for path in root.glob("*/*/forecast.json"))
    earliest = min(old, default=next_issue)
    root.mkdir(parents=True, exist_ok=True)
    for issue in pd.date_range(next_issue, periods=quarters, freq=QUARTER):
        sleep_until(issue - pd.Timedelta(seconds=75))
        if pd.Timestamp.now(tz="UTC") >= issue:
            print(f"{issue} pre-issue battery capture window missed", flush=True)
        else:
            try:
                captured = capture_battery(root / "battery")
            except (ValueError, OSError) as error:
                print(f"{issue} battery capture failed: {error}", flush=True)
            else:
                print(f"{issue} battery snapshot: {captured}", flush=True)
        sleep_until(issue)
        try:
            record(root, battery=root / "battery", live_issue=issue, curve_manifest=curve_manifest)
        except (ValueError, FileExistsError, OSError) as error:
            print(f"{issue} forecast: {error}", flush=True)
        try:
            refresh_settlements(root, earliest, issue-2*QUARTER)
        except (ValueError, OSError) as error:
            print(f"{issue} settlement: {error}", flush=True)
    # The final quarter needs time to finish delivery and publish its price.
    sleep_until(issue + QUARTER + pd.Timedelta(minutes=3))
    refresh_settlements(root, earliest, issue)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shadow", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quarters", type=int, choices=range(1, 97), metavar="1–96")
    mode.add_argument("--battery-roots", type=Path, nargs="+")
    mode.add_argument("--evaluate-at", help="First eligible test cutoff, as an ISO timestamp with offset")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--curve-manifest", type=Path)
    parser.add_argument("--start-at", help="First live quarter, as an ISO timestamp with offset")
    args = parser.parse_args()
    if args.quarters:
        start = pd.Timestamp(args.start_at).tz_convert("UTC") if args.start_at else None
        run(args.shadow, args.quarters, args.curve_manifest, start)
    elif not args.output:
        parser.error("--output is required for matching or evaluation")
    elif args.evaluate_at:
        evaluate(args.shadow / "battery_evaluation" / "matched_prospective.csv",
                 pd.Timestamp(args.evaluate_at).tz_convert("UTC"), args.output)
    else:
        matched(args.shadow, args.battery_roots, args.output)
