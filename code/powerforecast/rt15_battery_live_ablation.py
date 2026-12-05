"""Replay matched battery feature ablations using timestamped live captures."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_battery_shadow import matched
from .rt15_experiment import score
from .rt15_geography_shadow import sha
from .rt_dispatch import QUARTER

MARKET = ["lookahead_gap", "basis_sced", "system_gap"]
LEVEL = ["battery_net_mw"]
MOVES = ["battery_net_change_15m_mw", "battery_net_change_60m_mw"]
YESTERDAY = ["battery_net_24h_earlier_mw"]
FEATURES = {"market": MARKET, "market_and_battery_net": MARKET + LEVEL,
            "market_and_battery_ramps": MARKET + MOVES, "market_and_battery_yesterday": MARKET + YESTERDAY,
            "market_and_all_battery": MARKET + LEVEL + MOVES + YESTERDAY}
TIMES = ["issue_at_utc", "generated_at_utc", "actual_posted_at", "battery_seen_at", "battery_measurement_at"]


def validate(frame):
    for field in TIMES:
        frame[field] = pd.to_datetime(frame[field], utc=True, format="mixed")
    battery = frame.loc[frame.battery_eligible]
    if (not frame["mode"].eq("live").all()
            or not frame.actual_posted_at.ge(frame.issue_at_utc+QUARTER).all()
            or not frame.generated_at_utc.ge(frame.issue_at_utc).all()
            or not frame.generated_at_utc.lt(frame.actual_posted_at).all()
            or not battery.battery_seen_at.le(battery.issue_at_utc).all()
            or not battery.battery_measurement_at.le(battery.battery_seen_at).all()
            or not battery.battery_measurement_at.ge(battery.issue_at_utc-QUARTER).all()):
        raise ValueError("Battery capture, live issuance or settlement time failed audit")
    return frame


def verify_first_settlements(frame, root):
    folder = root / "settlements"
    original = pd.read_csv(folder / "original_publications.csv", dtype={"document_id": str},
                           parse_dates=["delivery_start_utc", "published_at_utc"])
    original = original.sort_values("published_at_utc").drop_duplicates("delivery_start_utc").set_index("delivery_start_utc")
    for row in frame.itertuples(index=False):
        original_row = original.loc[pd.Timestamp(row.issue_at_utc)]
        # Older audit CSVs inferred numeric IDs where pending settlements left blanks.
        if (original_row.document_id != str(row.actual_doc_id).removesuffix(".0") or original_row.sha256 != row.actual_sha256
                or pd.Timestamp(row.actual_posted_at) != original_row.published_at_utc
                or original_row.price != row.actual
                or sha((folder / "raw" / f"{original_row.document_id}.zip").read_bytes()) != row.actual_sha256):
            raise ValueError(f"Live settlement does not match the first retained release for {row.issue_at_utc}")


def evaluate(train_source, test_source, cutoff, output):
    train_source, test_source = validate(train_source), validate(test_source)
    design = []
    for frame in (train_source, test_source):
        frame = frame.assign(lookahead_gap=frame.north_rtd-frame.north_sced,
                             system_gap=frame.SystemLambda-frame.north_sced)
        design.append(frame.loc[frame.battery_eligible].dropna(subset=FEATURES["market_and_all_battery"]))
    train = design[0].loc[design[0].issue_at_utc.lt(cutoff) & design[0].actual_posted_at.le(cutoff)].copy()
    base_test = test_source.loc[test_source.issue_at_utc.ge(cutoff)]
    test = design[1].loc[design[1].issue_at_utc.ge(cutoff)].copy()
    if train.empty or test.empty or train.issue_at_utc.duplicated().any() or test.issue_at_utc.duplicated().any():
        raise ValueError("No unique matched chronological training and test samples")

    target = train.actual - train.latest_dispatch
    forecasts = {"latest_dispatch": test.latest_dispatch, "dispatch_plus_training_bias": test.latest_dispatch + target.median()}
    coefficients = []
    for name, columns in FEATURES.items():
        fit = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(train[columns], target)
        forecasts[name] = test.latest_dispatch + fit.predict(test[columns])
        ridge = fit.named_steps["ridge"]
        scaler = fit.named_steps["standardscaler"]
        coefficients.extend({"model": name, "input": column, "price_change_per_input_unit": coefficient / scale}
                            for column, coefficient, scale in zip(columns, ridge.coef_, scaler.scale_))
        joblib.dump({"model": fit, "features": columns, "cutoff": cutoff,
                     "latest_training_settlement_posted": train.actual_posted_at.max()}, output / f"{name}.joblib.gz", compress=3)
    keep = ["issue_at_utc", "actual", "actual_posted_at", "forecast_sha256", "actual_sha256", "battery_seen_at",
            "battery_measurement_at", "battery_sha256", *FEATURES["market_and_all_battery"]]
    test = test[keep].assign(**forecasts)
    results = [{"model": name, **score(test.actual.to_numpy(), test[name].to_numpy())} for name in forecasts]
    train.to_parquet(output / "matched_training.parquet", index=False)
    test.to_parquet(output / "matched_predictions.parquet", index=False)
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(coefficients).to_csv(output / "coefficients.csv", index=False)
    if len(train) >= 3:
        sensitivity = []
        for omitted in train.index:
            keep = train.index.difference([omitted])
            for name, columns in FEATURES.items():
                fit = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(train.loc[keep, columns], target.loc[keep])
                point = test.latest_dispatch + fit.predict(test[columns])
                sensitivity.append({"omitted_training_issue_utc": train.loc[omitted, "issue_at_utc"],
                                    "model": name, **score(test.actual.to_numpy(), point.to_numpy())})
        pd.DataFrame(sensitivity).to_csv(output / "remove_one_training_quarter.csv", index=False)
    pd.DataFrame([{"split_cutoff_utc": cutoff, "n_train": len(train), "n_test": len(test),
                   "n_test_before_battery_match": len(base_test), "latest_training_settlement_posted": train.actual_posted_at.max(),
                   "first_test_issue": test.issue_at_utc.min(), "last_test_issue": test.issue_at_utc.max()}]).to_csv(
        output / "coverage.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("early", "later", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--cutoff", required=True)
    args = parser.parse_args()
    sources = [args.early, args.later]
    paths = [args.output / source.name for source in sources]
    for source, folder in zip(sources, paths):
        matched(source, [entry / "battery" for entry in sources], folder)
    tables = [pd.read_csv(path / "matched_prospective.csv", dtype={"actual_doc_id": str}) for path in paths]
    for table, source in zip(tables, sources):
        verify_first_settlements(table, source)
    evaluate(*tables, pd.Timestamp(args.cutoff).tz_convert("UTC"), args.output)


if __name__ == "__main__":
    main()
