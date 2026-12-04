"""Audit a recovered paper split, feature matrix and predictions against original ERCOT settlements."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .rt15_experiment import score

DELIVERY = "delivery_start_utc"
ISSUE = "issue_at_utc"
KEY = ["fold", DELIVERY]
QUARTER = pd.Timedelta(minutes=15)


def stamps(frame, columns):
    result = frame.copy()
    for name in columns:
        values = result[name].map(pd.Timestamp)
        if not all(pd.notna(value) and value.tzinfo is not None for value in values):
            raise ValueError(f"{name} must contain original offset-aware timestamps")
        result[name] = pd.to_datetime(values, utc=True).astype("datetime64[ns, UTC]")
    return result


def audit(settlements, membership, features, point, point_type, published=None):
    selection = settlements.loc[settlements.point.eq(point) & settlements.type.eq(point_type)]
    target = stamps(selection, [DELIVERY, "published_at_utc"])
    if (target.empty or target[DELIVERY].duplicated().any() or not np.isfinite(target.price).all()
            or target.published_at_utc.lt(target[DELIVERY]+QUARTER).any()):
        raise ValueError("Provide one original first settlement per eligible quarter at the chosen point")
    assignments = stamps(membership, [DELIVERY, ISSUE])
    if (assignments.empty or assignments[KEY].isna().any().any() or assignments.duplicated(KEY).any()
            or not assignments.role.isin(("train", "test")).all()
            or (assignments[DELIVERY].dt.floor("15min") != assignments[DELIVERY]).any()
            or assignments[ISSUE].gt(assignments[DELIVERY]).any()):
        raise ValueError("Invalid or duplicate benchmark split membership")
    roles = assignments.groupby("fold").role.nunique()
    if not roles.eq(2).all() or assignments.loc[assignments.role.eq("test"), DELIVERY].duplicated().any():
        raise ValueError("Each fold needs train and test rows, with unique scored deliveries")
    assigned = assignments.merge(target[[DELIVERY, "price", "published_at_utc", "document_id", "source_sha256"]],
                                 on=DELIVERY, how="left", validate="many_to_one")
    if assigned.price.isna().any():
        raise ValueError("The original settlement archive does not cover every assigned quarter")
    values = stamps(features, [DELIVERY, "available_at_utc"])
    valid_keys = KEY+["feature"]
    if values.empty or values[valid_keys].isna().any().any() or values.duplicated(valid_keys).any():
        raise ValueError("A feature is missing its identity or occurs twice for one issue")
    if not np.isfinite(pd.to_numeric(values.value, errors="coerce")).all():
        raise ValueError("Benchmark feature values must be finite")
    shaped = values.merge(assigned[[*KEY, ISSUE, "role"]], on=KEY, how="outer", indicator=True,
                          validate="many_to_one")
    if not shaped._merge.eq("both").all():
        raise ValueError("The feature matrix does not cover precisely the declared benchmark rows")
    # Compare each issue with the union of the fold's predictor names.
    per_fold = shaped.groupby("fold").feature.nunique()
    expected = shaped.fold.map(per_fold)
    actual = shaped.groupby(KEY).feature.transform("nunique")
    if not expected.eq(actual).all():
        raise ValueError("Feature names differ across rows in a fold")
    shaped["released_after_issue"] = shaped.available_at_utc.gt(shaped[ISSUE])
    violations = shaped.loc[shaped.released_after_issue].drop(columns="_merge")
    overview = []
    for fold, rows in assigned.groupby("fold"):
        train, test = rows.loc[rows.role.eq("train")], rows.loc[rows.role.eq("test")]
        fit_deadline = test[ISSUE].min()
        future = train.published_at_utc.gt(fit_deadline)
        late_tests = violations.loc[violations.fold.eq(fold) & violations.role.eq("test")]
        late_train = violations.loc[violations.fold.eq(fold) & violations.role.eq("train")]
        overview.append({"fold": fold, "training_rows": len(train), "test_rows": len(test),
                         "earliest_test_issue_utc": fit_deadline,
                         "training_labels_released_after_first_test": int(future.sum()),
                         "training_rows_with_late_features": int(late_train[DELIVERY].nunique()),
                         "test_rows_with_late_features": int(late_tests[DELIVERY].nunique()),
                         "release_times_pass_point_in_time_checks":
                             not future.any() and late_train.empty and late_tests.empty})
    scored = assigned.loc[assigned.role.eq("test")].copy()
    observed = None
    if published is not None:
        points = stamps(published, [DELIVERY])
        points["prediction"] = pd.to_numeric(points.prediction, errors="coerce")
        if points.duplicated(KEY).any() or not np.isfinite(points.prediction).all():
            raise ValueError("Published predictions must be finite and unique per fold and delivery")
        scored = scored.merge(points[[*KEY, "prediction"]], on=KEY, how="outer", validate="one_to_one",
                              indicator=True)
        if not scored._merge.eq("both").all():
            raise ValueError("Predictions do not match the exact test membership")
        scored = scored.drop(columns="_merge")
        scored["absolute_error"] = (scored.price-scored.prediction).abs()
        observed = score(scored.price.to_numpy(), scored.prediction.to_numpy())
    return pd.DataFrame(overview), violations, scored, observed


def run(settlements, membership, features, point, point_type, output, published=None):
    parts = audit(pd.read_parquet(settlements), pd.read_csv(membership, dtype={"fold": str}),
                  pd.read_parquet(features).astype({"fold": str}), point, point_type,
                  pd.read_csv(published, dtype={"fold": str}) if published else None)
    coverage, violations, test, metric = parts
    output.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(output/"split_and_clock_audit.csv", index=False)
    violations.to_parquet(output/"late_features.parquet", index=False)
    test.to_parquet(output/"exact_test_rows.parquet", index=False)
    if metric is not None:
        pd.DataFrame([metric]).to_csv(output/"submitted_prediction_metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("settlements", "membership", "features", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--point", required=True)
    parser.add_argument("--point-type", required=True)
    parser.add_argument("--published", type=Path)
    run(**vars(parser.parse_args()))
