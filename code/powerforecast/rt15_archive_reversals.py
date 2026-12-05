"""Test a reversal-specific model on chronologically held-out 2026 archive events."""
import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, hub_archive, make_panel
from .rt15_experiment import score
from .rt_dispatch import QUARTER

BOUNDARY = pd.Timestamp("2026-07-01", tz="America/Chicago").tz_convert("UTC")
SPIKE = 200


def tree(**overrides):
    params = {"n_estimators": 110, "num_leaves": 15, "min_child_samples": 48,
              "n_jobs": 1, "verbosity": -1, "random_state": 17}
    params.update(overrides)
    return params


def fits(train, test, core, geo, folder):
    output = {"older_settlement": test.lag_2, "cleared_day_ahead": test.day_ahead}
    models = {}
    for name, predictor, columns in (
        ("robust_ar2", make_pipeline(RobustScaler(), HuberRegressor(max_iter=1000)), ["lag_2", "lag_3"]),
        ("median_tree", LGBMRegressor(objective="quantile", alpha=.5, **tree()), core),
        ("median_tree_four_hubs", LGBMRegressor(objective="quantile", alpha=.5, **tree()), core + geo),
    ):
        predictor.fit(train[columns], train.actual - train.lag_2)
        output[name] = test.lag_2 + predictor.predict(test[columns])
        models[name] = (predictor, columns)

    # Condition on the older settlement known to this replay at prediction time.
    columns = core + geo
    elevated_train = train.loc[train.lag_2.gt(SPIKE)]
    elevated_test = test.loc[test.lag_2.gt(SPIKE)]
    params = tree(n_estimators=70, num_leaves=7, min_child_samples=12)
    classifier = LGBMClassifier(**params)
    classifier.fit(elevated_train[columns], elevated_train.actual.le(SPIKE))
    output["reversal_probability"] = pd.Series(np.nan, index=test.index)
    output["reversal_probability"].loc[elevated_test.index] = classifier.predict_proba(elevated_test[columns])[:, 1]
    output["median_tree_reversal_gate"] = output["median_tree_four_hubs"].copy()
    reversal = elevated_train.loc[elevated_train.actual.le(SPIKE)]
    below_model = LGBMRegressor(objective="quantile", alpha=.5, **params)
    below_model.fit(reversal[columns], reversal.actual)
    apply = output["reversal_probability"].ge(.5)
    output["median_tree_reversal_gate"].loc[apply] = np.minimum(below_model.predict(test.loc[apply, columns]), SPIKE)
    models["reversal_classifier"] = (classifier, columns)
    models["reversal_price_below_threshold"] = (below_model, columns)
    for name, (model, features) in models.items():
        joblib.dump({"model": model, "features": features, "last_train_delivery": str(train.index.max()),
                     "gate": {"anchor_above": SPIKE, "probability_at_least": .5}}, folder / f"{name}.joblib.gz",
                    compress=3)
    return test.assign(**output), [name for name in output if name != "reversal_probability"]


def evaluate(prices, pred, models, output):
    windows = {
        "all": pred,
        "quiet": pred.loc[pred.actual.le(SPIKE) & pred.lag_2.le(SPIKE)],
        "above_200": pred.loc[pred.actual.gt(SPIKE)],
        "released_high_settlement": pred.loc[pred.lag_2.gt(SPIKE)],
        "released_high_then_below": pred.loc[pred.lag_2.gt(SPIKE) & pred.actual.le(SPIKE)],
    }
    events = event_cohorts(prices)
    # Keep entire event clusters on one side of the evaluation boundary.
    events = events.loc[events.event_start.ge(BOUNDARY)]
    merged = events.merge(pred.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    for phase in merged.phase.unique():
        windows[phase] = merged.loc[merged.phase.eq(phase)]
    rows = []
    for window, data in windows.items():
        for name in sorted(models):
            rows.append({"window": window, "model": name,
                         **score(data.actual.to_numpy(), data[name].to_numpy())})
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    paired = []
    for phase, points in merged.groupby("phase"):
        difference = ((points.median_tree_reversal_gate - points.actual).abs()
                      - (points.median_tree_four_hubs - points.actual).abs())
        days = points.event_start.dt.tz_convert("America/Chicago").dt.date
        blocks = difference.groupby(days).agg(["sum", "size"])
        samples = np.random.default_rng(17).integers(0, len(blocks), size=(10_000, len(blocks)))
        resampled = blocks["sum"].to_numpy()[samples].sum(axis=1) / blocks["size"].to_numpy()[samples].sum(axis=1)
        low, high = np.quantile(resampled, [.025, .975])
        paired.append({"phase": phase, "n_episodes": len(points), "n_operating_days": len(blocks),
                       "gate_minus_four_hub_absolute_error": difference.mean(),
                       "episodes_improved": int(difference.lt(0).sum()),
                       "episodes_worsened": int(difference.gt(0).sum()),
                       "bootstrap_95_low": low, "bootstrap_95_high": high})
    pd.DataFrame(paired).to_csv(output / "paired_phase_audit.csv", index=False)
    merged[["event_start", "phase", "quarter", "event_peak", "event_spike_quarters", "actual",
            "lag_2", "reversal_probability", *sorted(models)]].to_csv(output / "whole_event_phases.csv", index=False)
    pred[["actual", "lag_2", "reversal_probability", *sorted(models)]].to_parquet(output / "predictions.parquet")


def run(archives, output):
    output.mkdir(parents=True, exist_ok=True)
    models = output / "models"
    models.mkdir(exist_ok=True)
    source = archives / "RTMLZHBSPP_2026.zip"
    da_file = archives / "DAMLZHBSPP_2026.zip"
    cached = output / "four_hub_archive.parquet"
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    fingerprint = output / "four_hub_archive.sha256"
    if cached.exists() and fingerprint.exists() and fingerprint.read_text() == digest:
        hub = pd.read_parquet(cached)
    else:
        hub = hub_archive(archives, (2026,), partial_year=True)
        hub.to_parquet(cached)
        fingerprint.write_text(digest)
    north = hub.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    design = price_design(north, 2)
    design["day_ahead"] = day_ahead(da_file).reindex(design.index.floor("h")).to_numpy()
    design["day_ahead_gap"] = design.day_ahead - design.lag_2
    panel, core, geo = make_panel(design, hub)
    train = panel.loc[panel.index + 2 * QUARTER <= BOUNDARY]
    test = panel.loc[panel.index >= BOUNDARY]
    pred, estimators = fits(train, test, core, geo, models)
    evaluate(hub.HB_NORTH, pred, estimators, output)
    with da_file.open("rb") as stream:
        da_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    pd.DataFrame([
        {"source": source.name, "sha256": digest},
        {"source": da_file.name, "sha256": da_sha}
    ]).to_csv(output / "source_hashes.csv", index=False)
    pd.DataFrame([{"train_n": len(train), "test_n": len(test), "training_through": train.index.max(),
                   "test_from": test.index.min(), "test_through": test.index.max(),
                   "elevated_train_n": int(train.lag_2.gt(SPIKE).sum()),
                   "elevated_train_reversed_n": int((train.lag_2.gt(SPIKE) & train.actual.le(SPIKE)).sum())}
                  ]).to_csv(output / "window.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.archives, args.output)
