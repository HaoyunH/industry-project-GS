"""Compare quarter-hour settled-price residual and recurrent models over whole years."""
import argparse
import json
from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
import torch

from .paper_rt15 import price_design, recurrent
from .rt15_data import INTERVAL
from .rt15_experiment import assert_train_publications, save_lightgbm, score


def expanded(frame, anchor):
    added = pd.DataFrame(index=frame.index)
    keys = [f"lag_{n}" for n in range(anchor, anchor + 16)]
    first = frame[keys[0]]
    added["last_change"] = first - frame[keys[1]]
    for width in [3, 6, 16]:
        tail = frame[keys[:width]]
        added[f"median_{width}"] = tail.median(axis=1)
        added[f"range_{width}"] = tail.max(axis=1) - tail.min(axis=1)
        added[f"relative_to_mean_{width}"] = first - tail.mean(axis=1)
    for n in (23, 47, 95, 119):
        added[f"change_from_lag_{n}"] = first - frame[f"lag_{n + anchor}"]
    return pd.concat([frame, added], axis=1)


def run(cache, legacy, output):
    output.mkdir(parents=True, exist_ok=True)
    base = pd.read_parquet(legacy)
    archive = pd.concat([pd.read_parquet(cache / f"prices_{y}.parquet") for y in (2023, 2024, 2025)])
    recent = pd.read_csv(cache / "original_publications.csv",
                         parse_dates=["delivery_start_utc", "published_at_utc"])
    recent = recent.sort_values("published_at_utc").drop_duplicates("delivery_start_utc")
    checks = recent.set_index("delivery_start_utc").published_at_utc
    metrics, predictions, specs = [], [], []
    for year, minimum in [(2024, 1), (2024, 2), (2025, 1), (2025, 2), (2026, 2)]:
        label = f"{year}_archive_lag{minimum}" if year < 2026 else "2026_publication_checked_lag2"
        folder = output / label
        folder.mkdir(exist_ok=True)
        all_training = price_design(archive, minimum)
        old = base.loc[base.run.eq(label)].set_index("issue_at_utc")
        if year == 2026:
            # Do not require earlier quarters absent from the six-day capture.
            # Use signed offsets only for history actually present in this cohort.
            from .rt15_experiment import design
            live, _ = design(recent, minimum)
            candidate = price_design(recent, minimum)
            required = [c for c in candidate if c.startswith("lag_")]
            for column in required:
                n = int(column.removeprefix("lag_"))
                valid = checks.reindex(candidate.index - INTERVAL * n).to_numpy() <= candidate.index.to_numpy()
                candidate = candidate.loc[valid]
            point_times = old.index.intersection(live.index).intersection(candidate.index)
        else:
            candidate = all_training
            point_times = old.index.intersection(candidate.index)
        train = all_training.loc[all_training.index.tz_convert("America/Chicago").year < year]
        test = candidate.loc[point_times]
        old = old.loc[point_times]
        assert_train_publications(tuple(range(2023, year)), test.index.min())
        np.testing.assert_allclose(test.actual, old.actual)
        anchor = f"lag_{minimum}"
        points = {k: old[k].to_numpy() for k in
                  ("weekday_quarter_median", "last_eligible_price", "lightgbm_change", "bagged_60")}
        feature_cols = train.columns.drop("actual").tolist()
        px, tx = expanded(train, minimum).drop(columns="actual"), expanded(test, minimum).drop(columns="actual")
        px["ramp_clock"] = px.minute_of_day.mod(60)
        tx["ramp_clock"] = tx.minute_of_day.mod(60)
        for alpha, leaves in [(.5, 11), (.5, 23), (.55, 11)]:
            name = f"expanded_residual_q{int(100 * alpha)}_l{leaves}"
            model = LGBMRegressor(objective="quantile", alpha=alpha, num_leaves=leaves,
                                 n_estimators=340, learning_rate=.04, reg_lambda=20,
                                 min_child_samples=65, n_jobs=2, random_state=17, verbosity=-1)
            model.fit(px, train.actual - train[anchor])
            points[name] = model.predict(tx) + test[anchor].to_numpy()
            save_lightgbm(model, folder / f"{name}.txt.gz")
        normalizers = {"minute_of_day": 1440, "weekday": 7, "month": 12}
        tr = train.assign(**{c: train[c] / width for c, width in normalizers.items()})
        te = test.assign(**{c: test[c] / width for c, width in normalizers.items()})
        points["residual_rnn"], state = recurrent(tr, te, feature_cols, residual=True, epochs=10)
        state["calendar_divisors"] = normalizers
        torch.save(state, folder / "residual_rnn.pt")
        points["conservative_blend"] = .5 * (
            points["expanded_residual_q50_l11"] + points["last_eligible_price"])
        for name, point in points.items():
            metrics.append({"run": label, "model": name, **score(test.actual.to_numpy(), point)})
        table = pd.DataFrame(points, index=test.index).assign(run=label, actual=test.actual)
        predictions.append(table.rename_axis("issue_at_utc").reset_index())
        specs.append({"run": label, "training_rows": len(train), "test_rows": len(test),
                      "previous_test_rows": len(base.loc[base.run.eq(label)]),
                      "min_price_lag": minimum, "tree_features": list(px),
                      "starting_price": anchor, "latest_input": "original metadata" if year == 2026
                      else "assumed by delivery lag in final yearly archive"})
        print(label, sorted((round(score(test.actual.to_numpy(), p)["mae"], 3), n)
                            for n, p in points.items())[:7], flush=True)
        pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_parquet(output / "predictions.parquet", index=False)
    (output / "contracts.json").write_text(json.dumps(specs, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.legacy, args.output)
