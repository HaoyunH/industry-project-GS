"""Hourly real-time challenger via separate DA auction and RT-minus-DA forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .capacity_buffer import attach_capacity, BUFFER_FEATURES
from .hourly_price_challengers import (archive_series, lookup, market_features,
                                       physical_change, physical_features, recent_shape)
from .price_regimes import inputs
from .rt15_experiment import save_lightgbm, score


def run(cache, hourly, output):
    history, replay = inputs()
    rt, da = archive_series(cache)
    replay["rt_price_usd_mwh"] = lookup(rt, pd.DatetimeIndex(replay.delivery_start_utc))
    frame = pd.concat([history, replay], ignore_index=True).sort_values("delivery_start_utc")
    capacity = attach_capacity(frame)
    verified = pd.to_datetime(capacity.capacity_available_at_utc, utc=True) <= capacity.issue_at_utc
    supply = capacity[BUFFER_FEATURES].where(verified, np.nan)
    x = pd.concat([physical_features(frame, "RT"), market_features(frame, rt, da),
                   recent_shape(frame, rt, da), physical_change(frame), supply], axis=1)
    archive_basis = frame.rt_price_usd_mwh - frame.da_actual
    prior = pd.read_parquet(hourly / "predictions.parquet")
    records, predictions = [], []
    output.mkdir(parents=True, exist_ok=True)
    for year in [2024, 2025, 2026]:
        train, test = frame.year.lt(year), frame.year.eq(year)
        ids = frame.loc[test, ["delivery_start_utc", "issue_at_utc"]]
        actual = frame.loc[test, "rt_price_usd_mwh"].to_numpy()
        point = prior.loc[prior.year.eq(year) & prior.target.eq("DA") &
                          prior.model.eq("recent_tree_q55")].set_index("delivery_start_utc")
        learned_auction = point.prediction.reindex(ids.delivery_start_utc).to_numpy()
        point = prior.loc[prior.year.eq(year) & prior.target.eq("RT") &
                          prior.model.eq("recent_tree_q55")].set_index("delivery_start_utc")
        learned_rt = point.prediction.reindex(ids.delivery_start_utc).to_numpy()
        values = {"auction_forecast": learned_auction}
        for loss in [.5, .55, .6]:
            # Loss above the median offsets the downside bias of direct
            # median forecasts, at possible cost to ordinary hours.
            tree = LGBMRegressor(objective="quantile", alpha=loss, num_leaves=9,
                                 n_estimators=290, learning_rate=.04, min_child_samples=70,
                                 reg_lambda=12, n_jobs=2, verbosity=-1, random_state=17)
            tree.fit(x.loc[train], archive_basis.loc[train])
            name = f"spread_q{int(loss * 100)}"
            save_lightgbm(tree, output / f"{year}_{name}.txt.gz")
            point = learned_auction + tree.predict(x.loc[test])
            values[name] = point
            values[f"{name}_half_blend"] = .5 * (point + learned_rt)
            tree.fit(x.loc[train], frame.loc[train, "rt_price_usd_mwh"])
            name = f"direct_capacity_q{int(loss * 100)}"
            save_lightgbm(tree, output / f"{year}_{name}.txt.gz")
            values[name] = tree.predict(x.loc[test])
        for name, point in values.items():
            records.append({"target": "RT", "year": year, "model": name, **score(actual, point)})
            predictions.append(ids.assign(target="RT", year=year, model=name,
                                           actual=actual, prediction=point))
        print(year, sorted((round(score(actual, p)["mae"], 3), name)
                           for name, p in values.items()), flush=True)
    pd.DataFrame(records).to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(output / "predictions.parquet", index=False)
    (output / "contract.json").write_text(json.dumps({"features": list(x),
        "fallback": "NaNs for unavailable publication-admitted planning capacity",
        "formula": "separately forecast North Hub auction and North Hub hourly real-time minus auction spread",
        "auction_model": "hourly/recent_tree_q55",
        "blend": "half spread-adjusted auction forecast and half hourly recent_tree_q55 RT",
        "splits": "same delivery hours and archive-label training cutoff as the hourly comparison"},
        indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--hourly", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.hourly, args.output)
