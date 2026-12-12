"""Evaluate official hourly physical forecasts on matched modern Amistad prices."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
from lightgbm import LGBMRegressor
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .paper_rt15_reserve_tail import complete_events
from .rt15_amistad import NODE
from .rt15_amistad_families import build_panel, prepare_inputs
from .rt15_amistad_previous import TRAIN_CUTOFF
from .rt15_battery import attach, snapshot
from .rt15_curve_results import closed_episodes
from .rt15_experiment import score
from .rt15_fundamentals import PRODUCTS, listing, normalize
from .rt_dispatch import QUARTER

BASE = ["local_dispatch", "local_change", "proxy_gap", "sin_hour", "cos_hour", "lag_2", "lag_3", "lag_4", "lag_5"]
GROUPS = {"market": [], "load": ["load"], "wind_solar": ["wind", "solar"], "reserve": ["adequacy"],
          "net_load_reserve": ["net_load", "adequacy"], "all_physical": ["load", "wind", "solar", "adequacy"]}


REGIONAL = {
    "load": {"south_load": "Southern", "south_central_load": "SouthCentral", "farwest_load": "FarWest"},
    "wind": {"south_houston_wind": "STWPF_LZ_SOUTH_HOUSTON", "west_wind": "STWPF_LZ_WEST"},
    "regional_solar": {"farwest_solar": "STPPF_FarWest", "centerwest_solar": "STPPF_CenterWest"},
    "adequacy": {"south_capacity": "CapGenResSouth", "west_capacity": "CapGenResWest"},
}


def vintage_inputs(source, name, extra=None):
    product = "solar" if name == "regional_solar" else name
    feed = 21809 if name == "regional_solar" else PRODUCTS[product][0]
    filename = "adequacy.json" if name == "adequacy" else f"{name}_forecast.json"
    docs = pd.concat([listing(feed, root/filename) for root in source if (root/filename).is_file()])
    if docs.groupby("DocID").posted.nunique().gt(1).any():
        raise ValueError("Original physical listing publication clocks disagree")
    docs = docs.drop_duplicates("DocID").set_index("DocID")
    files = {path.stem: path for root in source for path in (root/f"{name}_fundamentals").glob("*.zip")}
    specs = [(doc, path, docs.loc[doc].posted) for doc, path in files.items() if doc in docs.index]

    def read(spec):
        doc, path, posted = spec
        return normalize(product, path.read_bytes(), {"DocID": doc, "posted": posted},
                         {f"{key}_value": column for key, column in (extra or {}).items()})

    with ThreadPoolExecutor(max_workers=4) as pool:
        return pd.concat(pool.map(read, specs), ignore_index=True)


def admit(panel, vintage, name):
    left = panel.reset_index()
    left["delivery_hour"] = left.issue_at_utc.dt.floor("h").astype("datetime64[ns, UTC]")
    right = vintage.rename(columns={key: f"{name}_{key}" for key in ("posted", "doc_id", "sha256", "value")})
    for key in ("delivery_hour", f"{name}_posted"):
        right[key] = right[key].astype("datetime64[ns, UTC]")
    left["cutoff"] = left.cutoff.astype("datetime64[ns, UTC]")
    result = pd.merge_asof(left.sort_values("cutoff"), right.sort_values(f"{name}_posted"),
                           left_on="cutoff", right_on=f"{name}_posted", by="delivery_hour",
                           tolerance=pd.Timedelta(hours=3), direction="backward")
    if result[f"{name}_posted"].gt(result.cutoff).any():
        raise ValueError("Physical forecast was published after cutoff")
    return result.drop(columns="delivery_hour").set_index("issue_at_utc").sort_index()


def run(market, settlements, adders, physical, battery, output, regional_solar=None):
    output.mkdir(parents=True, exist_ok=True)
    groups = GROUPS.copy()
    regional = REGIONAL if regional_solar else {}
    originals = {name: vintage_inputs(physical, name, regional.get(name)) for name in PRODUCTS}
    if regional_solar:
        originals["regional_solar"] = vintage_inputs([regional_solar], "regional_solar", regional["regional_solar"])
        groups.update({f"system_plus_{name}_regions": [*GROUPS["all_physical"], *features]
                       for name, features in regional.items()})
        groups["system_plus_all_regions"] = [*GROUPS["all_physical"],
                                             *(key for feature in regional.values() for key in feature)]
    for name, rows in originals.items():
        rows.to_parquet(output/f"{name}_vintages.parquet", index=False)
    labels, dispatch, outlook, adjusted = prepare_inputs(market, settlements, adders)
    phases = closed_episodes(labels[NODE])
    ledgers = [snapshot(path.parent) for path in battery.glob("*/source.json")] if battery else []
    metric, coverage, panels = [], [], []
    for buffer in (0, 5):
        frame = build_panel(labels, dispatch, outlook, adjusted, buffer)
        for name, rows in originals.items():
            frame = admit(frame, rows, name)
        frame["net_load_value"] = frame.load_value-frame.wind_value-frame.solar_value
        frame["battery_eligible"] = False
        if ledgers:
            observations = attach(pd.DatetimeIndex(frame.cutoff), pd.concat(ledgers, ignore_index=True))
            frame["battery_eligible"] = observations.battery_net_mw.notna().to_numpy()
        fit_eligible = (frame.index < TRAIN_CUTOFF) & frame.actual_posted.le(TRAIN_CUTOFF)
        test_eligible = frame.index >= TRAIN_CUTOFF
        all_inputs = list(dict.fromkeys(item for fields in groups.values() for item in fields if item != "net_load"))
        common = frame.dropna(subset=[*BASE, *[f"{name}_value" for name in all_inputs]])
        train = common.loc[(common.index < TRAIN_CUTOFF) & common.actual_posted.le(TRAIN_CUTOFF)]
        test = common.loc[common.index >= TRAIN_CUTOFF].copy()
        if train.empty or test.empty:
            raise ValueError(f"No matched physical split for {buffer} minute buffer")
        output_models = output/f"buffer_{buffer}"
        output_models.mkdir(exist_ok=True)
        models = ["local_dispatch", "previous_proxy"]
        for label, inputs in groups.items():
            columns = BASE+[f"{item}_value" for item in inputs]
            for family, estimator in (
                ("huber", make_pipeline(StandardScaler(), HuberRegressor(max_iter=800))),
                ("lightgbm", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=50, num_leaves=7,
                                          min_child_samples=15, verbosity=-1, n_jobs=1, random_state=17)),
            ):
                key = f"{family}_{label}"
                estimator.fit(train[columns], train.actual-train.previous_proxy)
                test[key] = test.previous_proxy+estimator.predict(test[columns])
                joblib.dump({"estimator": estimator, "predictors": columns, "anchor": "previous_proxy"},
                            output_models/f"{key}.joblib.gz", compress=3)
                models.append(key)
        events = complete_events(phases, test.index)
        stamps = [stamp for start, group in events.groupby("event_start")
                  for stamp in pd.date_range(start, group.quarter.max(), freq=QUARTER)]
        difference = test.actual-labels[NODE].reindex(test.index-QUARTER).to_numpy()
        cohorts = {"all": test, "whole_events": test.loc[stamps], "large_drops": test.loc[difference.le(-100)],
                  **{phase: test.loc[rows.quarter] for phase, rows in events.groupby("phase")}}
        metric.extend({"buffer": buffer, "cohort": cohort, "model": name,
                       **score(rows.actual.to_numpy(), rows[name].to_numpy())}
                      for cohort, rows in cohorts.items() if len(rows) for name in models)
        coverage.append({"buffer": buffer, "training_quarters": len(train), "test_quarters": len(test),
                         "last_training_label": train.actual_posted.max(), "whole_events": events.event_start.nunique(),
                         "battery_available_in_training": int(frame.loc[fit_eligible, "battery_eligible"].sum()),
                         "battery_available_in_test": int(frame.loc[test_eligible, "battery_eligible"].sum())})
        panels.append(test.assign(buffer=buffer))
    pd.DataFrame(metric).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)
    pd.concat(panels).reset_index().to_parquet(output/"predictions.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("market", "settlements", "adders", "physical"):
        parser.add_argument("--"+flag, type=Path, required=True, nargs="+")
    parser.add_argument("--battery", type=Path)
    parser.add_argument("--regional-solar", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
