"""Test original sub-hourly renewable forecasts and physical movements."""
import argparse
import hashlib
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_constraints import BASE, GEOGRAPHY
from .rt15_experiment import score
from .rt15_fundamentals import download, listing
from .rt15_observed_fundamentals import observation
from .rt15_production import timing
from .rt15_sequence_research import event_phases
from .rt_dispatch import FIVE, QUARTER, time_utc
from .rt_grid_signals import read_payload

REGIONS = {"solar_forecast": ("CENTEREAST", "CENTERWEST", "FAREAST", "FARWEST", "NORTHWEST", "SOUTHEAST"),
           "wind_forecast": ("COASTAL", "NORTH", "PANHANDLE", "SOUTH", "WEST")}
PRODUCTS = {"solar_forecast": 21812, "wind_forecast": 16554, "solar_actual": 21810}
BASE_CURRENT = BASE + GEOGRAPHY + ["load_mw", "wind_mw", "solar_mw", "adequacy_mw",
                                  "RTRDPA", "RTOLHSL", "RTOLLSL", "mcpc_ECRS", "mcpc_RRS"]
RENEWABLE = ["solar_forecast_level_gw", "solar_forecast_ramp_gw", "solar_forecast_regional_spread_gw",
             "wind_forecast_level_gw", "wind_forecast_ramp_gw", "wind_forecast_regional_spread_gw",
             "wind_forecast_coastal_ramp_gw", "wind_forecast_north_ramp_gw"]
ACTUAL = ["solar_actual_gw", "solar_actual_change_gw", "actual_wind_gw", "actual_wind_change_gw",
          "actual_load_gw", "actual_load_change_gw", "actual_net_load_change_gw"]
RESERVE = ["online_headroom_proxy_gw", "online_hsl_change_gw", "online_lsl_change_gw",
           "reliability_adder_change", "reserve_ecrs_price_change", "reserve_rrs_price_change"]


def latest_five_minute(issues, raw, doc, product):
    report = raw.loc[raw.InUseFlag.eq("Y")].copy()
    unique = report[["IntervalEnding", "DSTFlag"]].drop_duplicates()
    unique["target_end"] = [time_utc(t, flag) for t, flag in unique.itertuples(index=False, name=None)]
    report = report.merge(unique, on=["IntervalEnding", "DSTFlag"], validate="many_to_one")
    values = report.pivot(index="target_end", columns="Region", values="Value")
    rows = []
    for issue in issues:
        if not issue - QUARTER <= doc["posted"] <= issue:
            raise ValueError(f"{product} publication outside pre-issue freshness window")
        ends = [issue + i*FIVE for i in (1, 2, 3)]
        x = values.reindex(ends)[["SYSTEM_TOTAL", *REGIONS[product]]]
        if x.isna().any().any():
            continue
        moves = (x.iloc[-1] - x.iloc[0]) / 1000
        regional = moves.drop("SYSTEM_TOTAL")
        result = {f"{product}_level_gw": x.SYSTEM_TOTAL.mean() / 1000,
                  f"{product}_ramp_gw": moves.SYSTEM_TOTAL,
                  f"{product}_regional_spread_gw": regional.max()-regional.min()}
        if product == "wind_forecast":
            result.update(wind_forecast_coastal_ramp_gw=moves.COASTAL,
                          wind_forecast_north_ramp_gw=moves.NORTH)
        rows.append({"issue_at_utc": issue, **result})
    return rows


def collect(issues, folder):
    columns = pd.DataFrame({"issue_at_utc": issues})
    for product, code in PRODUCTS.items():
        docs = listing(code, folder / f"{product}.json")
        posted = pd.DatetimeIndex(docs.posted)
        pos = posted.searchsorted(issues, side="right") - 1
        oldest = posted.searchsorted(issues - QUARTER)
        if pos.min() < 0:
            raise ValueError(f"No pre-issue report for {product}")
        rows = []
        for issue, index, first in zip(issues, pos, oldest):
            for location in range(index, first - 1, -1):
                doc = docs.iloc[location]
                blob = download(doc.DocID, folder / product)
                if product == "solar_actual":
                    match = observation(product, blob, doc)
                else:
                    matched = latest_five_minute([issue], read_payload(blob), doc, product)
                    if not matched:
                        continue
                    match, = matched
                rows.append({**match, "issue_at_utc": issue, f"{product}_published_at": doc.posted,
                             f"{product}_doc_id": doc.DocID,
                             f"{product}_sha256": hashlib.sha256(blob).hexdigest()})
                break
            else:
                raise ValueError(f"No retained report for {product} at {issue}")
        frame = pd.DataFrame(rows).drop(columns="posted", errors="ignore")
        columns = columns.merge(frame, on="issue_at_utc", validate="one_to_one")
    return columns


def dynamics(frame):
    data = frame.sort_values("issue_at_utc").set_index("issue_at_utc", drop=False)
    previous = data.reindex(data.index-QUARTER).set_axis(data.index)
    data["online_headroom_proxy_gw"] = data.RTOLHSL / 1000 - data.actual_load_gw
    data["online_hsl_change_gw"] = (data.RTOLHSL - previous.RTOLHSL) / 1000
    data["online_lsl_change_gw"] = (data.RTOLLSL - previous.RTOLLSL) / 1000
    data["reliability_adder_change"] = data.RTRDPA - previous.RTRDPA
    data["reserve_ecrs_price_change"] = data.mcpc_ECRS - previous.mcpc_ECRS
    data["reserve_rrs_price_change"] = data.mcpc_RRS - previous.mcpc_RRS
    data["actual_net_load_change_gw"] = (data.actual_load_change_gw - data.actual_wind_change_gw
                                         - data.solar_actual_change_gw)
    return data.reset_index(drop=True)


def evaluate(frame, folder):
    available = frame[BASE_CURRENT + RENEWABLE + ACTUAL + RESERVE].notna().all(axis=1)
    predictions, rows = [], []
    variants = {"levels": BASE_CURRENT, "five_min_forecasts": BASE_CURRENT + RENEWABLE,
                "actual_movements": BASE_CURRENT + ACTUAL, "reserve_movements": BASE_CURRENT + RESERVE,
                "all_movements": BASE_CURRENT + RENEWABLE + ACTUAL + RESERVE}
    event = pd.Timestamp("2026-11-11", tz="America/Chicago").tz_convert("UTC")
    quiet = event + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    windows = [("spike_day", event, event, quiet), ("quiet", quiet, quiet, later)]
    if frame.issue_at_utc.max() >= later:
        windows.append(("later_no_refit", quiet, later, frame.issue_at_utc.max() + QUARTER))
    model_dir = folder / "models"
    model_dir.mkdir(exist_ok=True)
    saved = {}
    for split, cutoff, start, stop in windows:
        training = available & frame.issue_at_utc.lt(cutoff) & frame.actual_published_at.le(cutoff)
        testing = frame.issue_at_utc.ge(start) & frame.issue_at_utc.lt(stop)
        if not available.loc[testing].all():
            raise ValueError(f"Matched {split} lost one or more test quarters")
        train, test = frame.loc[training], frame.loc[testing].copy()
        control = "stress_guided_rtd_with_ramp"
        fitted = {control: test[control], "latest_dispatch": test.sced_last}
        for variant, columns in variants.items():
            for base, model in (
                ("median_linear", make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))),
                ("lightgbm", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                           num_leaves=7, min_child_samples=8, verbosity=-1,
                                           n_jobs=1, random_state=2026)),
            ):
                name = f"{base}_{variant}"
                if split == "later_no_refit":
                    model = saved[name]
                else:
                    model.fit(train[columns], train.actual-train.sced_last)
                if split == "quiet":
                    saved[name] = model
                    joblib.dump({"estimator": model, "features": columns, "anchor": "sced_last",
                                 "train_max_publication": str(train.actual_published_at.max())},
                                model_dir / f"{name}.joblib.gz", compress=3)
                fitted[name] = test.sced_last + model.predict(test[columns])
        test = test.assign(model_split=split, **{key: v for key, v in fitted.items() if key != control})
        cols = ["model_split", "issue_at_utc", "actual", *RENEWABLE, *ACTUAL, *RESERVE, *fitted]
        predictions.append(test[cols])
        masks = {"all_quarters": pd.Series(True, index=test.index)}
        if split == "spike_day":
            masks.update(event_phases(test))
        for period, selected in masks.items():
            for name in fitted:
                rows.append({"split": split, "phase": period, "model": name, "n_train": len(train),
                             **score(test.loc[selected, "actual"].to_numpy(),
                                     test.loc[selected, name].to_numpy())})
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(folder / "predictions.csv", index=False)


def assembled(market, hourly, actuals, intrahour):
    frame = pd.read_parquet(market).rename(columns={
        "prior_stress_rule": "stress_guided_rtd_with_ramp"}).sort_values("issue_at_utc")
    issue = pd.DatetimeIndex(frame.issue_at_utc)
    feeds = [pd.read_parquet(hourly), pd.read_parquet(actuals), intrahour]
    for feed in feeds:
        frame = frame.merge(feed, on="issue_at_utc", validate="one_to_one")
    if len(frame) != len(issue):
        raise ValueError("Physical joins dropped one or more quarters")
    for name in frame:
        if name.endswith(("_published", "_published_at", "_published_at_utc", "_posted",
                          "_posted_at", "_sced_time_utc", "_end", "_end_utc")):
            frame[name] = pd.to_datetime(frame[name], utc=True).astype("datetime64[ns, UTC]")
        elif name.endswith(("_doc_id", "_document_id")):
            frame[name] = frame[name].astype("string")
    timing(frame)
    for product in ("solar_actual", "actual_load", "actual_wind"):
        posted = f"{product}_{'published_at' if product == 'solar_actual' else 'posted'}"
        if not (frame[f"{product}_end"].le(frame[posted]) & frame[posted].le(frame.issue_at_utc)).all():
            raise ValueError(f"{product} measurement or publication after forecast cutoff")
    for source in ("capacity", "hubs"):
        if not frame[f"{source}_published_at_utc"].le(frame.issue_at_utc).all():
            raise ValueError(f"Missing or late publication for {source}")
    frame["sced_move"] = frame.sced_last - frame.sced_mean
    return frame


def run(folder, market, hourly, actuals, forward=None, forward_hourly=None):
    issue = pd.DatetimeIndex(pd.read_parquet(market, columns=["issue_at_utc"]).issue_at_utc)
    frame = assembled(market, hourly, actuals, collect(issue, folder))
    if forward is not None:
        extra = assembled(forward / "market.parquet", forward_hourly, forward / "actuals.parquet",
                          pd.read_parquet(forward / "intra_hour.parquet"))
        if extra.issue_at_utc.min() <= frame.issue_at_utc.max():
            raise ValueError("Forward evaluation overlaps the development data")
        frame = pd.concat([frame, extra], ignore_index=True)
    frame = dynamics(frame)
    frame.to_parquet(folder / "admitted_inputs.parquet", index=False)
    evaluate(frame, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "market", "hourly", "actuals"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--forward", type=Path)
    parser.add_argument("--forward-hourly", type=Path)
    run(**vars(parser.parse_args()))
