"""Fit prior-day 09:00 Central North Hub DA and hourly RT challengers."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import DATA, ROOT
from .forecast_engine import admissible_price_rows
from .price_regimes import inputs
from .price_models import design
from .prospective import interval_map
from .rt15_experiment import save_lightgbm, score

TZ = "America/Chicago"


def hourly_index(frame):
    maps = {day: interval_map(day) for day in frame.delivery_date.unique()}
    return pd.DatetimeIndex([maps[day][(int(hour), bool(repeat))]
                             for day, hour, repeat in frame[
                                  ["delivery_date", "hour_ending", "repeat"]].itertuples(index=False, name=None)])


def read_dam(path):
    rows = []
    with ZipFile(path) as archive:
        member, = [name for name in archive.namelist() if name.endswith(".xlsx")]
        book = load_workbook(BytesIO(archive.read(member)), read_only=True, data_only=True)
        try:
            for sheet in book.worksheets:
                sheet.reset_dimensions()
                cells = sheet.values
                header = next(cells)
                fields = [header.index(name) for name in ("Delivery Date", "Hour Ending", "Repeated Hour Flag",
                                                           "Settlement Point", "Settlement Point Price")]
                for row in cells:
                    day, hour, repeated, point, price = (row[i] for i in fields)
                    if point == "HB_NORTH":
                        if repeated not in ("Y", "N"):
                            raise ValueError("Unknown ERCOT repeated-hour flag")
                        rows.append((day, str(hour), repeated == "Y", float(price)))
        finally:
            book.close()
    f = pd.DataFrame(rows, columns=["delivery_date", "hour", "repeat", "price"])
    f.delivery_date = pd.to_datetime(f.delivery_date)
    f["hour_ending"] = f.hour.str.extract(r"^(\d+)").astype(int)
    return f.set_index(hourly_index(f)).price


def archive_series(cache):
    rt = pd.read_parquet(DATA / "processed/north_hub_rt_hourly.parquet")
    da = pd.read_parquet(DATA / "processed/north_hub_prices.parquet")
    r = rt.set_index(hourly_index(rt)).rt_price_usd_mwh
    d = da.set_index(hourly_index(da)).price_usd_mwh
    current_rt = cache / "prices_2026.parquet"
    if current_rt.exists():
        quarters = pd.read_parquet(current_rt).set_index("delivery_start_utc").price
        hourly = quarters.resample("h").agg(["size", "mean"])
        r = pd.concat([r, hourly.loc[hourly["size"].eq(4), "mean"]])
    current_da = cache / "DAMLZHBSPP_2026.zip"
    if current_da.exists():
        d = pd.concat([d, read_dam(current_da)])
    for series in (r, d):
        if not series.index.is_unique:
            raise ValueError("Duplicate UTC hours in price archive")
    return r.sort_index(), d.sort_index()


def local_day(index):
    return index.tz_convert(TZ).tz_localize(None).normalize()


def lookup(series, times):
    return series.reindex(times).to_numpy()


def market_features(frame, rt, da):
    delivery = pd.DatetimeIndex(frame.delivery_start_utc)
    issue = pd.DatetimeIndex(frame.issue_at_utc)
    delivery_day, issue_day = local_day(delivery), local_day(issue)
    if not (delivery_day - issue_day == pd.Timedelta(days=1)).all():
        raise ValueError("Expected tomorrow delivery relative to issue")
    if not (issue.tz_convert(TZ).hour == 9).all():
        raise ValueError("Expected fixed 09:00 Central issuance")
    x = pd.DataFrame(index=frame.index)
    # Market history is a replay of final archives. The assumed usable DAM
    # vintage is the posted price for the operating day already under way.
    # Exact UTC shifts are used so DST never merges two settlement hours.
    for day in [1, 2, 3, 7]:
        times = delivery - pd.Timedelta(days=day)
        approved_da = local_day(times) <= issue_day
        x[f"market_da_lag_{day}d"] = np.where(approved_da, lookup(da, times), np.nan)
        if day > 1:
            if not (times + pd.Timedelta(hours=2) <= issue).all():
                raise ValueError("Future real-time settlement input")
            x[f"market_rt_lag_{day}d"] = lookup(rt, times)
    # An hour is permitted after it has ended and an extra hour has elapsed.
    through = issue.floor("h") - pd.Timedelta(hours=2)
    rolling = rt.asfreq("h")
    for length in [3, 8, 24, 48, 168]:
        window = rolling.rolling(length, min_periods=length)
        x[f"market_rt_median_{length}h"] = lookup(window.median(), through)
        x[f"market_rt_mean_{length}h"] = lookup(window.mean(), through)
        if length in [24, 168]:
            x[f"market_rt_iqr_{length}h"] = lookup(window.quantile(.75) - window.quantile(.25), through)
    x["market_rt_latest"] = lookup(rt, through)
    da_day = da.groupby(local_day(da.index))
    for name, values in [("median", da_day.median()), ("peak", da_day.max()),
                         ("min", da_day.min())]:
        x[f"market_da_today_{name}"] = lookup(values, issue_day)
    x["market_rt_da_samehour_basis"] = x.market_rt_lag_2d - x.market_da_lag_2d
    return x


def recent_shape(frame, rt, da):
    delivery = pd.DatetimeIndex(frame.delivery_start_utc)
    issue = pd.DatetimeIndex(frame.issue_at_utc)
    result = pd.DataFrame(index=frame.index)
    for name, series in [("rt", rt), ("da", da)]:
        trailing = []
        for day in range(2, 29):
            time = delivery - pd.Timedelta(days=day)
            if not (time + pd.Timedelta(hours=2) <= issue).all():
                raise ValueError("Forward data in recent price profile")
            trailing.append(lookup(series, time))
        for window in [4, 10, 27]:
            newest = np.array(trailing[:window])
            result[f"market_{name}_hour_{window}d_median"] = np.nanmedian(newest, axis=0)
            result[f"market_{name}_hour_{window}d_upper"] = np.nanquantile(newest, .75, axis=0)
        result[f"market_{name}_weekly_median"] = np.nanmedian(np.array(trailing)[[5, 12, 19, 26]], axis=0)
    return result


def physical_change(frame):
    history = frame.set_index("delivery_start_utc")
    previous = pd.DatetimeIndex(frame.delivery_start_utc) - pd.Timedelta(days=1)
    earlier_issues = history.issue_at_utc.reindex(previous)
    available = earlier_issues.notna() & (earlier_issues <= pd.DatetimeIndex(frame.issue_at_utc))
    result = pd.DataFrame(index=frame.index)
    for name in ["load", "net_load", "wind", "solar"]:
        column = f"forecast_{name}_mw"
        earlier = history[column].reindex(previous).where(available).to_numpy()
        result[f"forecast_{name}_day_on_day_gw"] = (frame[column] - earlier) / 1000
    return result


def physical_features(frame, target):
    physical = design(frame, target)
    physical = physical.drop(columns=["gas_usd_mmbtu", "gas_age_days", "gas_x_netload"], errors="ignore")
    for name in ["load", "net_load", "solar", "wind"]:
        value = frame[f"forecast_{name}_mw"] / 1000
        by_day = value.groupby(frame.delivery_date)
        physical[f"forecast_{name}_ramp_gw"] = by_day.diff().fillna(0)
        physical[f"forecast_{name}_day_mean_gw"] = by_day.transform("mean")
        if name == "net_load":
            physical["forecast_net_load_day_peak_gw"] = by_day.transform("max")
    return physical


def candidates():
    for alpha in [.5, .55, .6]:
        for leaves in [11, 23]:
            yield f"tree_q{int(alpha * 100)}_l{leaves}", LGBMRegressor(
                objective="quantile", alpha=alpha, num_leaves=leaves, n_estimators=410,
                learning_rate=.035, min_child_samples=55, reg_lambda=8,
                random_state=17, n_jobs=2, verbosity=-1)


def rolling_bias(ids, actual, point, days):
    """Estimate median signed misses from completed days in an archive replay."""
    table = ids.assign(error=actual - point)
    delivery = pd.DatetimeIndex(table.delivery_start_utc)
    issue_day = local_day(pd.DatetimeIndex(table.issue_at_utc))
    delivery_day = local_day(delivery)
    hours = delivery.tz_convert(TZ).hour.to_numpy()
    error = table.error.to_numpy()
    result = np.zeros(len(table))
    for day in issue_day.unique():
        current = issue_day == day
        # Use only previous operating days, even though 07:00–09:00 of the
        # issue day could supply partial information.
        admitted = (delivery_day < day) & (delivery_day >= day - pd.Timedelta(days=days))
        if admitted.sum() < 4 * 24:
            continue
        overall = np.median(error[admitted])
        for hour in np.unique(hours[current]):
            same_period = admitted & (hours // 3 == hour // 3)
            local = np.median(error[same_period]) if same_period.sum() >= 12 else overall
            result[current & (hours == hour)] = np.clip(.5 * local + .5 * overall, -25, 25)
    return point + result


def run(cache, output):
    output.mkdir(parents=True, exist_ok=True)
    history, replay = inputs()
    rt, da = archive_series(cache)
    if rt.index.max().year == 2026:
        replay["rt_price_usd_mwh"] = lookup(rt, pd.DatetimeIndex(replay.delivery_start_utc))
    frame = pd.concat([history, replay], ignore_index=True).sort_values("delivery_start_utc")
    market = market_features(frame, rt, da)
    shape = recent_shape(frame, rt, da)
    changes = physical_change(frame)
    da_manifest = json.loads((DATA / "raw/prices/manifest.json").read_text())
    rt_listing = json.loads((DATA / "raw/context/rt_archive_listing.json").read_text())
    rt_publications = {row["Document"]["FriendlyName"]: pd.Timestamp(row["Document"]["PublishDate"])
                       for row in rt_listing["ListDocsByRptTypeRes"]["DocumentList"]}
    previous = pd.read_parquet(ROOT / "reports/battery_outage/predictions.parquet")
    previous_rt = pd.read_csv(ROOT / "reports/regional_sum/rt/hourly_predictions.csv",
                              parse_dates=["delivery_start_utc"])
    previous_da = pd.read_csv(ROOT / "reports/regional_sum/da/final2026_predictions.csv",
                              parse_dates=["delivery_start_utc"])
    previous_da_history = pd.concat([
        pd.read_csv(ROOT / "reports/regional_sum/da" / name, parse_dates=["delivery_start_utc"])
        for name in ("hourly_predictions.csv", "neural_predictions.csv")], ignore_index=True)
    records, predictions, importance, splits = [], [], [], []
    for target, label in [("DA", "da_actual"), ("RT", "rt_price_usd_mwh")]:
        physical = physical_features(frame, target)
        x = pd.concat([physical, market], axis=1)
        for year in [2024, 2025, 2026]:
            train = frame.year.lt(year) & frame[label].notna()
            test = frame.year.eq(year) & frame[label].notna()
            if not test.any() or market.loc[test].isna().mean().max() > .1:
                continue
            # Reuse the archive publication checks for training labels. 2026
            # RT has no prior model scores but uses the same Sep-Oct input panel.
            cutoff = frame.loc[test, "issue_at_utc"].min()
            if frame.loc[train, "delivery_start_utc"].max() >= cutoff:
                raise ValueError("Training labels overlap evaluation")
            if target == "DA" and len(admissible_price_rows(frame.loc[train], da_manifest, cutoff)) != train.sum():
                raise ValueError("Day-ahead training archive was unavailable at evaluation start")
            if target == "RT" and any(rt_publications[f"RTMLZHBSPP_{y}"] > cutoff for y in frame.loc[train, "year"].unique()):
                raise ValueError("Real-time training archive was unavailable at evaluation start")
            splits.append({"target": target, "year": year, "train_hours": int(train.sum()),
                           "test_hours": int(test.sum()), "first_issue_utc": str(cutoff),
                           "test_start": str(frame.loc[test, "delivery_start_utc"].min()),
                           "test_end": str(frame.loc[test, "delivery_start_utc"].max())})
            xtrain, xtest = x.loc[train], x.loc[test]
            y, actual = frame.loc[train, label], frame.loc[test, label].to_numpy()
            ids = frame.loc[test, ["delivery_start_utc", "issue_at_utc"]]
            anchor = "market_da_lag_1d"
            train_anchor = xtrain[anchor].fillna(xtrain.market_da_lag_2d)
            test_anchor = xtest[anchor].fillna(xtest.market_da_lag_2d).to_numpy()
            baseline = frame.loc[train].groupby(["weekday", "hour_ending"])[label].median()
            seasonal = baseline.reindex(pd.MultiIndex.from_frame(frame.loc[test, ["weekday", "hour_ending"]]))
            points = {"weekday_hour_median": seasonal.fillna(y.median()).to_numpy(),
                      "todays_dam_same_hour": test_anchor}
            group = output / f"{target}_{year}"
            group.mkdir(exist_ok=True)
            medians = xtrain.median().fillna(0)
            linear = make_pipeline(StandardScaler(), Ridge(alpha=40))
            linear.fit(xtrain.fillna(medians), np.arcsinh(y / 30))
            points["ridge_market"] = 30 * np.sinh(linear.predict(xtest.fillna(medians)))
            joblib.dump({"estimator": linear, "fill": medians, "features": list(x), "target_scale": 30},
                        group / "ridge_market.joblib.gz", compress=3)
            for model_name, regressor in candidates():
                options = [(model_name, xtrain, xtest, y, 0)]
                if model_name.endswith("q50_l23"):
                    options += [("tree_physical_only", xtrain[physical.columns], xtest[physical.columns], y, 0),
                                ("tree_market_only", xtrain[market.columns], xtest[market.columns], y, 0),
                                ("tree_residual", xtrain, xtest, y - train_anchor, test_anchor)]
                for name, features, future, truth, add in options:
                    estimator = regressor.fit(features, truth)
                    points[name] = estimator.predict(future) + add
                    save_lightgbm(estimator, group / f"{name}.txt.gz")
                    for column, gain in zip(estimator.feature_name_, estimator.feature_importances_):
                        importance.append({"target": target, "year": year, "model": name,
                                           "feature": column, "split_count": int(gain)})
            extended = pd.concat([x, shape, changes], axis=1)
            xs, xf = extended.loc[train], extended.loc[test]
            # Use a recent same-hour profile as a smoother market anchor.
            profile = shape[f"market_{target.lower()}_hour_10d_median"].fillna(x.market_da_lag_2d)
            points["recent_same_hour_median"] = profile.loc[test].to_numpy()
            for name, loss, offset, features in [
                    ("recent_tree", .5, 0, list(extended)),
                    ("recent_tree_q55", .55, 0, list(extended)),
                    ("recent_profile_residual", .5, 1, list(extended)),
                    ("recent_profile_residual_q55", .55, 1, list(extended)),
                    ("recent_simple_residual", .5, 1, list(market) + list(shape) + list(changes))]:
                tree = LGBMRegressor(objective="quantile", alpha=loss, num_leaves=9,
                                     n_estimators=310, learning_rate=.035, min_child_samples=55,
                                     reg_lambda=12, n_jobs=2, verbosity=-1, random_state=17)
                tree.fit(xs[features], y - offset * profile.loc[train])
                points[name] = tree.predict(xf[features]) + offset * profile.loc[test].to_numpy()
                save_lightgbm(tree, group / f"{name}.txt.gz")
            points["blend_residual"] = .5 * (points["tree_residual"] + points["recent_profile_residual"])
            points["blend_moderate_bias"] = .5 * (points["tree_q55_l11"] + points["recent_tree_q55"])
            for name in ["recent_tree", "recent_tree_q55", "recent_simple_residual"]:
                for days in [7, 21]:
                    points[f"{name}_rolling_bias_{days}d"] = rolling_bias(ids, actual, points[name], days)
            for source, sub in [
                    ("previous_battery", previous.loc[(previous.target == target) & (previous.year == year)]),
                    ("previous_gas", previous_rt.loc[previous_rt.year.eq(year)] if target == "RT" else
                     previous_da if year == 2026 else previous_da_history)]:
                if "variant" in sub:
                    sub = sub.assign(model=sub.model + "_" + sub.variant)
                for name, rows in sub.groupby("model"):
                    aligned = rows.set_index("delivery_start_utc").reindex(ids.delivery_start_utc)
                    if aligned.prediction.notna().all():
                        np.testing.assert_allclose(aligned.actual, actual)
                        points[f"{source}_{name}"] = aligned.prediction.to_numpy()
            for name, point in points.items():
                records.append({"target": target, "year": year, "model": name, **score(actual, point)})
                predictions.append(ids.assign(target=target, year=year, model=name,
                                               actual=actual, prediction=point))
            pd.DataFrame(records).to_csv(output / "metrics.csv", index=False)
            print(target, year, sorted((round(score(actual, p)["mae"], 3), n)
                                       for n, p in points.items())[:7], flush=True)
            (group / "contract.json").write_text(json.dumps(splits[-1] | {
                "features": list(x), "physical_features": list(physical), "market_features": list(market),
                "extended_features": list(extended),
                "price_units": "USD/MWh", "anchor": anchor, "archive_replay": True,
                "gas_quote_used_in_candidates": False,
            }, indent=2) + "\n")
    pd.concat(predictions, ignore_index=True).to_parquet(output / "predictions.parquet", index=False)
    pd.DataFrame(importance).to_csv(output / "tree_split_counts.csv", index=False)
    pd.DataFrame(splits).to_csv(output / "splits.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
