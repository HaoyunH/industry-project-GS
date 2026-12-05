"""Add historical public input proxies to the 2014–15 North Hub experiment."""
import argparse
from datetime import datetime, time
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

from .paper_rt15 import price_design
from .prospective import interval_map
from .rt15_experiment import score
from .rt_dispatch import QUARTER

TZ = "America/Chicago"


def day_ahead(path):
    with ZipFile(path) as source:
        name, = [name for name in source.namelist() if name.endswith(".xlsx")]
        book = pd.ExcelFile(BytesIO(source.read(name)))
        frames = pd.read_excel(book, sheet_name=None)
    rows = pd.concat(frames.values(), ignore_index=True)
    rows = rows.loc[rows["Settlement Point"].eq("HB_NORTH")]
    dates = pd.to_datetime(rows["Delivery Date"])
    endings = rows["Hour Ending"].str.extract(r"^(\d{1,2}):00$", expand=False).astype(int)
    flags = rows["Repeated Hour Flag"]
    if not flags.isin(["Y", "N"]).all():
        raise ValueError("Bad repeated-hour flag in day-ahead archive")
    mapping = {day: interval_map(day) for day in dates.unique()}
    index = pd.DatetimeIndex([mapping[d][(h, flag == "Y")] for d, h, flag in zip(dates, endings, flags)])
    result = pd.Series(rows["Settlement Point Price"].to_numpy(), index=index, name="day_ahead")
    if result.index.duplicated().any() or not np.isfinite(result).all():
        raise ValueError("Bad North Hub day-ahead coverage")
    return result.sort_index()


def system_load(path, year):
    data = pd.read_excel(path, usecols=["Hour_End", "ERCOT"])
    start = pd.Timestamp(f"{year}-01-01", tz=TZ)
    end = pd.Timestamp(f"{year+1}-01-01", tz=TZ)
    grid = pd.date_range(start, end, freq="h", inclusive="left")
    nominal_end = grid.tz_localize(None) + pd.Timedelta(hours=1)
    elapsed_end = (grid + pd.Timedelta(hours=1)).tz_localize(None)
    expected = nominal_end.where(nominal_end >= elapsed_end, elapsed_end)
    if not pd.DatetimeIndex(data.Hour_End.dt.round("h")).equals(expected):
        raise ValueError(f"Legacy hourly load workbook order or hour-ending labels disagree in {year}")
    return pd.Series(data.ERCOT.to_numpy(), index=grid.tz_convert("UTC"), name="system_load_mw")


def generation(path, year):
    rows = []
    with ZipFile(path) as source:
        workbook = pd.ExcelFile(BytesIO(source.read(f"IntGenByFuel{year}.xls")))
        for sheet in workbook.sheet_names:
            if not sheet.endswith(str(year)[-2:]) or len(sheet) != 5:
                continue
            frame = pd.read_excel(workbook, sheet_name=sheet)
            keys = [column for column in frame if isinstance(column, (time, datetime))]
            minutes = [key.hour * 60 + key.minute for key in keys]
            if minutes != [value % 1440 for value in range(15, 1441, 15)]:
                raise ValueError(f"Unexpected fuel workbook columns {year}/{sheet}")
            fuel = frame["Date-Fuel"].str.extract(r"^(\d{2}/\d{2}/\d{2})_(Wind|Solar)$")
            for i, (delivery, source_fuel) in fuel.dropna().iterrows():
                day = pd.to_datetime(delivery, format="%m/%d/%y")
                hours = interval_map(day)
                if len(hours) != 24:
                    # Legacy generation books use different repeated-hour conventions.
                    continue
                values = frame.loc[i, keys].astype(float).to_numpy()
                if not np.isfinite(values).all() or not np.isclose(values.sum(), frame.at[i, "Total"], atol=.1):
                    raise ValueError(f"Legacy generation intervals do not reconcile {delivery}/{source_fuel}")
                starts = pd.date_range(hours[(1, False)], periods=96, freq=QUARTER)
                rows.append(pd.Series(values*4, index=starts, name=source_fuel.lower()+"_mw"))
    result = pd.DataFrame({name: pd.concat([r for r in rows if r.name == name]).sort_index()
                           for name in ("wind_mw", "solar_mw")})
    if result.index.duplicated().any():
        raise ValueError("Duplicated fuel intervals")
    return result


def eia_forecasts(path):
    fields = ["Balancing Authority", "UTC Time at End of Hour", "Demand Forecast (MW)"]
    rows = pd.read_csv(path, usecols=fields)
    rows = rows.loc[rows["Balancing Authority"].eq("ERCO")]
    end = pd.to_datetime(rows["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
    result = pd.Series(rows["Demand Forecast (MW)"].to_numpy(), index=pd.DatetimeIndex(end-pd.Timedelta(hours=1)),
                       name="demand_forecast_mw")
    if result.index.duplicated().any() or not np.isfinite(result).all():
        raise ValueError("EIA ERCOT forecast series is incomplete")
    return result


def train_comparison(panel, sets, windows, output):
    metrics, scored = [], []
    for split, start, cutoff in windows:
        models = sets[split]
        common = list(dict.fromkeys(column for columns in models.values() for column in columns))
        rows = panel.loc[panel.index >= start].dropna(
            subset=["actual", *common])
        train = rows.loc[rows.index + 2*QUARTER <= cutoff]
        test = rows.loc[rows.index >= cutoff]
        actual = test.actual.to_numpy()
        baseline = {"last_older_settlement": test.lag_2.to_numpy(), "cleared_day_ahead_proxy": test.day_ahead.to_numpy()}
        for label, columns in models.items():
            forecasts = dict(baseline) if label == "price_and_calendar" else {}
            for name, estimator in (
                ("bagged_60_price_level", RandomForestRegressor(n_estimators=60, max_features=1.,
                                                                bootstrap=True, n_jobs=3, random_state=17)),
                ("median_lightgbm_change", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=110,
                                                         num_leaves=15, min_child_samples=48, n_jobs=1,
                                                         verbosity=-1, random_state=17)),
            ):
                if name.endswith("_change"):
                    estimator.fit(train[columns], train.actual - train.lag_2)
                    forecasts[name] = test.lag_2.to_numpy() + estimator.predict(test[columns])
                else:
                    estimator.fit(train[columns], train.actual)
                    forecasts[name] = estimator.predict(test[columns])
            for name, prediction in forecasts.items():
                metrics.append({"split": split, "inputs": label, "model": name, "training_rows": len(train),
                                **score(actual, prediction)})
                scored.append(pd.DataFrame({"delivery_start_utc": test.index, "split": split, "inputs": label,
                                            "model": name, "actual": actual, "prediction": prediction}))
            print(split, label, len(train), len(test), flush=True)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.concat(scored, ignore_index=True).to_parquet(output / "predictions.parquet", index=False)


def run(archives, prices, fuelmix):
    years = [2014, 2015]
    da = pd.concat([day_ahead(archives / f"DAMLZHBSPP_{year}.zip") for year in years])
    load = pd.concat([system_load(archives / f"Load_{year}.xls", year) for year in years])
    gen = pd.concat([generation(fuelmix, year) for year in years])
    eia_file = archives / "EIA930_BALANCE_2015_Jul_Dec.csv"
    eia = eia_forecasts(eia_file)
    price = pd.concat([pd.read_parquet(prices / f"prices_{year}.parquet") for year in years])
    base = price_design(price, first_lag=2)
    history = base.columns.drop("actual").tolist()
    base["day_ahead"] = da.reindex(base.index.floor("h")).to_numpy()
    base["day_ahead_gap"] = base.day_ahead - base.lag_2
    base["load_24h_mw"] = load.reindex(base.index.floor("h")-pd.Timedelta(hours=24)).to_numpy()
    base["load_48h_mw"] = load.reindex(base.index.floor("h")-pd.Timedelta(hours=48)).to_numpy()
    for name in gen:
        base[f"{name}_24h"] = gen[name].reindex(base.index-pd.Timedelta(hours=24)).to_numpy()
    base["demand_forecast_mw"] = eia.reindex(base.index.floor("h")).to_numpy()
    base.to_parquet(archives / "archive_proxy_panel.parquet")
    after = history + ["day_ahead", "day_ahead_gap"]
    more = after + ["load_24h_mw", "load_48h_mw", "wind_mw_24h", "solar_mw_24h"]
    basic = {"price_and_calendar": history, "plus_day_ahead": after, "plus_lagged_physical": more}
    sets = {"2015": basic, "2015_q4": {**basic, "plus_demand_forecast": more + ["demand_forecast_mw"]}}
    windows = [("2015", pd.Timestamp("2014-01-01", tz=TZ), pd.Timestamp("2015-01-01", tz=TZ)),
               ("2015_q4", pd.Timestamp("2015-07-01", tz=TZ), pd.Timestamp("2015-10-01", tz=TZ))]
    train_comparison(base, sets, windows, archives)
    paths = [*archives.glob("DAMLZHBSPP_*.zip"), *archives.glob("Load_*.xls"), eia_file, fuelmix]
    pd.DataFrame([{"source": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in paths]).to_csv(archives / "source_hashes.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archives", "prices", "fuelmix"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
