"""Test surface-weather observations on a fixed chronological North Hub replay."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, make_panel, point_forecast
from .rt15_archive_reversals import BOUNDARY
from .rt15_experiment import score
from .rt15_warning_holdout import bulletins, warning_counts
from .rt_dispatch import QUARTER

STATIONS = {"north": ("DFW", "ABI"), "west": ("MAF", "LBB"),
            "central": ("AUS",), "coast": ("IAH", "VCT", "CRP")}
SKY_FIELDS = ["skyc1", "skyc2", "skyc3", "skyc4"]
SKY = {"CLR": 0, "SKC": 0, "FEW": 2, "SCT": 4, "BKN": 6, "OVC": 8, "VV": 8}
MAX_AGE = pd.Timedelta(minutes=90)
STATS = {
    "rain_storm": {"rain_mm": "max", "thunder": "max", "visibility_mi": "min"},
    "wind": {"wind_kt": "mean", "gust_or_wind_kt": "max", "wind_change_kt": "min"},
    "thermal_cloud": {"temperature_f": "mean", "dewpoint_f": "mean", "cloud_eighths": "max",
                      "freezing_weather": "max", "temperature_change_f": "mean"},
}
HISTORY_STATS = {
    "precipitation_history": {"rain_6h_peak_mm": "max", "rain_24h_peak_mm": "max",
                              "wet_report_fraction_6h": "mean", "thunder_3h": "max"},
    "fast_weather_changes": {"gust_rise_1h_kt": "max", "gust_fall_1h_kt": "min",
                             "cloud_increase_1h": "max", "cloud_decrease_1h": "min"},
    "thermal_exposure": {"coldest_24h_f": "min", "hottest_24h_f": "max",
                         "dewpoint_gap_f": "min"},
}


def observations(path):
    raw = pd.read_csv(path, na_values=["M"]).drop_duplicates()
    raw["measured_utc"] = pd.to_datetime(raw.valid, utc=True)
    stamp = raw.measured_utc.dt.strftime("%d%H%MZ")
    message_stamp = raw.metar.str.extract(r"\b(\d{6}Z)\b", expand=False)
    ambiguous = raw.duplicated(["station", "measured_utc"], keep=False)
    rejected = ambiguous | raw.metar.str.contains(r"\bCOR\b", na=False) | message_stamp.ne(stamp)
    obs = raw.loc[~rejected].copy()
    obs["rain_mm"] = obs.p01i * 25.4
    obs["gust_or_wind_kt"] = obs[["sknt", "gust"]].max(axis=1)
    obs["cloud_eighths"] = obs[SKY_FIELDS].apply(lambda column: column.map(SKY)).max(axis=1)
    reported_weather = obs.vsby.notna() | obs.wxcodes.notna()
    obs["thunder"] = obs.wxcodes.str.contains("TS", na=False).where(reported_weather)
    obs["freezing_weather"] = obs.wxcodes.str.contains(r"FZ|SN|PL", na=False).where(reported_weather)
    obs = obs.rename(columns={"sknt": "wind_kt", "vsby": "visibility_mi", "tmpf": "temperature_f",
                              "dwpf": "dewpoint_f"})
    return obs, raw.loc[rejected]


def station_weather_history(ordered, cutoffs):
    observed = ordered.reindex(ordered.index.union(cutoffs))
    rain = observed.rain_mm
    wet = rain.gt(0).where(rain.notna()).astype(float)
    gust_cloud = ordered[["gust_or_wind_kt", "cloud_eighths"]]
    older = gust_cloud.reindex(cutoffs - pd.Timedelta(hours=1), method="ffill", tolerance=MAX_AGE)
    latest = gust_cloud.reindex(cutoffs, method="ffill", tolerance=MAX_AGE)
    change = latest - older.set_axis(cutoffs)
    history = pd.DataFrame({
        "rain_6h_peak_mm": rain.rolling("6h").max(),
        "rain_24h_peak_mm": rain.rolling("24h").max(),
        "wet_report_fraction_6h": wet.rolling("6h").mean(),
        "thunder_3h": observed.thunder.astype(float).rolling("3h").max(),
        "coldest_24h_f": observed.temperature_f.rolling("24h").min(),
        "hottest_24h_f": observed.temperature_f.rolling("24h").max(),
    }).reindex(cutoffs)
    history["dewpoint_gap_f"] = (ordered.temperature_f - ordered.dewpoint_f).reindex(
        cutoffs, method="ffill", tolerance=MAX_AGE)
    history["gust_rise_1h_kt"] = change.gust_or_wind_kt.clip(lower=0)
    history["gust_fall_1h_kt"] = change.gust_or_wind_kt.clip(upper=0)
    history["cloud_increase_1h"] = change.cloud_eighths.clip(lower=0)
    history["cloud_decrease_1h"] = change.cloud_eighths.clip(upper=0)
    return history


def station_inputs(issues, obs, latency, include_history=False):
    columns = ["rain_mm", "thunder", "visibility_mi", "wind_kt", "gust_or_wind_kt",
               "temperature_f", "dewpoint_f", "cloud_eighths", "freezing_weather"]
    frames = {}
    for code in {code for region in STATIONS.values() for code in region}:
        ordered = obs.loc[obs.station.eq(code)].set_index("measured_utc").sort_index()
        if ordered.empty:
            raise ValueError(f"Station {code} has no usable observations")
        latest = ordered[columns].reindex(issues - latency, method="ffill", tolerance=MAX_AGE - latency)
        older = ordered[["wind_kt", "temperature_f"]].reindex(
            issues - latency - pd.Timedelta(hours=1), method="ffill", tolerance=MAX_AGE - latency)
        latest["wind_change_kt"] = latest.wind_kt.to_numpy() - older.wind_kt.to_numpy()
        latest["temperature_change_f"] = latest.temperature_f.to_numpy() - older.temperature_f.to_numpy()
        index_audit = ordered.index.to_series().reindex(latest.index, method="ffill", tolerance=MAX_AGE - latency)
        latest["measured_utc"] = index_audit
        latest["assumed_available_utc"] = index_audit + latency
        if include_history:
            latest = latest.join(station_weather_history(ordered, latest.index).where(index_audit.notna(), axis=0))
        latest.index = issues
        frames[code] = latest
    return pd.concat(frames, names=["station", "issue_utc"]).sort_index()


def regional_inputs(stations, statistics=STATS):
    groups = {}
    for group, stats in statistics.items():
        frames = []
        for region, codes in STATIONS.items():
            local = stations.loc[list(codes)]
            features = local.groupby(level="issue_utc").agg(stats)
            # Float columns keep missing reports distinct from a reported absence of the hazard.
            frames.append(features.astype(float).add_prefix(f"{region}_"))
        groups[group] = pd.concat(frames, axis=1)
    return groups


def metrics(test, events, models, latency):
    phases = events.loc[events.event_start.ge(BOUNDARY)].merge(
        test.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    hours = test.index.tz_convert("America/Chicago").hour
    coast_rain = test.coast_rain_mm.ge(2.54)
    groups = {"all": test, "evening_19_to_22": test.loc[(hours >= 19) & (hours < 22)],
              "coast_rain_at_least_point_one_inch": test.loc[coast_rain],
              "above_200": test.loc[test.actual.gt(200)]}
    groups.update(dict(list(phases.groupby("phase"))))
    rows = []
    for cohort, data in groups.items():
        if data.empty:
            continue
        day = pd.to_datetime(data["event_start"] if "event_start" in data else data.index)
        if isinstance(day, pd.Series):
            day = pd.DatetimeIndex(day)
        day = day.tz_convert("America/Chicago").date
        baseline_error = data.market.sub(data.actual).abs()
        for model in models:
            difference = data[model].sub(data.actual).abs() - baseline_error
            blocks = difference.groupby(day).agg(["sum", "size"])
            draws = np.random.default_rng(17).integers(0, len(blocks), size=(10_000, len(blocks)))
            boot = blocks["sum"].to_numpy()[draws].sum(axis=1) / blocks["size"].to_numpy()[draws].sum(axis=1)
            low, high = np.quantile(boot, [.025, .975])
            rows.append({"assumed_latency_minutes": latency, "cohort": cohort, "model": model,
                         **score(data.actual.to_numpy(), data[model].to_numpy()),
                         "mae_minus_market": difference.mean(), "bootstrap_95_low": low,
                         "bootstrap_95_high": high, "operating_days": len(blocks)})
    return rows, phases


def run(hub_file, da_file, station_file, warnings_file, output, include_history=False):
    output.mkdir(parents=True, exist_ok=True)
    hub = pd.read_parquet(hub_file)
    north = hub.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    design = price_design(north, 2)
    design["day_ahead"] = day_ahead(da_file).reindex(design.index.floor("h")).to_numpy()
    design["day_ahead_gap"] = design.day_ahead - design.lag_2
    panel, core, geo = make_panel(design, hub)
    events = event_cohorts(hub.HB_NORTH)
    weather_obs, rejected = observations(station_file)
    warnings, _ = bulletins(warnings_file)
    rejected.to_csv(output / "excluded_station_reports.csv", index=False)
    results = []
    coverage = []
    for minutes in (10, 30):
        folder = output / f"latency_{minutes}min"
        folder.mkdir(exist_ok=True)
        latency = pd.Timedelta(minutes=minutes)
        station_panel = station_inputs(panel.index, weather_obs, latency, include_history)
        station_panel.to_parquet(folder / "station_inputs.parquet")
        groups = regional_inputs(station_panel, STATS | HISTORY_STATS if include_history else STATS)
        weather_warnings = warning_counts(panel.index, warnings, latency)
        frame = panel.join([*groups.values(), weather_warnings])
        train = frame.loc[frame.index + 2 * QUARTER <= BOUNDARY]
        test = frame.loc[frame.index >= BOUNDARY].copy()
        market = core + geo
        weather = [column for name in STATS for column in groups[name]]
        options = {"market": market, **{name: market + list(group) for name, group in groups.items()},
                   "market_weather_warnings": market + list(weather_warnings),
                   "all_station_weather": market + weather,
                   "stations_and_warnings": market + weather + list(weather_warnings)}
        if include_history:
            history = [column for name in HISTORY_STATS for column in groups[name]]
            floods = list(weather_warnings.filter(regex="^flood_"))
            options.update(all_weather_history=market + weather + history,
                           precipitation_and_flood=market + list(groups["rain_storm"])
                           + list(groups["precipitation_history"]) + floods)
            weather += history
        for name, columns in options.items():
            test[name] = point_forecast(train, test, columns, name, "actual", "lag_2", folder)
            if not np.isfinite(test[name]).all():
                raise ValueError(f"{name} produced invalid forecasts")
        rows, phases = metrics(test, events, options, minutes)
        results.extend(rows)
        phases.to_csv(folder / "event_phases.csv", index=False)
        test[["actual", "lag_2", *weather, *weather_warnings, *options]].to_parquet(folder / "predictions.parquet")
        for sample, indexes in {"train": train.index, "test": test.index}.items():
            available = station_panel.loc[station_panel.index.get_level_values("issue_utc").isin(indexes)]
            for code, records in available.groupby(level="station"):
                coverage.append({"latency_minutes": minutes, "sample": sample, "station": code,
                                 "intervals": len(records), "timely_reports": records.measured_utc.count(),
                                 "rain_readings": records.rain_mm.count()})
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "availability.csv", index=False)
    sources = []
    for path in (hub_file, da_file, station_file, warnings_file):
        with path.open("rb") as stream:
            sources.append({"file": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    pd.DataFrame(sources).to_csv(output / "source_hashes.csv", index=False)
    pd.DataFrame([{"train_n": len(train), "test_n": len(test), "last_training_delivery_utc": train.index.max(),
                   "first_test_cutoff_utc": test.index.min(), "last_test_cutoff_utc": test.index.max()}]).to_csv(
        output / "window.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-archive", type=Path, required=True)
    parser.add_argument("--day-ahead-archive", type=Path, required=True)
    parser.add_argument("--station-weather", type=Path, required=True)
    parser.add_argument("--warnings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-history", action="store_true")
    args = parser.parse_args()
    run(args.hub_archive, args.day_ahead_archive, args.station_weather, args.warnings, args.output,
        args.include_history)
