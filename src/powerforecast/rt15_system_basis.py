"""Forecast the ERCOT 15-minute system component and North Hub basis separately."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, make_panel
from .rt15_data import normalize
from .rt15_experiment import score
from .rt15_system_archive import PHYSICAL, PRICE, latest
from .rt_dispatch import QUARTER, TZ

CUTOFF = pd.Timestamp("2026-07-01", tz=TZ).tz_convert("UTC")


def system_quarter(issues, reports, *, duration=QUARTER):
    """Integrate the system energy price and adder over historical intervals."""
    clock = pd.DatetimeIndex(reports.run).as_unit("ns").asi8 / 1e9
    left_edge = pd.DatetimeIndex(issues).as_unit("ns").asi8 / 1e9
    right_edge = left_edge + duration.total_seconds()
    price = (reports.system_lambda + reports.energy_adder).to_numpy()
    if not np.isfinite(price).all() or not (np.diff(clock) > 0).all():
        raise ValueError("System prices must be finite with uniquely ordered dispatch runs")
    durations = np.diff(clock)
    valid = durations <= 10*60

    def integral(boundaries, values):
        idx = np.searchsorted(clock, boundaries, side="right") - 1
        clipped = np.maximum(idx, 0)
        cumulative = np.r_[0., np.cumsum(durations * values[:-1])]
        return (cumulative[clipped] + (boundaries-clock[clipped]) * values[clipped])

    gaps = (~np.r_[valid, False]).astype(float)
    seconds_without_coverage = integral(right_edge, gaps) - integral(left_edge, gaps)
    averages = (integral(right_edge, price) - integral(left_edge, price)) / duration.total_seconds()
    complete = (left_edge >= clock[0]) & (right_edge <= clock[-1]) & (seconds_without_coverage < .01)
    return pd.Series(np.where(complete, averages, np.nan), index=issues, name="realized_system_component")


def design(base, reports, system, lag):
    now = latest(base.index, reports, lag)
    previous = latest(base.index-QUARTER, reports, lag).set_axis(base.index)
    x = base.join(now.drop(columns="run"))
    x["system_run"] = now.run
    x["system_lambda_change"] = now.system_lambda - previous.system_lambda
    x["system_gap"] = now.system_lambda - x.lag_2
    x["adder_change"] = now.energy_adder - previous.energy_adder
    x["supply_limit_change_mw"] = now.supply_limit_mw - previous.supply_limit_mw
    x["last_system_price"] = now.system_lambda + now.energy_adder
    x["older_system_price"] = system.reindex(x.index-2*QUARTER).to_numpy()
    x["older_north_basis"] = x.lag_2-x.older_system_price
    x["target_system"] = system
    x["target_basis"] = x.actual-x.target_system
    return x


def fit(train, test, columns, target, anchor, path, *, sample_weight=None):
    estimator = LGBMRegressor(objective="quantile", alpha=.5, n_estimators=110, num_leaves=15,
                              min_child_samples=48, n_jobs=1, verbosity=-1, random_state=17)
    estimator.fit(train[columns], train[target]-train[anchor], sample_weight=sample_weight)
    joblib.dump({"estimator": estimator, "features": columns, "target": target, "anchor": anchor,
                 "last_training_delivery": str(train.index.max())}, path, compress=3)
    return test[anchor] + estimator.predict(test[columns])


def official_comparison(path, components, north, output):
    original = pd.read_csv(path)
    fields = ["DeliveryDate", "DeliveryHour", "DeliveryInterval", "RepeatedHourFlag", "SumRTSysLambdaRTRDPA"]
    prices = normalize(original[fields].itertuples(index=False, name=None)).set_index("delivery_start_utc")
    matched = prices.rename(columns={"price": "original_system_price"}).join(components).join(north.rename("actual"))
    matched["reconstruction_error"] = matched.realized_system_component-matched.original_system_price
    matched["north_basis"] = matched.actual-matched.original_system_price
    matched.to_csv(output / "official_quarter_comparison.csv")


def phase_audit(episodes, lag, output):
    parts = episodes.pivot(index="event_start", columns="phase", values=["actual", "target_system", "target_basis"])
    changes = parts.xs("first_sub_200", axis=1, level=1)-parts.xs("peak", axis=1, level=1)
    changes.to_csv(output / f"lag{lag}_component_changes.csv")
    rows = []
    for phase, block in episodes.groupby("phase"):
        improvement = (block.two_fitted_components-block.actual).abs()-(block.direct-block.actual).abs()
        day = block.event_start.dt.tz_convert(TZ).dt.date
        observed = improvement.groupby(day).agg(["sum", "size"])
        selections = np.random.default_rng(17).integers(0, len(observed), size=(10_000, len(observed)))
        samples = (observed["sum"].to_numpy()[selections].sum(axis=1)
                   / observed["size"].to_numpy()[selections].sum(axis=1))
        low, high = np.quantile(samples, [.025, .975])
        rows.append({"phase": phase, "n": len(block), "n_events_improved": int(improvement.lt(0).sum()),
                     "mean_difference": improvement.mean(), "bootstrap_low": low, "bootstrap_high": high})
    pd.DataFrame(rows).to_csv(output / f"lag{lag}_paired_phase_scores.csv", index=False)


def run(panel, hubs, day_ahead_path, output, official=None):
    output.mkdir(parents=True, exist_ok=True)
    model_dir = output / "models"
    model_dir.mkdir(exist_ok=True)
    base = pd.read_parquet(hubs)
    prices = base.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    quarter = price_design(prices, 2)
    quarter["day_ahead"] = day_ahead(day_ahead_path).reindex(quarter.index.floor("h")).to_numpy()
    quarter["day_ahead_gap"] = quarter.day_ahead-quarter.lag_2
    quarter, core, geography = make_panel(quarter, base)
    reports = pd.read_parquet(panel)
    components = system_quarter(base.index, reports)
    components.to_frame().to_parquet(output / "system_price_components.parquet")
    if official:
        official_comparison(official, components, base.HB_NORTH, output)
    rows = []
    for lag in (1, 5):
        x = design(quarter, reports, components, lag)
        fields = core + geography + PRICE + PHYSICAL
        augmented = fields + ["last_system_price", "older_system_price", "older_north_basis"]
        available = x.dropna(subset=augmented + ["target_system", "target_basis"])
        train = available.loc[available.index+2*QUARTER <= CUTOFF]
        test = available.loc[available.index >= CUTOFF].copy()
        prefix = model_dir / f"lag{lag}"
        price = fit(train, test, fields, "actual", "lag_2", prefix.with_name(prefix.name+"_direct.joblib.gz"))
        direct = fit(train, test, augmented, "actual", "lag_2",
                     prefix.with_name(prefix.name+"_direct_with_basis.joblib.gz"))
        system = fit(train, test, augmented, "target_system", "last_system_price",
                     prefix.with_name(prefix.name+"_system.joblib.gz"))
        basis = fit(train, test, augmented, "target_basis", "older_north_basis",
                    prefix.with_name(prefix.name+"_basis.joblib.gz"))
        predictions = {"older_settlement": test.lag_2, "direct": price, "direct_with_basis": direct,
                       "system_plus_static_basis": test.last_system_price+test.older_north_basis,
                       "system_plus_fitted_basis": test.last_system_price+basis,
                       "two_fitted_components": system+basis}
        test = test.assign(predicted_system=system, predicted_basis=basis, **predictions)
        episodes = event_cohorts(quarter.actual)
        episodes = episodes.loc[episodes.event_start.ge(CUTOFF)].merge(
            test.reset_index(names="quarter"), on="quarter", validate="many_to_one")
        windows = {"all": test, "above_200": test.loc[test.actual.gt(200)]}
        windows.update({phase: block for phase, block in episodes.groupby("phase")})
        for phase, block in windows.items():
            for model in predictions:
                rows.append({"assumed_delay_minutes": lag, "phase": phase, "model": model, "train_n": len(train),
                             **score(block.actual.to_numpy(), block[model].to_numpy())})
        phase_audit(episodes, lag, output)
        predictions_to_save = ["actual", "system_run", "target_system", "target_basis", "last_system_price",
                               "older_north_basis", "predicted_system", "predicted_basis", *predictions]
        test[predictions_to_save].to_parquet(output / f"lag{lag}_predictions.parquet")
        episodes[["event_start", "quarter", "phase", *predictions_to_save]].to_csv(
            output / f"lag{lag}_events.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "hubs", "day-ahead", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--official", type=Path)
    args = parser.parse_args()
    run(args.panel, args.hubs, args.day_ahead, args.output, args.official)
