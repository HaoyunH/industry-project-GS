"""Learn spike-size corrections from earlier out-of-sample North Hub forecasts."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, make_panel
from .paper_rt15_reserve_tail import complete_events
from .rt15_experiment import score
from .rt15_dispatch_reference import NORTH_FEATURES, inputs
from .rt15_forward_archive import DEVELOPMENT, START
from .rt15_forward_holdout import COLLECTED, PUBLISHED
from .rt15_five_minute_curve import make_targets
from .rt15_system_archive import PHYSICAL, PRICE
from .rt15_system_basis import CUTOFF, design, fit
from .rt_dispatch import QUARTER, TZ

COMPONENTS = {"system": ("target_system", "last_system_price"),
              "basis": ("target_basis", "older_north_basis")}
SIGNALS = ["current_system", "proposal_system_move", "system_move_15m", "current_basis",
           "proposal_basis_move", "older_settlement_gap", "is_falling", "is_rising"]
MODELS = ["base", "phase_bias", "system_correction", "local_correction", "both_corrections", "local_on_falling"]
NORTH_ALIASES = {"current": "last_system_price", "old_system_basis": "older_north_basis",
                 "move15": "system_lambda_change", "lag2": "lag_2", "sced0_run": "system_run"}


def projected(train, test, fields, folder):
    folder.mkdir(parents=True, exist_ok=True)
    return pd.DataFrame({name: fit(train, test, fields, target, anchor, folder / f"{name}.joblib.gz")
                         for name, (target, anchor) in COMPONENTS.items()}, index=test.index)


def calibration_design(public, point):
    # Keep calibration targets separate from the columns used for applying corrections.
    return pd.DataFrame({"current_system": public.last_system_price,
                         "proposal_system_move": point.system-public.last_system_price,
                         "system_move_15m": public.system_lambda_change,
                         "current_basis": public.older_north_basis,
                         "proposal_basis_move": point.basis-public.older_north_basis,
                         "older_settlement_gap": public.last_system_price-public.lag_2,
                         "is_falling": public.system_lambda_change.lt(-25),
                         "is_rising": public.system_lambda_change.gt(25)}, index=public.index)


def active(public):
    return public.last_system_price.ge(150) | public.lag_2.ge(150) | public.system_lambda_change.abs().ge(50)


def phase(features):
    return pd.Series(np.select([features.is_falling, features.is_rising], ["falling", "rising"], default="steady"),
                     index=features.index)


def corrections(calibration, cal_points, test, point, folder):
    earlier = calibration_design(calibration, cal_points)
    features = calibration_design(test, point)
    cal_gate, gate = active(calibration), active(test)
    earlier = earlier.loc[cal_gate]
    phase_bias = pd.Series(0., index=features.index)
    changes = {}
    for component, (target, _) in COMPONENTS.items():
        error = (calibration[target]-cal_points[component]).loc[cal_gate]
        median = error.groupby(phase(earlier)).median()
        phase_bias += phase(features).map(median).fillna(0.)
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(earlier[SIGNALS], error)
        limit = float(error.abs().quantile(.95))
        adjustment = np.clip(estimator.predict(features[SIGNALS]), -limit, limit)
        changes[component] = pd.Series(adjustment, index=test.index).where(gate, 0.)
        joblib.dump({"model": estimator, "features": SIGNALS, "limit": limit,
                     "phase_median": median.to_dict(), "training_labels_through_assumed_utc": calibration.index.max()+2*QUARTER},
                    folder / f"{component}_calibration.joblib.gz", compress=3)
    base = point.system+point.basis
    return pd.DataFrame({"actual": test.actual, "gate": gate, "phase_signal": phase(features),
                         "last_system_price": test.last_system_price, "system_run": test.system_run,
                         "predicted_system": point.system, "predicted_basis": point.basis,
                         "base": base, "phase_bias": base + phase_bias.where(gate, 0.),
                         "system_correction": base+changes["system"], "local_correction": base+changes["basis"],
                         "both_corrections": base+changes["system"]+changes["basis"],
                         "local_on_falling": base+changes["system"]+changes["basis"].where(features.is_falling, 0.)})


def evaluate(result, events, delay, folder):
    full = complete_events(events, result.index)
    cases = full.merge(result.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    cases.to_csv(folder / "event_phases.csv", index=False)
    windows = []
    for day, marked in full.groupby("event_start"):
        end, = marked.loc[marked.phase.eq("first_sub_200"), "quarter"]
        windows.append(result.loc[day:end].assign(event_start=day))
    whole = pd.concat(windows)
    whole.reset_index(names="quarter").to_csv(folder / "whole_event_forecasts.csv", index=False)
    cohorts = {"all": result, "above_200": result.loc[result.actual.gt(200)], "active": result.loc[result.gate],
               "whole_events": whole, **dict(list(cases.groupby("phase")))}
    metrics = []
    for name, sample in cohorts.items():
        if sample.empty:
            continue
        error = sample[MODELS].sub(sample.actual, axis=0).abs()
        stamps = sample.event_start if "event_start" in sample else sample.index
        operating_dates = pd.DatetimeIndex(stamps).tz_convert(TZ).date
        daily_delta = error.sub(error.base, axis=0).groupby(operating_dates).sum()
        days = error.groupby(operating_dates).size().to_numpy()
        draws = np.random.default_rng(17).integers(0, len(days), size=(10_000, len(days)))
        counts = days[draws].sum(axis=1)
        for model in MODELS:
            quantiles = np.quantile(daily_delta[model].to_numpy()[draws].sum(axis=1)/counts, [.025, .975])
            metrics.append({"assumed_delay_minutes": delay, "cohort": name, "model": model,
                            "mae_delta_low": quantiles[0], "mae_delta_high": quantiles[1],
                            **score(sample.actual.to_numpy(), sample[model].to_numpy())})
    return metrics


def north_fields(panel):
    return panel.rename(columns=NORTH_ALIASES)


def release_validation(args, hub, reports, boundaries, events):
    dispatch = reports.assign(published=reports.run)
    historical = hub.assign(settlement_posted=hub.index+2*QUARTER)
    targets = make_targets(hub.index, dispatch)
    fields = [NORTH_ALIASES.get(name, name) for name in NORTH_FEATURES]
    independent = events.loc[events.event_start.ge(START) & events.event_start.lt(DEVELOPMENT)]
    metrics = []
    for delay in (1, 5):
        folder = args.output / f"release_delay_{delay}min"
        folder.mkdir(exist_ok=True)
        archived = inputs(hub.index[hub.index < CUTOFF], dispatch, historical, delay, use_peers=False)
        archived = archived.join(targets.system_actual.rename("target_system")).dropna(subset=["target_system"])
        archived["target_basis"] = archived.actual-archived.target_system
        predictions = []
        for start, end in zip(boundaries, boundaries[1:]):
            train = archived.loc[archived.label_posted.le(start)]
            cal = archived.loc[(archived.index >= start) & archived.label_posted.le(end)]
            predictions.append(projected(north_fields(train), north_fields(cal), fields,
                                         folder / f"calibration_{start:%Y%m}"))
        cal_points = pd.concat(predictions, verify_integrity=True)
        base = args.release_tests / f"delay_{delay}min"
        for clock in (PUBLISHED, COLLECTED, f"{PUBLISHED}_matched_clocks", f"{COLLECTED}_matched_clocks"):
            file = base / f"{clock}_predictions.parquet"
            if not file.is_file():
                continue
            raw = pd.read_parquet(file)
            path = folder / clock
            path.mkdir(exist_ok=True)
            point = raw.rename(columns={"quarter_system": "system"})[["system", "basis"]]
            if not np.allclose(point.sum(axis=1), raw.quarter_components, atol=1e-8, rtol=0):
                raise ValueError("Original release components disagree with the frozen baseline")
            result = corrections(north_fields(archived.loc[cal_points.index]), cal_points,
                                 north_fields(raw), point, path)
            result.to_parquet(path / "test_forecasts.parquet")
            metrics.extend(dict(row, clock=clock) for row in evaluate(result, independent, delay, path))
    pd.DataFrame(metrics).to_csv(args.output / "release_metrics.csv", index=False)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    hub = pd.read_parquet(args.hubs)
    series = hub.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    prices = price_design(series, 2)
    prices["day_ahead"] = day_ahead(args.day_ahead).reindex(prices.index.floor("h")).to_numpy()
    prices["day_ahead_gap"] = prices.day_ahead-prices.lag_2
    prices, core, geo = make_panel(prices, hub)
    reports = pd.read_parquet(args.sced)
    system = pd.read_parquet(args.system).realized_system_component
    fields = core+geo+PRICE+PHYSICAL+["last_system_price", "older_system_price", "older_north_basis"]
    metrics, splits = [], []
    events = event_cohorts(prices.actual)
    events = events.loc[events.event_start.ge(CUTOFF)]
    boundaries = pd.date_range("2026-04-01", "2026-07-01", freq="MS", tz=TZ).tz_convert("UTC")
    for delay in (1, 5):
        folder = args.output / f"delay_{delay}min"
        frame = design(prices, reports, system, delay).dropna(subset=fields+["target_system", "target_basis"])
        first_predictions = []
        for start, end in zip(boundaries, boundaries[1:]):
            train = frame.loc[frame.index+2*QUARTER <= start]
            cal = frame.loc[(frame.index >= start) & (frame.index+2*QUARTER <= end)]
            first_predictions.append(projected(train, cal, fields, folder / f"calibration_{start:%Y%m}"))
            splits.append({"delay_minutes": delay, "sample": f"calibration_{start:%Y%m}", "train_rows": len(train),
                           "test_rows": len(cal), "first_issue": cal.index.min(), "last_issue": cal.index.max(),
                           "train_last_assumed_publication": train.index.max()+2*QUARTER, "gated_rows": active(cal).sum()})
        cal_points = pd.concat(first_predictions, verify_integrity=True)
        train = frame.loc[frame.index+2*QUARTER <= CUTOFF]
        test = frame.loc[frame.index >= CUTOFF]
        points = projected(train, test, fields, folder / "final")
        result = corrections(frame.loc[cal_points.index], cal_points, test, points, folder)
        splits.append({"delay_minutes": delay, "sample": "test", "train_rows": len(train), "test_rows": len(test),
                       "first_issue": test.index.min(), "last_issue": test.index.max(),
                       "train_last_assumed_publication": train.index.max()+2*QUARTER, "gated_rows": active(test).sum()})
        cal_points.to_parquet(folder / "calibration_forecasts.parquet")
        result.to_parquet(folder / "test_forecasts.parquet")
        metrics.extend(evaluate(result, events, delay, folder))
    pd.DataFrame(metrics).to_csv(args.output / "metrics.csv", index=False)
    pd.DataFrame(splits).to_csv(args.output / "splits.csv", index=False)
    if args.release_tests:
        release_validation(args, hub, reports, boundaries, events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("hubs", "sced", "system", "day-ahead", "output"):
        parser.add_argument("--"+arg, required=True, type=Path)
    parser.add_argument("--release-tests", type=Path)
    run(parser.parse_args())
