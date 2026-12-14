"""Compare mathematical and neural model families on held-out 2025 North Hub quarters."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from .paper_rt15_historical_hubs import event_cohorts, threshold_at_budget
from .paper_rt15_reserve_tail import complete_events
from .rt15_basis_model_comparison import two_steps
from .rt15_experiment import score
from .rt15_historical_reserves import HOLDOUT, MARKET, RESERVE, RAMPS, prepare
from .rt15_sequence_research import fit_neural, sequences
from .rt15_system_basis import fit
from .rt_dispatch import QUARTER, TZ

HISTORY = 8
CALENDAR = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
PRICE_ONLY = ["lag_2", "lag_3", "peer_lag_2", "basis_lag_2", "day_ahead_gap", *CALENDAR]
DISPATCH = ["last_system", "old_basis", "system_change5", "system_change15", "preceding_change5",
            "online_adder", "online_reserve_mw", "online_reserve_change15", "dispatch_headroom"]


def calendar(frame):
    hour = 2*np.pi*frame.minute_of_day/1440
    dow = 2*np.pi*frame.weekday/7
    return frame.assign(hour_sin=np.sin(hour), hour_cos=np.cos(hour), weekday_sin=np.sin(dow), weekday_cos=np.cos(dow))


def encode(history, training, testing):
    width = history.shape[2]
    selected = history[training]
    scaler = RobustScaler().fit(selected.reshape(-1, width))

    def transform(rows):
        return np.arcsinh(scaler.transform(rows.reshape(-1, width))).reshape(rows.shape)

    return transform(selected), transform(history[testing]), scaler


def neural(predictions, train, test, scaled, columns, group, anchor, root):
    x_train, x_test, scaler = scaled
    residual = (train.actual - train[anchor]).to_numpy()
    for family in ("ann", "rnn", "lstm"):
        name = f"{family}_{group}"
        points, learned = fit_neural(family, x_train, residual, x_test, epochs=12, batch_size=512)
        predictions[name] = test[anchor] + points
        torch.save(learned | {"kind": family, "columns": columns, "history": HISTORY, "anchor": anchor,
                              "input_center": scaler.center_, "input_scale": scaler.scale_,
                              "last_training_delivery": str(train.index.max())}, root / f"{name}.pt")
        print(root.name, name, flush=True)


def rescore(output, delay, forecast, names, phases):
    groups = {"all": forecast, "above_200": forecast.loc[forecast.actual.gt(200)],
              **dict(list(phases.groupby("phase")))}
    scores = [{"delay_minutes": delay, "phase": phase, "model": name,
               **score(rows.actual.to_numpy(), rows[name].to_numpy())}
              for phase, rows in groups.items() if len(rows) for name in names]
    high = forecast.actual.gt(200)
    ranks = []
    for name in names:
        threshold = threshold_at_budget(forecast[name], high, 30)
        alert = forecast[name].ge(threshold)
        ranks.append({"delay_minutes": delay, "model": name, "false_alarms": int((alert & ~high).sum()),
                      "spikes_detected": int((alert & high).sum()),
                      "onsets_detected": int(alert.reindex(phases.loc[phases.phase.eq("onset"), "quarter"]).sum())})
    pd.DataFrame(scores).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(ranks).to_csv(output / "matched_alarm_ranking.csv", index=False)


def paired_mae(output):
    test = pd.read_parquet(output / "predictions.parquet")
    events = pd.read_csv(output / "events.csv", parse_dates=["event_start"])
    windows = {"all": test, **dict(list(events.groupby("phase")))}
    rows = []
    for phase, frame in windows.items():
        day = (frame.event_start if "event_start" in frame else frame.index.to_series()).dt.tz_convert(TZ).dt.date
        control = (frame.lightgbm_current_inputs - frame.actual).abs()
        for name in ("lightgbm_current_inputs_lagged_anchor", "direct_reserves_and_ramps_frozen",
                     "ann_dispatch", "rnn_dispatch", "lstm_dispatch"):
            delta = (frame[name] - frame.actual).abs() - control
            blocks = delta.groupby(day).agg(["sum", "size"])
            positions = np.random.default_rng(17).integers(0, len(blocks), size=(10_000, len(blocks)))
            simulated = (blocks["sum"].to_numpy()[positions].sum(axis=1)
                         / blocks["size"].to_numpy()[positions].sum(axis=1))
            low, high = np.quantile(simulated, [.025, .975])
            rows.append({"phase": phase, "model": name, "mae_minus_dispatch_tree": delta.mean(),
                         "operating_days": len(blocks), "bootstrap_low": low, "bootstrap_high": high})
    pd.DataFrame(rows).to_csv(output / "paired_mae.csv", index=False)


def run(cache, existing, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    hub = pd.read_parquet(cache / "north_and_peers.parquet")
    core = json.loads((cache / "core.json").read_text())
    datasets = {delay: calendar(pd.read_parquet(cache / f"inputs_{delay}min.parquet")) for delay in (1, 5)}
    target = hub.HB_NORTH.asfreq(QUARTER)
    baseline = {name: two_steps(target, ma, output / f"{name}.joblib.gz", cutoff=HOLDOUT)
                for name, ma in (("ar1", False), ("arma11", True))}
    print("Fitted both autoregressions", flush=True)
    group_fields = {"prices": PRICE_ONLY, "dispatch": PRICE_ONLY + DISPATCH}
    histories = {delay: {group: sequences(frame, fields, width=HISTORY) for group, fields in group_fields.items()}
                 for delay, frame in datasets.items()}
    required = core + MARKET + RESERVE + RAMPS
    common = datasets[1].index
    for delay, frame in datasets.items():
        valid = frame[required].notna().all(axis=1).to_numpy() & histories[delay]["dispatch"][1]
        common = common.intersection(frame.index[valid])
    eligible_train = common[common + 2*QUARTER <= HOLDOUT]
    eligible_test = common[common >= HOLDOUT]
    events = event_cohorts(hub.HB_NORTH)
    episodes = complete_events(events.loc[events.event_start.ge(HOLDOUT)], eligible_test)
    for delay, frame in datasets.items():
        directory = output / f"delay_{delay}min"
        directory.mkdir(exist_ok=True)
        frame["system_with_old_basis"] = frame.last_system + frame.old_basis
        train, test = frame.loc[eligible_train], frame.loc[eligible_test]
        predictions = {"older_settlement": test.lag_2, "system_with_old_basis": test.system_with_old_basis}
        predictions.update({name: values.reindex(test.index) for name, values in baseline.items()})
        direct_existing = pd.read_parquet(existing / f"delay_{delay}min" / "predictions.parquet")
        if not np.array_equal(direct_existing.actual.reindex(test.index), test.actual):
            raise ValueError("Frozen trees and sequence models use different settlement values")
        for name in ("direct_reserves_and_ramps", "calibrated_falling_blend"):
            predictions[name+"_frozen"] = direct_existing[name].reindex(test.index)
        linear = make_pipeline(RobustScaler(), HuberRegressor(max_iter=1000))
        fields = PRICE_ONLY + DISPATCH
        linear.fit(train[fields], train.actual - train.system_with_old_basis)
        predictions["robust_linear"] = test.system_with_old_basis + linear.predict(test[fields])
        joblib.dump({"estimator": linear, "columns": fields, "anchor": "system_with_old_basis"},
                    directory / "robust_linear.joblib.gz", compress=3)
        predictions["lightgbm_current_inputs"] = fit(train, test, fields, "actual", "system_with_old_basis",
                                                     directory / "lightgbm_current_inputs.joblib.gz")
        predictions["lightgbm_current_inputs_lagged_anchor"] = fit(
            train, test, fields, "actual", "lag_2", directory / "lightgbm_current_inputs_lagged_anchor.joblib.gz")
        for group, fields in group_fields.items():
            cube, _ = histories[delay][group]
            mask_train, mask_test = frame.index.isin(train.index), frame.index.isin(test.index)
            scaled = encode(cube, mask_train, mask_test)
            anchor = "lag_2" if group == "prices" else "system_with_old_basis"
            neural(predictions, train, test, scaled, fields, group, anchor, directory)
            if group == "dispatch":
                neural(predictions, train, test, scaled, fields, "dispatch_lagged_anchor", "lag_2", directory)
        result = test[["actual", "sced_run"]].assign(**predictions)
        if not np.isfinite(result[list(predictions)].to_numpy()).all():
            raise ValueError("Unequal model prediction coverage")
        cases = episodes.merge(result.reset_index(names="quarter"), on="quarter", validate="many_to_one")
        rescore(directory, delay, result, predictions, cases)
        result.to_parquet(directory / "predictions.parquet")
        cases.to_csv(directory / "events.csv", index=False)
        paired_mae(directory)
    pd.DataFrame([{"train_n": len(eligible_train), "test_n": len(eligible_test),
                   "last_training_delivery": eligible_train.max(), "first_test": eligible_test.min(),
                   "last_test": eligible_test.max(), "whole_episodes": episodes.event_start.nunique()}]).to_csv(
        output / "coverage.csv", index=False)


def capture_inputs(sources, hubs, output):
    output.mkdir(parents=True, exist_ok=True)
    hub, frames, core, paths = prepare(sources, hubs)
    hub.to_parquet(output / "north_and_peers.parquet")
    for delay, frame in frames.items():
        frame.to_parquet(output / f"inputs_{delay}min.parquet")
    (output / "core.json").write_text(json.dumps(core))
    fingerprints = []
    for path in paths:
        with path.open("rb") as stream:
            fingerprints.append({"name": path.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    pd.DataFrame(fingerprints).to_csv(output / "archive_inputs.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-from", type=Path)
    mode.add_argument("--frozen", type=Path)
    parser.add_argument("--hub-sources", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare_from and args.hub_sources:
        capture_inputs(args.prepare_from, args.hub_sources, args.cache)
    elif args.frozen and args.output:
        run(args.cache, args.frozen, args.output)
    else:
        parser.error("Provide --hub-sources when preparing or --output when evaluating")
