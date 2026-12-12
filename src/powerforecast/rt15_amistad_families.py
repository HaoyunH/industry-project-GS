"""Compare Amistad model families with and without a pre-publication settlement proxy."""

import argparse
from pathlib import Path

import joblib
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
import torch

from .rt15_amistad import NODE, design, load_inputs
from .rt15_amistad_previous import TRAIN_CUTOFF, prior_rows
from .rt15_curve_results import closed_episodes
from .paper_rt15_reserve_tail import complete_events
from .rt15_experiment import score
from .rt15_geography_shadow import sha
from .rt15_prior_quarter import combine_sced_adders
from .rt15_sequence_research import fit_neural
from .rt_dispatch import QUARTER

LAGS = [f"lag_{lag}" for lag in range(2, 18)]
FEATURES = ["local_dispatch", "local_change", "sin_hour", "cos_hour", *LAGS]


def add_history(frame, labels):
    for hours in range(2, 18):
        history = labels.reindex(frame.index-hours*QUARTER)
        visible = history.label_posted.reset_index(drop=True).le(frame.cutoff.reset_index(drop=True))
        frame[f"lag_{hours}"] = history[NODE].where(visible.to_numpy()).to_numpy()
    return frame


def autoregression(train, test, labels, order):
    # Fit only to pre-split releases, then re-filter each row from released prices.
    approved = labels.loc[labels.label_posted.le(TRAIN_CUTOFF) & (labels.index <= train.index.max())]
    fitted = ARIMA(approved[NODE].asfreq(QUARTER), order=order).fit()
    predictions = []
    for row in test.itertuples():
        history = labels.loc[labels.label_posted.le(row.cutoff) & (labels.index < row.Index)]
        filtered = fitted.apply(history[NODE].asfreq(QUARTER), refit=False)
        steps = int((row.Index-history.index[-1])/QUARTER)
        predictions.append(filtered.forecast(steps).iloc[-1])
    return predictions, fitted


def train_models(train, test, labels, output):
    points = test.copy()
    for name, order in (("ar1", (1, 0, 0)), ("arma11", (1, 0, 1))):
        points[name], fitted = autoregression(train, test, labels, order)
        fitted.save(output/f"{name}.pkl")
    residual = train.actual-train.local_dispatch
    for group, fields in (("older_prices", FEATURES), ("plus_proxy", [*FEATURES, "proxy_gap"])):
        for name, model in (
            ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=25.))),
            ("bagged_60", RandomForestRegressor(n_estimators=60, max_leaf_nodes=51, min_samples_leaf=6,
                                                 max_features=1., n_jobs=1, random_state=17)),
            ("lightgbm", LGBMRegressor(n_estimators=50, num_leaves=7, min_child_samples=15, n_jobs=1,
                                      verbosity=-1, random_state=17)),
        ):
            model.fit(train[fields], residual)
            key = f"{name}_{group}"
            points[key] = test.local_dispatch+model.predict(test[fields])
            joblib.dump({"model": model, "features": fields, "anchor": "local_dispatch"}, output/f"{key}.joblib.gz",
                        compress=3)
        static = [field for field in fields if field not in LAGS]
        scaler = StandardScaler().fit(train[static])
        level = train[LAGS].to_numpy()
        center, scale = float(np.median(level)), max(float(np.std(level)), 1.)

        def tensors(frame):
            sequence = (frame[LAGS[::-1]].to_numpy()-center)/scale
            companions = np.repeat(scaler.transform(frame[static])[:, None, :], len(LAGS), axis=1)
            return np.concatenate([sequence[:, :, None], companions], axis=2)

        x_train, x_test = tensors(train), tensors(test)
        for family in ("ann", "rnn", "lstm"):
            key = f"{family}_{group}"
            change, weights = fit_neural(family, x_train, residual.to_numpy(), x_test, epochs=16)
            points[key] = test.local_dispatch+change
            torch.save(weights | {"kind": family, "static": static, "lags": list(reversed(LAGS)),
                                  "sequence_center": center, "sequence_scale": scale,
                                  "static_mean": scaler.mean_, "static_scale": scaler.scale_}, output/f"{key}.pt")
    return points


def prepare_inputs(market, settlement, adders):
    labels, dispatch, outlook = load_inputs(market, settlement)
    ledger = pd.concat([pd.read_csv(path, parse_dates=["run", "adder_posted"], dtype={"adder_doc": str})
                        for path in adders], ignore_index=True)
    if ledger.groupby("run")[["adder", "adder_posted", "adder_sha256"]].nunique().gt(1).any().any():
        raise ValueError("Original adder ledgers disagree on a dispatch run")
    ledger = ledger.drop_duplicates("run")
    for path, digest in ledger[["raw_path", "adder_sha256"]].itertuples(index=False):
        if sha(Path(path).read_bytes()) != digest:
            raise ValueError("Original adder checksum mismatch")
    market_dispatch = dispatch.drop_duplicates("run").rename(columns={NODE: "lmp"})
    adjusted = combine_sced_adders(market_dispatch.dropna(subset=["lmp"]), ledger)
    return labels, dispatch, outlook, adjusted


def build_panel(labels, dispatch, outlook, adjusted, buffer):
    target = labels.loc["2026-11-10T06:30Z":"2026-11-16T19:30Z"]
    panel = add_history(design(target, dispatch, outlook, buffer), labels).assign(buffer=buffer)
    prior_labels = labels.rename(columns={NODE: "price", "label_posted": "published_at_utc",
                                         "label_doc": "document_id", "label_hash": "sha256"})
    panel = prior_rows(panel.reset_index(), adjusted, prior_labels).set_index("issue_at_utc").sort_index()
    return panel.assign(proxy_gap=panel.previous_proxy-panel.local_dispatch)


def run(market, settlement, adders, output):
    torch.set_num_threads(1)
    labels, dispatch, outlook, adjusted = prepare_inputs(market, settlement, adders)
    phases = closed_episodes(labels[NODE])
    panels, metrics, coverage = [], [], []
    for buffer in (0, 5):
        panel = build_panel(labels, dispatch, outlook, adjusted, buffer)
        matched = panel.dropna(subset=[*FEATURES, "proxy_gap"])
        train = matched.loc[(matched.index < TRAIN_CUTOFF) & matched.actual_posted.le(TRAIN_CUTOFF)]
        test = matched.loc[matched.index >= TRAIN_CUTOFF]
        folder = output/f"buffer_{buffer}"
        folder.mkdir(parents=True, exist_ok=True)
        estimates = train_models(train, test, labels, folder)
        estimates["half_proxy_half_dispatch"] = estimates.local_dispatch+.5*estimates.proxy_gap
        learned = estimates.columns.difference(test.columns)
        series = ["local_dispatch", "local_settlement", "previous_proxy", *learned]
        events = complete_events(phases, test.index)
        event_rows = [stamp for onset, points in events.groupby("event_start")
                      for stamp in pd.date_range(onset, points.quarter.max(), freq=QUARTER)]
        drops = estimates.actual-labels[NODE].reindex(estimates.index-QUARTER).to_numpy()
        groups = {"all": estimates, "above_200": estimates.loc[estimates.actual.gt(200)],
                  "whole_events": estimates.loc[event_rows], "large_drop": estimates.loc[drops.le(-100)],
                  **{key: estimates.loc[points.quarter] for key, points in events.groupby("phase")}}
        metrics.extend({"buffer": buffer, "cohort": name, "model": model,
                        **score(group.actual.to_numpy(), group[model].to_numpy())}
                       for name, group in groups.items() if not group.empty for model in series)
        panels.append(estimates.assign(buffer=buffer).reset_index())
        coverage.append({"buffer": buffer, "training_quarters": len(train), "training_high": int(train.actual.gt(200).sum()),
                         "matched_test": len(test), "last_training_release": train.actual_posted.max(),
                         "test_high": int(test.actual.gt(200).sum()), "whole_events": events.event_start.nunique()})
        print(f"{buffer} minute buffer, fit {len(train)}, test {len(test)}", flush=True)
    pd.concat(panels).to_parquet(output/"matched_predictions.parquet", index=False)
    pd.DataFrame(metrics).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("market", "settlement", "adders"):
        parser.add_argument("--"+flag, nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(**vars(parser.parse_args()))
