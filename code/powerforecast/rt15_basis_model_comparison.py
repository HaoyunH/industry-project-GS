"""Compare statistical and sequence models on the matched 2026 archive replay."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler
from statsmodels.tsa.arima.model import ARIMA

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, make_panel
from .rt15_experiment import score
from .rt15_sequence_research import sequences, fit_neural
from .rt15_system_archive import PRICE, PHYSICAL
from .rt15_system_basis import CUTOFF, design, fit
from .rt_dispatch import QUARTER, TZ

HISTORY = 8


def two_steps(prices, moving_average, path, *, cutoff=CUTOFF):
    """Apply frozen ARMA parameters and read the state two intervals earlier."""
    order = (1, 0, int(moving_average))
    training = prices.loc[prices.index+2*QUARTER <= cutoff]
    fit_result = ARIMA(training, order=order).fit()
    if not fit_result.mle_retvals["converged"]:
        raise ValueError(f"{order} fit did not converge")
    pars = fit_result.params
    mean = pars["const"]
    phi = pars["ar.L1"]
    data = ARIMA(prices, order=order).filter(pars)
    level = mean + phi**2*(prices.shift(2)-mean)
    if moving_average:
        level += phi * pars["ma.L1"] * data.resid.shift(2)
    joblib.dump({"order": order, "parameters": pars.to_dict(), "training_count": int(training.notna().sum()),
                 "last_training_delivery": str(training.index.max())}, path, compress=3)
    return level


def network(kind, histories, train, test, target, anchor, columns, scale, path):
    change = (train[target]-train[anchor]).to_numpy()
    points, bundle = fit_neural(kind, histories[0], change, histories[1], epochs=20, batch_size=256)
    torch.save(bundle | {
        "kind": kind, "sequence_fields": columns, "sequence_length": HISTORY, "target": target,
        "anchor": anchor, "input_center": scale.center_, "input_scale": scale.scale_, "epochs": 20,
        "last_training_delivery": str(train.index.max()),
    }, path)
    return test[anchor].to_numpy()+points


def paired_scores(windows, delay):
    records = []
    for phase, frame in windows.items():
        delta = (frame.two_part_lstm-frame.actual).abs()-(frame.two_part_lightgbm-frame.actual).abs()
        dates = (frame.event_start if "event_start" in frame
                 else frame.index.to_series()).dt.tz_convert(TZ).dt.date
        blocks = delta.groupby(dates).agg(["sum", "size"])
        positions = np.random.default_rng(17).integers(0, len(blocks), size=(10_000, len(blocks)))
        draws = blocks["sum"].to_numpy()[positions].sum(axis=1) / blocks["size"].to_numpy()[positions].sum(axis=1)
        low, high = np.quantile(draws, [.025, .975])
        records.append({"lag_assumption_minutes": delay, "phase": phase, "n": len(frame),
                        "n_days": len(blocks), "lstm_minus_tree_mae": delta.mean(),
                        "bootstrap_95_low": low, "bootstrap_95_high": high})
    return records


def compare(path, hubs, system_prices, da, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    model_dir = output / "models"
    model_dir.mkdir(exist_ok=True)
    archive = pd.read_parquet(hubs)
    complete_prices = archive.HB_NORTH.asfreq(QUARTER)
    price = complete_prices.rename("price").rename_axis("delivery_start_utc").reset_index()
    base = price_design(price, 2)
    base["day_ahead"] = day_ahead(da).reindex(base.index.floor("h")).to_numpy()
    base["day_ahead_gap"] = base.day_ahead-base.lag_2
    base, price_features, geography = make_panel(base, archive)
    system = pd.read_parquet(system_prices).realized_system_component
    reports = pd.read_parquet(path)
    stat = {
        "ar_1_price": two_steps(complete_prices, False, model_dir/"ar_1_price.joblib.gz"),
        "arma_1_1_price": two_steps(complete_prices, True, model_dir/"arma_1_1_price.joblib.gz"),
        "arma_1_1_basis": two_steps(complete_prices-system, True, model_dir/"arma_1_1_basis.joblib.gz"),
    }
    static_fields = price_features+geography+PRICE+PHYSICAL
    decomposed_fields = ["last_system_price", "older_system_price", "older_north_basis"]
    sequence_fields = [
        "lag_2", "day_ahead_gap", "peer_lag_2", "basis_lag_2", "last_system_price",
        "system_lambda_change", "older_north_basis", "energy_adder", "supply_limit_change_mw",
        "down_limit_mw", "minute_of_day", "weekday",
    ]
    events = event_cohorts(base.actual)
    events = events.loc[events.event_start.ge(CUTOFF)]
    metrics, samples, comparisons = [], [], []
    for delay in (1, 5):
        x = design(base, reports, system, delay)
        array, complete = sequences(x, sequence_fields, width=HISTORY)
        finite = x[static_fields+decomposed_fields+["target_system", "target_basis"]].notna().all(axis=1)
        valid = complete & finite
        train_rows = valid & (x.index+2*QUARTER <= CUTOFF)
        test_rows = valid & (x.index >= CUTOFF)
        train, test = x.loc[train_rows], x.loc[test_rows].copy()

        actual_train = array[train_rows]
        scale = RobustScaler(unit_variance=True).fit(actual_train.reshape(-1, len(sequence_fields)))

        def transform(history):
            reformatted = scale.transform(history.reshape(-1, len(sequence_fields))).reshape(history.shape)
            return np.arcsinh(reformatted)

        histories = transform(actual_train), transform(array[test_rows])
        prefix = model_dir / f"lag{delay}"
        outputs = {"older_settlement": test.lag_2,
                   "ar_1_price": stat["ar_1_price"].reindex(test.index),
                   "arma_1_1_price": stat["arma_1_1_price"].reindex(test.index),
                   "system_plus_arma_basis": test.last_system_price+stat["arma_1_1_basis"].reindex(test.index)}
        outputs["direct_lightgbm"] = fit(train, test, static_fields, "actual", "lag_2",
                                         prefix.with_name(prefix.name+"_direct.joblib.gz"))
        components = []
        for target, anchor in (("target_system", "last_system_price"), ("target_basis", "older_north_basis")):
            components.append(fit(train, test, static_fields+decomposed_fields, target, anchor,
                                  prefix.with_name(prefix.name+f"_{target}.joblib.gz")))
        outputs["two_part_lightgbm"] = sum(components)
        for kind in ("ann", "rnn", "lstm"):
            outputs[f"{kind}_direct"] = network(kind, histories, train, test, "actual", "lag_2",
                                                sequence_fields, scale,
                                                prefix.with_name(prefix.name+f"_{kind}_direct.pt"))
        split_lstm = [
            network("lstm", histories, train, test, target, anchor, sequence_fields, scale,
                    prefix.with_name(prefix.name+f"_lstm_{target}.pt"))
            for target, anchor in (("target_system", "last_system_price"), ("target_basis", "older_north_basis"))
        ]
        outputs["two_part_lstm"] = sum(split_lstm)
        predictions = test[["actual", "target_system", "target_basis"]].assign(
            lightgbm_system=components[0], lightgbm_basis=components[1],
            lstm_system=split_lstm[0], lstm_basis=split_lstm[1], **outputs)
        if predictions.isna().any().any():
            raise ValueError("Model predictions have different coverage")
        episodes = events.merge(predictions.reset_index(names="quarter"), on="quarter", validate="many_to_one")
        windows = {"all": predictions, "over_200": predictions.loc[predictions.actual.gt(200)]}
        windows.update({phase: frame for phase, frame in episodes.groupby("phase")})
        for phase, window in windows.items():
            for label in outputs:
                metrics.append({"lag_assumption_minutes": delay, "phase": phase, "model": label,
                                "tree_and_neural_train_n": len(train),
                                **score(window.actual.to_numpy(), window[label].to_numpy())})
        comparisons.extend(paired_scores(windows, delay))
        predictions.to_parquet(output / f"lag{delay}_predictions.parquet")
        episodes.to_csv(output / f"lag{delay}_events.csv", index=False)
        samples.append({"lag_assumption_minutes": delay, "train_n": len(train), "test_n": len(test),
                        "train_last": train.index.max(), "test_first": test.index.min(),
                        "test_last": test.index.max(), "episodes": episodes.event_start.nunique()})
        print(delay, len(train), len(test), flush=True)
    pd.DataFrame(samples).to_csv(output / "sample.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "paired_mae.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("system-runs", "hubs", "system-prices", "day-ahead", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    compare(args.system_runs, args.hubs, args.system_prices, args.day_ahead, args.output)
