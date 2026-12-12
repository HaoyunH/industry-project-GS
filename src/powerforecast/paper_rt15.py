"""Partial reproduction of arXiv:1805.05431 on ERCOT's 2014–15 North Hub archive."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import torch
from torch import nn

from .rt15_data import INTERVAL
from .rt15_experiment import score

LAGS = tuple(range(16)) + (23, 47, 95, 119)


def price_design(prices, first_lag):
    indexed = prices.set_index("delivery_start_utc").sort_index().price
    index = indexed.index
    local = index.tz_convert("America/Chicago")
    frame = pd.DataFrame({f"lag_{lag}": indexed.reindex(index - lag * INTERVAL).to_numpy()
                          for lag in range(first_lag, first_lag + 16)}, index=index)
    for offset in LAGS[16:]:
        lag = first_lag + offset
        frame[f"lag_{lag}"] = indexed.reindex(index - lag * INTERVAL).to_numpy()
    frame["minute_of_day"] = local.hour * 60 + local.minute
    frame["weekday"] = local.dayofweek
    frame["month"] = local.month
    frame["actual"] = indexed
    return frame.dropna()


class PriceRNN(nn.Module):
    def __init__(self, sequence_width=1, static_width=3):
        super().__init__()
        self.recurrent = nn.RNN(sequence_width, 10, num_layers=3, batch_first=True)
        self.predictor = nn.Linear(10 + static_width, 1)

    def forward(self, history, calendar):
        state, _ = self.recurrent(history)
        return self.predictor(torch.cat([state[:, -1], calendar], dim=1)).squeeze(-1)


def recurrent(train, test, features, *, residual=False, epochs=14):
    torch.manual_seed(17)
    torch.set_num_threads(1)
    offset = float(train.actual.median())
    scale = max(float((train.actual - offset).abs().quantile(.75)), 1.)
    network = PriceRNN(static_width=len(features) - 16)
    optimizer = torch.optim.Adam(network.parameters(), lr=.004)

    def encode(frame):
        history = (frame[features[:16]].to_numpy()[:, ::-1] - offset) / scale
        calendar = frame[features[16:]].to_numpy()
        return (torch.tensor(np.arcsinh(history), dtype=torch.float32).unsqueeze(-1),
                torch.tensor(calendar, dtype=torch.float32))

    # Historical prices beyond the 16-step sequence get the same transformation.
    def prepare(frame):
        frame = frame.copy()
        for name in features[16:]:
            if name.startswith("lag_"):
                frame[name] = np.arcsinh((frame[name] - offset) / scale)
        return frame

    train_x = encode(prepare(train))
    test_x = encode(prepare(test))
    anchor = features[0]
    train_y = (train.actual - train[anchor] if residual else train.actual - offset) / scale
    y = torch.tensor(train_y.to_numpy(), dtype=torch.float32)
    order = torch.Generator().manual_seed(17)
    for _ in range(epochs):
        for idx in torch.randperm(len(train), generator=order).split(1024):
            optimizer.zero_grad()
            error = nn.functional.l1_loss(network(train_x[0][idx], train_x[1][idx]), y[idx])
            error.backward()
            optimizer.step()
    with torch.inference_mode():
        pred = network(*test_x).numpy() * scale + (test[anchor].to_numpy() if residual else offset)
    return pred, {"state_dict": network.state_dict(), "price_center": offset, "price_scale": scale,
                  "features": features, "residual": residual, "epochs": epochs}


def run(cache, output):
    output.mkdir(parents=True, exist_ok=True)
    prices = pd.concat([pd.read_parquet(cache / f"prices_{year}.parquet")
                        for year in (2014, 2015)], ignore_index=True)
    start = pd.Timestamp("2014-01-01", tz="America/Chicago").tz_convert("UTC")
    stop = pd.Timestamp("2016-01-01", tz="America/Chicago").tz_convert("UTC")
    expected = pd.date_range(start, stop, freq="15min", inclusive="left")
    if not pd.DatetimeIndex(prices.delivery_start_utc).equals(expected):
        missing = expected.difference(prices.delivery_start_utc)
        raise ValueError(f"Unexpected archive coverage: {len(missing)} missing quarters")
    metrics, evaluations = [], []
    for split, first_lag in [("random_close_assumed", 1), ("2015_close_assumed", 1),
                             ("2015_delayed_price", 2)]:
        frame = price_design(prices, first_lag)
        if split.startswith("random"):
            train, test = train_test_split(frame, test_size=.30, random_state=17)
            test = test.sort_index()
        else:
            boundary = pd.Timestamp("2015-01-01", tz="America/Chicago").tz_convert("UTC")
            train = frame.loc[frame.index < boundary]
            test = frame.loc[frame.index >= boundary]
        features = frame.columns.drop("actual").tolist()
        # Full-size bootstrap trees as described in the paper. Exact MATLAB
        # defaults, target node and original split are unavailable.
        forest = RandomForestRegressor(n_estimators=60, max_features=1., min_samples_leaf=1,
                                       bootstrap=True, oob_score=True, random_state=17, n_jobs=3)
        forest.fit(train[features], train.actual)
        oob = float(np.abs(train.actual - forest.oob_prediction_).mean())
        joblib.dump({"estimator": forest, "features": features},
                    output / f"{split}_bagged_60.joblib.gz", compress=3)
        normalizers = {"minute_of_day": 1440, "weekday": 7, "month": 12}
        rnn_train = train.assign(**{c: train[c] / d for c, d in normalizers.items()})
        rnn_test = test.assign(**{c: test[c] / d for c, d in normalizers.items()})
        rnn_pred, rnn = recurrent(rnn_train, rnn_test, features)
        rnn["calendar_divisors"] = normalizers
        torch.save(rnn, output / f"{split}_rnn.pt")
        models = {"bagged_60": forest.predict(test[features]), "three_layer_rnn": rnn_pred,
                  "last_price": test[features[0]].to_numpy()}
        for name, pred in models.items():
            metrics.append({"split": split, "model": name, "train_n": len(train),
                            "oob_mae": oob if name == "bagged_60" else None,
                            **score(test.actual.to_numpy(), pred)})
            evaluations.append(pd.DataFrame({"delivery_start_utc": test.index, "split": split,
                                              "model": name, "actual": test.actual.to_numpy(),
                                              "prediction": pred}))
        print(split, [(name, round(score(test.actual.to_numpy(), p)["mae"], 3))
                      for name, p in models.items()], flush=True)
        pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
        pd.concat(evaluations, ignore_index=True).to_parquet(output / "predictions.parquet", index=False)
    downloads = {str(year): {"docid": doc, "sha256": hashlib.sha256(
        (cache / f"RTMLZHBSPP_{year}.zip").read_bytes()).hexdigest()}
        for year, doc in [(2014, 468452453), (2015, 505283161)]}
    (output / "coverage.json").write_text(json.dumps({
        "archives": downloads, "settlement_point": "HB_NORTH", "quarters": len(prices),
        "mean": prices.price.mean(), "sample_sd": prices.price.std(), "maximum": prices.price.max(),
        "published_paper_summary": {"mean": 20.15, "sd": 59.22, "maximum": 5040.40},
        "past_input_lags": LAGS,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
