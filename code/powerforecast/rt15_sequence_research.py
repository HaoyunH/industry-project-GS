"""Chronological price and sequence challengers for published North Hub quarter-hours."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA

from .rt15_experiment import score
from .rt15_frozen_replay import reversal_candidate, revisions
from .rt15_production import CORE, PHYSICAL, design, timing
from .rt_dispatch import QUARTER

STRESS = ["hub_spread", "north_minus_others", "mcpc_ECRS", "mcpc_REGUP", "mcpc_RRS",
          "mcpc_NSPIN", "mcpc_REGDN", "RTRDPA", "RTOLHSL", "RTOLLSL", "RTDNCLR", "RTDERS"]
FEATURE_GROUPS = {"price": CORE, "physical": CORE + PHYSICAL,
                  "all": CORE + PHYSICAL + STRESS}
WINDOW = 8
TZ = "America/Chicago"
EVENT_START = pd.Timestamp("2026-11-11", tz=TZ).tz_convert("UTC")
QUIET_START = pd.Timestamp("2026-11-12", tz=TZ).tz_convert("UTC")


def sequences(frame, columns, width=WINDOW):
    """Build histories on exact timestamps, dropping windows with a missing quarter."""
    ends = frame.index
    if not ends.is_unique or not ends.is_monotonic_increasing:
        raise ValueError("Sequence frame requires unique, ordered issue times")
    arrays = [frame[columns].reindex(ends - offset * QUARTER).to_numpy()
              for offset in reversed(range(width))]
    cube = np.stack(arrays, axis=1)
    return cube, np.isfinite(cube).all(axis=(1, 2))


class Network(nn.Module):
    def __init__(self, kind, width, history):
        super().__init__()
        if kind == "ann":
            self.encode = nn.Sequential(nn.Flatten(), nn.Linear(width * history, 24), nn.Tanh())
        elif kind == "rnn":
            self.encode = nn.RNN(width, 16, batch_first=True)
        elif kind == "lstm":
            self.encode = nn.LSTM(width, 16, batch_first=True)
        else:
            raise ValueError(kind)
        self.kind = kind
        self.readout = nn.Linear(24 if kind == "ann" else 16, 1)

    def forward(self, x):
        state = self.encode(x)
        if self.kind != "ann":
            state = state[0][:, -1]
        return self.readout(state).squeeze(-1)


def fit_neural(kind, x, y, test, *, epochs=24, batch_size=32):
    torch.manual_seed(17)
    network = Network(kind, x.shape[2], x.shape[1])
    center = np.median(y)
    scale = max(float(np.quantile(np.abs(y - center), .75)), 1.)
    target = torch.tensor((y - center) / scale, dtype=torch.float32)
    predictors = torch.tensor(x, dtype=torch.float32)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.005, weight_decay=.01)
    order = torch.Generator().manual_seed(17)
    for _ in range(epochs):
        for batch in torch.randperm(len(y), generator=order).split(batch_size):
            optimizer.zero_grad()
            loss = nn.functional.l1_loss(network(predictors[batch]), target[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.)
            optimizer.step()
    network.eval()
    with torch.inference_mode():
        prediction = network(torch.tensor(test, dtype=torch.float32)).numpy() * scale + center
    return prediction, {"weights": network.state_dict(), "target_center": center, "target_scale": scale}


def arma_forecast(frame, train, test):
    # Re-estimate no coefficients while scoring. A new residual can update
    # the filter only when the ERCOT settlement producing it is published.
    residual = frame.actual - frame.sced_last
    issue = pd.DatetimeIndex(frame.issue_at_utc)
    published = pd.DatetimeIndex(frame.actual_published_at)
    if not published.is_monotonic_increasing or (published < issue + QUARTER).any():
        raise ValueError("ARMA replay requires temporally ordered settlement releases")
    fit_indices = np.flatnonzero(train)
    last = fit_indices[-1]
    grid = pd.date_range(issue[fit_indices[0]], issue[last], freq=QUARTER)
    y = pd.Series(residual.to_numpy()[train], index=issue[train]).reindex(grid)
    model = ARIMA(y.to_numpy(), order=(1, 0, 1)).fit()
    initial = model
    result = []
    for i in np.flatnonzero(test):
        ready = published.searchsorted(issue[i], side="right") - 1
        if ready > last:
            times = pd.date_range(issue[last] + QUARTER, issue[ready], freq=QUARTER)
            path = pd.Series(residual.iloc[last+1:ready+1].to_numpy(), index=issue[last+1:ready+1])
            model = model.extend(path.reindex(times).to_numpy())
            last = ready
        step = int((issue[i] - issue[last]) / QUARTER)
        result.append(model.forecast(steps=step)[-1])
    return np.asarray(result), initial


def event_phases(frame):
    """Choose timestamps for scoring only. These labels are never predictors."""
    day = frame.loc[frame.issue_at_utc.ge(EVENT_START) & frame.issue_at_utc.lt(QUIET_START)]
    above = day.loc[day.actual.gt(200)]
    if above.empty:
        return {}
    first = above.issue_at_utc.min()
    peak = day.loc[day.actual.idxmax(), "issue_at_utc"]
    return {"onset": frame.issue_at_utc.eq(first),
            "rise": frame.issue_at_utc.gt(first) & frame.issue_at_utc.lt(peak)
                    & frame.actual.gt(200),
            "peak": frame.issue_at_utc.eq(peak),
            "reversal_three_quarters": frame.issue_at_utc.gt(peak)
                    & frame.issue_at_utc.le(peak + 3 * QUARTER)}


def run(quarter, physical, output, rtd_path=None, actuals_path=None):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    frame = pd.read_parquet(quarter).merge(pd.read_parquet(physical), on="issue_at_utc",
                                           validate="one_to_one").sort_values("issue_at_utc")
    timing(frame)
    for source in ("capacity", "hubs"):
        if not frame[f"{source}_published_at_utc"].le(frame.issue_at_utc).all():
            raise ValueError(f"Unavailable {source} report in replay")
    x = design(frame).join(frame[STRESS])
    groups = FEATURE_GROUPS.copy()
    if rtd_path is not None:
        vintage = revisions(frame.issue_at_utc, pd.read_parquet(rtd_path))
        frame = frame.merge(vintage, on="issue_at_utc", how="left", validate="one_to_one")
        available = frame.rtd_latest_posted.notna()
        if not (frame.loc[available, "rtd_latest_posted"].eq(frame.loc[available, "rtd_published"])
                & frame.loc[available, "rtd_earlier_posted"].lt(frame.loc[available, "rtd_latest_posted"])
                & frame.loc[available, "rtd_latest_posted"].le(frame.loc[available, "issue_at_utc"])).all():
            raise ValueError("Revision must compare two pre-issue vintages against the original forecast")
        x = x.reset_index(drop=True)
        x["rtd_update"] = frame.rtd_update.fillna(0)
        x["rtd_update_available"] = available.astype(float)
        groups.update({name + "_with_revisions": columns + ["rtd_update", "rtd_update_available"]
                       for name, columns in FEATURE_GROUPS.items()})
        frame[["issue_at_utc", "rtd_earlier_posted", "rtd_latest_posted",
               "rtd_earlier_mean", "rtd_latest_mean", "rtd_update"]].to_csv(
                   output / "revision_audit.csv", index=False)
    if actuals_path is not None:
        readings = pd.read_parquet(actuals_path)
        frame = frame.merge(readings, on="issue_at_utc", how="left", validate="one_to_one")
        x = x.reset_index(drop=True)
        actuals = []
        for name in ("actual_load", "actual_wind"):
            posted = frame[f"{name}_posted"]
            end = frame[f"{name}_end"]
            available = posted.notna()
            if (posted[available].gt(frame.issue_at_utc[available]) |
                    end[available].gt(posted[available])).any():
                raise ValueError(f"{name} was not publicly available at issue")
            for field in ("gw", "change_gw"):
                col = f"{name}_{field}"
                x[col] = frame[col].fillna(0.)
                x[col + "_available"] = frame[col].notna().astype(float)
                actuals.extend([col, col + "_available"])
        groups["all_with_actuals"] = FEATURE_GROUPS["all"] + actuals
    x.index = pd.DatetimeIndex(frame.issue_at_utc)
    cube, admitted = sequences(x, list(x))
    y = (frame.actual - frame.sced_last).to_numpy()
    actual = frame.actual.to_numpy()
    anchor = frame.sced_last.to_numpy()
    rows, forecasts, phase_scores = [], [], []
    phases = event_phases(frame)
    for split, start, stop in [("spike_day", EVENT_START, QUIET_START),
                               ("quiet", QUIET_START, frame.issue_at_utc.max() + QUARTER)]:
        train = admitted & frame.issue_at_utc.lt(start).to_numpy() & frame.actual_published_at.le(start).to_numpy()
        test = admitted & frame.issue_at_utc.ge(start).to_numpy() & frame.issue_at_utc.lt(stop).to_numpy()
        training_cutoff = str(frame.actual_published_at.loc[train].max())
        folder = output / split
        folder.mkdir(exist_ok=True)
        points = {"sced_latest": anchor[test], "rtd_ercot": frame.rtd_mean.to_numpy()[test],
                  "prior_stress_rule": frame.stress_guided_rtd_with_ramp.to_numpy()[test],
                  "last_settlement": frame.last_settlement.to_numpy()[test]}
        if rtd_path is not None:
            rule_input = frame.rename(columns={"stress_guided_rtd_with_ramp": "prior_stress_rule"})
            points["exploratory_revision_rule"] = reversal_candidate(rule_input).to_numpy()[test]
        # Fitted AR with one lag of the already published five-minute quote.
        ar = Ridge(alpha=1.).fit(anchor[train, None], actual[train])
        points["ar1_sced"] = ar.predict(anchor[test, None])
        joblib.dump(ar, folder / "ar1_sced.joblib.gz", compress=3)
        residual_arma, arma = arma_forecast(frame, train, test)
        points["arma11_sced_residual"] = anchor[test] + residual_arma
        arma.save(folder / "arma11_sced_residual.pkl")
        for group, columns in groups.items():
            ix = [x.columns.get_loc(name) for name in columns]
            history = cube[:, :, ix]
            scaler = StandardScaler().fit(history[train].reshape(-1, len(ix)))
            scaled = scaler.transform(history.reshape(-1, len(ix))).reshape(history.shape)
            estimators = {
                "ridge": Ridge(alpha=20.),
                "median_linear": QuantileRegressor(quantile=.5, alpha=.05, solver="highs"),
                "bagged": RandomForestRegressor(n_estimators=60, min_samples_leaf=6, random_state=17, n_jobs=1),
                "lightgbm": LGBMRegressor(n_estimators=75, max_depth=3, num_leaves=7,
                                          min_child_samples=12, learning_rate=.05,
                                          objective="quantile", alpha=.5, verbosity=-1, n_jobs=1),
            }
            for name, model in estimators.items():
                model.fit(scaled[train, -1], y[train])
                points[f"{name}_{group}"] = anchor[test] + model.predict(scaled[test, -1])
                joblib.dump({"estimator": model, "scaler": scaler, "features": columns,
                             "training_max_publication": training_cutoff},
                            folder / f"{name}_{group}.joblib.gz", compress=3)
            for kind in ("ann", "rnn", "lstm"):
                outputs, state = fit_neural(kind, scaled[train], y[train], scaled[test])
                points[f"{kind}_{group}"] = anchor[test] + outputs
                torch.save(state | {"center": scaler.mean_, "scale": scaler.scale_, "history": WINDOW,
                                    "features": columns, "training_max_publication": training_cutoff},
                           folder / f"{kind}_{group}.pt")
        for name, pred in points.items():
            rows.append({"split": split, "model": name, "train_n": int(train.sum()),
                         **score(actual[test], pred)})
            if split == "spike_day":
                for phase, mask in phases.items():
                    selected = mask.to_numpy()[test]
                    if selected.any():
                        phase_scores.append({"phase": phase, "model": name,
                                             **score(actual[test][selected], pred[selected])})
        forecasts.append(pd.DataFrame(points).assign(
            split=split, issue_at_utc=frame.issue_at_utc.loc[test].to_numpy(), actual=actual[test]))
    result = pd.DataFrame(rows)
    result.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(phase_scores).to_csv(output / "event_phase_metrics.csv", index=False)
    pd.concat(forecasts).to_csv(output / "predictions.csv", index=False)
    diagnostics = frame.assign(stress_error=frame.stress_guided_rtd_with_ramp - frame.actual)
    diagnostics["absolute_error"] = diagnostics.stress_error.abs()
    columns = ["issue_at_utc", "actual", "sced_last", "rtd_mean", "stress_guided_rtd_with_ramp",
               "stress_error", "absolute_error", "hub_spread", "SystemLambda", "mcpc_ECRS"]
    diagnostics.nlargest(30, "absolute_error")[columns].to_csv(output / "largest_misses.csv", index=False)
    print(result.sort_values("mae").groupby("split").head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("quarter", "physical", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rtd-path", type=Path)
    parser.add_argument("--actuals-path", type=Path)
    run(**vars(parser.parse_args()))
