"""Test combinations of Amistad's known preceding price and confirmed outlook moves."""

import argparse
from pathlib import Path

import pandas as pd

from .rt15_amistad_previous import TRAIN_CUTOFF
from .rt15_experiment import score

GRID = (0., .25, .5, .75, 1.)
MODELS = ("local_dispatch", "previous_proxy", "west_hub_split_moves", "half_proxy_half_dispatch",
          "switch_on_confirmed_move", "half_when_confirmed", "add_outlook_move_to_proxy", "calibrated_mix")


def fit_mix(train):
    if (train.actual_posted.gt(TRAIN_CUTOFF) | train.issue_at_utc.ge(TRAIN_CUTOFF)).any():
        raise ValueError("Late event label entered the fit")
    weights = {}
    for gate, group in train.groupby("outlook_active"):
        # Fit separately for quarters with and without a geographic adjustment.
        errors = {weight: (group.previous_proxy + weight*group.geography_gap - group.actual).abs().mean()
                  for weight in GRID}
        weights[gate] = min(GRID, key=lambda weight: (errors[weight], weight))
    return weights


def fixed_combinations(frame):
    return frame.assign(
        switch_on_confirmed_move=frame.west_hub_split_moves.where(frame.outlook_active, frame.previous_proxy),
        half_when_confirmed=frame.previous_proxy + (.5*frame.geography_gap).where(frame.outlook_active, 0.),
        add_outlook_move_to_proxy=frame.previous_proxy+frame.west_adjustment,
    )


def run(panel, output):
    source = pd.read_parquet(panel)
    deadlines = ["dispatch_posted", "last_dispatch_publication", "outlook_posted", "earlier_outlook_posted"]
    if any(source[key].gt(source.cutoff).any() for key in deadlines):
        raise ValueError("A forecast input was published after cutoff")
    source = source.assign(
        outlook_active=source.west_hub_shared_signal | source.west_hub_basis_signal,
        geography_gap=source.west_hub_split_moves-source.previous_proxy,
        west_adjustment=source.west_hub_split_moves-source.local_dispatch,
    )
    predictions, diagnostics, metrics, earlier_metrics = [], [], [], []
    for buffer, frame in source.groupby("buffer"):
        train = frame.loc[frame.issue_at_utc.lt(TRAIN_CUTOFF) & frame.actual_posted.le(TRAIN_CUTOFF)]
        test = frame.loc[frame.issue_at_utc.ge(TRAIN_CUTOFF)].copy()
        weights = fit_mix(train)
        earlier = fixed_combinations(train.loc[train.whole_event])
        if not earlier.empty:
            earlier_metrics.extend({"buffer": buffer, "model": model,
                                    **score(earlier.actual.to_numpy(), earlier[model].to_numpy())}
                                   for model in MODELS if model != "calibrated_mix")
        test = fixed_combinations(test).assign(
            calibrated_mix=test.previous_proxy+test.outlook_active.map(weights).fillna(0.)*test.geography_gap,
        )
        predictions.append(test)
        diagnostics.extend({"buffer": buffer, "outlook_active": state, "training_quarters": int(train.outlook_active.eq(state).sum()),
                            "test_quarters": int(test.outlook_active.eq(state).sum()),
                            "geography_weight": weights.get(state, 0.), "fit_cutoff": TRAIN_CUTOFF,
                            "last_training_release": train.actual_posted.max()} for state in (False, True))
        groups = {"all": test, "large_drop": test.loc[test.realized_change.le(-100)],
                  "confirmed_move": test.loc[test.outlook_active], "other_quarters": test.loc[~test.outlook_active]}
        complete = test.loc[test.whole_event]
        expected = frame.loc[frame.whole_event & frame.issue_at_utc.ge(TRAIN_CUTOFF)]
        if not complete.empty and len(complete) == len(expected):
            groups["whole_event"] = complete
        metrics.extend({"buffer": buffer, "cohort": cohort, "model": model,
                        **score(subset.actual.to_numpy(), subset[model].to_numpy())}
                       for cohort, subset in groups.items() if not subset.empty for model in MODELS)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions, ignore_index=True).to_parquet(output/"predictions.parquet", index=False)
    pd.DataFrame(diagnostics).to_csv(output/"fit_ledger.csv", index=False)
    pd.DataFrame(metrics).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(earlier_metrics).to_csv(output/"fixed_earlier_episode_diagnostic.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(**vars(parser.parse_args()))
