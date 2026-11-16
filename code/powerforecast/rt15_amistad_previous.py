"""Compare Amistad's latest dispatch with an available proxy for the previous settlement."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.linear_model import Ridge

from .paper_rt15_node_identity import scan
from .rt15_amistad import NODE, read_clocked
from .rt15_amistad_intraquarter import carry
from .rt15_experiment import score
from .rt15_geography_shadow import sha
from .rt15_intraquarter_audit import observed_area
from .rt15_prior_quarter import combine_sced_adders
from .rt_dispatch import QUARTER

MODELS = ("local_dispatch", "local_settlement", "west_hub_split_moves", "previous_proxy",
          "half_proxy_half_dispatch", "previous_exact_diagnostic", "ridge_adjustment")
TRAIN_CUTOFF = pd.Timestamp("2026-11-16T05:00Z")


def prior_rows(data, dispatch, published):
    rows = []
    for row in data.itertuples(index=False):
        start = row.issue_at_utc-QUARTER
        observation = observed_area(start, row.cutoff, dispatch)
        if observation is None or start not in published.index:
            continue
        label = published.loc[start]
        estimate = carry(observation, (row.cutoff-start).total_seconds())
        if observation["last_dispatch_publication"] > row.cutoff or label.published_at_utc <= row.cutoff:
            raise ValueError("Prior-quarter diagnostic crossed the forecast cutoff")
        rows.append({"issue_at_utc": row.issue_at_utc, "buffer": row.buffer,
                     "previous_proxy": estimate, "previous_exact_diagnostic": label.price,
                     "previous_exact_posted": label.published_at_utc,
                     "previous_exact_doc": label.document_id, "previous_exact_hash": label.sha256,
                     **observation})
    return data.merge(pd.DataFrame(rows), on=["issue_at_utc", "buffer"], validate="one_to_one")


def run(panel, market, settlements, adders, output):
    data = pd.read_parquet(panel)
    dispatch = read_clocked(market, "sced").rename(columns={NODE: "lmp"})
    dispatch = dispatch.dropna(subset=["lmp"]).drop_duplicates("run").sort_values("run")
    originals = pd.read_csv(adders, parse_dates=["run", "adder_posted"], dtype={"adder_doc": str})
    for path, digest in originals[["raw_path", "adder_sha256"]].itertuples(index=False):
        if sha(Path(path).read_bytes()) != digest:
            raise ValueError("Original adder checksum mismatch")
    originals = combine_sced_adders(dispatch, originals)
    labels = pd.concat([scan(root)[0] for root in settlements], ignore_index=True)
    labels = labels.loc[labels.point.eq(NODE)].sort_values("published_at_utc")
    labels = labels.drop_duplicates("delivery_start_utc").set_index("delivery_start_utc")
    matched = prior_rows(data, originals, labels)
    matched["prior_release_lateness_seconds"] = (matched.previous_exact_posted-matched.issue_at_utc).dt.total_seconds()
    matched["fit_feature"] = matched.previous_proxy-matched.local_dispatch
    matched["half_proxy_half_dispatch"] = matched.local_dispatch+.5*matched.fit_feature
    forecasts, metrics, proxy_quality, fits = [], [], [], []
    for buffer, buffer_data in matched.groupby("buffer"):
        train = buffer_data.loc[buffer_data.issue_at_utc.lt(TRAIN_CUTOFF) & buffer_data.actual_posted.le(TRAIN_CUTOFF)]
        test = buffer_data.loc[buffer_data.issue_at_utc.ge(TRAIN_CUTOFF)].copy()
        model = Ridge(alpha=50_000.).fit(train[["fit_feature"]], train.actual-train.local_dispatch)
        test["ridge_adjustment"] = test.local_dispatch+model.predict(test[["fit_feature"]])
        forecasts.append(test)
        fits.append({"buffer": buffer, "train_quarters": len(train), "trained_before": TRAIN_CUTOFF,
                     "last_label_release": train.actual_posted.max(), "lag_gap_weight": model.coef_[0],
                     "intercept": model.intercept_})
        for window, frame in buffer_data.groupby("window"):
            abs_error = frame.previous_proxy.sub(frame.previous_exact_diagnostic).abs()
            proxy_quality.append({"window": window, "buffer": buffer, "quarters": len(frame),
                                  "prior_official_release_min_seconds": frame.prior_release_lateness_seconds.min(),
                                  "prior_official_release_median_seconds": frame.prior_release_lateness_seconds.median(),
                                  "reconstruction_mae": abs_error.mean(),
                                  "reconstruction_median_abs_error": abs_error.median()})
        groups = {"all": test, "above_200": test.loc[test.actual.gt(200)],
                  "large_drop": test.loc[test.realized_change.le(-100)]}
        event = test.loc[test.whole_event]
        expected = data.loc[data.buffer.eq(buffer) & data.window.eq("november_16") & data.whole_event]
        if len(event) == len(expected):
            groups["whole_event"] = event
        metrics.extend({"buffer": buffer, "cohort": group, "model": name,
                        **score(frame.actual.to_numpy(), frame[name].to_numpy())}
                       for group, frame in groups.items() if not frame.empty for name in MODELS)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(proxy_quality).to_csv(output/"proxy_quality.csv", index=False)
    pd.DataFrame(fits).to_csv(output/"fit_ledger.csv", index=False)
    matched.to_parquet(output/"audited_proxy.parquet", index=False)
    pd.concat(forecasts, ignore_index=True).to_parquet(output/"test_predictions.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("panel", "adders", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    for flag in ("market", "settlements"):
        parser.add_argument("--"+flag, required=True, nargs="+", type=Path)
    run(**vars(parser.parse_args()))
