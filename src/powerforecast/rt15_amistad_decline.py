"""Test whether two Amistad outlooks support a lower prior-price forecast."""

import argparse
from pathlib import Path

import pandas as pd

from .rt15_amistad import NODE, read_clocked
from .rt15_experiment import score
from .rt_dispatch import FIVE

MODELS = ("previous_proxy", "local_dispatch", "west_hub_split_moves", "confirmed_lower_level",
          "confirmed_falling_shape", "confirmed_level_or_shape")


def add_curves(panel, outlooks):
    curves = outlooks.set_index(["doc_id", "ending"])
    for version, prefix in (("latest", "outlook"), ("earlier", "earlier_outlook")):
        document = panel[f"{prefix}_doc"]
        posted = panel[f"{prefix}_posted"]
        if (document.notna() & (posted.isna() | posted.gt(panel.cutoff))).any():
            raise ValueError("Original outlook missed its cutoff")
        for step in (1, 2, 3):
            keys = pd.MultiIndex.from_arrays([document, panel.issue_at_utc + step * FIVE])
            quotes = curves.reindex(keys)
            covered = document.notna()
            indexed_posted = pd.Series(quotes.published.array, index=panel.index)
            indexed_hash = pd.Series(quotes.sha256.array, index=panel.index)
            if (covered & (~indexed_posted.eq(posted) | ~indexed_hash.eq(panel[f"{prefix}_hash"]))).any():
                raise ValueError("Outlook keys do not match the source ledger")
            panel[f"{version}_{step}"] = quotes[NODE].to_numpy()
    return panel


def predict(panel):
    data = panel.copy()
    base = data.previous_proxy
    latest_mean = data[["latest_1", "latest_2", "latest_3"]].mean(axis=1, skipna=False)
    earlier_mean = data[["earlier_1", "earlier_2", "earlier_3"]].mean(axis=1, skipna=False)
    level = base.ge(200) & (base - latest_mean).ge(50) & (base - earlier_mean).ge(50)
    shape = (base.ge(200) & (data.latest_1 - data.latest_3).ge(50)
             & (data.earlier_1 - data.earlier_3).ge(50) & latest_mean.lt(base))
    data["level_alert"] = level
    data["shape_alert"] = shape
    data["confirmed_lower_level"] = latest_mean.where(level, base)
    data["confirmed_falling_shape"] = latest_mean.where(shape, base)
    data["confirmed_level_or_shape"] = latest_mean.where(level | shape, base)
    return data


def summarize(predictions):
    result = []
    for (window, buffer), frame in predictions.groupby(["window", "buffer"]):
        groups = {"all": frame, "whole_event": frame.loc[frame.whole_event],
                  "large_drop": frame.loc[frame.realized_change.le(-100)]}
        for cohort, sample in groups.items():
            if not sample.empty:
                for model in MODELS:
                    result.append({"window": window, "buffer": buffer, "cohort": cohort,
                                   "model": model, "level_alerts": int(sample.level_alert.sum()),
                                   "shape_alerts": int(sample.shape_alert.sum()),
                                   **score(sample.actual.to_numpy(), sample[model].to_numpy())})
    return pd.DataFrame(result)


def alert_counts(predictions):
    records = []
    for buffer, group in predictions.groupby("buffer"):
        observed = group.realized_change.le(-100)
        for rule in ("level_alert", "shape_alert"):
            triggered = group[rule]
            records.append({"buffer": buffer, "rule": rule,
                            "quarters": len(group), "large_drops": int(observed.sum()),
                            "detected": int((observed & triggered).sum()),
                            "missed": int((observed & ~triggered).sum()),
                            "false_alarms": int((~observed & triggered).sum())})
    return pd.DataFrame(records)


def run(panel, market, output):
    quarters = pd.read_parquet(panel)
    outlooks = read_clocked(market, "rtd")
    forecasts = predict(add_curves(quarters, outlooks))
    output.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(output / "predictions.parquet", index=False)
    summarize(forecasts).to_csv(output / "metrics.csv", index=False)
    summarize(forecasts.assign(window="pooled")).to_csv(output / "pooled_metrics.csv", index=False)
    alert_counts(forecasts).to_csv(output / "alert_counts.csv", index=False)
    cases = forecasts.loc[forecasts.realized_change.le(-100) | forecasts.level_alert | forecasts.shape_alert]
    cases[["window", "buffer", "issue_at_utc", "realized_change", "actual", "level_alert", "shape_alert",
           "outlook_doc", "earlier_outlook_doc", "outlook_posted", "earlier_outlook_posted",
           *MODELS]].to_csv(output / "alerts_and_drop_cases.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("panel", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--market", required=True, nargs="+", type=Path)
    run(**vars(parser.parse_args()))
