"""Measure sensitivity to interpolation and five-minute timing in the public LMP proxy."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15 import price_design
from .paper_rt15_nodal_proxy import BOUNDARY, NODES, load_year
from .rt15_experiment import score
from .rt15_system_basis import fit
from .rt_dispatch import FIVE, QUARTER


def noncent(values):
    scaled = values * 100
    return scaled.sub(scaled.round()).abs().gt(1e-6)


def make_panel(raw):
    flagged = noncent(raw)
    quarter = raw[NODES[0]].resample(QUARTER).agg(["mean", "count"])
    quarter = quarter["mean"].where(quarter["count"].eq(3))
    quarter_flag = flagged.any(axis=1).resample(QUARTER).max()
    long = quarter.rename("price").rename_axis("delivery_start_utc").reset_index()
    panel = price_design(long, 2)
    lags = [name for name in panel if name.startswith("lag_")]
    used_quarter = [quarter_flag.reindex(panel.index-int(name.removeprefix("lag_"))*QUARTER).to_numpy()
                    for name in lags]
    skip = quarter_flag.reindex(panel.index).to_numpy() | np.stack(used_quarter).any(axis=0)
    marker = flagged.any(axis=1)
    for delay in (1, 2, 3):
        earlier = panel.index-delay*FIVE
        panel[f"tick_{delay}"] = raw[NODES[0]].reindex(earlier).to_numpy()
        skip |= marker.reindex(earlier, fill_value=True).to_numpy()
    panel["flagged_in_target_or_inputs"] = skip
    panel = panel.dropna(subset=["tick_1", "tick_2", "tick_3"])
    return panel, flagged


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.concat([load_year(source / f"ercot-lmp-rt-{year}.gz") for year in (2014, 2015)], verify_integrity=True)
    panel, flags = make_panel(raw)
    counts = flags.groupby(flags.index.tz_convert("America/Chicago").year).sum()
    counts["across_nodes"] = flags.any(axis=1).groupby(flags.index.tz_convert("America/Chicago").year).sum()
    counts.to_csv(output/"raw_subcent_counts.csv", index_label="operating_year")
    observed = raw.loc[flags.any(axis=1)].join(flags.add_suffix("_subcent"))
    observed.to_csv(output/"flagged_raw_prices.csv", index_label="utc_time")
    train = panel.loc[panel.index+2*QUARTER <= BOUNDARY]
    original = panel.loc[panel.index >= BOUNDARY].copy()
    clean = original.loc[~original.flagged_in_target_or_inputs]
    fields = [name for name in train if name.startswith("lag_")] + ["minute_of_day", "weekday", "month"]
    names = ["older_quarter", "carry_nominal_5min", "carry_nominal_10min"]
    original[names] = original[["lag_2", "tick_1", "tick_2"]]
    sample = []
    for issue_buffer in (1, 2):
        anchor, previous = f"tick_{issue_buffer}", f"tick_{issue_buffer+1}"
        for label, fit_rows in (("all_fit", train), ("screened_fit", train.loc[~train.flagged_in_target_or_inputs])):
            name = f"tree_{5*issue_buffer}min_{label}"
            names.append(name)
            original[name] = fit(fit_rows, original, fields+[anchor, previous], "actual", anchor,
                                 output/f"{name}.joblib.gz")
            sample.append({"model": name, "fit_quarters": len(fit_rows)})
    clean = original.loc[clean.index]
    results = [{"sample": label, "model": name, **score(frame.actual, frame[name])}
               for label, frame in (("all_2015", original), ("no_subcent_markers", clean))
               for name in names]
    pd.DataFrame(results).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(sample).to_csv(output/"fit_coverage.csv", index=False)
    original[["actual", "flagged_in_target_or_inputs", *names]].to_parquet(output/"predictions.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
