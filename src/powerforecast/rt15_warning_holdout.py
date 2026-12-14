"""Test whether recent Texas hazard bulletins add value to a 15-minute archive replay."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, make_panel, point_forecast
from .rt15_archive_reversals import BOUNDARY
from .rt15_experiment import score
from .rt_dispatch import QUARTER

HAZARDS = {
    "flood": ("FF", "FA", "FL", "CF"),
    "convective": ("SV", "TO"),
    "wind": ("HW", "WI", "TC", "HU", "TR"),
    "heat": ("HI", "EH"),
    "cold_ice": ("WC", "EC", "CW", "WS", "WW", "IS", "ZR", "FZ"),
}
FOOTPRINTS = {
    "north_central": ("FWD", "SHV", "EWX", "SJT"),
    "coast_south": ("HGX", "LCH", "CRP", "BRO"),
    "west_panhandle": ("ABQ", "AMA", "EPZ", "LUB", "MAF", "OUN"),
}


def bulletins(path):
    raw = pd.read_csv(path, usecols=["wfo", "utc_prodissue", "product_id", "phenomena",
                                    "significance"])
    raw = raw.drop_duplicates()
    raw["issued_utc"] = pd.to_datetime(raw.utc_prodissue, utc=True)
    identifier = pd.to_datetime(raw.product_id.str.split("-", n=1).str[0],
                                format="%Y%m%d%H%M", utc=True)
    inconsistent = raw.loc[identifier.ne(raw.issued_utc), "product_id"]
    # An inconsistent product cannot supply a verified timestamp even if another row agrees.
    return raw.loc[~raw.product_id.isin(inconsistent)], raw.loc[raw.product_id.isin(inconsistent)]


def warning_counts(issues, rows, lag):
    frame = pd.DataFrame(index=issues)
    for hazard, phenomena in HAZARDS.items():
        relevant = rows.loc[rows.phenomena.isin(phenomena)]
        for footprint, offices in {"texas": None, **FOOTPRINTS}.items():
            local = relevant if offices is None else relevant.loc[relevant.wfo.isin(offices)]
            admitted = pd.DatetimeIndex(local.drop_duplicates("product_id").issued_utc).sort_values() + lag
            # Use fixed bulletin-age windows. Final expiration and updated geometry are retrospective.
            windows = (3, 24) if hazard == "flood" and footprint == "texas" else (3,)
            for hours in windows:
                count = admitted.searchsorted(issues, side="right") - admitted.searchsorted(
                    issues - pd.Timedelta(hours=hours), side="right")
                frame[f"{hazard}_{footprint}_{hours}h"] = count
    return frame


def summarize(test, events, models, admitted_columns, output, label):
    cases = {
        "all": test,
        "recent_flood_bulletin": test.loc[test.flood_texas_3h.gt(0)],
        "recent_convective_bulletin": test.loc[test.convective_texas_3h.gt(0)],
        "recent_wind_bulletin": test.loc[test.wind_texas_3h.gt(0)],
        "recent_heat_bulletin": test.loc[test.heat_texas_3h.gt(0)],
        "recent_cold_ice_bulletin": test.loc[test.cold_ice_texas_3h.gt(0)],
        "no_recent_bulletins": test.loc[test[admitted_columns].sum(axis=1).eq(0)],
        "above_200": test.loc[test.actual.gt(200)],
    }
    phases = events.loc[events.event_start.ge(BOUNDARY)].merge(
        test.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    cases.update(dict(list(phases.groupby("phase"))))
    phases.to_csv(output / f"{label}_event_phases.csv", index=False)
    rows = [{"window": window, "model": name, **score(data.actual.to_numpy(), data[name].to_numpy())}
            for window, data in cases.items() if len(data) for name in models]
    pd.DataFrame(rows).to_csv(output / f"{label}_metrics.csv", index=False)
    test[["actual", "lag_2", *admitted_columns, *models]].to_parquet(output / f"{label}_predictions.parquet")


def run(hub_file, da_file, warnings_file, output):
    output.mkdir(parents=True, exist_ok=True)
    hub = pd.read_parquet(hub_file)
    north = hub.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    design = price_design(north, 2)
    design["day_ahead"] = day_ahead(da_file).reindex(design.index.floor("h")).to_numpy()
    design["day_ahead_gap"] = design.day_ahead - design.lag_2
    panel, core, geo = make_panel(design, hub)
    events = event_cohorts(hub.HB_NORTH)
    warnings, rejected = bulletins(warnings_file)
    warnings.to_csv(output / "retained_bulletins.csv", index=False)
    rejected.to_csv(output / "ambiguous_bulletins.csv", index=False)
    for minutes in (5, 30):
        label = f"assumed_{minutes}min_warning_latency"
        folder = output / label
        folder.mkdir(exist_ok=True)
        weather = warning_counts(panel.index, warnings, pd.Timedelta(minutes=minutes))
        joined = panel.join(weather)
        train = joined.loc[joined.index + 2 * QUARTER <= BOUNDARY]
        test = joined.loc[joined.index >= BOUNDARY].copy()
        options = {"market": core + geo, "market_plus_flood": core + geo + list(weather.filter(like="flood_")),
                   "market_plus_weather": core + geo + list(weather)}
        for name, columns in options.items():
            test[name] = point_forecast(train, test, columns, name, "actual", "lag_2", folder)
            if not np.isfinite(test[name]).all():
                raise ValueError(f"{name} produced invalid forecasts")
        summarize(test, events, options, list(weather), output, label)
    paths = (hub_file, da_file, warnings_file)
    sources = []
    for path in paths:
        with path.open("rb") as stream:
            sources.append({"file": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    pd.DataFrame(sources).to_csv(output / "source_hashes.csv", index=False)
    pd.DataFrame([{"train_n": len(train), "test_n": len(test), "last_training_delivery_utc": train.index.max(),
                   "first_test_cutoff_utc": test.index.min(), "last_test_cutoff_utc": test.index.max()}]).to_csv(
        output / "window.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-archive", type=Path, required=True)
    parser.add_argument("--day-ahead-archive", type=Path, required=True)
    parser.add_argument("--warnings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.hub_archive, args.day_ahead_archive, args.warnings, args.output)
