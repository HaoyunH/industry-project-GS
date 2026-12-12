"""Measure pre-cutoff radar rainfall at the published locations of ERCOT plants."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .rt15_mrms_weather import radar_grid

RAIN_WINDOWS = (1, 3, 6)
HEAVY_RAIN_MM = 25.0


def eia_fleet(path):
    coords = ["Plant Code", "Plant Name", "County", "Latitude", "Longitude", "Balancing Authority Code"]
    units = ["Plant Code", "Generator ID", "Technology", "Status", "Nameplate Capacity (MW)",
             "RTO/ISO LMP Node Designation"]
    with ZipFile(path) as archive:
        plants = pd.read_excel(BytesIO(archive.read("2___Plant_Y2024.xlsx")), header=1, usecols=coords)
        generators = pd.read_excel(BytesIO(archive.read("3_1_Generator_Y2024.xlsx")),
                                   sheet_name="Operable", header=1, usecols=units)
    plants = plants.loc[plants["Balancing Authority Code"].eq("ERCO")].dropna(subset=["Latitude", "Longitude"])
    generators = generators.loc[generators.Status.eq("OP") & generators["Nameplate Capacity (MW)"].gt(0)]
    fleet = generators.merge(plants, on="Plant Code", validate="many_to_one")
    return fleet.drop(columns=["Status", "Balancing Authority Code"])


def samples(folder, fleet):
    sites = fleet[["Plant Code", "Latitude", "Longitude"]].drop_duplicates().set_index("Plant Code")
    sampled = []
    checks = {}
    for hours in RAIN_WINDOWS:
        records = pd.read_csv(folder / f"regional_radar_{hours}h_rain.csv").drop(columns="region")
        stamps = ["issue_at_utc", "measured_at_utc", "s3_last_modified_at_utc", "assumed_available_at_utc"]
        rows = records[[*stamps, "source", "source_sha256"]].drop_duplicates()
        for row in rows.itertuples(index=False):
            issue, measured, posted, available = map(pd.Timestamp, row[:4])
            if not measured <= posted <= available <= issue or available - posted < pd.Timedelta(minutes=5):
                raise ValueError(f"Radar receipt guard failed for {row.source}")
            if row.source not in checks:
                blob = (folder / Path(row.source).name).read_bytes()
                if hashlib.sha256(blob).hexdigest() != row.source_sha256:
                    raise ValueError(f"Radar file hash mismatch for {row.source}")
                lat, lon, grid = radar_grid(blob, measured)
                if not (sites.Latitude.between(lat.min(), lat.max()).all()
                        and sites.Longitude.between(lon.min(), lon.max()).all()):
                    raise ValueError("An ERCOT site lies outside the radar grid")
                i = np.abs(lat[:, None] - sites.Latitude.to_numpy()).argmin(axis=0)
                j = np.abs(lon[:, None] - sites.Longitude.to_numpy()).argmin(axis=0)
                values = grid[i, j]
                checks[row.source] = np.where((values >= 0) & (values < 1e4), values, np.nan)
            sampled.append(sites.reset_index()[["Plant Code"]].assign(
                issue_at_utc=issue, rain_window_hours=hours, rain_mm=checks[row.source],
                measured_at_utc=measured, available_at_utc=available, source_sha256=row.source_sha256))
    return pd.concat(sampled, ignore_index=True)


def run(inventory, radar, output):
    output.mkdir(parents=True, exist_ok=True)
    fleet = eia_fleet(inventory)
    if fleet.empty:
        raise ValueError("The EIA inventory returned no operating ERCOT generators")
    exposure = samples(radar, fleet).merge(fleet, on="Plant Code", validate="many_to_many")
    capacity = exposure["Nameplate Capacity (MW)"]
    exposure["observed_mw"] = capacity.where(exposure.rain_mm.notna(), 0)
    exposure["exposed_mw"] = capacity.where(exposure.rain_mm.ge(HEAVY_RAIN_MM), 0)
    extent = exposure.groupby(["issue_at_utc", "rain_window_hours", "Technology"], as_index=False).agg(
        plants=("Plant Code", "nunique"), nameplate_mw=("Nameplate Capacity (MW)", "sum"),
        observed_mw=("observed_mw", "sum"), exposed_mw=("exposed_mw", "sum"), max_rain_mm=("rain_mm", "max"))
    extent.to_csv(output / "capacity_exposure.csv", index=False)
    exposure.to_parquet(output / "plant_samples.parquet", index=False)
    fleet.to_csv(output / "eia_fleet.csv", index=False)
    with inventory.open("rb") as source:
        (output / "eia_source_sha256.txt").write_text(hashlib.file_digest(source, "sha256").hexdigest() + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--radar", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.inventory, args.radar, args.output)
