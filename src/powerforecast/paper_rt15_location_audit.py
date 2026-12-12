"""Compare the study's price statistics against public ERCOT hub and zone archives."""
import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook


def scan_records(path, points=None):
    prices = defaultdict(dict)
    incomplete_keys = 0
    with ZipFile(path) as archive:
        member, = (name for name in archive.namelist() if name.endswith(".xlsx"))
        workbook = load_workbook(BytesIO(archive.read(member)), read_only=True, data_only=True)
        try:
            for sheet in workbook.worksheets:
                sheet.reset_dimensions()
                rows = sheet.values
                columns = next(rows)
                location = "Settlement Point Name" if "Settlement Point Name" in columns else "Settlement Point"
                positions = [columns.index(name) for name in (
                    location, "Settlement Point Type", "Delivery Date", "Delivery Hour", "Delivery Interval",
                    "Repeated Hour Flag", "Settlement Point Price")]
                for row in sheet.iter_rows(min_row=2, max_col=len(columns), values_only=True):
                    if all(value is None for value in row):
                        continue
                    location, point_type, date, hour, quarter, repeated, price = (row[i] for i in positions)
                    if any(value is None for value in (location, date, hour, quarter, repeated)):
                        incomplete_keys += 1
                        continue
                    if points is not None and location not in points:
                        continue
                    location = (str(location), str(point_type or "UNSPECIFIED"))
                    key = (date, hour, quarter, repeated)
                    if key in prices[location]:
                        raise ValueError(f"Duplicated quarter at {location} in {path.name}: {key}")
                    prices[location][key] = float(price) if price is not None else np.nan
        finally:
            workbook.close()
    print(f"{path.name}: {incomplete_keys} rows without a complete settlement key", flush=True)
    return prices


def scan(path):
    return {location: np.fromiter(rows.values(), dtype=float)
            for location, rows in scan_records(path).items()}


def audit(files, output):
    annual = [scan(path) for path in files]
    union = set().union(*annual)
    rows = []
    for location in sorted(union):
        parts = [year.get(location, np.array([])) for year in annual]
        series = np.concatenate(parts)
        recorded = series[np.isfinite(series)]
        if not len(recorded):
            continue
        mean = recorded.mean()
        pop_sd = recorded.std()
        sample_sd = recorded.std(ddof=1)
        peak = recorded.max()
        mean_match = abs(mean-20.15) < .005
        sd_match = min(abs(sd-59.22) for sd in (pop_sd, sample_sd)) < .005
        peak_match = abs(peak-5040.40) < .005
        rows.append({"location": location[0], "point_type": location[1], "observations": len(recorded),
                     "missing_prices": len(series) - len(recorded),
                     **{f"rows_{path.stem[-4:]}": len(part) for path, part in zip(files, parts)},
                     "mean": mean, "population_sd": pop_sd, "sample_sd": sample_sd,
                     "maximum": peak, "mean_matches": mean_match, "sd_matches": sd_match,
                     "maximum_matches": peak_match, "all_match": mean_match and sd_match and peak_match})
    result = pd.DataFrame(rows)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    result.to_csv(output / "location_audit.csv", index=False)
    pd.DataFrame([{"archive": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                  for path in files]).to_csv(output / "sources.csv", index=False)
    print(result.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs=2, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.files, args.output)
