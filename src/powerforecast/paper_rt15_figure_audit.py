"""Compare the paper's plotted ERCOT prices to archived hub and zone series."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from PIL import Image

from .paper_rt15_location_audit import scan_records
from .rt15_data import normalize

CENTRAL = "America/Chicago"
FIGURES = {
    # Raster calibration pairs are (sample number, x pixel) and (price, y pixel).
    "hourly_regular": ("price_and_demand.png", (0, 79), (10, 275), (20, 538), (70, 49), range(1, 49)),
    "hourly_spike": ("price_and_demand_spike.png", (0, 116), (10, 312), (0, 598), (5000, 109), range(1, 49)),
    "quarter_spike": ("ARIMA_forecast_peak.png", (1950, 121), (2000, 434), (0, 514), (5000, 11),
                      range(1951, 2110)),
}


def digitize(folder):
    samples = []
    for name, (file, left, right, bottom, top, indices) in FIGURES.items():
        pixels = np.asarray(Image.open(folder / file).convert("RGB"), dtype=np.int16)
        # Restrict the line trace to the chart body and exclude colored legend swatches.
        if name == "hourly_regular":
            pixels[:179, 704:] = 255
        elif name == "hourly_spike":
            pixels[:190, 742:] = 255
        else:
            pixels[:104, 831:] = 255
        red, green, blue = np.moveaxis(pixels, -1, 0)
        masks = {"rt": (red > 175) & (red - np.maximum(green, blue) > 130),
                 "da": (blue > 175) & (blue - np.maximum(red, green) > 130)}
        for sample in indices:
            x = int(round(left[1] + (sample-left[0]) * (right[1]-left[1])/(right[0]-left[0])))
            for market, mask in masks.items():
                if name == "quarter_spike" and market == "da":
                    continue  # The blue line depicts an ARIMA forecast in this figure.
                ys = np.flatnonzero(mask[:, x])
                ys = ys[(ys >= max(0, top[1]-5)) & (ys <= bottom[1]+50)]
                if not len(ys):
                    continue
                y = np.median(ys)
                price = bottom[0] + (y-bottom[1])*(top[0]-bottom[0])/(top[1]-bottom[1])
                samples.append((name, market, sample, x, y, price, np.ptp(ys) if len(ys) > 1 else 0))
    return pd.DataFrame(samples, columns=["figure", "market", "sample", "x", "y", "price", "vertical_pixels"])


def january_rt(path):
    points = scan_records(path)
    series = {}
    for key, records in points.items():
        january = [(*interval, value) for interval, value in records.items()
                   if pd.Timestamp(interval[0]).month == 1 and pd.notna(value)]
        if january:
            series["|".join(key)] = normalize(january).set_index("delivery_start_utc").price
    return pd.DataFrame(series)


def january_da(path):
    rows = []
    with ZipFile(path) as archive:
        name, = [name for name in archive.namelist() if name.endswith(".xlsx")]
        book = load_workbook(BytesIO(archive.read(name)), read_only=True, data_only=True)
        try:
            sheet = book.worksheets[0]
            sheet.reset_dimensions()
            values = iter(sheet.values)
            header = next(values)
            if header != ("Delivery Date", "Hour Ending", "Repeated Hour Flag", "Settlement Point",
                          "Settlement Point Price"):
                raise ValueError(f"Unexpected DAM worksheet header: {header}")
            for date, ending, repeated, location, price in values:
                if date is None:
                    continue
                start = pd.Timestamp(date) + pd.Timedelta(hours=int(ending.split(":")[0])-1)
                if start.month != 1 or repeated != "N":
                    raise ValueError("Unexpected interval in January DAM worksheet")
                rows.append((start.tz_localize(CENTRAL).tz_convert("UTC"), location, price))
        finally:
            book.close()
    return pd.DataFrame(rows, columns=["hour", "point", "price"]).pivot(index="hour", columns="point", values="price")


def archive_shapes(rt):
    grouper = rt.resample("h")
    yield "hourly_mean", grouper.mean().where(grouper.count().eq(4))
    yield "hourly_max", grouper.max().where(grouper.count().eq(4))
    for index in range(4):
        view = rt.loc[rt.index.minute == index*15].copy()
        view.index = view.index.floor("h")
        yield f"quarter_{index+1}_each_hour", view


def match(trace, start, transformations, anchors, *, unit="h"):
    candidates = []
    for transform, observations in transformations:
        for offset, hours in anchors:
            index = start + pd.to_timedelta(np.asarray(hours), unit=unit)
            values = observations.reindex(index)
            errors = values.to_numpy() - trace.price.to_numpy()[:, None]
            for col, point in enumerate(values):
                errors_at_point = errors[:, col]
                if not np.isfinite(errors_at_point).all():
                    continue
                candidates.append({"location": point, "transform": transform, "offset": offset,
                                   "n": len(trace), "sample_at_utc": index[0],
                                   "mae": np.mean(np.abs(errors_at_point)),
                                   "median_absolute_error": np.median(np.abs(errors_at_point)),
                                   "rmse": np.sqrt(np.mean(errors_at_point**2)),
                                   "peak_error": errors_at_point[np.argmax(trace.price)]})
    return pd.DataFrame(candidates).sort_values("mae", ignore_index=True)


def compare(trace, rt, da, output):
    for (figure, market), drawn in trace.groupby(["figure", "market"]):
        if figure == "quarter_spike":
            # Align sample 2045 to each quarter of January 6. The figure's axis has no dates.
            start = pd.Timestamp("2014-01-06", tz=CENTRAL)
            anchors = [(step, (drawn["sample"]-2045+step)/4) for step in range(96)]
            shapes = [("quarterly", rt)]
        else:
            date = "2014-01-06" if figure == "hourly_spike" else "2014-01-15"
            start = pd.Timestamp(date, tz=CENTRAL)
            anchors = [(step, drawn["sample"]-1+step) for step in range(-2, 3)]
            shapes = [("hourly", da)] if market == "da" else list(archive_shapes(rt))
        scores = match(drawn, start.tz_convert("UTC"), shapes, anchors)
        scores.to_csv(output / f"{figure}_{market}_matches.csv", index=False)
        stable = drawn.loc[drawn.vertical_pixels.le(5)]
        stable_anchors = [(step, hours.loc[stable.index]) for step, hours in anchors]
        match(stable, start.tz_convert("UTC"), shapes, stable_anchors).to_csv(
            output / f"{figure}_{market}_narrow_trace_matches.csv", index=False)
        print(figure, market, scores.head(3).round(3).to_string(index=False), flush=True)
    # The quarter-spike figure calls its x-axis "Hour" without calendar dates.
    # Evaluate two alternative readings with sufficient January archive coverage.
    drawn = trace.loc[trace.figure.eq("quarter_spike")]
    start = pd.Timestamp("2014-01-06", tz=CENTRAL).tz_convert("UTC")
    alternate = []
    for cadence in (.5, 1):
        anchors = [(step, (drawn["sample"]-2045)*cadence + step/4) for step in range(96)]
        shapes = [("quarterly_subsampled", rt)]
        if cadence == 1:
            shapes += [(label, data) for label, data in archive_shapes(rt) if label in ("hourly_mean", "hourly_max")]
        scores = match(drawn, start, shapes, anchors)
        alternate.append(scores.assign(hours_per_sample=cadence))
    pd.concat(alternate, ignore_index=True).sort_values("mae").to_csv(
        output / "quarter_spike_alternative_cadences.csv", index=False)


def run(folder, rt_file, da_file, output):
    output.mkdir(parents=True, exist_ok=True)
    trace = digitize(folder)
    trace.to_csv(output / "digitized_prices.csv", index=False)
    rt = january_rt(rt_file)
    da = january_da(da_file)
    rt.to_parquet(output / "january_archive_rt.parquet")
    da.to_parquet(output / "january_archive_da.parquet")
    compare(trace, rt, da, output)
    paths = [rt_file, da_file, *(folder/spec[0] for spec in FIGURES.values())]
    sources = []
    for path in paths:
        with path.open("rb") as stream:
            sources.append({"source": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    pd.DataFrame(sources).to_csv(output / "sources.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--rt-archive", type=Path, required=True)
    parser.add_argument("--da-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.figures, args.rt_archive, args.da_archive, args.output)
