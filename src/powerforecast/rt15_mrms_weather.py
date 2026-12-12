"""Compare NOAA radar and flood guidance around ERCOT forecast cutoffs."""
import argparse
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from .http import session
from .rt15_hrrr_weather import REGIONS

BUCKET = "https://noaa-mrms-pds.s3.amazonaws.com/"
PRODUCTS = {
    "rate": "PrecipRate_00.00",
    "1h": "RadarOnly_QPE_01H_00.00",
    "3h": "RadarOnly_QPE_03H_00.00",
    "6h": "RadarOnly_QPE_06H_00.00",
    "flash_guidance": "FLASH_QPE_FFG01H_00.00",
    "soil_saturation": "FLASH_CREST_MAXSOILSAT_00.00",
    "unit_streamflow": "FLASH_CREST_MAXUNITSTREAMFLOW_00.00",
}
UNITS = {"rate": "mm_per_hour", "1h": "mm", "3h": "mm", "6h": "mm",
         "flash_guidance": "guidance_native_ratio", "soil_saturation": "soil_saturation_pct",
         "unit_streamflow": "m3_per_second_per_km2"}


def day_objects(client, product, day):
    prefix = f"CONUS/{product}/{day:%Y%m%d}/"
    params = {"list-type": 2, "prefix": prefix}
    objects = []
    while True:
        response = client.get(BUCKET, params=params, timeout=20)
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
        for item in root.findall("./{*}Contents"):
            key = item.findtext("{*}Key")
            if not key.endswith(".grib2.gz"):
                continue
            posted = pd.Timestamp(item.findtext("{*}LastModified"))
            measured = pd.to_datetime(key.rsplit("_", 1)[-1].split(".")[0],
                                      format="%Y%m%d-%H%M%S", utc=True)
            if measured <= posted:
                objects.append((measured, posted, key))
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            return objects
        params["continuation-token"] = token


def radar_grid(blob, measured):
    from eccodes import codes_get, codes_get_values, codes_new_from_message, codes_release

    handle = codes_new_from_message(gzip.GzipFile(fileobj=BytesIO(blob)).read())
    try:
        def get(field):
            return codes_get(handle, field)

        stamp = f"{get('validityDate'):08d}{get('validityTime'):04d}"
        if stamp != measured.strftime("%Y%m%d%H%M") or get("gridType") != "regular_ll":
            raise ValueError("Unexpected radar measurement time or grid geometry")
        if get("jPointsAreConsecutive") or get("alternativeRowScanning"):
            raise ValueError("Unsupported MRMS radar scan order")
        ni, nj = get("Ni"), get("Nj")
        lat = np.linspace(get("latitudeOfFirstGridPointInDegrees"),
                          get("latitudeOfLastGridPointInDegrees"), nj)
        lon = np.linspace(get("longitudeOfFirstGridPointInDegrees"),
                          get("longitudeOfLastGridPointInDegrees"), ni)
        return lat, (lon + 180) % 360 - 180, codes_get_values(handle).reshape(nj, ni)
    finally:
        codes_release(handle)


def run(cutoffs, output, product="rate", receipt_minutes=0):
    output.mkdir(parents=True, exist_ok=True)
    rows, listings, summaries = [], {}, {}
    unit = UNITS[product]
    receipt_delay = pd.Timedelta(minutes=receipt_minutes)
    if not pd.Timedelta(0) <= receipt_delay < pd.Timedelta(hours=2):
        raise ValueError("Receipt delay must be between 0 and 119 minutes")
    with session() as client:
        for cutoff in pd.to_datetime(cutoffs, utc=True):
            days = {cutoff.normalize(), (cutoff - pd.Timedelta(hours=2)).normalize()}
            eligible = []
            for day in days:
                if day not in listings:
                    listings[day] = day_objects(client, PRODUCTS[product], day)
                eligible.extend(record for record in listings[day]
                                if cutoff - pd.Timedelta(hours=2) <= record[0] <= record[1]
                                <= cutoff - receipt_delay)
            if not eligible:
                raise ValueError(f"No originally available radar object for cutoff {cutoff}")
            measured, posted, key = max(eligible)
            if key in summaries:
                rows.extend(dict(row, issue_at_utc=cutoff) for row in summaries[key])
                continue
            first_row = len(rows)
            response = client.get(BUCKET + key, timeout=30)
            response.raise_for_status()
            if pd.Timestamp(response.headers["Last-Modified"]) != posted:
                raise ValueError("Object listing and served radar timestamps differ")
            blob = response.content
            (output / Path(key).name).write_bytes(blob)
            checksum = hashlib.sha256(blob).hexdigest()
            lat, lon, data = radar_grid(blob, measured)
            for region, (south, north, west, east) in REGIONS.items():
                i = np.flatnonzero((lat >= south) & (lat <= north))
                j = np.flatnonzero((lon >= west) & (lon <= east))
                local = data[np.ix_(i, j)]
                valid = np.isfinite(local) & (local >= 0) & (local < 1e4)
                expected = local.size
                if not valid.any():
                    raise ValueError(f"No usable radar measurement for {region} at {cutoff}")
                ii, jj = np.unravel_index(np.where(valid, local, -np.inf).argmax(), local.shape)
                values = local[valid]
                rows.append({"issue_at_utc": cutoff, "measured_at_utc": measured,
                             "s3_last_modified_at_utc": posted, "region": region,
                             "assumed_available_at_utc": posted + receipt_delay,
                             "observed_cell_fraction": len(values)/expected,
                             f"mean_{unit}": values.mean(), f"p95_{unit}": np.quantile(values, .95),
                             f"max_{unit}": values.max(), "max_latitude": lat[i[ii]],
                             "max_longitude": lon[j[jj]], "source": BUCKET+key,
                             "source_sha256": checksum})
            summaries[key] = rows[first_row:]
    filename = {
        "rate": "regional_radar_samples.csv",
        "1h": "regional_radar_1h_rain.csv",
        "3h": "regional_radar_3h_rain.csv",
        "6h": "regional_radar_6h_rain.csv",
    }.get(product, f"regional_{product}.csv")
    pd.DataFrame(rows).to_csv(output / filename, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoffs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--products", choices=PRODUCTS, nargs="+", default=["rate"])
    parser.add_argument("--receipt-minutes", type=int, default=0)
    args = parser.parse_args()
    for product in args.products:
        run(args.cutoffs, args.output, product, args.receipt_minutes)
