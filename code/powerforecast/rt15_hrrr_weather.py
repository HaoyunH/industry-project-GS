"""Read selected NOAA HRRR forecast fields and audit their S3 availability."""
import argparse
from email.utils import parsedate_to_datetime
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .http import session

REGIONS = {
    "north_dallas_fort_worth": (32.3, 33.6, -98.0, -96.0),
    "central_llano_austin": (30.0, 31.2, -99.1, -97.0),
    "coast_houston_to_blessing": (28.4, 30.3, -96.6, -94.8),
    "blessing_vicinity": (28.7, 29.1, -96.5, -95.95),
    "south_brooks": (26.6, 27.5, -99.0, -97.5),
    "west_permian": (30.7, 33.6, -105.0, -101.4),
}
FIELDS = {
    "rain_1h_mm": ":APCP:surface:1-2 hour acc fcst:",
    "gust_mps": ":GUST:surface:2 hour fcst:",
    "composite_radar_dbz": ":REFC:entire atmosphere:2 hour fcst:",
    "visibility_m": ":VIS:surface:2 hour fcst:",
    "lightning": ":LTNG:entire atmosphere:2 hour fcst:",
    "temperature_k": ":TMP:2 m above ground:2 hour fcst:",
    "relative_humidity_pct": ":RH:2 m above ground:2 hour fcst:",
    "total_cloud_pct": ":TCDC:entire atmosphere:2 hour fcst:",
    "surface_solar_w_m2": ":DSWRF:surface:2 hour fcst:",
}


def run(issues, folder):
    from eccodes import (codes_get, codes_get_array, codes_get_values, codes_grib_new_from_file,
                         codes_release)

    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for issue in issues:
        issue = pd.Timestamp(issue).tz_convert("UTC")
        valid = issue.ceil("h")
        initialized = valid - pd.Timedelta(hours=2)
        url = ("https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"
               f"hrrr.{initialized:%Y%m%d}/conus/hrrr.t{initialized:%H}z.wrfsfcf02.grib2")
        prefix = initialized.strftime("%Y%m%dT%H%MZ")
        with session() as client:
            detail = client.head(url, timeout=20)
            detail.raise_for_status()
            posted = pd.Timestamp(parsedate_to_datetime(detail.headers["Last-Modified"]))
            if posted > issue:
                raise ValueError(f"NOAA forecast object unavailable at {issue}")
            index = client.get(url + ".idx", timeout=20)
            index.raise_for_status()
            (folder / f"{prefix}.idx").write_bytes(index.content)
            lines = index.text.splitlines()
            offsets = [int(line.split(":")[1]) for line in lines]
            grid = None
            for field, selector in FIELDS.items():
                position, = [i for i, line in enumerate(lines) if selector in line]
                start, stop = offsets[position], offsets[position+1]-1
                with client.get(url, headers={"Range": f"bytes={start}-{stop}",
                                              "If-Match": detail.headers["ETag"]},
                                stream=True, timeout=30) as response:
                    response.raise_for_status()
                    if (response.status_code != 206
                            or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{stop}/")):
                        raise ValueError("NOAA did not return the requested GRIB byte range")
                    payload = response.content
                if len(payload) != stop-start+1:
                    raise ValueError("Incomplete GRIB record")
                path = folder / f"{prefix}_{field}.grib2"
                path.write_bytes(payload)
                with path.open("rb") as stream:
                    sample = codes_grib_new_from_file(stream)
                    try:
                        stamp = f"{codes_get(sample, 'validityDate'):08d}{codes_get(sample, 'validityTime'):04d}"
                        if stamp != valid.strftime("%Y%m%d%H%M"):
                            raise ValueError("Unexpected HRRR valid time")
                        values = codes_get_values(sample)
                        if grid is None:
                            grid = (codes_get_array(sample, "latitudes"),
                                    (codes_get_array(sample, "longitudes") + 180) % 360 - 180)
                    finally:
                        codes_release(sample)
                latitude, longitude = grid
                for region, (south, north, west, east) in REGIONS.items():
                    inside = ((latitude >= south) & (latitude <= north)
                              & (longitude >= west) & (longitude <= east))
                    inside &= np.isfinite(values) & (np.abs(values) < 1e8) & (values != 9999)
                    local = values[inside]
                    if not len(local):
                        raise ValueError(f"No finite values for {region} and {field}")
                    rows.append({"issue_at_utc": issue, "initialized_at_utc": initialized, "valid_at_utc": valid,
                                 "s3_last_modified_at_utc": posted, "region": region, "field": field,
                                 "points": len(local), "mean": local.mean(), "p95": np.quantile(local, .95),
                                 "minimum": local.min(), "maximum": local.max(),
                                 "maximum_latitude": latitude[inside][local.argmax()],
                                 "maximum_longitude": longitude[inside][local.argmax()], "source": url,
                                 "grib_field_sha256": hashlib.sha256(payload).hexdigest()})
    pd.DataFrame(rows).to_csv(folder / "regional_forecast_samples.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoffs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.cutoffs, args.output)
