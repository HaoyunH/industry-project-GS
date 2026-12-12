"""Validate selected Zenodo ZIP ranges and test paper prices against the ERCOT LMP panels."""
import argparse
import gzip
import hashlib
import re
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_figure_audit import CENTRAL, archive_shapes, digitize, match

BOUND = 2 ** 32
MEMBERS = {"rt14": "data/lmp/ercot-lmp-rt-2014.gz", "rt15": "data/lmp/ercot-lmp-rt-2015.gz",
           "da14": "data/lmp/ercot-lmp-da-2014.gz"}


def range_headers(path):
    result = re.findall(r"^content-range:\s*bytes (\d+)-(\d+)/(\d+)", path.read_text(), re.M | re.I)
    if not result:
        raise ValueError(f"Byte range not acknowledged in {path}")
    return tuple(map(int, result[-1]))


def central_entries(folder):
    raw = (folder / "zip-tail.bin").read_bytes()
    first, last, total = range_headers(folder / "zip-tail.headers")
    end = raw.rfind(b"PK\x05\x06")
    if len(raw) != last-first+1 or last != total-1 or end < 0:
        raise ValueError("Incomplete central directory suffix")
    _, disk, central_disk, count, total_count, length, offset, comment_len = struct.unpack_from("<4sHHHHIIH", raw, end)
    if disk or central_disk or count != total_count or end+22+comment_len != len(raw):
        raise ValueError("Unsupported spanned archive or EOCD")
    position = end-length
    if position < 0 or (first+position) % BOUND != offset:
        raise ValueError("Central directory offset does not reconcile")
    files, last_offset, wraps = {}, 0, 0
    for _ in range(count):
        fields = struct.unpack_from("<4s6H3I5H2I", raw, position)
        if fields[0] != b"PK\x01\x02":
            raise ValueError("Invalid central directory record")
        name_len, extra_len, member_comment_len = fields[10:13]
        name = raw[position+46:position+46+name_len].decode("utf-8")
        local = fields[-1]
        if local < last_offset:
            wraps += 1
        files[name] = {"byte_offset": local+wraps*BOUND, "compressed_size": fields[8],
                       "size": fields[9], "crc32": fields[7], "method": fields[4], "whole_archive_bytes": total}
        last_offset = local
        position += 46+name_len+extra_len+member_comment_len
    if position != end:
        raise ValueError("Central directory size does not reconcile")
    return files


def extract(folder):
    files = central_entries(folder)
    audit = []
    for stem, member in MEMBERS.items():
        record = files[member]
        blob = (folder / f"{stem}.bin").read_bytes()
        first, last, total = range_headers(folder / f"{stem}.headers")
        fields = struct.unpack_from("<4s5H3I2H", blob)
        name_len, extra_len = fields[-2:]
        if (len(blob) != last-first+1 or total != record["whole_archive_bytes"] or first != record["byte_offset"]
                or fields[0] != b"PK\x03\x04" or fields[3] != record["method"] or fields[2] & 1
                or record["method"] not in (0, 8) or blob[30:30+name_len].decode() != member):
            raise ValueError(f"Range does not contain expected unencrypted ZIP member {member}")
        start = 30+name_len+extra_len
        compressed = blob[start:start+record["compressed_size"]]
        data = zlib.decompress(compressed, wbits=-15) if record["method"] == 8 else compressed
        if len(data) != record["size"] or zlib.crc32(data) != record["crc32"]:
            raise ValueError(f"CRC or length mismatch for {member}")
        file = folder / Path(member).name
        file.write_bytes(data)
        with gzip.open(file, "rt") as text:
            header, row = text.readline(), text.readline()
        audit.append({"member": member, "sha256": hashlib.sha256(data).hexdigest(),
                      "columns": len(header.split(","))-1, "first_timestamp": row.split(",", 1)[0], **record})
    pd.DataFrame(audit).to_csv(folder / "members.csv", index=False)


def january(file):
    frequency = "h" if "-da-" in file.name else "5min"
    # January contains no daylight-saving transition. Preserve the source's fixed UTC offset.
    rows = pd.read_csv(file, index_col=0, nrows=31*(24 if frequency == "h" else 288))
    index = pd.DatetimeIndex(pd.to_datetime(rows.index, utc=True))
    expected = pd.date_range(pd.Timestamp("2014-01-01", tz=CENTRAL).tz_convert("UTC"),
                             periods=len(rows), freq=frequency)
    if not expected.equals(index):
        raise ValueError(f"January time grid in {file.name} disagrees with UTC conversion")
    return rows.set_axis(index)


def candidate_scores(folder, figures):
    raw = january(folder / Path(MEMBERS["rt14"]).name)
    da = january(folder / Path(MEMBERS["da14"]).name)
    draws = digitize(figures)
    shape_rows = []
    hourly = [("five_minute_first_each_hour", raw.loc[raw.index.minute == 0])]
    for minute_shift in (-5, 0, 5):
        view = raw.copy(deep=False)
        view.index += pd.Timedelta(minutes=minute_shift)
        groups = view.resample("15min")
        quarter = groups.mean().where(groups.count().eq(3))
        hourly.extend((f"quarter_mean_shift_{minute_shift}_{name}", values) for name, values in archive_shapes(quarter))
    for (figure, market), drawn in draws.groupby(["figure", "market"]):
        if figure == "quarter_spike":
            base = pd.Timestamp("2014-01-06", tz=CENTRAL).tz_convert("UTC")
            # A lag in sample phase can mimic node differences. Allow any Jan 6 center at five-minute spacing.
            shapes = [("quarter_mean", raw.resample("15min").mean()), ("five_minute_native", raw)]
            for name, values in shapes:
                cadence = 5 if name == "five_minute_native" else 15
                offsets = range(288) if name == "five_minute_native" else range(96)
                slots = [(step, (drawn["sample"]-2045+step)*cadence) for step in offsets]
                score = match(drawn, base, [(name, values)], slots, unit="min")
                shape_rows.append(score.groupby("location", sort=False).head(1).assign(figure=figure, market=market,
                                                                                         cadence=name))
            continue
        base = pd.Timestamp("2014-01-15" if figure == "hourly_regular" else "2014-01-06", tz=CENTRAL).tz_convert("UTC")
        # Narrow spans avoid losing the figure's extrema to a steep line at one pixel column.
        stable = drawn.loc[drawn.vertical_pixels.le(5)]
        slots = [(step, stable["sample"]-1+step) for step in range(-2, 3)]
        score = match(stable, base, [("hourly", da)] if market == "da" else hourly, slots)
        shape_rows.append(score.groupby("location", sort=False).head(1).assign(figure=figure, market=market,
                                                                                 cadence="hourly"))
    pd.concat(shape_rows, ignore_index=True).to_csv(folder / "nodal_figure_matches.csv", index=False)


def annual_fingerprints(folder):
    # Chunk size is divisible by three so quarter means never cross chunk boundaries.
    rows = []
    for stem in ("rt14", "rt15"):
        file = folder / Path(MEMBERS[stem]).name
        by_aggregation = {"native_5min": [], "three_sample_average": []}
        expected = pd.Timestamp(f"20{stem[-2:]}-01-01T06:00Z")
        for chunk in pd.read_csv(file, index_col=0, chunksize=2400):
            time = pd.DatetimeIndex(pd.to_datetime(chunk.index, utc=True))
            if not time.equals(pd.date_range(expected, periods=len(chunk), freq="5min")) or len(chunk) % 3:
                raise ValueError(f"Irregular 5-minute grid in {file.name}")
            expected = time[-1]+pd.Timedelta(minutes=5)
            data = chunk.to_numpy()
            for label, values, stamps in (("native_5min", data, time),
                                           ("three_sample_average", data.reshape(-1, 3, data.shape[1]).mean(axis=1), time[::3])):
                gaps = np.abs(values-5040.40)
                gap_array = np.where(np.isfinite(gaps), gaps, np.inf)
                indices = gap_array.argmin(axis=0)
                columns = np.arange(len(chunk.columns))
                by_aggregation[label].append(pd.DataFrame({
                    "location": chunk.columns, "closest_price": values[indices, columns], "at_utc": stamps[indices],
                    "peak_gap": gap_array[indices, columns], "exact_matches": np.sum(gap_array < .005, axis=0)}))
        for label, frames in by_aggregation.items():
            candidates = pd.concat(frames, ignore_index=True)
            exact = candidates.groupby("location").exact_matches.sum()
            best = candidates.sort_values("peak_gap").drop_duplicates("location").drop(columns="exact_matches")
            rows.append(best.join(exact, on="location").assign(year=int("20"+stem[-2:]), aggregation=label))
    pd.concat(rows, ignore_index=True).to_csv(folder / "nodal_peak_fingerprints.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    extract(args.folder)
    candidate_scores(args.folder, args.figures)
    annual_fingerprints(args.folder)
