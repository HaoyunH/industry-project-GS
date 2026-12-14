"""Verify candidate ERCOT settlement names against retained original report files."""

import argparse
import csv
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from .rt15_data import normalize
from .rt15_geography_shadow import sha

POINTS = frozenset(("AMISTAD_ALL", "AMI_AMISTAG1", "AMI_AMISTAG2", "AMISTAD_AMISTAG1",
                    "AMISTAD_AMISTAG2", "HB_NORTH"))


def scan(root):
    ledger = pd.read_csv(root/"original_publications.csv", dtype={"document_id": str},
                         parse_dates=["delivery_start_utc", "published_at_utc"])
    ledger = ledger.sort_values("published_at_utc").drop_duplicates("delivery_start_utc")
    if not ledger.published_at_utc.ge(ledger.delivery_start_utc+pd.Timedelta(minutes=15)).all():
        raise ValueError("Settlement release precedes delivery end")
    extracted = []
    for row in ledger.itertuples(index=False):
        content = (root/"raw"/f"{row.document_id}.zip").read_bytes()
        if sha(content) != row.sha256:
            raise ValueError("Original settlement checksum does not match")
        with ZipFile(BytesIO(content)) as archive:
            member, = [name for name in archive.namelist() if name.endswith(".csv")]
            records = list(csv.DictReader(StringIO(archive.read(member).decode("utf-8-sig"))))
        matches = [item for item in records if item["SettlementPointName"] in POINTS]
        north, = [item for item in matches if item["SettlementPointName"] == "HB_NORTH"]
        if float(north["SettlementPointPrice"]) != row.price:
            raise ValueError("Published North Hub price disagrees with the ledger")
        for item in matches:
            match = normalize([tuple(item[key] for key in
                               ("DeliveryDate", "DeliveryHour", "DeliveryInterval", "DSTFlag", "SettlementPointPrice"))])
            if match.delivery_start_utc.item() != row.delivery_start_utc:
                raise ValueError("Settlement point interval disagrees with the original release ledger")
            extracted.append({"document_id": row.document_id, "published_at_utc": row.published_at_utc,
                              "delivery_start_utc": row.delivery_start_utc, "sha256": row.sha256,
                              "point": item["SettlementPointName"], "point_type": item["SettlementPointType"],
                              "price": match.price.item()})
    return pd.DataFrame(extracted), len(ledger)


def run(settlements, output):
    rows, reports = scan(settlements)
    coverage = rows.groupby("point").document_id.nunique().reindex(sorted(POINTS), fill_value=0)
    summary = coverage.rename("matched_original_reports").to_frame().assign(total_original_reports=reports)
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output/"candidate_original_report_rows.csv", index=False)
    summary.to_csv(output/"candidate_name_coverage.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("settlements", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
