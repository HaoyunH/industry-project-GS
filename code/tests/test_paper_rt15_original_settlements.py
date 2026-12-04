import hashlib
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from powerforecast.paper_rt15_original_settlements import run


def test_original_archive_keeps_first_publication_by_distinct_repeated_hour(tmp_path):
    records = []
    for document, flag, publish, value in (("one", "N", "2026-11-01T06:17Z", 50),
                                           ("two", "Y", "2026-11-01T07:17Z", 11),
                                           ("three", "N", "2026-11-01T08:00Z", 52)):
        filename = f"{document}.zip"
        path = tmp_path / filename
        with ZipFile(path, "w") as archive:
            archive.writestr("prices.csv", "DeliveryDate,DeliveryHour,DeliveryInterval,DSTFlag,"
                            "SettlementPointName,SettlementPointType,SettlementPointPrice\n"
                            f"11/01/2026,2,1,{flag},TEST_RN,RN,{value}\n")
        records.append({"document_id": document, "published_at_utc": publish, "file": filename,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = tmp_path / "sources.csv"
    pd.DataFrame(records).to_csv(manifest, index=False)
    output = tmp_path / "output"
    run(manifest, tmp_path, output, None)
    assert pd.read_parquet(output / "first_retained_prices.parquet").price.tolist() == [50, 11]
    assert len(pd.read_parquet(output / "all_publications.parquet")) == 3

    (tmp_path / Path(records[0]["file"])).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        run(manifest, tmp_path, output, None)
