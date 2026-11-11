"""Download ERCOT's free annual Native Load archives, no API account required."""
import csv
import logging
from datetime import datetime, timezone
from pathlib import Path

from .config import RAW_LOAD, REPORTS
from .http import download_file, session
from .sources import LOAD_ARCHIVES

LOG = logging.getLogger(__name__)


def collect_load(start_year: int, end_year: int, force: bool = False, strict: bool = False):
    if start_year > end_year:
        raise ValueError("start-year must not exceed end-year")
    unknown = [y for y in range(start_year, end_year + 1) if y not in LOAD_ARCHIVES]
    if unknown:
        raise ValueError(f"No verified archive URL for year(s) {unknown}; use 2016-2026")
    client = session()
    report = REPORTS / "download_load_manifest.csv"
    rows = []
    failures = []
    for year in range(start_year, end_year + 1):
        url = LOAD_ARCHIVES[year]
        out = RAW_LOAD / f"ercot_native_load_{year}.zip"
        if out.exists() and not force:
            LOG.info("SKIP %s: exists (%s bytes)", year, out.stat().st_size)
            status = "existing"
            digest = ""
        else:
            LOG.info("Downloading ERCOT load %s -> %s", year, out)
            try:
                meta = download_file(client, url, out)
                status = "downloaded"
                digest = meta["sha256"]
            except Exception as ex:
                LOG.error("Failed %s: %s", year, ex)
                failures.append((year, str(ex)))
                status = "failed"
                digest = ""
        rows.append({"year": year, "url": url, "local_file": str(out), "status": status,
                     "sha256": digest, "checked_at_utc": datetime.now(timezone.utc).isoformat()})
    with report.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    LOG.info("Manifest: %s", report)
    if failures and strict:
        raise RuntimeError(f"{len(failures)} year(s) failed: {failures}")
    if failures:
        LOG.warning("Failed years: %s (check links and network, re-run)", failures)
    return rows
