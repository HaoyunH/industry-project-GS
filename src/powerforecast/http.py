"""Conservative HTTPS downloader: streaming, retries, length and zip checks."""
import hashlib
import logging
import time
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LOGGER = logging.getLogger(__name__)


def session() -> requests.Session:
    client = requests.Session()
    retry = Retry(total=4, backoff_factor=1.25, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET", "POST"])
    client.mount("https://", HTTPAdapter(max_retries=retry))
    client.headers.update({"User-Agent": "ERCOT-Public-Research/0.1 (+https://www.ercot.com/)",
                           "Accept": "application/zip, application/octet-stream, */*"})
    return client


def download_file(client: requests.Session, url: str, destination: Path,
                  params: dict | None = None, headers: dict | None = None,
                  expect_zip: bool = True) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(destination.suffix + ".partial")
    h = hashlib.sha256()
    with client.get(url, params=params, headers=headers, stream=True, timeout=(15, 180)) as response:
        response.raise_for_status()
        with temp.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=262144):
                if chunk:
                    h.update(chunk)
                    stream.write(chunk)
    if temp.stat().st_size < 50:
        temp.unlink(missing_ok=True)
        raise ValueError(f"Suspiciously small download from {url}")
    if expect_zip:
        try:
            with ZipFile(temp) as archive:
                if archive.testzip() is not None:
                    raise BadZipFile("ZIP CRC check failed")
                if not archive.namelist():
                    raise BadZipFile("Empty ZIP")
        except BadZipFile:
            temp.unlink(missing_ok=True)
            raise ValueError(f"Expected a ZIP archive, but server returned something else: {url}")
    temp.replace(destination)
    return {"bytes": destination.stat().st_size, "sha256": h.hexdigest()}


def polite_sleep(seconds: float = 2.1):
    time.sleep(seconds)
