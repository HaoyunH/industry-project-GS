from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_LOAD = DATA / "raw" / "load_archive"
RAW_API = DATA / "raw" / "api"
PROCESSED = DATA / "processed"
REPORTS = DATA / "reports"

for directory in (RAW_LOAD, RAW_API, PROCESSED, REPORTS):
    directory.mkdir(parents=True, exist_ok=True)
