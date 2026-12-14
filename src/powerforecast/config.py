from pathlib import Path

# ROOT remains the historical code/report root for existing research scripts.
# Resolve data explicitly: a fresh clone need not recreate code/data by hand.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPOSITORY_ROOT / "code"
DATA = REPOSITORY_ROOT / "data"
RAW_LOAD = DATA / "raw" / "load_archive"
RAW_API = DATA / "raw" / "api"
PROCESSED = DATA / "processed"
REPORTS = DATA / "reports"

for directory in (RAW_LOAD, RAW_API, PROCESSED, REPORTS):
    directory.mkdir(parents=True, exist_ok=True)
