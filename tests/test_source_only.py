"""Prevent a future bulk-add from publishing local research artifacts."""
from pathlib import Path
import subprocess


def test_git_index_contains_no_research_artifacts():
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        return  # Source tarballs have no Git index to inspect.
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    banned_roots = ("data/", "output/", "runs/", "reports/", "presentations/", "code/reports/", "code/evidence/", "code/presentations/")
    banned_suffixes = {".csv", ".parquet", ".joblib", ".npz", ".pt", ".pth", ".pkl", ".xlsx", ".xls", ".zip", ".pdf", ".html"}
    violations = [p for p in files if p and
        (p.startswith(banned_roots) or p in {s.rstrip('/') for s in banned_roots}
         or Path(p).suffix in banned_suffixes or Path(p).name.startswith('.env'))]
    assert not violations, f"Local artifacts staged for Git: {violations[:10]}"
