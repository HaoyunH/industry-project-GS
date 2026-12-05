import pandas as pd
import pytest

from powerforecast.rt15_amistad_previous import prior_rows


def test_prior_quarter_proxy_uses_release_eligible_dispatch_and_separate_oracle():
    issue = pd.Timestamp("2026-11-16T14:00Z")
    start = issue-pd.Timedelta(minutes=15)
    data = pd.DataFrame({"issue_at_utc": [issue], "cutoff": [issue], "buffer": [0]})
    runs = pd.DataFrame({
        "run": [start+pd.Timedelta(minutes=m) for m in (-5, 0, 5, 10)],
        "published": [start+pd.Timedelta(minutes=m) for m in (-4, 0, 5, 16)],
        "lmp": [50., 100., 130., 220.], "doc_id": ["a", "b", "c", "late"], "sha256": ["hash"]*4,
    })
    # The first carry-in is aligned to the interval start.
    runs.loc[2, "run"] = start+pd.Timedelta(minutes=7)
    runs.loc[2, "published"] = start+pd.Timedelta(minutes=7)
    labels = pd.DataFrame({"price": [150.], "published_at_utc": [issue+pd.Timedelta(minutes=2)],
                           "document_id": ["settlement"], "sha256": ["hash"]}, index=[start])
    row, = prior_rows(data, runs, labels).itertuples(index=False)
    assert row.previous_proxy == 116.
    assert row.previous_exact_diagnostic == 150.
    assert row.dispatch_docs == "b|c"
    labels["published_at_utc"] = issue
    with pytest.raises(ValueError, match="crossed the forecast cutoff"):
        prior_rows(data, runs, labels)
