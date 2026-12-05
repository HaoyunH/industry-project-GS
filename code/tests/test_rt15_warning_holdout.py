import pandas as pd

from powerforecast.rt15_warning_holdout import bulletins, warning_counts


def test_warning_counts_exclude_ambiguous_and_future_publications(tmp_path):
    archive = tmp_path / "warnings.csv"
    archive.write_text(
        "wfo,utc_prodissue,product_id,phenomena,significance\n"
        "FWD,2026-07-01 10:01,202607011001-issued,FF,W\n"
        "FWD,2026-07-01 10:01,202607011001-issued,FA,W\n"
        "FWD,2026-07-01 10:00,202607011000-conflict,FF,W\n"
        "FWD,2026-07-02 10:00,202607011000-conflict,FF,W\n"
    )
    included, rejected = bulletins(archive)
    assert len(rejected) == 2
    cutoffs = pd.to_datetime(["2026-07-01 10:05", "2026-07-01 10:06", "2026-07-01 13:06"], utc=True)
    counts = warning_counts(cutoffs, included, pd.Timedelta(minutes=5))
    assert counts.flood_texas_3h.tolist() == [0, 1, 0]
    assert counts.flood_texas_24h.tolist() == [0, 1, 1]
    assert counts.flood_coast_south_3h.eq(0).all()
