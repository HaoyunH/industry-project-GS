import pandas as pd
import pytest

from powerforecast.paper_rt15_benchmark_intake import DELIVERY, ISSUE, audit


def fixture():
    ticks = pd.date_range("2026-11-12T01:00Z", periods=4, freq="15min")
    target = pd.DataFrame({DELIVERY: ticks, "published_at_utc": ticks+pd.Timedelta(minutes=17),
                           "point": "AMISTAD_ALL", "type": "RN", "price": [100., 140., 300., 150.],
                           "document_id": ["a", "b", "c", "d"], "source_sha256": ["hash"]*4})
    split = pd.DataFrame({"fold": "original", DELIVERY: ticks[[0, 2, 3]], ISSUE: ticks[[0, 2, 3]],
                          "role": ["train", "test", "test"]})
    values = split[["fold", DELIVERY]].assign(feature="price_lag", value=50.,
                                              available_at_utc=split[ISSUE]-pd.Timedelta(minutes=2))
    forecasts = split.loc[split.role.eq("test"), ["fold", DELIVERY]].assign(prediction=[280., 130.])
    return target, split, values, forecasts


def test_checks_exact_rows_and_reports_available_history():
    target, split, values, forecasts = fixture()
    timing, late, scored, metrics = audit(target, split, values, "AMISTAD_ALL", "RN", forecasts)
    assert timing.release_times_pass_point_in_time_checks.item()
    assert late.empty
    assert len(scored) == 2
    assert metrics["mae"] == 20.
    with pytest.raises(ValueError, match="exact test membership"):
        audit(target, split, values, "AMISTAD_ALL", "RN", forecasts.iloc[:1])


def test_reports_unreleased_features_and_future_fitting_labels():
    target, split, values, _ = fixture()
    split["role"] = ["test", "test", "train"]
    values.loc[1, "available_at_utc"] = split[ISSUE].iloc[1]+pd.Timedelta(minutes=2)
    timing, late, _, _ = audit(target, split, values, "AMISTAD_ALL", "RN")
    assert timing.training_labels_released_after_first_test.item() == 1
    assert timing.test_rows_with_late_features.item() == 1
    assert not timing.release_times_pass_point_in_time_checks.item()
    assert len(late) == 1
