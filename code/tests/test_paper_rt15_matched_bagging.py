import pandas as pd

from powerforecast.paper_rt15_matched_bagging import overlap, split_indices
from powerforecast.paper_rt15_single_tree import BOUNDARY


def test_purged_training_prices_are_disjoint_from_held_out_inputs():
    dates = pd.date_range(BOUNDARY-pd.Timedelta(days=2), BOUNDARY+pd.Timedelta(days=2), freq="15min")
    test, splits = split_indices(dates, [1, 2, 8])
    assert len({len(x) for x in splits.values()}) == 1
    assert all(len(test.intersection(x)) == 0 for x in splits.values())
    assert overlap(splits["mixed_dates"], test, [1, 2, 8])["test_prices_used_as_training_features"] > 0
    assert overlap(splits["mixed_no_test_price_as_feature"], test, [1, 2, 8]) == {
        "test_prices_used_as_training_features": 0,
        "test_prices_used_as_closest_training_price": 0,
    }
