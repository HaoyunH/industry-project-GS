import pandas as pd

from powerforecast.rt15_node_breadth import mean_at_quarter


def test_mean_uses_only_three_matching_endings_with_complete_node_coverage():
    issue = pd.Timestamp("2026-11-12T04:15Z")
    values = pd.DataFrame(
        {**{f"node_{i}": [900., 10., 20., 30., 900.] for i in range(500)},
         "missing_node": [2., 2., None, 2., 2.]},
        index=pd.date_range(issue, periods=5, freq="5min"),
    )
    result = mean_at_quarter(values, issue)
    assert len(result) == 500
    assert (result == 20.).all()
