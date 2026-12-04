import pandas as pd
import pytest

from powerforecast.rt15_amistad_hybrid import fit_mix, fixed_combinations


def test_fixed_hybrid_changes_only_when_west_hub_outlook_is_eligible():
    scores = pd.DataFrame({"previous_proxy": [100., 100.], "west_hub_split_moves": [220., 130.],
                           "outlook_active": [True, False], "geography_gap": [120., 30.],
                           "west_adjustment": [80., 0.]})
    out = fixed_combinations(scores)
    assert out.switch_on_confirmed_move.tolist() == [220., 100.]
    assert out.half_when_confirmed.tolist() == [160., 100.]
    assert out.add_outlook_move_to_proxy.tolist() == [180., 100.]


def test_hybrid_fit_rejects_a_settlement_published_after_calibration():
    pre = pd.Timestamp("2026-11-16T04:45Z")
    late = pd.Timestamp("2026-11-16T05:02Z")
    with pytest.raises(ValueError, match="Late event label"):
        fit_mix(pd.DataFrame({"issue_at_utc": [pre], "actual_posted": [late]}))
