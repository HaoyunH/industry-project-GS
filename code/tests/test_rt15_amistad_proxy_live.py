from powerforecast.rt15_amistad_proxy_live import confirmed
from powerforecast.rt15_amistad import NODE
from powerforecast.rt15_amistad_geography import WEST


def test_confirmation_can_hold_when_opposite_geographic_moves_cancel():
    reports = {
        "dispatch": {"means": {NODE: 200., WEST: 100.}},
        "latest": {"means": {NODE: 200., WEST: 175.}},
        "previous": {"means": {NODE: 200., WEST: 160.}},
    }
    assert confirmed(reports)
    reports.pop("previous")
    assert not confirmed(reports)
