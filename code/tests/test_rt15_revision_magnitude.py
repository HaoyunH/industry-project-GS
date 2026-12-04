import numpy as np

from powerforecast.rt15_revision_magnitude import corrections


def test_north_adjustment_requires_agreement_from_the_same_delivery_quarter():
    latest = np.array([450.0, 360.0, 330.0])
    previous = np.array([400.0, 420.0, 410.0])
    forecast = corrections(620.0, latest, previous)
    assert forecast["capped_level"] == 570.0
    assert forecast["capped_agreement"] == 570.0
    assert forecast["capped_overlap"] == 612.5
    assert forecast["capped_reversal_tail"] == 570.0
    assert corrections(620.0, latest, latest-30)["capped_agreement"] == 620.0
    assert corrections(620.0, latest)["capped_reversal_tail"] == 620.0
    assert corrections(620.0, None)["capped_level"] == 620.0
