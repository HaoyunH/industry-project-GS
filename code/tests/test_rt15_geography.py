"""Protect the hub decomposition and the regional fallback rule."""
import pandas as pd
import pytest

from powerforecast.rt15_geography import components, regional_reversal


def test_basis_reconstructs_north_using_three_other_hubs():
    hubs = pd.DataFrame({"HB_NORTH": [50., 10.], "HB_SOUTH": [30., 35.],
                         "HB_HOUSTON": [35., 45.], "HB_WEST": [70., 30.]})
    split = components(hubs)
    assert split.peer.tolist() == [35., 35.]
    assert split.basis.tolist() == [15., -25.]
    assert (split.peer + split.basis).tolist() == hubs.HB_NORTH.tolist()


def test_regional_reversal_needs_two_issued_revisions_during_stress():
    rows = pd.DataFrame({"revision_available": [1, 0, 1, 1], "SystemLambda": [300., 300., 100., 300.],
                         "peer_rtd_revision": [-50., -50., -50., 10.],
                         "basis_rtd_revision": [-30., -30., -30., -30.],
                         "basis_sced": [20.] * 4, "peer_rtd": [150.] * 4,
                         "prior_stress_rule": [175.] * 4})
    assert regional_reversal(rows).tolist() == pytest.approx([150., 175., 175., 175.])
