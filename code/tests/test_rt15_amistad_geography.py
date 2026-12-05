import pandas as pd

from powerforecast.rt15_amistad_geography import predict


def test_geographic_components_can_move_separately():
    frame = pd.DataFrame({
        "local_dispatch": [300., 300.], "local_outlook": [180., 180.], "earlier_outlook": [160., 160.],
        "local_peers_dispatch": [50., 50.], "local_peers_latest": [45., -5.], "local_peers_previous": [40., -10.],
        "west_hub_dispatch": [100., 100.], "west_hub_latest": [30., 30.], "west_hub_previous": [20., 130.],
    })
    result = predict(frame)
    assert result.local_peers_shared.tolist() == [300., 272.5]
    assert result.local_peers_local_basis.tolist() == [242.5, 267.5]
    assert result.west_hub_split_moves.tolist() == [240., 275.]
