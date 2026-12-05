import numpy as np
import pandas as pd

from powerforecast.rt15_amistad_confirm import predict


def test_two_releases_require_same_delivery_side_and_direction():
    inputs = pd.DataFrame({"local_dispatch": [100., 100., 350., 350.],
                           "local_outlook": [300., 300., 100., np.nan],
                           "earlier_outlook": [110., 320., 90., 90.],
                           "local_change": [10., -5., -20., -20.]})
    forecasts = predict(inputs)
    assert forecasts.one_release.tolist() == [200., 200., 225., 350.]
    assert forecasts.two_releases.tolist() == [100., 200., 225., 350.]
    assert forecasts.two_plus_dispatch_move.tolist() == [100., 100., 225., 350.]
    assert forecasts.conditional_outlook.tolist() == [300., 300., 100., 350.]
