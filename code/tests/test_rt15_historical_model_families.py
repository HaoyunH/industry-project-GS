import numpy as np

from powerforecast.rt15_historical_model_families import encode


def test_sequence_scaler_ignores_test_prices():
    history = np.array([[[10.], [20.]], [[20.], [30.]], [[100.], [200.]]])
    train = np.array([True, True, False])
    test = ~train
    encoded_train, encoded_test, scaler = encode(history, train, test)
    assert scaler.center_[0] == 20
    assert np.isclose(encoded_train.mean(), 0)
    assert encoded_test.min() > encoded_train.max()
