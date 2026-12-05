import pandas as pd

from powerforecast.rt15_calibrated_outlook import compare


def test_rule_uses_one_larger_agreeing_correction_and_ignores_missing_forecasts():
    base = pd.Series([700., 700., 30., 500.])
    learned = pd.Series([-80., -40., 0., 20.])
    outlook = pd.Series([600., 710., 400., float("nan")])
    revision = pd.Series([-250., -300., 400., float("nan")])
    forecasts = compare(base, learned, outlook, revision, pd.Series([True, True, False, True]))
    assert forecasts.dominant_agreed_move.tolist() == [575., 700., 30., 500.]
    assert forecasts.learned_with_agreement.tolist() == [620., 700., 30., 500.]
    assert forecasts.learned_correction.tolist() == [620., 660., 30., 520.]
