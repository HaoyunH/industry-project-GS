import numpy as np
import pytest
from powerforecast.ar_arma import fit_history

def test_ar1_supports_negative_prices_and_matches_recursive_forecast():
    rng=np.random.default_rng(4)
    history=np.zeros(600)
    history[0]=-20
    for i in range(1,len(history)):
        history[i]=-8+.7*history[i-1]+rng.normal()
    forecast,fit=fit_history("AR1",history,24)
    intercept,phi=fit.params
    assert np.isfinite(forecast).all()
    expected=100*intercept+phi*history[-1]
    assert forecast[0]==pytest.approx(expected)
    assert forecast[1]==pytest.approx(100*intercept+phi*forecast[0])

def test_arma_forecasts_require_no_evaluation_observations():
    rng=np.random.default_rng(8)
    innovation=rng.normal(size=800)
    history=np.zeros(800)
    for i in range(1,len(history)):
        history[i]=.5*history[i-1]+innovation[i]+.3*innovation[i-1]
    short,_=fit_history("ARMA11",history,24)
    extended,_=fit_history("ARMA11",history,168)
    np.testing.assert_allclose(short,extended[:24],rtol=1e-6,atol=1e-6)

def test_missing_history_is_rejected():
    with pytest.raises(ValueError,match="Finite"):
        fit_history("AR1",[1,np.nan,3],24)
