import numpy as np
import pandas as pd
from powerforecast.physical_price import daylight,price_x
from powerforecast.shap_physical import raw_inputs,engineer
from powerforecast.prospective import interval_map

def example(day="2025-03-09"):
    d=pd.Timestamp(day); rows=[]
    for (he,repeat),t in interval_map(d).items():
        rows.append({"delivery_date":d,"hour_ending":he,"repeat":repeat,"delivery_start_utc":t,"month":str(d.month),"weekday":str(d.dayofweek),"hour":str(he),"target":10.,"gas_usd_mmbtu":3.,"gas_age_days":8,
            "temperature_Austin":20.,"temperature_DFW":18.,"temperature_Houston":22.,"temperature_SanAntonio":21.,"forecast_load_mw":50000.,"forecast_wind_mw":15000.,"forecast_solar_mw":5000.,"forecast_net_load_mw":30000.,
            "actual_wind_mw":999999.,"actual_solar_mw":-999999.})
    return pd.DataFrame(rows)

def test_price_features_exclude_unknown_target_and_actual_generation():
    a=example(); before=price_x(a,"components").to_numpy()
    a["target"]=np.nan; a["actual_wind_mw"]=-1e12; a["actual_solar_mw"]=1e12
    np.testing.assert_array_equal(before,price_x(a,"components").to_numpy())


def test_da_uses_hdd_cdd_without_raw_temperature_or_storage():
    frame=example()
    x=price_x(frame,"components")
    assert x.shape[1] == 38
    for city in ["Austin","DFW","Houston","SanAntonio"]:
        assert "temperature_"+city not in x
        assert "temperature_"+city+"_hdd" in x
        assert "temperature_"+city+"_cdd" in x
    frame["storage_charging_mw"]=1e12
    frame["storage_profile_gw"]=-1e12
    np.testing.assert_array_equal(x,price_x(frame,"components"))


def test_legacy_temperature_design_remains_readable_for_old_weights():
    frame=example()
    assert price_x(frame,"components",include_raw_temperature=True).shape[1] == 42

def test_shap_recomputes_physics_and_exact_native_feature_order():
    frame=example(); raw=raw_inputs(frame)
    np.testing.assert_allclose(engineer(raw,"components"),price_x(frame,"components"),rtol=1e-12,atol=1e-10)
    # One additional GW of wind lowers net load and the gas interaction.
    raw[:,27]+=1
    changed=engineer(raw,"components")
    np.testing.assert_allclose(changed.forecast_wind_gw,16)
    np.testing.assert_allclose(changed.gas_x_netload,87)

def test_known_solar_geometry_has_day_night_and_bounds():
    t=pd.to_datetime(["2025-06-21T05:00Z","2025-06-21T18:30Z"],utc=True)
    v=daylight(t,31.8,-102.4)
    assert v[0]==0 and v[1]>.9 and (v<=1).all()

def test_lstm_padding_cannot_change_valid_dst_outputs():
    # Isolate Torch from other tests that fit LightGBM: their native CPU thread
    # runtimes can crash when fitted sequentially in the same macOS process.
    import subprocess,sys
    script = """import runpy,numpy as np,torch
from powerforecast.physical_neural import Network,panels
from powerforecast.physical_price import price_x
example=runpy.run_path("tests/test_physical_price.py")["example"]
torch.set_num_threads(1); torch.manual_seed(17)
for day,n in [("2025-03-09",23),("2025-11-02",25)]:
    f=example(day); x=price_x(f,"components"); width=x.shape[1]
    a,y,mask,rowmap=panels(f,list(x),np.zeros(width),np.ones(width))
    assert len(f)==n and mask.sum()==n and len(rowmap)==n
    model=Network(width,"LSTM").eval()
    b=a.copy(); b[:,n:]=1e6
    with torch.no_grad():
        actual=model(torch.from_numpy(a)).numpy()
        altered=model(torch.from_numpy(b)).numpy()
    np.testing.assert_array_equal(actual[:,:n],altered[:,:n])
    f["target"]=np.nan
    unknown,_,_,_=panels(f,list(x),np.zeros(width),np.ones(width))
    np.testing.assert_array_equal(a,unknown)
"""
    from pathlib import Path
    subprocess.run([sys.executable,"-c",script],check=True,capture_output=True,text=True,
                   cwd=Path(__file__).resolve().parents[1])
