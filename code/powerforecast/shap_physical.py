"""Faithful dollar-output SHAP for physical-input price models."""
import json
import joblib
import numpy as np
import pandas as pd
from .config import ROOT,DATA
from .physical_price import price_x
from .shapley import exact_group_shap,save_explanation
from .shap_neural import catalog_record
OUT=ROOT/"reports/regional_sum/da"
SHAP_OUT=ROOT/"reports/regional_sum/shap"
TEMPS=["temperature_Austin","temperature_DFW","temperature_Houston","temperature_SanAntonio"]
RAW=[f"calendar_{i}" for i in range(20)]+["gas_usd_mmbtu","gas_age_days"]+TEMPS+["forecast_load_gw","forecast_wind_gw","forecast_solar_gw"]
NAMES=["Calendar seasonality","Henry Hub gas vintage"]+["Forecast "+s+" temperature" for s in ["Austin","DFW","Houston","San Antonio"]]+["Forecast load","Forecast wind","Forecast solar"]
GROUPS=[list(range(20)),[20,21],[22],[23],[24],[25],[26],[27],[28]]


def configure_regions():
    from .regional_history import FEATURES
    if FEATURES[0] not in RAW:
        start = len(RAW)
        RAW.extend(FEATURES)
        GROUPS.append(list(range(start, len(RAW))))
        NAMES.append("Published regional history")

def raw_inputs(frame):
    x=price_x(frame,"components",include_raw_temperature=True)
    return x[RAW].to_numpy()

def engineer(raw,group):
    a=pd.DataFrame(np.asarray(raw,dtype=float),columns=RAW)
    x=a[[f"calendar_{i}" for i in range(20)]].copy()
    if group=="calendar": return x
    for c in ["gas_usd_mmbtu","gas_age_days"]+TEMPS:
        if c not in TEMPS:
            x[c]=a[c]
        if c.startswith("temperature_"):
            x[c+"_hdd"]=np.maximum(18-a[c],0)
            x[c+"_cdd"]=np.maximum(a[c]-18,0)
    if group in ["components","netload"]:
        net=a.forecast_load_gw-a.forecast_wind_gw-a.forecast_solar_gw
        if group=="components":
            for name in ["load","wind","solar"]: x["forecast_"+name+"_gw"]=a["forecast_"+name+"_gw"]
        else: x["forecast_net_load_gw"]=net
        for knot in [30,40,50,60]: x["netload_above_"+str(knot)+"_gw"]=np.maximum(net-knot,0)
        x["gas_x_netload"]=a.gas_usd_mmbtu*net
    if len(RAW) > 29:
        for c in RAW[29:]: x[c] = a[c]
    return x

def run_tabular():
    from .regional_history import optional_regions
    frame=optional_regions(pd.read_parquet(DATA/"feature_store/own_physical_forecasts.parquet"))
    if any(c.startswith("region_history_") for c in frame): configure_regions()
    train=frame[frame.delivery_date.dt.year.lt(2025)].reset_index(drop=True)
    future=frame[frame.delivery_date.dt.year.eq(2025)].reset_index(drop=True)
    # Fixed dates across seasons plus DST and cold-price event; not high-error selection.
    wanted=["2025-02-20","2025-03-09","2025-04-15","2025-05-15","2025-06-15","2025-07-15","2025-08-15","2025-09-15","2025-10-15","2025-11-02","2025-12-15"]
    cases=future[future.delivery_date.isin(pd.to_datetime(wanted))].reset_index(drop=True)
    background=train.sample(n=8,random_state=17).sort_values("delivery_start_utc")
    raw,bg=raw_inputs(cases),raw_inputs(background)
    np.testing.assert_allclose(engineer(raw,"components").to_numpy(),price_x(cases,"components").to_numpy(),rtol=1e-12,atol=1e-10)
    predicted=pd.read_csv(OUT/"hourly_predictions.csv")
    records=[]
    for name in predicted.model.unique():
        bundle=joblib.load(OUT/f"price_2025_{name}.joblib")
        if name=="weekday_hour_median":
            a=cases[["weekday","hour"]].astype(int).to_numpy(); b=background[["weekday","hour"]].astype(int).to_numpy()
            lookup=train.groupby(["weekday","hour"]).target.median().to_dict()
            def predict(z):
                return np.array([lookup.get((str(int(d)),str(int(h))),train.target.mean()) for d,h in z])
            groups,names,display=([[0],[1]],["Weekday","Hour ending"],a)
        else:
            a,b=raw,bg; groups,names,display=GROUPS,NAMES,np.column_stack([a[:,g].mean(axis=1) for g in GROUPS])
            def predict(z):
                x=engineer(z,bundle["group"])
                np.testing.assert_array_equal(x.columns,bundle["features"])
                y=bundle["estimator"].predict(x)
                return 20*np.sinh(y) if bundle["transform"]=="asinh" else y
        expected=predicted[predicted.model.eq(name)&predicted.split.eq("development_2025")].copy()
        expected["delivery_start_utc"]=pd.to_datetime(expected.delivery_start_utc,utc=True)
        expected=cases[["delivery_start_utc"]].merge(expected,on="delivery_start_utc",validate="one_to_one").prediction.to_numpy()
        parity=float(np.max(np.abs(predict(a)-expected)))
        np.testing.assert_allclose(predict(a),expected,rtol=1e-7,atol=1e-5)
        values,base,pred,_=exact_group_shap(predict,a,b,groups)
        folder=SHAP_OUT/("physical_"+name)
        meta=save_explanation(folder,"physical_"+name,names,values[:,:,0],base[:,0],pred[:,0],display,
            {"scope":"2025 development; own OOF physical forecasts and published gas/weather","method":"Exact grouped interventional Shapley enumeration on model-dollar output; derived net load, hinges and gas interactions recomputed for every coalition.","background":"8 fixed-seed training hours from 2023–2024 OOF physical forecasts","groups":"Calendar Fourier basis together; each forecast temperature; gas+age; own forecast load, wind and solar separately.","colors":"Group mean for calendar/gas; actual raw predictor for single physical/temperature groups. Calendar color is only a numerical group summary.","native_prediction_max_error_usd_mwh":parity,"limitations":"Interventional replacements can be unusual under correlated physical quantities; not causal. Explanations concern the reconstructed own-forecast model, not archived ERCOT forecasts."})
        records.append(catalog_record(folder,meta)); print("Physical SHAP",name,flush=True)
    path=SHAP_OUT/"physical_index.json"
    existing=json.loads(path.read_text())["records"] if path.exists() else []
    records += [r for r in existing if r["model_id"] in ["physical_physical_MLP","physical_physical_LSTM"]]
    path.write_text(json.dumps({"records":records,"failures":[]},indent=2))
    return records

def run_neural(architectures=("MLP", "LSTM")):
    import torch
    from .physical_neural import Network
    torch.set_num_threads(1)
    from .regional_history import optional_regions
    frame=optional_regions(pd.read_parquet(DATA/"feature_store/own_physical_forecasts.parquet"))
    if any(c.startswith("region_history_") for c in frame): configure_regions()
    wanted=["2025-02-20","2025-03-09","2025-07-15","2025-11-02"]
    backgrounds=["2023-04-15","2023-07-15","2023-10-15","2023-12-15"]
    def matrix(dates):
        values=[]; lengths=[]
        for date in dates:
            g=frame[frame.delivery_date.eq(pd.Timestamp(date))].sort_values("delivery_start_utc")
            if len(g) not in [23,24,25]: raise ValueError("Incomplete SHAP day")
            a=np.zeros((25,len(RAW))); a[:len(g)]=raw_inputs(g); values.append(a); lengths.append(len(g))
        return np.array(values),lengths
    cases,lengths=matrix(wanted); background,_=matrix(backgrounds)
    groups=[[h*len(RAW)+c for h in range(25) for c in g] for g in GROUPS]
    records=[]
    for arch in architectures:
        bundle=torch.load(OUT/f"price_2025_physical_{arch}.pt",weights_only=True,map_location="cpu")
        model=Network(len(bundle["columns"]),arch); model.load_state_dict(bundle["state_dict"]); model.eval()
        mean,scale=np.array(bundle["mean"]),np.array(bundle["scale"])
        def predict(z):
            a=z.reshape(-1,25,len(RAW)); x=engineer(a.reshape(-1,len(RAW)),"components")
            np.testing.assert_array_equal(x.columns,bundle["columns"])
            x=((x.to_numpy()-mean)/scale).reshape(-1,25,len(bundle["columns"])).astype(np.float32)
            with torch.no_grad(): return model(torch.from_numpy(x)).numpy()*100
        expected=pd.read_csv(OUT/"neural_predictions.csv")
        parity=0.
        native=predict(cases.reshape(len(cases),-1))
        for i,date in enumerate(wanted):
            e=expected[expected.model.eq("physical_"+arch)&expected.delivery_date.eq(date)].sort_values("delivery_start_utc").prediction.to_numpy()
            np.testing.assert_allclose(native[i,:lengths[i]],e,rtol=2e-5,atol=.003)
            parity=max(parity,float(np.max(np.abs(native[i,:lengths[i]]-e))))
        values,base,pred,_=exact_group_shap(predict,cases.reshape(len(cases),-1),background.reshape(len(background),-1),groups)
        v,b,p,colors=[],[],[],[]
        for i,n in enumerate(lengths):
            v.extend(values[i,:,:n].T); b.extend(base[i,:n]); p.extend(pred[i,:n])
            color=np.array([cases[i,:n,g].mean() for g in GROUPS])
            colors.extend(np.repeat(color[None,:],n,axis=0))
        folder=SHAP_OUT/("physical_physical_"+arch)
        meta=save_explanation(folder,"physical_physical_"+arch,NAMES,np.array(v),np.array(b),np.array(p),np.array(colors),
            {"scope":"2025 development; matched physical-forecast "+arch+" day-curve","method":"Exact grouped interventional Shapley over nine complete future-feature profile groups; nonlinear physical interactions recomputed per coalition.","background":"Four specified 2023 training days; no test labels or future realized generation in inputs.","horizon":"Native23/24/25 valid outputs; feature profiles aligned by physical hour index in a25-slot panel. End padding cannot affect earlier outputs in the unidirectional LSTM.","colors":"Mean raw feature or profile value over the explained day's valid hours; repeated for hourly outputs, not an hour-specific feature color.","native_prediction_max_error_usd_mwh":parity,"limitations":"Four explanation dates are illustrative, not representative global causal importance. Counterfactual profiles may mix correlated weather/generation or ragged calendars."})
        records.append(catalog_record(folder,meta)); print("Physical neural SHAP",arch,flush=True)
    path=SHAP_OUT/"physical_index.json"; prior=json.loads(path.read_text())["records"] if path.exists() else []
    prior=[r for r in prior if r["model_id"] not in ["physical_physical_MLP","physical_physical_LSTM"]]
    path.write_text(json.dumps({"records":prior+records,"failures":[]},indent=2))
    return records
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("stage",choices=["tabular","neural"]); a=parser.parse_args()
    run_tabular() if a.stage=="tabular" else run_neural()
