"""Cross-fitted physical forecasts and interpretable price experiments.

Only past annual labels available before issue may fit component forecasts.
These are our own weather-based forecasts, never archived ERCOT forecasts.
"""
import json,hashlib,time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LinearRegression
from lightgbm import LGBMRegressor
from .config import ROOT,DATA,PROCESSED
from .linear_fuel import prepare
from .benchmark import canonical_load,features,model_predict,score,block_comparison
from .forecast_engine import admissible_price_rows
from .renewable_weather import SITES
OUT=ROOT/"reports/regional_sum/da"
COMPONENT_OUT=ROOT/"reports/power_components"
TARGETS=["load","wind","solar"]

def daylight(times,lat,lon):
    """NOAA fractional-year solar geometry at interval midpoint; not irradiance."""
    t=pd.DatetimeIndex(pd.to_datetime(times,utc=True))+pd.Timedelta(minutes=30)
    h=t.hour.to_numpy()+t.minute.to_numpy()/60
    gamma=2*np.pi/(365+t.is_leap_year.astype(int))*(t.dayofyear.to_numpy()-1+(h-12)/24)
    eq=229.18*(.000075+.001868*np.cos(gamma)-.032077*np.sin(gamma)-.014615*np.cos(2*gamma)-.040849*np.sin(2*gamma))
    dec=.006918-.399912*np.cos(gamma)+.070257*np.sin(gamma)-.006758*np.cos(2*gamma)+.000907*np.sin(2*gamma)-.002697*np.cos(3*gamma)+.00148*np.sin(3*gamma)
    ha=np.deg2rad((h*60+eq+4*lon)/4-180); phi=np.deg2rad(lat)
    return np.maximum(0,np.sin(phi)*np.sin(dec)+np.cos(phi)*np.cos(dec)*np.cos(ha))

def regional_frame():
    folder=DATA/"processed/renewable_weather_daily"
    files=sorted(folder.glob("*.parquet"))
    ledger=pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
    for col in ["issue_at_utc","delivery_start_utc","available_at_utc"]:
        ledger[col]=pd.to_datetime(ledger[col],utc=True)
    if ledger.duplicated(["issue_at_utc","delivery_start_utc","feature","location"]).any(): raise ValueError("Duplicate regional forecast")
    if (ledger.available_at_utc>ledger.issue_at_utc).any(): raise ValueError("Future regional forecast")
    counts=ledger.groupby(["issue_at_utc","delivery_start_utc"]).size()
    if not counts.eq(10).all(): raise ValueError("Incomplete wind/cloud point coverage")
    ledger["column"]=ledger.feature+"_"+ledger.location
    wide=ledger.pivot(index=["issue_at_utc","delivery_start_utc"],columns="column",values="value").reset_index()
    base,frame=prepare()
    frame=frame.merge(wide,on=["issue_at_utc","delivery_start_utc"],validate="one_to_one")
    for name,(lat,lon) in SITES.items():
        d=daylight(frame.delivery_start_utc,lat,lon)
        frame["daylight_"+name]=d
        frame["cloud_daylight_"+name]=d*(1-frame["total_cloud_cover_forecast_pct_"+name]/100)
    # Only complete local operating days, native 23/24/25 hours.
    expected=base.groupby("delivery_date").size()
    counts=frame.groupby("delivery_date").size()
    dates=counts[counts.eq(expected.reindex(counts.index))].index
    return frame[frame.delivery_date.isin(dates)].sort_values("delivery_start_utc").reset_index(drop=True)

def annual_generation():
    """Annual load+generation labels from independently dated primary files."""
    root=DATA/"raw/generation_year_archives"; frames=[]; sources=[]
    base=canonical_load()
    # Original 2022 generation workbook has Last-Modified 7 March 2023.
    meta=json.loads((root/"fuel2022_metadata.json").read_text())
    stamp=pd.Timestamp(meta["headers"]["Last-Modified"])
    if stamp>pd.Timestamp("2023-03-08",tz="UTC"): raise ValueError("2022 generation revision is too late")
    loadmeta=json.loads((root/"load2022_metadata.json").read_text())
    loadstamp=pd.Timestamp(loadmeta["headers"]["Last-Modified"])
    if loadstamp>pd.Timestamp("2023-03-08",tz="UTC"): raise ValueError("2022 load revision is too late")
    rows=[]
    book=pd.ExcelFile(root/"fuel2022.xlsx")
    for sheet in ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]:
        data=pd.read_excel(book,sheet_name=sheet)
        for _,r in data[data.Fuel.isin(["Wind","Solar"])].iterrows():
            cols=[c for c in data if ":" in str(c)]
            if not np.isclose(pd.to_numeric(r[cols]).sum(),float(r.Total),rtol=1e-6,atol=.1): raise ValueError("Generation energy reconciliation")
            for he in range(1,25):
                names=[f"{he-1}:15",f"{he-1}:30",f"{he-1}:45",f"{he}:00" if he<24 else "0:00"]
                vals=pd.to_numeric(r[names])
                if vals.isna().all(): continue
                if vals.isna().any(): raise ValueError("Partial generation hour")
                rows.append({"delivery_date":pd.Timestamp(r.Date),"hour_ending":he,"repeat":False,"fuel":r.Fuel.lower(),"value":float(vals.sum())})
            names=["01:15 (DST)","01:30 (DST)","01:45 (DST)","02:00 (DST)"]
            if set(names).issubset(r.index) and r[names].notna().all():
                rows.append({"delivery_date":pd.Timestamp(r.Date),"hour_ending":2,"repeat":True,"fuel":r.Fuel.lower(),"value":float(pd.to_numeric(r[names]).sum())})
    gen=pd.DataFrame(rows).pivot(index=["delivery_date","hour_ending","repeat"],columns="fuel",values="value").reset_index()
    part=base[base.delivery_date.dt.year.eq(2022)].merge(gen,on=["delivery_date","hour_ending","repeat"],validate="one_to_one")
    if len(part)!=8760: raise ValueError("2022 generation native-hour mismatch")
    part["load"]=part.ercot_load_mw
    part["labels_available_at_utc"]=pd.Timestamp("2023-03-08",tz="UTC")
    frames.append(part[["delivery_start_utc","load","wind","solar","labels_available_at_utc"]])
    sources.append({"year":2022,"path":"fuel2022.xlsx","available_at_utc":"2023-03-08T00:00:00Z","generation_last_modified":str(stamp),"load_last_modified":str(loadstamp),"sha256":meta["sha256"]})
    docs=json.loads((root/"listing.json").read_text())["ListDocsByRptTypeRes"]["DocumentList"]
    for year in [2023,2024]:
        file=root/(str(year)+(".xlsx" if year==2023 else ".zip"))
        doc=next(x["Document"] for x in docs if str(year)+"_Hourly" in x["Document"]["FriendlyName"])
        a=pd.read_excel(file,sheet_name="Wind Data"); b=pd.read_excel(file,sheet_name="Solar Data")
        grid=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="h",inclusive="left",tz="America/Chicago").tz_convert("UTC")
        local=(grid+pd.Timedelta(hours=1)).tz_convert("America/Chicago").tz_localize(None)
        # Workbook hour-ending clocks can repeat at DST; UTC order preserves both.
        if len(a)!=len(grid) or len(b)!=len(grid) or not np.array_equal(pd.to_datetime(a["Time (Hour-Ending)"]).to_numpy(),local.to_numpy()) or not np.array_equal(pd.to_datetime(b["Time (Hour-Ending)"]).to_numpy(),local.to_numpy()):
            raise ValueError("Annual generation UTC/local hour-ending mismatch")
        if not np.allclose(a["ERCOT.LOAD"],b["ERCOT.LOAD"]): raise ValueError("Annual load mismatch")
        loadmeta=json.loads((root/f"load{year}_metadata.json").read_text())
        load_available=pd.Timestamp(loadmeta["headers"]["Last-Modified"]).tz_convert("UTC")
        native=base[base.delivery_date.dt.year.eq(year)].set_index("delivery_start_utc").reindex(grid).ercot_load_mw.to_numpy()
        frame=pd.DataFrame({"delivery_start_utc":grid,"load":native,"wind":a["ERCOT.WIND.GEN"].to_numpy(),"solar":b["ERCOT.PVGR.GEN"].to_numpy(),"labels_available_at_utc":max(pd.Timestamp(doc["PublishDate"]).tz_convert("UTC"),load_available)})
        frames.append(frame); sources.append({"year":year,"path":file.name,"publication":doc["PublishDate"],"DocID":doc["DocID"],"sha256":hashlib.sha256(file.read_bytes()).hexdigest()})
    result=pd.concat(frames,ignore_index=True)
    if not np.isfinite(result[TARGETS]).all().all(): raise ValueError("Missing generation training label")
    COMPONENT_OUT.mkdir(parents=True,exist_ok=True)
    (COMPONENT_OUT/"component_training_sources.json").write_text(json.dumps(sources,indent=2))
    return result

def component_x(frame):
    x=pd.DataFrame(features(frame,"fourier"),index=frame.index,columns=[f"calendar_{i}" for i in range(20)])
    for c in frame:
        if c.startswith(("temperature_","wind_speed_","total_cloud_","daylight_","cloud_daylight_")):
            x[c]=frame[c].to_numpy()
            if c.startswith("temperature_"):
                x[c+"_hdd"]=np.maximum(18-frame[c],0).to_numpy()
                x[c+"_cdd"]=np.maximum(frame[c]-18,0).to_numpy()
            if c.startswith("wind_speed_"):
                x[c+"_square"]=frame[c].to_numpy()**2
                x[c+"_cube"]=frame[c].to_numpy()**3
    from .regional_history import regional_columns
    for column in regional_columns(frame):x[column]=frame[column].to_numpy()
    if not np.isfinite(x.to_numpy()).all(): raise ValueError("Missing component predictor")
    return x

def components():
    COMPONENT_OUT.mkdir(parents=True,exist_ok=True)
    frame=regional_frame(); labels=annual_generation()
    joined=frame.merge(labels,on="delivery_start_utc",validate="one_to_one")
    outputs=[]; metrics=[]; audit=[]
    for year in [2023,2024,2025]:
        test=frame[frame.delivery_date.between(f"{year}-04-01" if year==2023 else f"{year}-02-01",f"{year}-12-31")].copy()
        train=joined[joined.delivery_date.dt.year.lt(year)].copy()
        if train.empty or test.empty: raise ValueError("Insufficient physical forecast history")
        if (train.labels_available_at_utc>test.issue_at_utc.min()).any(): raise ValueError("Component labels unavailable at forecast issue")
        x,xf=component_x(train),component_x(test)
        for target in TARGETS:
            # Fixed modest nonlinear weather model; no price-based tuning.
            model=LGBMRegressor(objective="regression_l1",n_estimators=250,num_leaves=15,min_child_samples=72,learning_rate=.04,n_jobs=2,verbosity=-1,random_state=17)
            annual_means=train.groupby(train.delivery_date.dt.year)[target].mean()
            # Only completed, published training years determine the growth estimate.
            # Normalize historical levels so a tree need not extrapolate time splits.
            slope=float(np.polyfit(annual_means.index.to_numpy(),annual_means.to_numpy(),1)[0]) if len(annual_means)>1 else 0.
            level=max(1.,float(annual_means.iloc[-1])+slope)
            normalization=train.delivery_date.dt.year.map(annual_means).to_numpy()
            model.fit(x,train[target].to_numpy()/normalization)
            values=np.maximum(0,model.predict(xf)*level)
            test["forecast_"+target+"_mw"]=values
            joblib.dump({"estimator":model,"features":list(x),"target":target,"label_publication_max":str(train.labels_available_at_utc.max()),"train_end":str(train.delivery_date.max()),"forecast_year":year,"annual_mean_projection_mw":level,"annual_means":{str(k):float(v) for k,v in annual_means.items()},"annual_slope_mw":slope},COMPONENT_OUT/f"component_{year}_{target}.joblib")
        test["forecast_net_load_mw"]=test.forecast_load_mw-test.forecast_wind_mw-test.forecast_solar_mw
        test["component_train_end"]=str(train.delivery_date.max().date())
        test["component_labels_available_at_utc"]=train.labels_available_at_utc.max()
        outputs.append(test)
        audit.append({"year":year,"n_train":len(train),"n_forecast":len(test),"first_issue":str(test.issue_at_utc.min()),"last_training_delivery":str(train.delivery_start_utc.max()),"labels_available":str(train.labels_available_at_utc.max()),"features":list(x)})
        print("Physical component forecasts",year,len(test),flush=True)
    output=pd.concat(outputs,ignore_index=True)
    truth=pd.read_parquet(PROCESSED/"ercot_hourly_research.parquet")
    truth=truth[["delivery_start_utc","actual_load_mw","actual_wind_mw","actual_solar_mw"]]
    check=output.merge(truth,on="delivery_start_utc",validate="one_to_one")
    for year,g in check.groupby(check.delivery_date.dt.year):
        for target in TARGETS:
            metrics.append({"year":int(year),"target":target,**score(g["actual_"+target+"_mw"].to_numpy(),g["forecast_"+target+"_mw"].to_numpy())})
    output.to_parquet(DATA/"feature_store/own_physical_forecasts.parquet",index=False)
    pd.DataFrame(metrics).to_csv(COMPONENT_OUT/"component_metrics.csv",index=False)
    (COMPONENT_OUT/"components.json").write_text(json.dumps({"status":"completed","folds":audit,"semantics":"Own independently cross-fitted MW forecasts, not ERCOT published forecasts. Training uses past annual load/generation labels with source publication checks; no same-delivery actual generation as input.","limits":"Annual files may have revisions not reconstructable from today's archive. Five geographic weather proxies, no asset capacity weights; no known future capacity additions or outages.","solar_geometry_source":"https://gml.noaa.gov/grad/solcalc/solareqns.PDF","radiation":"Cloud and solar geometry proxies; missing HRRR Zarr radiation is not zero filled.","growth":"Normalize each past annual target by that past annual mean; forecast next annual mean using a straight line through completed past years (one available year: zero trend). All level estimates use only publication-admitted training labels, never future actual capacity or volumes. A deliberately simple growth forecast, not known capacity."},indent=2))
    return output

TEMPERATURES = ["temperature_Austin", "temperature_DFW", "temperature_Houston", "temperature_SanAntonio"]


def price_x(frame,group,include_raw_temperature=False):
    x=pd.DataFrame(features(frame,"fourier"),index=frame.index,columns=[f"calendar_{i}" for i in range(20)])
    if group=="calendar": return x
    for c in ["gas_usd_mmbtu","gas_age_days"]+TEMPERATURES:
        if c not in TEMPERATURES or include_raw_temperature:
            x[c]=frame[c].to_numpy()
        if c.startswith("temperature_"):
            x[c+"_hdd"]=np.maximum(18-frame[c],0).to_numpy()
            x[c+"_cdd"]=np.maximum(frame[c]-18,0).to_numpy()
    if group in ["components","netload"]:
        names=["load","wind","solar"] if group=="components" else ["net_load"]
        for name in names:
            values=frame["forecast_"+name+"_mw"].to_numpy()/1000
            x["forecast_"+name+"_gw"]=values
        net=frame.forecast_net_load_mw.to_numpy()/1000
        # Fixed physical thresholds, not fit to development outcomes.
        for knot in [30,40,50,60]:
            x["netload_above_"+str(knot)+"_gw"]=np.maximum(net-knot,0)
        x["gas_x_netload"]=frame.gas_usd_mmbtu.to_numpy()*net
    from .regional_history import regional_columns
    for column in regional_columns(frame):x[column]=frame[column].to_numpy()
    return x

def fit_price(train,group,transform="asinh",ridge=False):
    x=price_x(train,group); y=train.target.to_numpy()
    if transform=="asinh": y=np.arcsinh(y/20)
    estimator=make_pipeline(StandardScaler(),Ridge(alpha=10) if ridge else LinearRegression())
    estimator.fit(x,y)
    return {"estimator":estimator,"features":list(x),"group":group,"transform":transform}

def predict_price(bundle,frame):
    legacy = any(c in TEMPERATURES for c in bundle["features"])
    values=bundle["estimator"].predict(price_x(frame,bundle["group"],include_raw_temperature=legacy))
    if bundle["transform"]=="asinh": values=20*np.sinh(values)
    if not np.isfinite(values).all(): raise ValueError("Nonfinite price forecast")
    return values

def price_run():
    OUT.mkdir(parents=True,exist_ok=True)
    from .regional_history import optional_regions
    frame=optional_regions(pd.read_parquet(DATA/"feature_store/own_physical_forecasts.parquet"))
    archive=json.loads((DATA/"raw/prices/manifest.json").read_text())
    outputs=[]; metrics=[]; specs=[("seasonal_ols", "calendar","raw",False),("seasonal_ols_asinh","calendar","asinh",False),
        ("weather_gas_ols_asinh","weather","asinh",False),("physical_ols","components","raw",False),
        ("physical_ols_asinh","components","asinh",False),("netload_ols_asinh","netload","asinh",False),
        ("physical_ridge_asinh","components","asinh",True)]
    for year in [2024,2025]:
        test=frame[frame.delivery_date.dt.year.eq(year)].copy()
        train=frame[frame.delivery_date.dt.year.lt(year)].copy()
        if len(admissible_price_rows(train,archive,test.issue_at_utc.min()))!=len(train): raise ValueError("Downstream fit price label unavailable")
        if not (pd.to_datetime(train.component_train_end)<train.delivery_date).all(): raise ValueError("In-sample component forecast used for price fit")
        for name,group,transform,ridge in [("weekday_hour_median",None,None,False)]+specs+[("physical_lightgbm",None,None,False)]:
            started=time.monotonic()
            if name=="weekday_hour_median":
                values=model_predict(name,train,test); bundle={"train":train,"model":name}
            elif name=="physical_lightgbm":
                x,xf=price_x(train,"components"),price_x(test,"components")
                estimator=LGBMRegressor(objective="quantile",alpha=.5,n_estimators=200,num_leaves=15,min_child_samples=72,learning_rate=.04,n_jobs=2,verbosity=-1,random_state=17)
                estimator.fit(x,train.target)
                values=estimator.predict(xf); bundle={"estimator":estimator,"features":list(x),"group":"components","transform":"raw"}
            else:
                bundle=fit_price(train,group,transform,ridge); values=predict_price(bundle,test)
                names=bundle["features"]; coef=bundle["estimator"][-1].coef_/bundle["estimator"][0].scale_
                pd.DataFrame({"feature":names,"coefficient_unscaled_input":coef,"response_scale":"asinh(price/20)" if transform=="asinh" else "USD/MWh"}).to_csv(OUT/f"{year}_{name}_coefficients.csv",index=False)
            joblib.dump(bundle,OUT/f"price_{year}_{name}.joblib")
            p=test[["delivery_date","delivery_start_utc","issue_at_utc","hour_ending","repeat"]].copy()
            p["actual"],p["prediction"],p["model"]=test.target.to_numpy(),values,name
            p["split"]="validation_2024" if year==2024 else "development_2025"
            p["target_name"],p["track"]="north_hub_da_usd_mwh","cross_fitted_physical_forecasts"
            # Prior genuinely OOS errors; no interval claim for the first validation.
            p["lower90"],p["upper90"]=np.nan,np.nan
            if year==2025:
                prior=next(g for g in outputs if g.model.iloc[0]==name)
                errors=np.abs(prior.actual-prior.prediction)
                q=float(np.quantile(errors,min(1,np.ceil((len(errors)+1)*.9)/len(errors)),method="higher"))
                p["lower90"],p["upper90"]=values-q,values+q
            outputs.append(p)
            metrics.append({"year":year,"model":name,"n_train":len(train),"seconds":time.monotonic()-started,**score(p.actual.to_numpy(),values)})
            print("Physical price",year,name,metrics[-1]["mae"],flush=True)
    predictions=pd.concat(outputs,ignore_index=True); scores=pd.DataFrame(metrics)
    predictions.to_csv(OUT/"hourly_predictions.csv",index=False); scores.to_csv(OUT/"metrics.csv",index=False)
    block_comparison(predictions,track="cross_fitted_physical_forecasts").to_csv(OUT/"statistical_comparisons.csv",index=False)
    selected=str(scores[scores.year.eq(2024)].sort_values(["mae","model"]).iloc[0].model)
    selected_ols=str(scores[scores.year.eq(2024)&scores.model.str.contains("ols")].sort_values(["mae","model"]).iloc[0].model)
    (OUT/"run.json").write_text(json.dumps({"status":"completed","selected_on_2024":selected,"selected_ols_on_2024":selected_ols,
       "train":"Price model fits only preceding years of historically out-of-sample own load/wind/solar forecasts. The 2023 component model uses 2022 labels admitted after March7; first downstream training forecasts April2023.",
       "validation":"February–December2024, price fit on April–December2023; own component models fit through2023 with January publication checks.",
       "development":"February–December2025, price fit on 2023–2024 historical OOF physical forecasts; own component models fit through2024. Previously inspected development, not fresh test.",
       "features":"Daily/weekly/annual Fourier terms; four forecast temperatures, Henry Hub vintage; separate predicted load/wind/solar or forecast net load with fixed scarcity hinges and gas interaction. No realized future quantities.",
       "intervals":"2025 bands use 2024 OOS residuals. 2024 has no bands; no false finite-sample coverage guarantee.",
       "asinh":"Inverse transformed OLS location, not necessarily a conditional dollar mean. Negative prices supported.",
       "limits":"No outages, reserves, transmission, forecast-vintage capacity additions or news. Annual label revisions incompletely certified. 2026 remains unscored."},indent=2))
    print(scores.sort_values(["year","mae"]).to_string(index=False),flush=True)
    return scores

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("stage",choices=["components","prices"])
    a=parser.parse_args()
    components() if a.stage=="components" else price_run()
