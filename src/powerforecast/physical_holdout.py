"""Locked 2026 evaluation: inputs and forecasts written before prices opened."""
import hashlib,io,json,time
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import joblib
from .config import ROOT,DATA
from .http import session
from .hrrr import collect_day as temperature_day,grid_for
from .renewable_weather import collect_day as regional_day,make_grid,SITES
from .physical_price import OUT,daylight,annual_generation,regional_frame,component_x,price_x,fit_price,predict_price
from .gas_vintages import URL,parse_vintage
from .linear_fuel import add_gas
from .benchmark import model_predict,score,block_comparison
from .forecast_engine import admissible_price_rows
from .prospective import interval_map
RAW=DATA/"raw/final2026"
FINAL=OUT/"final2026"

def lock_check():
    lock=json.loads((OUT/"final_test_lock.json").read_text())
    for name,digest in lock["code_sha256"].items():
        if hashlib.sha256((ROOT/"powerforecast"/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Locked modeling code changed: "+name)
    return lock

def chosen_docs():
    listing=json.loads((RAW/"listing.json").read_text())
    docs=[i["Document"] for i in listing["ListDocsByRptTypeRes"]["DocumentList"] if i["Document"]["FriendlyName"].endswith("_csv")]
    capture_day=pd.Timestamp(lock_check()["locked_at_utc"]).tz_convert("America/Chicago").date()
    pairs=[(pd.Timestamp(d["PublishDate"]).tz_convert("America/Chicago").tz_localize(None).normalize()+pd.Timedelta(days=1),d) for d in docs]
    pairs=[(day,d) for day,d in pairs if day.date()<capture_day]
    if len(set(day for day,d in pairs))!=len(pairs): raise ValueError("Duplicate final delivery day")
    return sorted(pairs,key=lambda v:v[0])

def inputs():
    lock_check(); FINAL.mkdir(parents=True,exist_ok=True)
    pairs=chosen_docs(); days=[day for day,d in pairs]
    (FINAL/"sample_dates.json").write_text(json.dumps({"dates":[str(d.date()) for d in days],"source":"DAM publication metadata+1 local day; completed days only","selected_before_price_download":True},indent=2))
    grid=grid_for(days[0]); rgrid=make_grid()
    failure=[]
    def collect(day):
        errors=[]
        for name,folder,fn,g in [("temperature","hrrr_daily",temperature_day,grid),("regional","renewable_weather_daily",regional_day,rgrid)]:
            path=DATA/"processed"/folder/(str(day.date())+".parquet")
            if path.exists(): continue
            try: fn(day,g)
            except Exception as e: errors.append({"day":str(day.date()),"kind":name,"reason":repr(e)})
        return errors
    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(collect,d) for d in days]): failure+=f.result()
    (FINAL/"weather_exclusions.json").write_text(json.dumps(failure,indent=2))
    print("Final weather",len(days),"days;",len(failure),"rejections",flush=True)
    # Isolated gas ledger: do not alter the 2021–2025 training ledger.
    client=session(); rows=[]
    for week in sorted({d-pd.Timedelta(days=d.dayofweek) for d in days}):
        vintage=week-pd.Timedelta(days=3); label=str(vintage.date()); path=RAW/("gas_"+label+".csv")
        if not path.exists():
            r=client.get(URL,params={"id":"DHHNGSP","cosd":str((vintage-pd.Timedelta(days=60)).date()),"coed":label,"vintage_date":label},timeout=45); r.raise_for_status(); parse_vintage(r.content,vintage)
            path.write_bytes(r.content); (RAW/("gas_"+label+".json")).write_text(json.dumps({"url":r.url,"sha256":hashlib.sha256(r.content).hexdigest(),"retrieved_at_utc":datetime.now(timezone.utc).isoformat()},indent=2)); time.sleep(1)
        obs,value=parse_vintage(path.read_bytes(),vintage)
        rows.append({"week_start":str(week.date()),"vintage_date":label,"observation_date":str(obs.date()),"gas_usd_mmbtu":value,"available_at_utc":(vintage+pd.Timedelta(days=2)).tz_localize("America/Chicago").tz_convert("UTC"),"source":"ALFRED DHHNGSP archived vintage","version":hashlib.sha256(path.read_bytes()).hexdigest()})
    gas=pd.DataFrame(rows); gas.to_parquet(FINAL/"gas.parquet",index=False)
    base=[]
    for d in days:
        for (he,repeat),t in interval_map(d).items():
            base.append({"delivery_date":d,"hour_ending":he,"repeat":repeat,"delivery_start_utc":t,"issue_at_utc":(d-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize("America/Chicago").tz_convert("UTC"),"month":str(d.month),"weekday":str(d.dayofweek),"hour":str(he)})
    frame=pd.DataFrame(base)
    for name,folder in [("temperature","hrrr_daily"),("regional","renewable_weather_daily")]:
        paths=[DATA/"processed"/folder/(str(d.date())+".parquet") for d in days]
        ledger=pd.concat([pd.read_parquet(p) for p in paths if p.exists()],ignore_index=True)
        if (pd.to_datetime(ledger.available_at_utc,utc=True)>pd.to_datetime(ledger.issue_at_utc,utc=True)).any(): raise ValueError("Final weather publication leakage")
        ledger["column"]=ledger.location.map(lambda s:"temperature_"+s) if name=="temperature" else ledger.feature+"_"+ledger.location
        wide=ledger.pivot(index=["delivery_start_utc","issue_at_utc"],columns="column",values="value").reset_index()
        frame=frame.merge(wide,on=["delivery_start_utc","issue_at_utc"],validate="one_to_one")
    frame=add_gas(frame,gas)
    for name,(lat,lon) in SITES.items():
        d=daylight(frame.delivery_start_utc,lat,lon); frame["daylight_"+name]=d
        frame["cloud_daylight_"+name]=d*(1-frame["total_cloud_cover_forecast_pct_"+name]/100)
    expected=pd.DataFrame(base).groupby("delivery_date").size(); counts=frame.groupby("delivery_date").size()
    admitted=counts[counts.eq(expected.reindex(counts.index))].index
    frame=frame[frame.delivery_date.isin(admitted)].sort_values("delivery_start_utc").reset_index(drop=True)
    if frame.empty: raise ValueError("No complete final input days")
    frame["target"]=np.nan # Inference functions never access unknown test labels.
    frame.to_parquet(FINAL/"inputs_before_prices.parquet",index=False)
    # Public original annual 2025 generation labels, published January2026.
    docs=json.loads((DATA/"raw/generation_year_archives/listing.json").read_text())["ListDocsByRptTypeRes"]["DocumentList"]
    doc=next(x["Document"] for x in docs if "2025_Hourly" in x["Document"]["FriendlyName"])
    path=RAW/"generation2025.xlsx"
    if not path.exists():
        r=client.get("https://www.ercot.com/misdownload/servlets/mirDownload",params={"doclookupId":doc["DocID"]},timeout=90); r.raise_for_status()
        if r.content[:2]!=b"PK": raise ValueError("Annual generation download is not XLSX")
        path.write_bytes(r.content)
    (RAW/"generation2025_metadata.json").write_text(json.dumps({**doc,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()},indent=2))
    return frame

def component_forecasts():
    from lightgbm import LGBMRegressor
    lock_check()
    future=pd.read_parquet(FINAL/"inputs_before_prices.parquet")
    frame=regional_frame() # Only 2021–2025 canonical price rows; no 2026 truth.
    labels=annual_generation()
    a=pd.read_excel(RAW/"generation2025.xlsx",sheet_name="Wind Data"); b=pd.read_excel(RAW/"generation2025.xlsx",sheet_name="Solar Data")
    grid=pd.date_range("2025-01-01","2026-01-01",freq="h",inclusive="left",tz="America/Chicago").tz_convert("UTC")
    ends=(grid+pd.Timedelta(hours=1)).tz_convert("America/Chicago").tz_localize(None)
    if len(a)!=len(grid) or not np.array_equal(pd.to_datetime(a["Time (Hour-Ending)"]).to_numpy(),ends.to_numpy()) or not np.array_equal(pd.to_datetime(b["Time (Hour-Ending)"]).to_numpy(),ends.to_numpy()): raise ValueError("2025 generation hour-ending mismatch")
    doc=json.loads((RAW/"generation2025_metadata.json").read_text())
    from .benchmark import canonical_load
    native=canonical_load().set_index("delivery_start_utc").reindex(grid).ercot_load_mw.to_numpy()
    loadmeta=json.loads((DATA/"raw/generation_year_archives/load2025_metadata.json").read_text())
    load_available=pd.Timestamp(loadmeta["headers"]["Last-Modified"]).tz_convert("UTC")
    extra=pd.DataFrame({"delivery_start_utc":grid,"load":native,"wind":a["ERCOT.WIND.GEN"].to_numpy(),"solar":b["ERCOT.PVGR.GEN"].to_numpy(),"labels_available_at_utc":max(pd.Timestamp(doc["PublishDate"]).tz_convert("UTC"),load_available)})
    labels=pd.concat([labels,extra],ignore_index=True)
    train=frame.merge(labels,on="delivery_start_utc",validate="one_to_one")
    if (train.labels_available_at_utc>future.issue_at_utc.min()).any(): raise ValueError("2026 component training label unavailable")
    x,xf=component_x(train),component_x(future)
    for target in ["load","wind","solar"]:
        means=train.groupby(train.delivery_date.dt.year)[target].mean()
        slope=float(np.polyfit(means.index.to_numpy(),means.to_numpy(),1)[0]) if len(means)>1 else 0.
        level=max(1.,float(means.iloc[-1])+slope)
        model=LGBMRegressor(objective="regression_l1",n_estimators=250,num_leaves=15,min_child_samples=72,learning_rate=.04,n_jobs=2,verbosity=-1,random_state=17)
        model.fit(x,train[target].to_numpy()/train.delivery_date.dt.year.map(means).to_numpy())
        future["forecast_"+target+"_mw"]=np.maximum(0,model.predict(xf)*level)
        joblib.dump({"estimator":model,"features":list(x),"annual_mean_projection_mw":level,"target":target,"train_end":str(train.delivery_date.max())},FINAL/f"component_2026_{target}.joblib")
    future["forecast_net_load_mw"]=future.forecast_load_mw-future.forecast_wind_mw-future.forecast_solar_mw
    future.to_parquet(FINAL/"physical_inputs_before_prices.parquet",index=False)
    print("Final physical input hours",len(future),flush=True)

def tabular_forecasts():
    from lightgbm import LGBMRegressor
    lock=lock_check(); train=pd.read_parquet(DATA/"feature_store/own_physical_forecasts.parquet")
    test=pd.read_parquet(FINAL/"physical_inputs_before_prices.parquet")
    archive=json.loads((DATA/"raw/prices/manifest.json").read_text())
    if len(admissible_price_rows(train,archive,test.issue_at_utc.min()))!=len(train): raise ValueError("2026 price fit publication leakage")
    if not (pd.to_datetime(train.component_train_end)<train.delivery_date).all(): raise ValueError("In-sample physical forecasts")
    outputs=[]
    for name in [m for m in lock["models"] if m not in ["physical_MLP","physical_LSTM"]]:
        if name=="weekday_hour_median":
            values=model_predict(name,train,test); bundle={"train":train,"model":name}
        elif name=="physical_lightgbm":
            x,xf=price_x(train,"components"),price_x(test,"components")
            model=LGBMRegressor(objective="quantile",alpha=.5,n_estimators=200,num_leaves=15,min_child_samples=72,learning_rate=.04,n_jobs=2,verbosity=-1,random_state=17)
            model.fit(x,train.target); values=model.predict(xf); bundle={"estimator":model,"group":"components","transform":"raw","features":list(x)}
        else:
            bundle=fit_price(train,"components","raw" if name=="physical_ols" else "asinh",name=="physical_ridge_asinh"); values=predict_price(bundle,test)
        bundle["training_end"]=str(train.delivery_date.max()); bundle["locked_at_utc"]=lock["locked_at_utc"]
        joblib.dump(bundle,FINAL/("price_2026_"+name+".joblib"))
        p=test[["delivery_date","delivery_start_utc","issue_at_utc","hour_ending","repeat"]].copy()
        p["prediction"],p["model"]=values,name
        previous=pd.read_csv(OUT/"hourly_predictions.csv"); previous=previous[previous.split.eq("development_2025")&previous.model.eq(name)]
        errors=np.abs(previous.actual-previous.prediction); q=float(np.quantile(errors,min(1,np.ceil((len(errors)+1)*.9)/len(errors)),method="higher"))
        p["lower90"],p["upper90"]=values-q,values+q
        outputs.append(p)
    result=pd.concat(outputs,ignore_index=True); result.to_csv(FINAL/"tabular_predictions_before_prices.csv",index=False)
    print("Final numeric predictions saved before opening final target prices",len(result),flush=True)

def neural_forecasts():
    import torch
    from .physical_neural import Network,panels,fitted_predict
    lock=lock_check(); torch.set_num_threads(1)
    train=pd.read_parquet(DATA/"feature_store/own_physical_forecasts.parquet").reset_index(drop=True)
    test=pd.read_parquet(FINAL/"physical_inputs_before_prices.parquet").reset_index(drop=True)
    archive=json.loads((DATA/"raw/prices/manifest.json").read_text())
    if len(admissible_price_rows(train,archive,test.issue_at_utc.min()))!=len(train): raise ValueError("Final neural label publication leakage")
    x=price_x(train,"components"); cols=list(x); mean=x.mean().to_numpy(); scale=x.std(ddof=0).to_numpy(); scale[scale<1e-8]=1
    tx,ty,mask,_=panels(train,cols,mean,scale); tensors=[torch.from_numpy(z) for z in [tx,ty,mask]]
    outputs=[]
    for arch in ["MLP","LSTM"]:
        torch.manual_seed(17); rng=np.random.default_rng(17); model=Network(len(cols),arch)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4)
        history=[]
        for step in range(1000):
            ix=rng.choice(len(tx),size=min(32,len(tx)),replace=False)
            optimizer.zero_grad(); loss=(torch.abs(model(tensors[0][ix])-tensors[1][ix])*tensors[2][ix]).sum()/tensors[2][ix].sum()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            if step%25==0 or step==999: history.append({"step":step+1,"training_mae_usd_mwh":float(loss.detach())*100})
        bundle={"architecture":arch,"columns":cols,"mean":mean.tolist(),"scale":scale.tolist(),"state_dict":model.state_dict(),"year":2026,"train_end":str(train.delivery_date.max()),"steps":1000,"locked_at_utc":lock["locked_at_utc"]}
        torch.save(bundle,FINAL/f"price_2026_physical_{arch}.pt")
        pd.DataFrame(history).to_csv(FINAL/f"{arch}_training.csv",index=False)
        values=fitted_predict(bundle,test)
        p=test[["delivery_date","delivery_start_utc","issue_at_utc","hour_ending","repeat"]].copy(); p["prediction"],p["model"]=values,"physical_"+arch
        old=pd.read_csv(OUT/"neural_predictions.csv"); old=old[old.split.eq("development_2025")&old.model.eq("physical_"+arch)]
        errors=np.abs(old.actual-old.prediction); q=float(np.quantile(errors,min(1,np.ceil((len(errors)+1)*.9)/len(errors)),method="higher"))
        p["lower90"],p["upper90"]=values-q,values+q; outputs.append(p)
    result=pd.concat(outputs,ignore_index=True); result.to_csv(FINAL/"neural_predictions_before_prices.csv",index=False)
    # Hash all forecasts before opening any 2026 target file.
    paths=[FINAL/"tabular_predictions_before_prices.csv",FINAL/"neural_predictions_before_prices.csv",FINAL/"physical_inputs_before_prices.parquet"]
    (FINAL/"predictions_frozen.json").write_text(json.dumps({"created_at_utc":datetime.now(timezone.utc).isoformat(),"locked_at_utc":lock["locked_at_utc"],"hashes":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},"prices_opened":False},indent=2))
    print("All locked final predictions saved",flush=True)

def evaluate():
    lock=lock_check(); frozen=json.loads((FINAL/"predictions_frozen.json").read_text())
    for name,digest in frozen["hashes"].items():
        if hashlib.sha256((FINAL/name).read_bytes()).hexdigest()!=digest: raise ValueError("Frozen predictions changed")
    rows=[]; client=session(); captures=[]
    for expected,doc in chosen_docs():
        path=RAW/(doc["DocID"]+".zip")
        if not path.exists():
            r=client.get("https://www.ercot.com/misdownload/servlets/mirDownload",params={"doclookupId":doc["DocID"]},timeout=60); r.raise_for_status()
            if r.content[:2]!=b"PK": raise ValueError("DAM report not ZIP")
            path.write_bytes(r.content)
        with ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith(".csv")]
            if len(names)!=1: raise ValueError("Unexpected DAM ZIP")
            data=pd.read_csv(io.BytesIO(z.read(names[0])))
        point="SettlementPoint"; value="SettlementPointPrice"; date="DeliveryDate"; hour="HourEnding"
        if not {point,value,date,hour,"DSTFlag"}.issubset(data.columns): raise ValueError("Unexpected daily DAM schema: "+str(list(data)))
        data=data[data[point].eq("HB_NORTH")].copy()
        days=pd.to_datetime(data[date])
        if not days.eq(expected).all(): raise ValueError("DAM metadata delivery-date mismatch")
        mapping=interval_map(expected)
        for r in data.to_dict("records"):
            he=int(str(r[hour]).split(":")[0]); repeat=str(r["DSTFlag"]).upper()=="Y"; key=(he,repeat)
            if key not in mapping: raise ValueError("DAM hour/DST mismatch")
            rows.append({"delivery_start_utc":mapping[key],"actual":float(r[value])})
        captures.append({**doc,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"retrieved_at_utc":datetime.now(timezone.utc).isoformat()})
    truth=pd.DataFrame(rows).sort_values("delivery_start_utc")
    if truth.delivery_start_utc.duplicated().any() or not np.isfinite(truth.actual).all(): raise ValueError("Invalid final actual prices")
    truth.to_parquet(FINAL/"actual_prices.parquet",index=False)
    (RAW/"price_manifest.json").write_text(json.dumps(captures,indent=2))
    pred=pd.concat([pd.read_csv(FINAL/"tabular_predictions_before_prices.csv"),pd.read_csv(FINAL/"neural_predictions_before_prices.csv")],ignore_index=True)
    pred["delivery_start_utc"]=pd.to_datetime(pred.delivery_start_utc,utc=True)
    pred=pred.merge(truth,on="delivery_start_utc",validate="many_to_one")
    pred["split"],pred["track"],pred["target_name"]="final_partial_2026","cross_fitted_physical_forecasts","north_hub_da_usd_mwh"
    pred.to_csv(FINAL/"hourly_predictions.csv",index=False)
    metrics=[]
    for name,g in pred.groupby("model"):
        metrics.append({"year":2026,"model":name,**score(g.actual.to_numpy(),g.prediction.to_numpy(),g.lower90.to_numpy(),g.upper90.to_numpy())})
    pd.DataFrame(metrics).to_csv(FINAL/"metrics.csv",index=False)
    # Reuse dependence-aware comparison with a fixed champion, never chosen on test.
    validation=pd.DataFrame({"delivery_date":["2024-01-01"],"prediction":[0.],"actual":[0.],"model":[lock["primary_champion"]],"split":["validation_2024"],"track":["cross_fitted_physical_forecasts"],"target_name":["north_hub_da_usd_mwh"]})
    statistical=pd.concat([validation,pred.assign(split="development_2025")],ignore_index=True)
    block_comparison(statistical,track="cross_fitted_physical_forecasts").to_csv(FINAL/"statistical_comparisons.csv",index=False)
    (FINAL/"evaluation.json").write_text(json.dumps({"status":"completed","locked_at_utc":lock["locked_at_utc"],"predictions_frozen_at_utc":frozen["created_at_utc"],"evaluated_at_utc":datetime.now(timezone.utc).isoformat(),"first_delivery_utc":str(truth.delivery_start_utc.min()),"last_delivery_utc":str(truth.delivery_start_utc.max()),"n_actual":len(truth),"n_matched_per_model":pred.groupby("model").size().to_dict(),"champion":lock["primary_champion"],"interpretation":"Locked partial 2026 evaluation; about one month in one season. No full-year generalization, no post-test retuning. Annual-label/weather revision certification remains incomplete. Forecasts reconstructed after their historical issue dates, not live trading records.","intervals":"Prior 2025 out-of-sample residual calibration, empirical coverage only."},indent=2))
    print(pd.DataFrame(metrics).sort_values("mae").to_string(index=False),flush=True)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("stage",choices=["inputs","components","tabular","neural","evaluate"]); a=parser.parse_args()
    {"inputs":inputs,"components":component_forecasts,"tabular":tabular_forecasts,"neural":neural_forecasts,"evaluate":evaluate}[a.stage]()
