"""Matched load and price comparisons using published eight-region histories."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"reports/regional_history"


def load_models():
    from lightgbm import LGBMRegressor
    from powerforecast.linear_fuel import prepare
    from powerforecast.physical_price import component_x,daylight
    from powerforecast.renewable_weather import SITES
    from powerforecast.regional_history import attach_regions,ZONES,FEATURES,MANIFEST
    from powerforecast.benchmark import score
    base,frame=prepare()
    ledger=pd.read_parquet(ROOT/"data/feature_store/renewable_weather_vintages.parquet")
    ledger["column"]=ledger.feature+"_"+ledger.location
    wide=ledger.pivot(index=["issue_at_utc","delivery_start_utc"],columns="column",values="value").reset_index()
    frame=frame.merge(wide,on=["issue_at_utc","delivery_start_utc"],validate="one_to_one")
    counts=frame.groupby("delivery_date").size();expected=base.groupby("delivery_date").size()
    frame=frame.loc[frame.delivery_date.isin(counts[counts.eq(expected.reindex(counts.index))].index)].copy()
    for name,(lat,lon) in SITES.items():
        frame["daylight_"+name]=daylight(frame.delivery_start_utc,lat,lon)
        frame["cloud_daylight_"+name]=frame["daylight_"+name]*(1-frame["total_cloud_cover_forecast_pct_"+name]/100)
    actual=pd.read_parquet(ROOT/"data/preserved/regional_load_and_storage.parquet")
    frame=frame.merge(actual[["interval_start_utc"]+ZONES],left_on="delivery_start_utc",right_on="interval_start_utc",validate="one_to_one")
    frame=attach_regions(frame,allow_missing=True)
    frame=frame.dropna(subset=FEATURES).sort_values("delivery_start_utc").reset_index(drop=True)
    own=pd.read_parquet(ROOT/"data/feature_store/own_physical_forecasts.parquet")
    dates=own.delivery_start_utc
    source={x["year"]:pd.Timestamp(x["available_at_utc"]) for x in json.loads(MANIFEST.read_text())}
    rows=[];predictions=[];audits=[]
    for year in [2024,2025]:
        test=frame.loc[frame.delivery_date.dt.year.eq(year)&frame.delivery_start_utc.isin(dates)].copy()
        train=frame.loc[frame.delivery_date.dt.year.between(2022,year-1)].copy()
        assert all(source[y]<=test.issue_at_utc.min() for y in train.delivery_date.dt.year.unique())
        for target in ["system_load"]+ZONES:
            column="ercot_load_mw" if target=="system_load" else target
            means=train.groupby(train.delivery_date.dt.year)[column].mean()
            slope=np.polyfit(means.index.to_numpy(),means.to_numpy(),1)[0] if len(means)>1 else 0.
            level=max(1.,float(means.iloc[-1])+float(slope))
            normalization=train.delivery_date.dt.year.map(means).to_numpy()
            for version in ["without_regions","with_regions"]:
                x=component_x(train);xt=component_x(test)
                if version=="without_regions":x=x.drop(columns=FEATURES);xt=xt.drop(columns=FEATURES)
                model=LGBMRegressor(objective="regression_l1",n_estimators=250,num_leaves=15,min_child_samples=72,learning_rate=.04,n_jobs=2,verbosity=-1,random_state=17)
                model.fit(x,train[column].to_numpy()/normalization)
                values=np.maximum(0,model.predict(xt)*level)
                rows.append({"year":year,"target":target,"version":version,"n_train":len(train),"n_features":len(x.columns),**score(test[column].to_numpy(),values)})
                p=test[["delivery_date","delivery_start_utc","hour_ending"]].copy()
                p["actual"],p["prediction"],p["target"],p["version"],p["year"]=test[column].to_numpy(),values,target,version,year
                predictions.append(p)
        audits.append({"year":year,"n_train":len(train),"n_test":len(test),"training_start":str(train.delivery_date.min()),"training_end":str(train.delivery_date.max()),"earliest_test_issue":str(test.issue_at_utc.min()),"max_zone_sum_residual_mw":float((test[ZONES].sum(axis=1)-test.ercot_load_mw).abs().max())})
    predictions=pd.concat(predictions,ignore_index=True)
    truth=pd.read_parquet(ROOT/"data/processed/ercot_hourly_research.parquet")
    extra=[]
    for (year,version),group in predictions.groupby(["year","version"]):
        total=group[group.target.eq("system_load")].copy()
        total=total.merge(own[["delivery_start_utc","forecast_wind_mw","forecast_solar_mw"]],on="delivery_start_utc",validate="one_to_one")
        total=total.merge(truth[["delivery_start_utc","actual_net_load_mw"]],on="delivery_start_utc",validate="one_to_one")
        total["prediction"]-=total.forecast_wind_mw+total.forecast_solar_mw
        total["actual"],total["target"]=total.actual_net_load_mw,"net_load"
        rows.append({"year":year,"target":"net_load","version":version,**score(total.actual.to_numpy(),total.prediction.to_numpy())})
        extra.append(total[predictions.columns])
        bottom=group[group.target.isin(ZONES)].groupby("delivery_start_utc").prediction.sum().rename("bottom_up").reset_index()
        bottom=group[group.target.eq("system_load")].merge(bottom,on="delivery_start_utc",validate="one_to_one")
        bottom["prediction"],bottom["target"]=bottom.bottom_up,"bottom_up_system_load"
        rows.append({"year":year,"target":"bottom_up_system_load","version":version,**score(bottom.actual.to_numpy(),bottom.prediction.to_numpy())})
        extra.append(bottom[predictions.columns])
    pd.concat([predictions]+extra,ignore_index=True).to_parquet(OUT/"load_predictions.parquet",index=False)
    pd.DataFrame(rows).to_csv(OUT/"load_metrics.csv",index=False)
    (OUT/"load_audit.json").write_text(json.dumps(audits,indent=2))


def compare():
    from powerforecast.benchmark import score
    rows=[]
    load=pd.read_csv(OUT/"load_metrics.csv")
    for (year,target),g in load.groupby(["year","target"]):
        old=g[g.version.eq("without_regions")].iloc[0];new=g[g.version.eq("with_regions")].iloc[0]
        row={"family":"load","year":year,"model":"LightGBM","target":target,"unit":"MW","n":int(old.n)}
        for metric in ["mae","rmse","bias","wape"]:
            row[metric+"_before"],row[metric+"_after"]=old[metric],new[metric]
        rows.append(row)
    da=pd.read_csv(OUT/"da/old_vs_new.csv")
    for _,g in da.iterrows():
        row={"family":"DA","year":g.year,"model":g.model,"target":"North Hub DA","unit":"USD/MWh","n":g.n}
        for metric in ["mae","rmse","bias","wape","coverage90","width90"]:
            if metric+"_old" in g:row[metric+"_before"],row[metric+"_after"]=g[metric+"_old"],g[metric+"_new"]
        rows.append(row)
    old=pd.read_csv(ROOT/"reports/week2_realtime_rerun/metrics.csv")
    new=pd.read_csv(OUT/"rt/metrics.csv")
    old_predictions=pd.read_csv(ROOT/"reports/week2_realtime_rerun/hourly_predictions.csv")
    new_predictions=pd.read_csv(OUT/"rt/hourly_predictions.csv")
    matched=new_predictions.merge(old_predictions,on=["year","model","delivery_start_utc"],suffixes=("_new","_old"),validate="one_to_one")
    assert len(matched)==len(old_predictions)==len(new_predictions)
    np.testing.assert_array_equal(matched.actual_new,matched.actual_old)
    for _,g in old.merge(new,on=["year","model"],suffixes=("_old","_new"),validate="one_to_one").iterrows():
        assert g.n_old==g.n_new
        row={"family":"RT","year":g.year,"model":g.model,"target":"North Hub RT","unit":"USD/MWh","n":g.n_old}
        for metric in ["mae","rmse","bias","wape"]:row[metric+"_before"],row[metric+"_after"]=g[metric+"_old"],g[metric+"_new"]
        rows.append(row)
    result=pd.DataFrame(rows)
    for metric in ["mae","rmse","bias","wape"]:result[metric+"_change"]=result[metric+"_after"]-result[metric+"_before"]
    result.to_csv(OUT/"comparison.csv",index=False,encoding="utf-8-sig")
    for relative,count in [("da/experiment.json",46),("rt/run.json",43)]:
        path=OUT/relative;metadata=json.loads(path.read_text())
        metadata.update(regional_features=8,feature_count=count,availability_audit="../availability_audit.json")
        path.write_text(json.dumps(metadata,indent=2))
    print(result.loc[result.year.eq(2025),["family","target","model","n","mae_before","mae_after","mae_change"]].round(4).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--stage",choices=["load","compare"]);args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=="load":load_models()
    elif args.stage=="compare":compare()
    else:
        env=os.environ.copy();env["LOAD_FORECAST_MODE"]="direct";env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONIOENCODING="utf-8",MPLBACKEND="Agg",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
        jobs=[("load",[str(Path(__file__).resolve()),"--stage","load"],{}),
              ("da",["da_temperature.py"],{"USE_REGIONAL_HISTORY":"1","DA_OUTPUT":str(OUT/"da"),"DA_BASELINE":str(ROOT/"data/evaluation_inputs/regional_history_da_baseline")}),
              ("rt",["scripts/week2/run_extension.py",str(ROOT),str(OUT/"rt")],{"USE_REGIONAL_HISTORY":"1"}),
              ("compare",[str(Path(__file__).resolve()),"--stage","compare"],{})]
        for name,command,extra in jobs:
            print(name,"START",flush=True)
            with (OUT/(name+".log")).open("w",encoding="utf-8") as stream:
                subprocess.run([sys.executable]+command,cwd=ROOT,env=env|extra,stdout=stream,stderr=subprocess.STDOUT,check=True)
            print(name,"DONE",flush=True)
