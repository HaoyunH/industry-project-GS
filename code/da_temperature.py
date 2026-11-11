"""Current DA fits and the retained regional-history comparison."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("DA_OUTPUT",ROOT / "reports/regional_sum/da"))
OLD = Path(os.environ.get("DA_BASELINE",ROOT / "data/evaluation_inputs/regional_history_da_baseline"))


def final_inputs():
    train = pd.read_parquet(ROOT / "data/feature_store/own_physical_forecasts.parquet").reset_index(drop=True)
    test = pd.read_parquet(ROOT / "data/evaluation_inputs/da_2026/physical_inputs_before_prices.parquet").reset_index(drop=True)
    from powerforecast.forecast_engine import admissible_price_rows
    manifest=json.loads((ROOT/"data/raw/prices/manifest.json").read_text())
    assert len(admissible_price_rows(train,manifest,test.issue_at_utc.min())) == len(train)
    assert (pd.to_datetime(train.component_train_end) < train.delivery_date).all()
    from powerforecast.regional_history import optional_regions
    return optional_regions(train), optional_regions(test)


def final_tabular():
    from lightgbm import LGBMRegressor
    from powerforecast.physical_price import fit_price, predict_price, price_x
    from powerforecast.benchmark import model_predict
    train, test = final_inputs()
    records = []
    for name in ["weekday_hour_median","physical_ols","physical_ols_asinh","physical_ridge_asinh","physical_lightgbm"]:
        if name == "weekday_hour_median":
            values = model_predict(name,train,test)
        elif name == "physical_lightgbm":
            model = LGBMRegressor(objective="quantile",alpha=.5,n_estimators=200,num_leaves=15,min_child_samples=72,learning_rate=.04,n_jobs=2,verbosity=-1,random_state=17)
            model.fit(price_x(train,"components"),train.target)
            values = model.predict(price_x(test,"components"))
        else:
            model = fit_price(train,"components","raw" if name == "physical_ols" else "asinh",name == "physical_ridge_asinh")
            values = predict_price(model,test)
        p = test[["delivery_date","delivery_start_utc","hour_ending"]].copy()
        p["model"], p["prediction"] = name, values
        previous = pd.read_csv(OUT / "hourly_predictions.csv")
        previous["year"] = pd.to_datetime(previous.delivery_date).dt.year
        errors = previous.loc[previous.year.eq(2025)&previous.model.eq(name)]
        width = np.quantile((errors.actual-errors.prediction).abs(), min(1,np.ceil((len(errors)+1)*.9)/len(errors)),method="higher")
        p["lower90"],p["upper90"] = values-width,values+width
        records.append(p)
    pd.concat(records).to_csv(OUT / "final_tabular.csv",index=False)


def final_neural():
    import torch
    from powerforecast.physical_price import price_x
    from powerforecast.physical_neural import Network,panels,fitted_predict
    torch.set_num_threads(1)
    train,test = final_inputs()
    x = price_x(train,"components")
    cols = list(x); mean=x.mean().to_numpy();scale=x.std(ddof=0).to_numpy();scale[scale<1e-8]=1
    tx,ty,mask,_=panels(train,cols,mean,scale)
    tensors=[torch.from_numpy(z) for z in [tx,ty,mask]]
    records=[]
    for architecture in ["MLP","LSTM"]:
        torch.manual_seed(17); rng=np.random.default_rng(17)
        model=Network(len(cols),architecture)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4)
        for step in range(1000):
            ix=rng.choice(len(tx),size=min(32,len(tx)),replace=False)
            optimizer.zero_grad()
            loss=(torch.abs(model(tensors[0][ix])-tensors[1][ix])*tensors[2][ix]).sum()/tensors[2][ix].sum()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
        bundle={"architecture":architecture,"columns":cols,"mean":mean.tolist(),"scale":scale.tolist(),"state_dict":model.state_dict()}
        values=fitted_predict(bundle,test)
        p=test[["delivery_date","delivery_start_utc","hour_ending"]].copy()
        p["model"],p["prediction"]="physical_"+architecture,values
        prior=pd.read_csv(OUT/"neural_predictions.csv")
        prior["year"] = pd.to_datetime(prior.delivery_date).dt.year
        errors=prior.loc[prior.year.eq(2025)&prior.model.eq("physical_"+architecture)]
        width=np.quantile((errors.actual-errors.prediction).abs(),min(1,np.ceil((len(errors)+1)*.9)/len(errors)),method="higher")
        p["lower90"],p["upper90"]=values-width,values+width
        records.append(p)
        torch.save(bundle,OUT/f"2026_{architecture}.pt")
    pd.concat(records).to_csv(OUT/"final_neural.csv",index=False)


def predictions(folder):
    records=[]
    for name in ["hourly_predictions.csv","neural_predictions.csv"]:
        f=pd.read_csv(folder/name)
        if "year" not in f: f["year"]=pd.to_datetime(f.delivery_date).dt.year
        records.append(f)
    return pd.concat(records,ignore_index=True)


def compare():
    from powerforecast.benchmark import score
    old=predictions(OLD);new=predictions(OUT)
    names=["final_tabular.csv","final_neural.csv"] if (OLD/"final_tabular.csv").exists() else ["final2026/tabular_predictions_before_prices.csv","final2026/neural_predictions_before_prices.csv"]
    old_final=pd.concat([pd.read_csv(OLD/name) for name in names])
    final=pd.concat([pd.read_csv(OUT/"final_tabular.csv"),pd.read_csv(OUT/"final_neural.csv")])
    truth=pd.read_csv(ROOT/"data/evaluation_inputs/da_2026/targets.csv")
    old_final=old_final.merge(truth,on="delivery_start_utc",validate="many_to_one").rename(columns={"da_price":"actual"})
    final=final.merge(truth,on="delivery_start_utc",validate="many_to_one").rename(columns={"da_price":"actual"})
    final["year"]=2026;old_final["year"]=2026
    old=pd.concat([old,old_final],ignore_index=True);new=pd.concat([new,final],ignore_index=True)
    rows=[]; paired=[]
    for (year,name),g in new.groupby(["year","model"]):
        before=old.loc[old.year.eq(year)&old.model.eq(name)].copy()
        assert len(before)==len(g)
        aligned=g.merge(before,on="delivery_start_utc",suffixes=("_new","_old"),validate="one_to_one")
        np.testing.assert_array_equal(aligned.actual_new,aligned.actual_old)
        record={"year":year,"model":name,"n":len(g)}
        for label,frame in [("old",before),("new",g)]:
            band=frame.lower90.notna().all()
            result=score(frame.actual.to_numpy(),frame.prediction.to_numpy(),frame.lower90.to_numpy() if band else None,frame.upper90.to_numpy() if band else None)
            record.update({k+"_"+label:v for k,v in result.items()})
        for metric in ["mae","rmse","bias","wape","coverage90","width90"]:
            if metric+"_old" in record and metric+"_new" in record:
                record[metric+"_change"]=record[metric+"_new"]-record[metric+"_old"]
        rows.append(record)
        differences=aligned.assign(day=pd.to_datetime(aligned.delivery_start_utc,utc=True).dt.tz_convert("America/Chicago").dt.date,
            difference=(aligned.prediction_new-aligned.actual_new).abs()-(aligned.prediction_old-aligned.actual_old).abs()).groupby("day").difference.mean().to_numpy()
        rng=np.random.default_rng(17);draws=[]
        for _ in range(1000):
            starts=rng.integers(0,len(differences),size=int(np.ceil(len(differences)/7)))
            ix=np.concatenate([(s+np.arange(7))%len(differences) for s in starts])[:len(differences)]
            draws.append(differences[ix].mean())
        paired.append({"year":year,"model":name,"days":len(differences),"daily_mae_change":differences.mean(),
                       "ci_low":np.quantile(draws,.025),"ci_high":np.quantile(draws,.975)})
    old["version"]="old";new["version"]="new"
    both=pd.concat([old,new],ignore_index=True)
    both["abs_error"]=(both.prediction-both.actual).abs();both["error"]=both.prediction-both.actual
    both["month"]=pd.to_datetime(both.delivery_date).dt.month
    both["regime"]=np.select([both.actual.lt(0),both.actual.gt(200)],["negative","above_200"],default="normal")
    for dimension in ["hour_ending","month","regime"]:
        both.groupby(["year","model","version",dimension]).agg(n=("actual","size"),mae=("abs_error","mean"),bias=("error","mean")).to_csv(OUT/f"errors_by_{dimension}.csv")
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"old_vs_new.csv",index=False,encoding="utf-8-sig")
    columns=["model","n"]+[k for k in result if k.endswith("_new") and k != "n_new"]
    result.loc[result.year.eq(2026),columns].rename(columns=lambda c:c[:-4] if c.endswith("_new") else c).to_csv(OUT/"final2026_metrics.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"paired_daily_errors.csv",index=False)
    final.to_csv(OUT/"final2026_predictions.csv",index=False)
    print(result[["year","model","n","mae_old","mae_new","mae_change"]].round(4).to_string(index=False))
    regional=os.environ.get("USE_REGIONAL_HISTORY")=="1"
    (OUT/"experiment.json").write_text(json.dumps({"change":"Add eight published regional history profiles; HDD/CDD retained; no storage." if regional else "Remove four raw temperature columns; retain eight HDD/CDD terms. No storage inputs.","feature_count_old":38 if regional else 42,"feature_count_new":46 if regional else 38,"same_targets_and_hours":True,"seed":17,"neural_updates":1000,"2026":"Known historical outcomes, replay only; not a new locked holdout.","old_reference":"Local prior run, not Adi's platform-dependent original scores."},indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--stage",choices=["prices","neural","final_tabular","final_neural","compare"])
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=="prices":
        import powerforecast.physical_price as module
        module.OUT=OUT;module.price_run()
    elif args.stage=="neural":
        import powerforecast.physical_neural as module
        module.OUT=OUT;module.run()
    elif args.stage: globals()[args.stage]()
    else:
        env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONIOENCODING="utf-8",MPLBACKEND="Agg",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
        for stage in ["prices","neural","final_tabular","final_neural","compare"]:
            print(stage,flush=True)
            with (OUT/f"{stage}.log").open("w",encoding="utf-8") as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),"--stage",stage],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
