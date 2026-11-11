"""Matched numeric MLP and LSTM on cross-fitted physical forecast curves."""
import json,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from .config import ROOT,DATA
from .physical_price import price_x,TEMPERATURES
from .forecast_engine import admissible_price_rows
from .benchmark import score,block_comparison
OUT=ROOT/"reports/regional_sum/da"
class Network(nn.Module):
    def __init__(self,width,architecture):
        super().__init__(); self.architecture=architecture
        if architecture=="LSTM":
            self.sequence=nn.LSTM(width,32,num_layers=2,dropout=.1,batch_first=True)
            self.output=nn.Linear(32,1)
        else: self.sequence=nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x):
        if self.architecture=="LSTM":
            values,_=self.sequence(x); return self.output(values).squeeze(-1)
        return self.sequence(x).squeeze(-1)

def panels(frame,columns,mean,scale):
    legacy = any(c in TEMPERATURES for c in columns)
    x=price_x(frame,"components",include_raw_temperature=legacy)[columns].to_numpy()
    x=(x-mean)/scale
    groups=list(frame.groupby("delivery_date",sort=True).indices.values())
    values=np.zeros((len(groups),25,len(columns)),dtype=np.float32)
    labels=np.zeros((len(groups),25),dtype=np.float32); mask=np.zeros_like(labels)
    rowmap=[]
    for i,ix in enumerate(groups):
        if len(ix) not in [23,24,25]: raise ValueError("NN requires native complete days")
        values[i,:len(ix)]=x[ix]; labels[i,:len(ix)]=frame.target.to_numpy()[ix]/100
        mask[i,:len(ix)]=1; rowmap.extend([(i,j,int(k)) for j,k in enumerate(ix)])
    return values,labels,mask,rowmap

def fitted_predict(bundle,frame):
    model=Network(len(bundle["columns"]),bundle["architecture"])
    model.load_state_dict(bundle["state_dict"]); model.eval()
    x,_,_,rowmap=panels(frame,bundle["columns"],np.array(bundle["mean"]),np.array(bundle["scale"]))
    with torch.no_grad(): values=model(torch.from_numpy(x)).numpy()*100
    output=np.zeros(len(frame))
    for i,j,k in rowmap: output[k]=values[i,j]
    return output

def run():
    torch.set_num_threads(2)
    from .regional_history import optional_regions
    frame=optional_regions(pd.read_parquet(DATA/"feature_store/own_physical_forecasts.parquet"))
    archive=json.loads((DATA/"raw/prices/manifest.json").read_text())
    outputs=[]; metrics=[]; configs=[]
    for year in [2024,2025]:
        train=frame[frame.delivery_date.dt.year.lt(year)].reset_index(drop=True)
        test=frame[frame.delivery_date.dt.year.eq(year)].reset_index(drop=True)
        if len(admissible_price_rows(train,archive,test.issue_at_utc.min()))!=len(train): raise ValueError("Neural fit label publication leakage")
        x=price_x(train,"components"); cols=list(x); mean=x.mean().to_numpy(); scale=x.std(ddof=0).to_numpy(); scale[scale<1e-8]=1
        tx,ty,mask,_=panels(train,cols,mean,scale)
        tensors=[torch.from_numpy(z) for z in [tx,ty,mask]]
        for arch in ["MLP","LSTM"]:
            torch.manual_seed(17); rng=np.random.default_rng(17)
            model=Network(len(cols),arch); optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4)
            history=[]; start=time.monotonic()
            # Fixed equal update budget, no development-based early stopping.
            for step in range(1000):
                ix=rng.choice(len(tx),size=min(32,len(tx)),replace=False)
                optimizer.zero_grad()
                residual=torch.abs(model(tensors[0][ix])-tensors[1][ix])*tensors[2][ix]
                loss=residual.sum()/tensors[2][ix].sum()
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
                if step%25==0 or step==999: history.append({"step":step+1,"training_mae_usd_mwh":float(loss.detach())*100})
            seconds=time.monotonic()-start
            bundle={"architecture":arch,"columns":cols,"mean":mean.tolist(),"scale":scale.tolist(),"state_dict":model.state_dict(),"year":year,"train_end":str(train.delivery_date.max()),"steps":1000}
            torch.save(bundle,OUT/f"price_{year}_physical_{arch}.pt")
            pd.DataFrame(history).to_csv(OUT/f"{year}_{arch}_training.csv",index=False)
            values=fitted_predict(bundle,test)
            p=test[["delivery_date","delivery_start_utc","issue_at_utc","hour_ending","repeat"]].copy()
            p["actual"],p["prediction"],p["model"]=test.target.to_numpy(),values,"physical_"+arch
            p["split"]="validation_2024" if year==2024 else "development_2025"
            p["target_name"],p["track"]="north_hub_da_usd_mwh","cross_fitted_physical_forecasts"
            p["lower90"],p["upper90"]=np.nan,np.nan
            if year==2025:
                prior=next(g for g in outputs if g.model.iloc[0]==p.model.iloc[0])
                errors=np.abs(prior.actual-prior.prediction)
                q=float(np.quantile(errors,min(1,np.ceil((len(errors)+1)*.9)/len(errors)),method="higher"))
                p["lower90"],p["upper90"]=values-q,values+q
            outputs.append(p)
            metrics.append({"year":year,"model":"physical_"+arch,"seconds":seconds,"n_train":len(train),**score(p.actual.to_numpy(),values)})
            configs.append({"year":year,"architecture":arch,"steps":1000,"batch_days":32,"learning_rate":.001,"weight_decay":.0001,"gradient_clip":1,"seed":17,"parameters":sum(p.numel() for p in model.parameters()),"seconds":seconds,"train_days":len(tx),"n_inputs":len(cols)})
            print("Physical",year,arch,metrics[-1]["mae"],seconds,flush=True)
    preds=pd.concat(outputs,ignore_index=True); scores=pd.DataFrame(metrics)
    preds.to_csv(OUT/"neural_predictions.csv",index=False); scores.to_csv(OUT/"neural_metrics.csv",index=False)
    (OUT/"neural_run.json").write_text(json.dumps({"status":"completed","design":"Common cross-fitted physical MW forecasts, weather, gas, Fourier inputs; no realized future generation and no historical actual price channel. MLP maps each hour; two-layer unidirectional LSTM processes the known future-day feature curve with a shared output head.","loss":"Dollar-price MAE scaled by100; no asinh price transform in the neural models.","training":"1000 optimizer updates per architecture per annual fold. Train-only feature scaling; fixed seed17; no tuning on development2025.","horizon":"Native 23/24/25-hour local days, padded to25 with a loss mask. Padding is after valid hours; unidirectional LSTM ensures it cannot affect earlier outputs.","scope":"Two modest, fully specified neural baselines, not a claim of exhaustive architecture optimization.","configurations":configs},indent=2))
    print(scores.to_string(index=False),flush=True)
if __name__=="__main__": run()
