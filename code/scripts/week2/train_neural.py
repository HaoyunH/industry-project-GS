"""Run Torch separately from tree libraries, preserve daily DST masks."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.preprocessing import StandardScaler
out=Path(sys.argv[1]);name=sys.argv[2];year=int(sys.argv[3]);torch.set_num_threads(1);torch.manual_seed(17)
x=pd.read_parquet(out/'neural_x.parquet').to_numpy();xt=pd.read_parquet(out/'neural_xt.parquet').to_numpy();y=np.load(out/'neural_y.npy')
root=Path(sys.argv[4]).resolve()
f=pd.read_parquet(root/'data/feature_store/own_physical_forecasts.parquet');tr=f[f.delivery_date.dt.year.lt(year)];te=f[f.delivery_date.dt.year.eq(year)]
sc=StandardScaler().fit(x);x=sc.transform(x);xt=sc.transform(xt);ym=float(np.mean(y));ys=float(np.std(y));yy=(y-ym)/ys
def panel(a,dates):
    ids=pd.factorize(dates)[0];z=np.zeros((ids.max()+1,25,a.shape[1]),np.float32);m=np.zeros(z.shape[:2],bool);positions=[]
    for i in range(len(z)):
        ix=np.where(ids==i)[0];assert 23<=len(ix)<=25;z[i,:len(ix)]=a[ix];m[i,:len(ix)]=True;positions.extend(ix)
    assert positions==list(range(len(a)))
    return torch.tensor(z),torch.tensor(m)
xx,mask=panel(x,tr.delivery_date);xxx,mt=panel(xt,te.delivery_date);yt,_=panel(yy[:,None],tr.delivery_date);yt=yt[:,:,0]
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__();self.lstm=torch.nn.LSTM(x.shape[1],32,batch_first=True) if 'LSTM' in name else None
        self.head=torch.nn.Linear(32,1) if self.lstm else torch.nn.Sequential(torch.nn.Linear(x.shape[1],64),torch.nn.ReLU(),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Linear(32,1))
    def forward(self,z):return self.head(self.lstm(z)[0] if self.lstm else z)[:,:,0]
n=Net();opt=torch.optim.Adam(n.parameters(),lr=.001);rng=np.random.default_rng(17);losses=[]
for step in range(600):
    ix=torch.tensor(rng.integers(len(xx),size=32));opt.zero_grad();v=n(xx[ix]);loss=torch.abs(v-yt[ix])[mask[ix]].mean();loss.backward();opt.step();losses.append(float(loss.detach())*ys)
n.eval()
with torch.no_grad():p=n(xxx)[mt].numpy()*ys+ym
np.save(out/f'{year}_{name}_prediction.npy',p);torch.save({'state_dict':n.state_dict(),'scaler_mean':sc.mean_,'scaler_scale':sc.scale_,'target_mean':ym,'target_scale':ys,'features':list(pd.read_parquet(out/'neural_x.parquet'))},out/f'{year}_{name}.pt')
pd.DataFrame({'step':range(600),'training_batch_mae_usd_mwh':losses}).to_csv(out/f'{year}_{name}_training.csv',index=False)
if year==2025:
    sys.path.insert(0,str(root))
    from powerforecast.shapley import exact_group_shap,save_explanation
    columns=list(pd.read_parquet(out/'neural_x.parquet'));width=len(columns)
    groupcols=[list(range(20)),[i for i,c in enumerate(columns) if c.startswith('temperature_')]]+[[columns.index('forecast_'+v+'_gw')] for v in ['load','wind','solar']]+[[i for i,c in enumerate(columns) if c.startswith('netload_above_')]]
    groups=[[h*width+i for h in range(25) for i in g] for g in groupcols]
    names=['Calendar','Forecast temperature','Forecast load','Forecast wind','Forecast solar','Net-load hinges']
    regional=[i for i,c in enumerate(columns) if c.startswith('region_history_')]
    if regional:
        groupcols.append(regional)
        groups=[[h*width+i for h in range(25) for i in g] for g in groupcols]
        names.append('Published regional history')
    # Four predetermined representative index positions, no choice based on errors.
    ci=np.linspace(0,len(xxx)-1,4,dtype=int);bi=np.linspace(0,len(xx)-1,2,dtype=int)
    def predictor(z):
        with torch.no_grad():return n(torch.tensor(z.reshape(-1,25,width),dtype=torch.float32)).numpy()*ys+ym
    cases=xxx.numpy()[ci].reshape(4,-1);background=xx.numpy()[bi].reshape(2,-1)
    vals,base,pred,_=exact_group_shap(predictor,cases,background,groups)
    valid=mt.numpy()[ci];v=vals.transpose(0,2,1)[valid];b=base[valid];pred=pred[valid]
    display=np.array([[cases[j,g].mean() for g in groups] for j in range(4)])
    display=np.repeat(display[:,None,:],25,axis=1)[valid]
    meta=save_explanation(out/'shap'/name,name,names,v,b,pred,display,{'scope':'2025 hourly RT development; four fixed-index delivery-day profiles','algorithm':'Exact grouped interventional Shapley across six full-day engineered feature profiles; two training days as background','limitations':'Only four days; illustrative, not representative global ranking. Engineered hinges replaced separately from MW; standardized profile averages determine colors. Masked padding outputs excluded; unidirectional LSTM padding cannot affect earlier hours.'})
