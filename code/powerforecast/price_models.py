"""The existing DA/RT estimators with optional hourly expert loss masks."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .benchmark import features
from .physical_price import price_x
from .physical_neural import Network
from .regional_history import regional_columns
from .capacity_buffer import BUFFER_FEATURES


def rt_design(f,gas=False):
    x=pd.DataFrame(features(f,'fourier'),index=f.index,columns=[f'calendar_{i}' for i in range(20)])
    for c in [c for c in f if c.startswith('temperature_')]:
        x[c+'_hdd']=np.maximum(18-f[c],0);x[c+'_cdd']=np.maximum(f[c]-18,0)
    for name in ['load','wind','solar']:x['forecast_'+name+'_gw']=f['forecast_'+name+'_mw']/1000
    net=f.forecast_net_load_mw/1000
    for k in [30,40,50,60]:x['netload_above_'+str(k)]=np.maximum(net-k,0)
    if gas:
        x['gas_usd_mmbtu']=f.gas_usd_mmbtu;x['gas_age_days']=f.gas_age_days;x['gas_x_netload']=net*f.gas_usd_mmbtu
    for c in regional_columns(f):x[c]=f[c].to_numpy()
    return x


def design(frame,target,buffer=False):
    x=price_x(frame,'components') if target=='DA' else rt_design(frame)
    if buffer:
        if not (pd.to_datetime(frame.capacity_available_at_utc,utc=True)<=frame.issue_at_utc).all():raise ValueError('Capacity publication leakage')
        for c in BUFFER_FEATURES:x[c]=frame[c].to_numpy()
    if not np.isfinite(x.to_numpy()).all():raise ValueError('Missing model input')
    return x


class RTNetwork(nn.Module):
    def __init__(self,width,architecture):
        super().__init__()
        self.lstm=nn.LSTM(width,32,batch_first=True) if architecture=='LSTM' else None
        self.head=nn.Linear(32,1) if self.lstm else nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,z):return self.head(self.lstm(z)[0] if self.lstm else z)[:,:,0]


def panel(values,dates):
    ids=pd.factorize(dates)[0]
    result=np.zeros((ids.max()+1,25,values.shape[1]),np.float32);valid=np.zeros(result.shape[:2],bool)
    for i in range(len(result)):
        ix=np.flatnonzero(ids==i)
        if not 23<=len(ix)<=25:raise ValueError('Incomplete day; never drop individual hours for a sequence model')
        result[i,:len(ix)]=values[ix];valid[i,:len(ix)]=True
    return result,valid


def tabular(x,y,xt,name,member,*,threads=2):
    if 'lightgbm' in name:
        model=LGBMRegressor(objective='quantile',alpha=.5,n_estimators=200,num_leaves=15,min_child_samples=72,learning_rate=.04,n_jobs=threads,verbosity=-1,random_state=17)
        model.fit(x.loc[member],y[member]);pred=model.predict(xt)
    else:
        model=make_pipeline(StandardScaler(),Ridge(alpha=10) if 'ridge' in name else LinearRegression())
        model.fit(x.loc[member],np.arcsinh(y[member]/20));pred=20*np.sinh(model.predict(xt))
    return pred,model


def neural(x,y,xt,train_dates,test_dates,target,architecture,members,*,threads=None):
    final_da=target=='DA' and pd.to_datetime(test_dates).dt.year.min()==2026
    torch.set_num_threads(threads if threads is not None else (2 if target=='DA' and not final_da else 1))
    if target=='DA':
        mean=x.mean().to_numpy();scale=x.std(ddof=0).to_numpy();scale[scale<1e-8]=1
        ym,ys=0.,100.;steps=1000
    else:
        scaler=StandardScaler().fit(x);mean,scale=scaler.mean_,scaler.scale_
        ym,ys=float(y.mean()),float(y.std());steps=600
    z,valid=panel((x.to_numpy()-mean)/scale,train_dates)
    zt,test_valid=panel((xt.to_numpy()-mean)/scale,test_dates)
    yt,_=panel(((y-ym)/ys)[:,None],train_dates)
    tensors=torch.from_numpy(z),torch.from_numpy(yt[:,:,0])
    result={};bundles={}
    for label,member in members.items():
        gates,_=panel(member.astype(float)[:,None],train_dates)
        mask=torch.from_numpy(valid & gates[:,:,0].astype(bool))
        if not mask.any():raise ValueError('Empty expert training regime')
        torch.manual_seed(17);rng=np.random.default_rng(17)
        model=Network(x.shape[1],architecture) if target=='DA' else RTNetwork(x.shape[1],architecture)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001,**({'weight_decay':1e-4} if target=='DA' else {}))
        for step in range(steps):
            ix=rng.choice(len(z),size=min(32,len(z)),replace=False) if target=='DA' else rng.integers(len(z),size=32)
            m=mask[ix]
            if not m.any():continue
            optimizer.zero_grad();error=torch.abs(model(tensors[0][ix])-tensors[1][ix])
            loss=(error*m.float()).sum()/m.float().sum() if target=='DA' else error[m].mean()
            loss.backward()
            if target=='DA':torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():result[label]=model(torch.from_numpy(zt))[torch.from_numpy(test_valid)].numpy()*ys+ym
        bundles[label]={'model':model,'mean':mean,'scale':scale,'target_mean':ym,'target_scale':ys,'steps':steps}
    return result,bundles


def predict_bundle(bundle,frame):
    """Route by forecast load only; target columns are never read."""
    x=design(frame,bundle['target'],bundle['scheme'].startswith('buffer'))
    if list(x)!=bundle['features']:raise ValueError('Model feature order changed')
    predictions={}
    for label,fitted in bundle['models'].items():
        if isinstance(fitted,dict):
            values,valid=panel((x.to_numpy()-fitted['mean'])/fitted['scale'],frame.delivery_date)
            model=fitted['model'];model.eval()
            with torch.no_grad():predictions[label]=model(torch.from_numpy(values))[torch.from_numpy(valid)].numpy()*fitted['target_scale']+fitted['target_mean']
        else:
            p=fitted.predict(x, num_threads=1) if isinstance(fitted, LGBMRegressor) else fitted.predict(x)
            predictions[label]=20*np.sinh(p) if hasattr(fitted,'named_steps') else p
    if 'global' in predictions:return predictions['global']
    high=frame.forecast_load_mw.ge(bundle['cutoff_mw'])
    return np.where(high,predictions['high'],predictions['low'])
