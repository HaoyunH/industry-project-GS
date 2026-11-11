"""Week 2: frozen next-day hourly RT forecasts; never claim a live SCED backtest."""
import sys,json,hashlib,time
from pathlib import Path
ROOT=Path(sys.argv[1]); OUT=Path(sys.argv[2]); OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMRegressor
from powerforecast.benchmark import features,model_predict,score
from powerforecast.shapley import exact_group_shap,save_explanation
from powerforecast.regional_history import optional_regions,regional_columns

def design(f,gas=False):
    x=pd.DataFrame(features(f,'fourier'),index=f.index,columns=[f'calendar_{i}' for i in range(20)])
    for c in [c for c in f if c.startswith('temperature_')]:
        x[c+'_hdd']=np.maximum(18-f[c],0);x[c+'_cdd']=np.maximum(f[c]-18,0)
    for name in ['load','wind','solar']:x['forecast_'+name+'_gw']=f['forecast_'+name+'_mw']/1000
    net=f.forecast_net_load_mw/1000
    for k in [30,40,50,60]:x['netload_above_'+str(k)]=np.maximum(net-k,0)
    if gas:
        x['gas_usd_mmbtu']=f.gas_usd_mmbtu;x['gas_age_days']=f.gas_age_days;x['gas_x_netload']=net*f.gas_usd_mmbtu
    for c in regional_columns(f):x[c]=f[c].to_numpy()
    assert np.isfinite(x).all().all()
    return x

def main():
    frame=optional_regions(pd.read_parquet(ROOT/'data/feature_store/own_physical_forecasts.parquet'))
    rt=pd.read_parquet(ROOT/'data/processed/north_hub_rt_hourly.parquet')
    frame=frame.merge(rt.drop(columns='source'),on=['delivery_date','hour_ending','repeat'],validate='one_to_one')
    manifest=json.loads((ROOT/'data/raw/context/rt_archive_listing.json').read_text())['ListDocsByRptTypeRes']['DocumentList']
    metrics=[];predictions=[];audit=[];explanations=[]
    for year in [2024,2025]:
        tr=frame[frame.delivery_date.dt.year.lt(year)].copy();te=frame[frame.delivery_date.dt.year.eq(year)].copy()
        assert (pd.to_datetime(tr.component_train_end)<tr.delivery_date).all()
        assert tr.delivery_start_utc.max()<te.issue_at_utc.min()
        for y in tr.delivery_date.dt.year.unique():
            doc=next(x['Document'] for x in manifest if x['Document']['FriendlyName']==f'RTMLZHBSPP_{y}')
            stamp=doc['PublishDate']
            assert pd.Timestamp(stamp)<te.issue_at_utc.min(),stamp
        tr['target']=tr.rt_price_usd_mwh;te['target']=te.rt_price_usd_mwh
        tr.to_parquet(OUT/f'training_{year}.parquet',index=False)
        # Only permitted forecast inputs enter design; realized target/quantities cannot enter.
        audit.append({'year':year,'train_start':str(tr.delivery_date.min().date()),'train_end':str(tr.delivery_date.max().date()),'n_train':len(tr),'first_issue':str(te.issue_at_utc.min()),'test_start':str(te.delivery_date.min().date()),'test_end':str(te.delivery_date.max().date()),'n_test':len(te),'rt_archive_publication_check':True})
        specs=['weekday_hour_median','seasonal_ols_asinh','physical_ols_raw','physical_ols_asinh','physical_ridge_asinh','physical_lightgbm','physical_MLP','physical_LSTM','gas_ridge_asinh','gas_lightgbm']
        for name in specs:
            start=time.monotonic();gas=name.startswith('gas_');x=design(tr,gas);xt=design(te,gas)
            if name.startswith('seasonal_'):x=x.iloc[:,:20];xt=xt.iloc[:,:20]
            predict=None
            if name=='weekday_hour_median':
                p=model_predict(name,tr,te)
                if year==2025:
                    a=tr[['weekday','hour']].astype(int).to_numpy();z=te[['weekday','hour']].astype(int).to_numpy()
                    ci=np.linspace(0,len(z)-1,48,dtype=int);bi=np.linspace(0,len(a)-1,8,dtype=int)
                    def med(z):return model_predict(name,tr,pd.DataFrame(z.astype(int).astype(str),columns=['weekday','hour']))
                    v,b,o,_=exact_group_shap(med,z[ci],a[bi],[[0],[1]])
                    save_explanation(OUT/'shap'/name,name,['Weekday','Hour ending'],v[:,:,0],b[:,0],o[:,0],z[ci],{'scope':'2025 hourly RT development; 48 deterministic hours','algorithm':'Exact grouped interventional Shapley; eight training background rows','limitations':'Category codes do not represent monotonic numerical effects.'})
            elif 'MLP' in name or 'LSTM' in name:
                # Torch is isolated in a child process from native tree fitting.
                x.to_parquet(OUT/'neural_x.parquet');xt.to_parquet(OUT/'neural_xt.parquet');np.save(OUT/'neural_y.npy',tr.target.to_numpy())
                import subprocess
                subprocess.run([sys.executable,str(Path(__file__).with_name('train_neural.py')),str(OUT),name,str(year),str(ROOT)],check=True)
                p=np.load(OUT/f'{year}_{name}_prediction.npy')
            else:
                if 'lightgbm' in name:
                    estimator=LGBMRegressor(objective='quantile',alpha=.5,n_estimators=200,num_leaves=15,min_child_samples=72,learning_rate=.04,n_jobs=2,verbosity=-1,random_state=17)
                    estimator.fit(x,tr.target);transform=False
                else:
                    transform='asinh' in name
                    estimator=make_pipeline(StandardScaler(),Ridge(alpha=10) if 'ridge' in name else LinearRegression())
                    estimator.fit(x,np.arcsinh(tr.target/20) if transform else tr.target)
                def predict(z):
                    v=estimator.predict(pd.DataFrame(z,columns=x.columns))
                    return 20*np.sinh(v) if transform else v
                p=predict(xt.to_numpy())
                joblib.dump({'estimator':estimator,'features':list(x),'asinh':transform},OUT/f'{year}_{name}.joblib')
                if year==2025:
                    # Exact grouped Shapley on engineered model inputs; documented dependent-column caveat.
                    names=['Calendar','Forecast temperature','Forecast load','Forecast wind','Forecast solar','Net-load hinges']+(['Gas vintage'] if gas else [])
                    cols=list(x);groups=[list(range(20)),[i for i,c in enumerate(cols) if c.startswith('temperature_')]]
                    if not name.startswith('seasonal_'):
                        groups += [[cols.index('forecast_'+n+'_gw')] for n in ['load','wind','solar']]
                        groups += [[i for i,c in enumerate(cols) if c.startswith('netload_above_')]]
                    if gas:groups += [[i for i,c in enumerate(cols) if c.startswith('gas_')]]
                    regional=[i for i,c in enumerate(cols) if c.startswith('region_history_')]
                    if regional:groups += [regional];names += ['Published regional history']
                    if name.startswith('seasonal_'):names=['Calendar'];groups=[list(range(20))]
                    ci=np.linspace(0,len(xt)-1,48,dtype=int);bi=np.linspace(0,len(x)-1,4,dtype=int)
                    v,b,o,_=exact_group_shap(predict,xt.to_numpy()[ci],x.to_numpy()[bi],groups)
                    display=np.column_stack([xt.to_numpy()[ci][:,g].mean(axis=1) for g in groups])
                    meta=save_explanation(OUT/'shap'/name,name,names,v[:,:,0],b[:,0],o[:,0],display,{'scope':'2025 hourly RT development; 48 evenly spaced hours','algorithm':'Exact grouped interventional Shapley; four 2023–2024 training background rows','limits':'Engineered inputs are replaced by group; net-load hinges are not recomputed when individual forecast MW groups change. Dependent-feature credit is not a physical or causal effect. Calendar/temperature group colors are average engineered values.'})
                    explanations.append({'model':name,'method':meta})
            assert np.isfinite(p).all()
            rows=te[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','repeat']].copy();rows['actual']=te.target.to_numpy();rows['prediction']=p;rows['model']=name;rows['year']=year
            predictions.append(rows)
            metrics.append({'year':year,'model':name,'gas':gas,'n_train':len(tr),'seconds':time.monotonic()-start,**score(rows.actual.to_numpy(),p)})
            print(year,name,round(metrics[-1]['mae'],4),flush=True)
    pd.concat(predictions).to_csv(OUT/'hourly_predictions.csv',index=False);pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
    (OUT/'run.json').write_text(json.dumps({'target':'HB_NORTH hourly arithmetic average of 15-minute RT settlement point prices, USD/MWh','forecast':'09:00 America/Chicago prior day; native 23/24/25 hourly delivery curve','splits':audit,'selection':'2024 validation; 2025 already-inspected historical development, not untouched final test','features':'35 no-gas engineered inputs; seasonal-only20; gas ablations add3. No recent RT prices, no SCED observations or realized same-delivery MW. Nonredundant HDD/CDD temperature basis.','neural':'Two hidden64/32 ReLU MLP or one32-unit unidirectional LSTM over each delivery-day forecast feature curve, linear output; 600 Adam updates, seed17, batch32 days; train-only standardized inputs and target; dollar absolute loss. No past price channel.','limitations':'Final annual RT price revisions not fully certified; weather historical object bounds inherited. No fresh RT holdout. Hourly RT target is not five-minute SCED LMP; One public SCED sample inspected for schema/timing only; no SCED predictor modeled. No trading P&L.','shap':explanations,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))

if __name__=='__main__':main()
