"""Matched DA/RT load-regime and publication-admitted capacity experiments."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .config import ROOT, DATA
from .regional_history import optional_regions
from .benchmark import score, features
from .capacity_buffer import attach_capacity, BUFFER_FEATURES, LEDGER

OUT=ROOT/'reports/market_regimes_extended'
MODELS=['physical_ols_asinh','physical_ridge_asinh','physical_lightgbm','physical_MLP','physical_LSTM']


def inputs():
    f=optional_regions(pd.read_parquet(DATA/'feature_store/own_physical_forecasts.parquet'))
    f['year']=f.delivery_date.dt.year
    rt=pd.read_parquet(DATA/'processed/north_hub_rt_hourly.parquet')
    f=f.merge(rt[['delivery_date','hour_ending','repeat','rt_price_usd_mwh']],on=['delivery_date','hour_ending','repeat'],validate='one_to_one')
    f['da_actual']=f.target
    final=optional_regions(pd.read_parquet(ROOT/'reports/physical_price/final2026/physical_inputs_before_prices.parquet'))
    truth=pd.read_csv(DATA/'evaluation_inputs/da_2026/targets.csv')
    truth['delivery_start_utc']=pd.to_datetime(truth.delivery_start_utc,utc=True)
    final=final.drop(columns=['target'],errors='ignore').merge(truth[['delivery_start_utc','da_price']],on='delivery_start_utc',validate='one_to_one')
    final['da_actual']=final.da_price;final['year']=2026
    return f,final


def baseline():
    parts=[]
    for target,paths in [('DA',['da/hourly_predictions.csv','da/neural_predictions.csv','da/final2026_predictions.csv']),('RT',['rt/hourly_predictions.csv'])]:
        for path in paths:
            f=pd.read_csv(ROOT/'reports/regional_sum'/path)
            f['year']=pd.to_datetime(f.delivery_date).dt.year
            f['target_name']=target
            f['delivery_start_utc']=pd.to_datetime(f.delivery_start_utc,utc=True)
            f['delivery_date']=pd.to_datetime(f.delivery_date)
            parts.append(f)
    return pd.concat(parts,ignore_index=True)


def summarize(frame, keys):
    rows=[]
    for key,g in frame.groupby(keys,dropna=False,observed=True):
        key=key if isinstance(key,tuple) else (key,)
        e=g.prediction-g.actual
        rows.append(dict(zip(keys,key))|score(g.actual.to_numpy(),g.prediction.to_numpy())|
                    {'underprediction_rate':float(e.lt(0).mean()),'absolute_error_sum':float(e.abs().sum()),'actual_mean':float(g.actual.mean())})
    return pd.DataFrame(rows)


def load_gate(train,future,quantile=.75):
    if not 0<quantile<1:raise ValueError('Invalid load quantile')
    cutoff=float(train.forecast_load_mw.quantile(quantile))
    return cutoff,train.forecast_load_mw.ge(cutoff).to_numpy(),future.forecast_load_mw.ge(cutoff).to_numpy()


def diagnose():
    OUT.mkdir(parents=True,exist_ok=True)
    f,final=inputs();all_inputs=pd.concat([f,final],ignore_index=True)
    p=baseline()
    extras=[]
    for year,g in all_inputs.groupby('year'):
        train=f.loc[f.year.lt(year)]
        cutoff=float(train.forecast_load_mw.quantile(.75))
        g=g[['delivery_start_utc','forecast_load_mw','forecast_net_load_mw']].copy()
        g['load_regime']=np.where(g.forecast_load_mw.ge(cutoff),'high','low')
        g['load_cutoff_mw']=cutoff;extras.append(g)
    p=p.merge(pd.concat(extras),on='delivery_start_utc',validate='many_to_one')
    p['hour_start']=p.delivery_start_utc.dt.tz_convert('America/Chicago').dt.hour
    p['month']=p.delivery_date.dt.month
    p['period']=np.where(p.hour_start.isin([20,21]),'20:00-21:59','other_hours')
    p['price_regime']=np.select([p.actual.gt(200),p.actual.lt(0)],['above_200','negative'],default='0_to_200')
    for dimension in ['period','hour_start','month','load_regime','price_regime']:
        result=summarize(p,['target_name','year','model',dimension])
        total=result.groupby(['target_name','year','model']).absolute_error_sum.transform('sum')
        result['absolute_error_share']=result.absolute_error_sum/total
        result.to_csv(OUT/f'baseline_by_{dimension}.csv',index=False)
    summarize(p,['target_name','year','model']).to_csv(OUT/'baseline_metrics.csv',index=False)
    p.to_parquet(OUT/'baseline_diagnostics.parquet',index=False)
    wanted=p.loc[p.year.eq(2025)&p.model.isin(['physical_ols_asinh','physical_MLP','physical_LSTM'])]
    print(summarize(wanted,['target_name','model','period'])[['target_name','model','period','n','mae','rmse','bias']].round(3).to_string(index=False),flush=True)


def fit():
    import hashlib
    import joblib
    from .price_models import design,tabular,neural
    from .forecast_engine import admissible_price_rows
    OUT.mkdir(parents=True,exist_ok=True);runs=OUT/'runs';runs.mkdir(exist_ok=True)
    base,final=inputs();base=attach_capacity(base);final=attach_capacity(final)
    pd.concat([base,final],ignore_index=True).to_parquet(OUT/'model_inputs.parquet',index=False)
    archives=json.loads((DATA/'raw/prices/manifest.json').read_text())
    rt_archives=json.loads((DATA/'raw/context/rt_archive_listing.json').read_text())['ListDocsByRptTypeRes']['DocumentList']
    thresholds=[];audit=[];predictions=[];old=baseline()
    for target in ['DA','RT']:
        for year in ([2024,2025,2026] if target=='DA' else [2024,2025]):
            original_train=base.loc[base.year.lt(year)].copy()
            original_test=(final if year==2026 else base.loc[base.year.eq(year)]).copy()
            original_train['target']=original_train['da_actual' if target=='DA' else 'rt_price_usd_mwh']
            original_test['target']=original_test['da_actual' if target=='DA' else 'rt_price_usd_mwh']
            if original_train.delivery_start_utc.max()>=original_test.issue_at_utc.min():raise ValueError('Training overlaps test issue')
            if target=='DA':
                if len(admissible_price_rows(original_train,archives,original_test.issue_at_utc.min()))!=len(original_train):raise ValueError('DA training labels unavailable')
            else:
                for y in original_train.year.unique():
                    doc=next(r['Document'] for r in rt_archives if r['Document']['FriendlyName']==f'RTMLZHBSPP_{y}')
                    if pd.Timestamp(doc['PublishDate'])>original_test.issue_at_utc.min():raise ValueError('RT labels unavailable')
            for cohort in ['full','capacity_overlap']:
                tr,te=original_train.copy(),original_test.copy()
                if cohort=='capacity_overlap':
                    tr=tr.dropna(subset=BUFFER_FEATURES);te=te.dropna(subset=BUFFER_FEATURES)
                tr=tr.sort_values('delivery_start_utc').reset_index(drop=True);te=te.sort_values('delivery_start_utc').reset_index(drop=True)
                if tr.empty or te.empty:raise ValueError('No matched capacity sample')
                cutoff,high_train,high_test=load_gate(tr,te)
                thresholds.append({'target_name':target,'year':year,'cohort':cohort,'cutoff_mw':cutoff,'n_train':len(tr),'n_train_high':int(high_train.sum()),'n_test':len(te),'n_test_high':int(high_test.sum())})
                for scheme in (['global','split'] if cohort=='full' else ['global','split','buffer_global','buffer_split']):
                    buffer=scheme.startswith('buffer');split=scheme.endswith('split')
                    x,xt=design(tr,target,buffer),design(te,target,buffer)
                    members={'low':~high_train,'high':high_train} if split else {'global':np.ones(len(tr),bool)}
                    for name in MODELS:
                        stem=f'{target}_{year}_{cohort}_{scheme}_{name}';path=runs/(stem+'.parquet')
                        print(stem,flush=True)
                        cached=ROOT/'reports/market_regimes/runs'/f'{target}_{year}_full_{scheme}_{name}'
                        reuse=not buffer and len(tr)==len(original_train) and cached.with_suffix('.parquet').exists()
                        if reuse:
                            previous=pd.read_parquet(cached.with_suffix('.parquet'))
                            np.testing.assert_array_equal(previous.delivery_start_utc,te.delivery_start_utc)
                            np.testing.assert_array_equal(previous.actual,te.target)
                            for column in ['forecast_load_mw','forecast_net_load_mw']:
                                np.testing.assert_array_equal(previous[column],te[column])
                            saved=joblib.load(cached.with_suffix('.joblib'))
                            if saved['features']!=list(x) or saved['cutoff_mw']!=cutoff or saved['train_end']!=str(tr.delivery_date.max()):
                                raise ValueError('Cached baseline specification differs')
                            values=previous.prediction.to_numpy();bundles=saved['models']
                        elif 'MLP' in name or 'LSTM' in name:
                            pred,bundles=neural(x,tr.target.to_numpy(),xt,tr.delivery_date,te.delivery_date,target,name.removeprefix('physical_'),members)
                        else:
                            fitted=[(label,tabular(x,tr.target.to_numpy(),xt,name,member)) for label,member in members.items()]
                            pred={label:p[0] for label,p in fitted};bundles={label:p[1] for label,p in fitted}
                        if not reuse:values=np.where(high_test,pred['high'],pred['low']) if split else pred['global']
                        if not np.isfinite(values).all():raise ValueError('Nonfinite predictions')
                        p=te[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','forecast_load_mw','forecast_net_load_mw','dispatchable_capacity_mw','supply_buffer_gw']].copy()
                        p['actual']=te.target.to_numpy();p['prediction']=values;p['model']=name;p['target_name']=target;p['year']=year;p['cohort']=cohort;p['scheme']=scheme
                        p['load_regime']=np.where(high_test,'high','low');p['cutoff_mw']=cutoff
                        p.to_parquet(path,index=False);predictions.append(p)
                        joblib.dump({'models':bundles,'features':list(x),'target':target,'scheme':scheme,'cutoff_mw':cutoff,'train_end':str(tr.delivery_date.max())},runs/(stem+'.joblib'))
                        if cohort=='full' and scheme=='global':
                            prior=old.loc[old.target_name.eq(target)&old.year.eq(year)&old.model.eq(name)]
                            a=p.merge(prior[['delivery_start_utc','prediction']],on='delivery_start_utc',suffixes=('_new','_old'),validate='one_to_one')
                            if len(a)!=len(p) or len(a)!=len(prior):raise ValueError('Baseline sample mismatch')
                            np.testing.assert_allclose(a.prediction_new,a.prediction_old,rtol=2e-5,atol=.003)
                        audit.append({'target':target,'year':year,'cohort':cohort,'scheme':scheme,'model':name,'n_train':len(tr),'n_test':len(te),'n_features':len(x.columns),'train_end':str(tr.delivery_start_utc.max()),'first_issue':str(te.issue_at_utc.min()),'same_upstream_inputs':True,'training_labels_admitted':True,'unchanged_fit_reused':bool(reuse)})
    pd.concat(predictions,ignore_index=True).to_parquet(OUT/'predictions.parquet',index=False)
    pd.DataFrame(thresholds).to_csv(OUT/'thresholds.csv',index=False)
    (OUT/'fit_audit.json').write_text(json.dumps(audit,indent=2))
    (OUT/'experiment.json').write_text(json.dumps({'gate':'forecast system load >= training-only 75th percentile','gate_uses_actual_load_or_prices':False,
       'full':'Original training/test sample, identical baseline prediction parity checked.',
       'capacity_overlap':'All variants use identical publication-admitted SARA/MORA overlap rows. Expanded coverage now matches the full original training and evaluation samples.',
       'buffer':'Publication-admitted SARA seasonal dispatchable-capacity components + hydro - typical thermal outages for March-November2023; original MORA definition thereafter. No storage/imports; planning proxy, not hourly operating reserves.',
       'buffer_formula':'dispatchable planning capacity + own forecast wind + own forecast solar - own forecast load',
       'neural_gate':'Full native-day feature sequences retained. Expert loss masks select high/low hours; sequence is never compressed.',
       'budget':'Two experts each retain the original per-model update budget; split has roughly twice the fit budget.',
       'selection':'Fixed q75 and original model parameters; no 2025/2026 tuning. All development/replay results, not a new blind test.',
       'renewables':'Existing own OOF forecasts retained as an explicit historical research specification; official-vintage benchmark deferred.',
       'limitations':'Single seed; historical object revisions not fully certified; SARA/MORA capacities are seasonal/monthly planning scenarios and exclude storage/imports; no realized future data.'},indent=2))


def compare():
    p=pd.read_parquet(OUT/'predictions.parquet')
    p['hour_start']=p.delivery_start_utc.dt.tz_convert('America/Chicago').dt.hour;p['month']=p.delivery_date.dt.month
    p['period']=np.where(p.hour_start.isin([20,21]),'20:00-21:59','other_hours')
    p['price_regime']=np.select([p.actual.gt(200),p.actual.lt(0)],['above_200','negative'],default='0_to_200')
    keys=['target_name','year','cohort','scheme','model']
    scores=summarize(p,keys);scores.to_csv(OUT/'metrics.csv',index=False)
    for dimension in ['period','month','hour_start','load_regime','price_regime']:
        summarize(p,keys+[dimension]).to_csv(OUT/f'by_{dimension}.csv',index=False)
    pairs=[]
    for (target,year,cohort,model),g in p.groupby(['target_name','year','cohort','model']):
        base=g.loc[g.scheme.eq('global')]
        for scheme,v in g.loc[~g.scheme.eq('global')].groupby('scheme'):
            a=v.merge(base[['delivery_start_utc','actual','prediction']],on='delivery_start_utc',suffixes=('_new','_base'),validate='one_to_one')
            np.testing.assert_array_equal(a.actual_new,a.actual_base)
            a['old_abs']=(a.prediction_base-a.actual_base).abs();a['new_abs']=(a.prediction_new-a.actual_new).abs()
            daily=a.groupby('delivery_date').agg(old=('old_abs','sum'),new=('new_abs','sum'),n=('actual_new','size')).reset_index()
            rng=np.random.default_rng(17)
            starts=rng.integers(len(daily),size=(1000,int(np.ceil(len(daily)/7))))
            ix=((starts[:,:,None]+np.arange(7))%len(daily)).reshape(1000,-1)[:,:len(daily)]
            totals=daily[['old','new','n']].to_numpy()[ix].sum(axis=1)
            draws=(totals[:,0]-totals[:,1])/totals[:,2]
            old,new=score(a.actual_base.to_numpy(),a.prediction_base.to_numpy()),score(a.actual_new.to_numpy(),a.prediction_new.to_numpy())
            pairs.append({'target_name':target,'year':year,'cohort':cohort,'model':model,'scheme':scheme,'n':len(a),'mae_before':old['mae'],'mae_after':new['mae'],
                          'mae_improvement':old['mae']-new['mae'],'rmse_before':old['rmse'],'rmse_after':new['rmse'],'bias_before':old['bias'],'bias_after':new['bias'],
                          'bootstrap_improvement_low':np.quantile(draws,.025),'bootstrap_improvement_high':np.quantile(draws,.975)})
    result=pd.DataFrame(pairs);result.to_csv(OUT/'comparison.csv',index=False)
    print(result.loc[result.year.eq(2025),['target_name','cohort','model','scheme','mae_before','mae_after','mae_improvement']].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['diagnose','fit','compare'],nargs='?',default='diagnose');args=parser.parse_args()
    globals()[args.stage]()
