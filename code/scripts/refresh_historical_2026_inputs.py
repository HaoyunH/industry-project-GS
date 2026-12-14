"""Prepare the latest2026 physical data, then update test-only predictions.

No price model refit. Assert all pre2026 feature rows remain identical.
Run --prepare while forecasts run, --apply only after original forecast/eval ends.
"""
from pathlib import Path
import json,shutil,hashlib,sys
import torch,joblib
import numpy as np,pandas as pd
from powerforecast import trading_physical_history_data as hd
from powerforecast.trading_physical_history import OUT,GROUPS,WINDOWS,MODELS,evaluate
from powerforecast.trading_walkforward import cached_neural
FRESH=OUT/'latest_2026_inputs'

def prepare():
 FRESH.mkdir(exist_ok=True)
 for sub in ['raw','normalized','component_models']:(FRESH/sub).mkdir(exist_ok=True)
 shutil.copyfile(OUT/'raw/native_load_2026_latest.zip',FRESH/'raw/native_load_2026_latest.zip')
 for p in (OUT/'normalized').glob('*'):
  if p.name!='load_2026.parquet':shutil.copyfile(p,FRESH/'normalized'/p.name)
 for p in (OUT/'component_models').glob('*'):
  if not ('2026-' in p.name and '_load_mw' in p.name):shutil.copyfile(p,FRESH/'component_models'/p.name)
 hd.OUT=FRESH;hd.build()
 print('Prepared refreshed physical features',flush=True)

def apply():
 status=pd.read_csv(OUT/'model_run_status.csv')
 if len(status)!=96 or not status.status.eq('done').all():raise ValueError('Do not alter inputs before all forecast jobs finish')
 f=pd.read_parquet(OUT/'price_panel.parquet');freshf=pd.read_parquet(FRESH/'price_panel.parquet');pd.testing.assert_frame_equal(f,freshf)
 oldph=pd.read_parquet(OUT/'physical_features.parquet');newph=pd.read_parquet(FRESH/'physical_features.parquet');pre=f.delivery_date.dt.year.lt(2026);pd.testing.assert_frame_equal(oldph.loc[pre],newph.loc[pre]);assert list(oldph)==list(newph)
 price=pd.read_parquet(OUT/'inputs_prices_calendar.parquet');forecast=[c for c in newph if not c.startswith('historical_49d_')];xs={'physical_seasonal':pd.concat([price,newph[forecast]],axis=1),'physical_seasonal_history':pd.concat([price,newph],axis=1)}
 key=json.loads((OUT/'model_grid_design.json').read_text())['input_version'];take=f.delivery_date.dt.year.eq(2026);g=f.loc[take].reset_index(drop=True);updated=[]
 for window in WINDOWS:
  for group,x in xs.items():
   old=pd.read_parquet(OUT/f'inputs_{group}.parquet');pd.testing.assert_frame_equal(old.loc[pre],x.loc[pre]);folder=OUT/f'models/{key}/2026/{window}/{group}';df=pd.read_parquet(folder/'predictions.parquet');pred={};testx=x.loc[take].reset_index(drop=True)
   for model in MODELS:
    pred[model]={}
    for target in ['rt','spread']:
     bundle=joblib.load(folder/f'{model}_{target}.joblib');dx=testx[bundle['features']]
     if model in ['ann','rnn','lstm']:p=cached_neural(dx,g.delivery_date,pd.Series(False,index=g.index),g.rt_price_usd_mwh,model,folder/f'{model}_{target}.npz')
     else:p=bundle['model'].predict(dx)
     pred[model][target]=p
   for how,agg in [('mean',np.mean),('median',np.median)]:pred['combined_'+how]={t:agg(np.array([pred[m][t] for m in MODELS]),axis=0) for t in ['rt','spread']}
   for model,targets in pred.items():
    mask=df.model.eq(model)&df.split.eq('test');assert df.loc[mask,'delivery_start_utc'].reset_index(drop=True).equals(g.delivery_start_utc)
    df.loc[mask,'predicted_rt']=targets['rt'];df.loc[mask,'predicted_spread']=targets['spread']
   oldpath=folder/'predictions_before_latest_load.parquet'
   if not oldpath.exists():shutil.copyfile(folder/'predictions.parquet',oldpath)
   df.to_parquet(folder/'predictions.parquet',index=False);audit=json.loads((folder/'audit.json').read_text());audit['test_input_refresh']='Latest2026load and regional actuals. Pre2026feature equality verified; same trained weights and validation rules.';(folder/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');updated.append(dict(window=window,group=group,forecast_sha256=hashlib.sha256((folder/'predictions.parquet').read_bytes()).hexdigest()))
 for group,x in xs.items():
  old=OUT/f'inputs_{group}.parquet';backup=OUT/f'inputs_{group}_before_latest_load.parquet'
  if not backup.exists():shutil.copyfile(old,backup)
  x.to_parquet(old,index=False)
 if not (OUT/'physical_features_before_latest_load.parquet').exists():shutil.copyfile(OUT/'physical_features.parquet',OUT/'physical_features_before_latest_load.parquet')
 newph.to_parquet(OUT/'physical_features.parquet',index=False);shutil.copyfile(FRESH/'actual_physical_coverage.csv',OUT/'actual_physical_coverage.csv');shutil.copyfile(FRESH/'actual_physical_history.parquet',OUT/'actual_physical_history.parquet')
 (OUT/'latest_input_refresh.json').write_text(json.dumps(dict(updated=updated,training_and_validation_unchanged=True,latest_load='October2026 native load and regional measurements, current public archive',original_input_version=key,refreshed_physical_sha256=hashlib.sha256((OUT/'physical_features.parquet').read_bytes()).hexdigest(),source=json.loads((OUT/'raw/native_load_2026_latest.metadata.json').read_text()),note='Original predictions and feature snapshots retained. Only2026testinputs changed. Archive-revision and45day availability caveats remain.'),indent=2)+'\n')
 evaluate()
 print('Updated all2026physical-testpredictions and replayed matched accounts',flush=True)

if __name__=='__main__':
 if '--apply' in sys.argv:apply()
 else:prepare()
