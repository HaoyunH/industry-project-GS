"""Add richer physical forecasts where originally available, without backcasting.

Before 2023 there are no trainable weather rows, so explicitly alias the
simpler physical-history model. 2023–2026 fit the richer inputs on all eligible
past rows, with missingness flags and no invented historical weather.
"""
from pathlib import Path
import json,shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import torch
import pandas as pd,numpy as np
from powerforecast.trading_physical_comparison import admissible_days
from powerforecast.hourly_price_challengers import physical_features
from powerforecast.trading_physical_history import OUT,WINDOWS,worker,evaluate
B=Path(__file__).resolve().parents[2];GROUP='physical_history_weather_2021'

def prepare():
 from build_historical_weather_inputs import prepare as build
 build()


def main():
 status=pd.read_csv(OUT/'model_run_status.csv');status=status.loc[status.group.ne(GROUP)].copy()
 if len(status)!=96 or not status.status.eq('done').all():raise ValueError('Finish original96jobs before addingrichvariant')
 prepare();design=json.loads((OUT/'model_grid_design.json').read_text());key=design['input_version'];records=[]
 for year in range(2011,2023):
  for window in WINDOWS:
   base=OUT/f'models/{key}/{year}/{window}/physical_seasonal_history';dest=OUT/f'models/{key}/{year}/{window}/{GROUP}';dest.mkdir(parents=True,exist_ok=True);shutil.copyfile(base/'predictions.parquet',dest/'predictions.parquet');audit=json.loads((base/'audit.json').read_text());audit.update(group=GROUP,model_alias=str(base.relative_to(OUT)),rich_training_observations=0,explanation='Richerinputsunavailableintraining. Same forecast as physicalhistorycontrol.');(dest/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');(dest/'MODEL_ALIAS.json').write_text(json.dumps(dict(parameter_directory=str(base.relative_to(OUT)),reason=audit['explanation']),indent=2));records.append(audit)
 tasks=[(year,window,GROUP,key) for year in [2023,2024,2025,2026] for window in WINDOWS]
 with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
  for future in as_completed([pool.submit(worker,t) for t in tasks]):
   record=future.result();records.append(record);print('Added richmodel',json.dumps(record),flush=True)
 pd.concat([status,pd.DataFrame(records)],ignore_index=True).to_csv(OUT/'model_run_status.csv',index=False);design['groups']=list(dict.fromkeys([*design['groups'],GROUP]));design['recent_rich_extension']='Archivedweatherfrom2021, ownweatherphysicalforecastsfrom2022, planning/regionalfeaturesfrom2023. Fitpriceversions2023–26; earlierpredictionsaliasphysicalhistory. Samepricecohort.';(OUT/'model_grid_design.json').write_text(json.dumps(design,indent=2)+'\n')
 evaluate()

if __name__=='__main__':
 import sys
 if '--recent-fits-only' in sys.argv:
  prepare();key=json.loads((OUT/'model_grid_design.json').read_text())['input_version']
  tasks=[(year,window,GROUP,key) for year in [2023,2024,2025,2026] for window in WINDOWS]
  with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
   for future in as_completed([pool.submit(worker,t) for t in tasks]):print('Prefit richmodel',json.dumps(future.result()),flush=True)
 else:main()
