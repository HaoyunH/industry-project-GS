"""Collect original ERCOT forecast reports posted before daily 09:00 decisions."""
from pathlib import Path
import json,hashlib
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from powerforecast.rt15_fundamentals import PRODUCTS,normalize,download
B=Path(__file__).resolve().parents[2];OUT=B/'output/trading_physical_comparison/ercot_vintages'

def main():
 manifest=[]
 for name in ['load','wind','solar']:
  payload=json.loads((OUT/f'{name}_listing.json').read_text());docs=pd.DataFrame([r['Document'] for r in payload['ListDocsByRptTypeRes']['DocumentList']]);docs=docs.loc[docs.FriendlyName.str.endswith('_csv')].copy();docs['posted']=pd.to_datetime(docs.PublishDate,utc=True)
  choices={}
  for day in pd.date_range('2026-11-01','2026-12-03'):
   issue=(day-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
   ready=docs.loc[(docs.posted+pd.Timedelta(minutes=5)<=issue)&(docs.posted>=issue-pd.Timedelta(hours=3))].sort_values('posted')
   if len(ready):choices[ready.iloc[-1].DocID]=ready.iloc[-1].to_dict()
  folder=OUT/name;folder.mkdir(exist_ok=True)
  def one(doc):
   blob=download(doc['DocID'],folder);f=normalize(name,blob,doc);rec=dict(product=name,doc_id=doc['DocID'],published_at=str(doc['posted']),retrieved_at=str(pd.Timestamp.now(tz='UTC')),sha256=hashlib.sha256(blob).hexdigest(),url='https://www.ercot.com/misdownload/servlets/mirDownload?doclookupId='+doc['DocID']);return f,rec
  with ThreadPoolExecutor(max_workers=4) as pool:got=list(pool.map(one,choices.values()))
  frames=[v[0] for v in got];manifest.extend(v[1] for v in got)
  cached=B/f'output/rt15_amistad_physical/{name}_vintages.parquet'
  if cached.exists():frames.append(pd.read_parquet(cached))
  allf=pd.concat(frames,ignore_index=True).drop_duplicates(['delivery_hour','posted','doc_id']);allf['available_at_utc']=allf.posted+pd.Timedelta(minutes=5);allf.to_parquet(OUT/f'{name}_vintages.parquet',index=False)
  print(name,len(choices),'new reports',len(allf),'rows',flush=True)
 (OUT/'download_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
