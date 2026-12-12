"""Extend North Hub final-archive price history; never substitutes future physicals."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from zipfile import ZipFile
import sys,json,hashlib
import torch
import numpy as np
import pandas as pd
from .http import session,download_file
from .hourly_price_challengers import hourly_index
from .rt15_data import normalize
from .trading_latest import complete_hourly

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'output/trading_history'


def read_archive(path,kind):
    runtime=BASE/'output/local_runtime'
    if runtime.exists() and str(runtime) not in sys.path:sys.path.insert(0,str(runtime))
    with ZipFile(path) as z:
        member,=[n for n in z.namelist() if n.lower().endswith('.xlsx')]
        sheets=pd.read_excel(BytesIO(z.read(member)),sheet_name=None,engine='calamine')
    pieces=[]
    for f in sheets.values():
        point='Settlement Point Name' if 'Settlement Point Name' in f else 'Settlement Point'
        f=f.loc[f[point].eq('HB_NORTH')].copy()
        if f.empty:continue
        if kind=='rt':
            rows=f[['Delivery Date','Delivery Hour','Delivery Interval','Repeated Hour Flag','Settlement Point Price']].itertuples(index=False,name=None)
            pieces.append(normalize(rows).set_index('delivery_start_utc').price)
        else:
            h=pd.DataFrame(dict(delivery_date=pd.to_datetime(f['Delivery Date']).dt.normalize().to_numpy(),
                 hour=f['Hour Ending'].astype(str).to_numpy(),repeat=f['Repeated Hour Flag'].eq('Y').to_numpy(),price=f['Settlement Point Price'].astype(float).to_numpy()))
            if not f['Repeated Hour Flag'].isin(['Y','N']).all():raise ValueError('Unknown DA DST flag')
            h['hour_ending']=h.hour.str.extract(r'^(\d+)').astype(int)
            pieces.append(h.set_index(hourly_index(h)).price)
    s=pd.concat(pieces).sort_index()
    if not s.index.is_unique or not np.isfinite(s).all():raise ValueError('Invalid old price archive')
    return complete_hourly(s) if kind=='rt' else s


def run():
    OUT.mkdir(parents=True,exist_ok=True);raw=OUT/'raw';raw.mkdir(exist_ok=True)
    tasks=[]
    for report,kind in [(13060,'da'),(13061,'rt')]:
        path=BASE/f'output/trading_latest/raw/listing_{report}.json'
        docs=[r['Document'] for r in json.loads(path.read_text())['ListDocsByRptTypeRes']['DocumentList']]
        for year in range(2010,2021):
            name=('DAMLZHBSPP_' if kind=='da' else 'RTMLZHBSPP_')+str(year)
            d=max([d for d in docs if d['FriendlyName']==name],key=lambda r:r['PublishDate'])
            tasks.append((kind,year,d))
    def one(task):
        kind,year,d=task;p=raw/(d['FriendlyName']+'.zip')
        if not p.exists():download_file(session(),'https://www.ercot.com/misdownload/servlets/mirDownload',p,params={'doclookupId':d['DocID']})
        return dict(kind=kind,year=year,doc=d,path=str(p.relative_to(BASE)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(one,tasks))
    (OUT/'source_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    parts=[];audits=[]
    for record in records:
        kind=record['kind'];year=record['year'];target=OUT/f'{kind}_{year}_hourly.parquet'
        if not target.exists():
            s=read_archive(BASE/record['path'],kind)
            s.rename('price').rename_axis('delivery_start_utc').reset_index().to_parquet(target,index=False)
        f=pd.read_parquet(target)
        audits.append(dict(kind=kind,year=year,rows=len(f),first=str(f.delivery_start_utc.min()),last=str(f.delivery_start_utc.max()),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        print('Normalized',kind,year,len(f),flush=True)
    pd.DataFrame(audits).to_csv(OUT/'historical_coverage.csv',index=False)

if __name__=='__main__':run()
