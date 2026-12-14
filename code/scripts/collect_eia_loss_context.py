"""Collect ERCO-only EIA-930 actuals for retrospective loss diagnosis, not predictors."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,json,hashlib
from datetime import datetime,timezone
import requests
ROOT=Path(__file__).resolve().parents[2]/'output/trading_diagnosis/raw'

def collect(item):
    year,half=item;url=f'https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{year}_{half}.csv'
    p=ROOT/f'EIA930_ERCO_{year}_{half}.csv'
    if p.exists():return dict(url=url,path=p.name,status='cached',sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    response=requests.get(url,stream=True,timeout=(20,120));response.raise_for_status();response.encoding='utf-8-sig'
    reader=csv.DictReader(response.iter_lines(decode_unicode=True));headers=reader.fieldnames
    if not headers:raise ValueError('Empty EIA response')
    ba=next((c for c in headers if c.lower().strip()=='balancing authority'),None)
    if ba is None:raise ValueError('Unknown EIA fields: '+str(headers))
    rows=0;tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=headers);writer.writeheader()
        for row in reader:
            if row[ba]=='ERCO':writer.writerow(row);rows+=1
    if not rows:tmp.unlink();raise ValueError('No ERCO observations')
    tmp.replace(p)
    result=dict(url=url,path=p.name,rows=rows,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),retrieved_at_utc=datetime.now(timezone.utc).isoformat(),role='After-event actual/context only; EIA definitions may differ from ERCOT native load')
    print(json.dumps(result),flush=True);return result

if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(collect,[(y,h) for y in [2025,2026] for h in ['Jan_Jun','Jul_Dec']]))
    (ROOT/'eia_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
