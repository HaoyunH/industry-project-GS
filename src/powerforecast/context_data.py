"""Additional public context acquisition; observational data remain EDA-only."""
import io
import json
import hashlib
from datetime import datetime,timezone
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from .config import DATA,PROCESSED
from .http import session,download_file

def collect_context():
    client=session()
    root=DATA/'raw'/'context'
    root.mkdir(parents=True,exist_ok=True)
    old_path=root/'manifest.json'
    old={r['file']:r for r in json.loads(old_path.read_text())} if old_path.exists() else {}
    manifest=[]
    def get(url,name,zip_expected=False):
        path=root/name
        if path.exists() and name.startswith('noaa_') and path.read_bytes().lstrip().startswith(b'<!DOCTYPE'):
            quarantine=root/'rejected_http'; quarantine.mkdir(exist_ok=True)
            path.replace(quarantine/(name+'.html'))
        if not path.exists():
            download_file(client,url,path,expect_zip=zip_expected)
        if name.startswith('noaa_'):
            check=pd.read_csv(path,nrows=2)
            if not {'STATION','DATE','TMP'}.issubset(check.columns):
                raise ValueError('NOAA returned an unrecognized schema')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        earlier=old.get(name,{})
        retrieved=earlier.get('retrieved_at_utc') if earlier.get('sha256')==digest else None
        manifest.append({'file':name,'url':url,'sha256':digest,
                         'retrieved_at_utc':retrieved or datetime.now(timezone.utc).isoformat(),'checked_at_utc':datetime.now(timezone.utc).isoformat(),'use':'Observation/target only until original availability audited'})
        (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
        return path
    listing='https://www.ercot.com/misapp/servlets/IceDocListJsonWS?reportTypeId=13061'
    response=client.get(listing,timeout=45)
    response.raise_for_status()
    docs=response.json()['ListDocsByRptTypeRes']['DocumentList']
    for item in docs:
        doc=item['Document']
        if doc['FriendlyName'] not in {f'RTMLZHBSPP_{y}' for y in range(2021,2026)}:
            continue
        get('https://www.ercot.com/misdownload/servlets/mirDownload?doclookupId='+doc['DocID'],doc['FriendlyName']+'.zip',True)
    book_path=get('https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls','henry_hub_daily.xls')
    book=pd.ExcelFile(book_path)
    print('EIA sheets',book.sheet_names,flush=True)
    print(pd.read_excel(book,sheet_name=book.sheet_names[-1],header=None,nrows=6).to_string(index=False,header=False),flush=True)
    stations=get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv','isd-history.csv')
    station_data=pd.read_csv(stations,dtype=str)
    matches=station_data[station_data['WBAN'].eq('03927') & station_data['USAF'].ne('999999') & station_data['END'].ge('20250101')]
    if matches.empty:
        raise ValueError('Cannot independently locate DFW station')
    chosen=matches.iloc[0]
    station=chosen['USAF']+chosen['WBAN']
    print('NOAA station',chosen[['USAF','WBAN','STATION NAME']].to_dict(),flush=True)
    for year in range(2021,2026):
        print('NOAA',year,flush=True)
        get(f'https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{station}.csv',f'noaa_dfw_{year}.csv')
    with ZipFile(root/'RTMLZHBSPP_2025.zip') as z:
        names=z.namelist()
        print('RT members',names[:3],flush=True)
        book=pd.ExcelFile(io.BytesIO(z.read(names[0])))
        print('RT sheets',book.sheet_names,flush=True)
        print(pd.read_excel(book,nrows=3).to_string(index=False),flush=True)
    return root
