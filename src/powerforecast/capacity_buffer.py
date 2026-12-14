"""Publication-admitted SARA/MORA planning capacity, excluding storage."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd
import requests
from .config import DATA, ROOT

RAW = DATA / 'raw/mora'
MORA_LEDGER = DATA / 'feature_store/mora_capacity_vintages.parquet'
LEDGER = DATA / 'feature_store/planning_capacity_vintages.parquet'
BUFFER_FEATURES = ['supply_buffer_gw', 'supply_buffer_fraction', 'buffer_below_5_gw']


def parse_workbook(path, index_date=None):
    cover=pd.read_excel(path,sheet_name='Cover',header=None).astype(str)
    text=' '.join(cover.to_numpy().ravel())
    month=re.search(r'Reporting Month:\s*([A-Za-z]+\s+\d{4})',text)
    stamp=re.search(r'Report Date:.*?([A-Za-z]+\s+\d{1,2},\s*\d{4})',text)
    if month:
        report_month=pd.Timestamp(datetime.strptime(month[1],'%B %Y'))
    else:
        # Later MORA workbooks use a native Excel timestamp instead of month text.
        native=pd.read_excel(path,sheet_name='Cover',header=None)
        dates=[]
        for _,row in native.iterrows():
            for c,value in row.items():
                if isinstance(value,str) and value.strip()=='Reporting Month:':
                    dates.extend(v for v in row.iloc[c+1:] if isinstance(v,(pd.Timestamp,datetime)))
        if len(dates)!=1:raise ValueError('MORA publication dates missing')
        report_month=pd.Timestamp(dates[0]).normalize().replace(day=1)
    if not stamp and index_date is None:raise ValueError('MORA publication dates missing')
    published=pd.Timestamp(datetime.strptime(stamp[1],'%B %d, %Y')) if stamp else pd.Timestamp(index_date)
    if index_date is not None:published=max(published,pd.Timestamp(index_date))
    table=pd.read_excel(path,sheet_name='Monthly Outlook',header=None)
    labels={}
    for i,row in table.iterrows():
        for c,v in row.items():
            if isinstance(v,str):
                label=' '.join(v.split()).lower()
                if label.startswith('thermal, excluding'):label='thermal'
                if label in ['thermal','hydro','expected thermal outages']:
                    values=pd.to_numeric(row.iloc[c+1:],errors='coerce').dropna()
                    if len(values):labels.setdefault(label,float(values.iloc[0]))
    if set(labels)!= {'thermal','hydro','expected thermal outages'}:raise ValueError('Unexpected MORA scenario table: '+str(labels))
    capacity=labels['thermal']+labels['hydro']-labels['expected thermal outages']
    if not 30000<capacity<150000:raise ValueError('Invalid dispatchable planning capacity')
    return {'report_month':report_month,'report_date':published,'thermal_mw':labels['thermal'],
            'hydro_mw':labels['hydro'],'expected_thermal_outages_mw':labels['expected thermal outages'],
            'dispatchable_capacity_mw':capacity}


def collect_mora():
    RAW.mkdir(parents=True,exist_ok=True)
    links={}
    for year in [2023,2024,2025,2026]:
        url=f'https://www.ercot.com/gridinfo/resource/{year}' if year<2026 else 'https://www.ercot.com/gridinfo/resource'
        response=requests.get(url,timeout=60);response.raise_for_status()
        (RAW/f'index_{year}.html').write_text(response.text,encoding='utf-8')
        for match in re.finditer(r'href="([^"]+\.xlsx)"',response.text,re.I):
            url=match[1]
            if 'mora' not in url.lower():continue
            if 'december2026' in url.lower() or 'january_2027' in url.lower():continue
            date=re.search(r'([A-Z][a-z]{2}\s+\d{1,2},\s+\d{4})\s*-\s*xlsx',response.text[match.end():match.end()+1200])
            if not date:raise ValueError('MORA index posting date unavailable: '+url)
            published=pd.Timestamp(date[1])
            links[url]=max(links.get(url,published),published)
    def fetch(url):
        url='https://www.ercot.com'+url if url.startswith('/') else url
        path=RAW/url.rsplit('/',1)[-1]
        response=requests.get(url,timeout=90);response.raise_for_status();path.write_bytes(response.content)
        row=parse_workbook(path,links[url])
        modified=pd.Timestamp(response.headers['Last-Modified']).tz_convert('UTC')
        # Date-only report stamps receive the complete publication day plus one day.
        available=max((row['report_date']+pd.Timedelta(days=2)).tz_localize('America/Chicago').tz_convert('UTC'),modified)
        return row|{'url':url,'file':path.name,'sha256':hashlib.sha256(response.content).hexdigest(),
                    'last_modified_utc':modified,'available_at_utc':available,
                    'original_historical_object_certified':False}
    rows=[];errors=[]
    with ThreadPoolExecutor(6) as pool:
        futures=[(u,pool.submit(fetch,u)) for u in sorted(links)]
        for url,f in futures:
            try:rows.append(f.result())
            except Exception as e:errors.append({'url':url,'error':str(e)})
    ledger=pd.DataFrame(rows).sort_values(['report_month','available_at_utc'])
    ledger.to_parquet(MORA_LEDGER,index=False)
    (RAW/'manifest.json').write_text(json.dumps({'reports':ledger.astype(str).to_dict('records'),'errors':errors,
       'semantics':'First published deterministic scenario: thermal + hydro - expected thermal outages; no storage/imports; monthly planning proxy, not hourly operating reserve.',
       'revision_limit':'Report dates and HTTP object metadata checked; original historical revision history not independently certified.'},indent=2))
    print('MORA',len(ledger),'reports',len(errors),'parse/download errors',flush=True)
    return ledger


def parse_sara(path, published, modified):
    book=pd.ExcelFile(path)
    capacity=pd.read_excel(book,sheet_name='Forecasted Capacity',header=None)
    values={}
    for _,row in capacity.iterrows():
        for c,v in row.items():
            if isinstance(v,str):
                numeric=pd.to_numeric(row.iloc[c+1:],errors='coerce').dropna()
                if len(numeric)>=2:values[' '.join(v.split())]=float(numeric.iloc[1])
    thermal=sum(v for k,v in values.items() if k.startswith(('Thermal Resources,',
        'Switchable Capacity Total','Less Switchable Capacity Unavailable',
        'Available Mothballed Capacity','Capacity from Private Use Networks',
        'Operational Co-located Resources','Planned Thermal Resources')))
    hydro=next(v for k,v in values.items() if k.startswith('Hydroelectric,'))
    sheet=next(s for s in book.sheet_names if s.startswith('Base &'))
    scenarios=pd.read_excel(book,sheet_name=sheet,header=None)
    outages={'planned':[],'unplanned':[]}
    for _,row in scenarios.iterrows():
        for c,v in row.items():
            if isinstance(v,str):
                label=' '.join(v.split()).lower()
                for key,text in [('planned','typical planned outages, thermal'),('unplanned','typical unplanned outages, thermal')]:
                    if label==text:
                        outages[key].append(float(pd.to_numeric(row.iloc[c+1:],errors='coerce').dropna().iloc[0]))
    spring='Spring' in path.name
    months=[3,4,5] if spring else ([6,7,8,9] if 'Summer' in path.name else [10,11])
    if len(outages['planned'])!=(2 if spring else 1) or len(outages['unplanned'])!=len(outages['planned']):
        raise ValueError('Unexpected SARA outage scenarios')
    available=max((pd.Timestamp(published)+pd.Timedelta(days=2)).tz_localize('America/Chicago').tz_convert('UTC'),pd.Timestamp(modified))
    rows=[]
    for month in months:
        j=1 if spring and month==5 else 0
        outage=outages['planned'][j]+outages['unplanned'][j]
        net=thermal+hydro-outage
        if not 30000<net<150000:raise ValueError('Invalid SARA capacity')
        rows.append({'report_month':pd.Timestamp(2023,month,1),'report_date':pd.Timestamp(published),
          'thermal_mw':thermal,'hydro_mw':hydro,'expected_thermal_outages_mw':outage,
          'dispatchable_capacity_mw':net,'available_at_utc':available,'file':path.name,
          'report_family':'SARA','thermal_components':json.dumps(values),
          'original_historical_object_certified':False})
    return rows


def collect():
    mora=pd.read_parquet(MORA_LEDGER) if MORA_LEDGER.exists() else collect_mora()
    mora=mora.assign(report_family='MORA')
    root=DATA/'raw/sara';root.mkdir(parents=True,exist_ok=True)
    response=requests.get('https://www.ercot.com/gridinfo/resource/2023',timeout=60);response.raise_for_status()
    (root/'index_2023.html').write_text(response.text,encoding='utf-8')
    specifications=[('SARA_Spring2023.xlsx','2023-03-08'),
        ('SARA_Summer2023_Revised.xlsx','2023-05-05'),('SARA_Fall2023.xlsx','2023-09-19')]
    rows=[]
    for name,published in specifications:
        urls=re.findall(r'href="([^"]*'+re.escape(name)+r')"',response.text)
        if len(set(urls))!=1:raise ValueError('SARA source ambiguous: '+name)
        url=urls[0];url='https://www.ercot.com'+url if url.startswith('/') else url
        r=requests.get(url,timeout=60);r.raise_for_status();path=root/name;path.write_bytes(r.content)
        modified=pd.Timestamp(r.headers['Last-Modified']).tz_convert('UTC')
        for row in parse_sara(path,published,modified):
            row.update(url=url,sha256=hashlib.sha256(r.content).hexdigest(),last_modified_utc=modified)
            rows.append(row)
    combined=pd.concat([pd.DataFrame(rows),mora],ignore_index=True).sort_values(['report_month','available_at_utc'])
    combined.to_parquet(LEDGER,index=False)
    (root/'manifest.json').write_text(json.dumps({'records':pd.DataFrame(rows).astype(str).to_dict('records'),
      'mapping':'Expected seasonal thermal + net switchable + available mothball + PUN + co-located LFL generation + planned thermal, plus hydro, minus typical planned and unplanned thermal outages. Storage/imports/wind/solar excluded.',
      'validity':'Spring March-May (separate May outage assumptions), summer June-September, fall October-November. No extrapolation beyond season.',
      'limits':'Same planning-capacity concept as MORA, different seasonal/monthly granularity. Original object revision history not independently certified.'},indent=2))
    print('Combined planning capacity:',len(combined),'monthly vintage records',flush=True)
    return combined


def attach_capacity(frame, ledger=None):
    ledger=pd.read_parquet(LEDGER) if ledger is None else ledger
    ledger=ledger.copy()
    ledger['available_at_utc']=pd.to_datetime(ledger.available_at_utc,utc=True).astype('datetime64[ns, UTC]')
    f=frame.copy();f['_row']=np.arange(len(f));f['_month']=f.delivery_date.dt.to_period('M').dt.to_timestamp()
    f['issue_at_utc']=pd.to_datetime(f.issue_at_utc,utc=True).astype('datetime64[ns, UTC]')
    parts=[]
    for month,g in f.groupby('_month',sort=False):
        reports=ledger.loc[ledger.report_month.eq(month)].sort_values('available_at_utc')
        if reports.empty:
            g['dispatchable_capacity_mw']=np.nan;g['capacity_available_at_utc']=pd.NaT;g['capacity_source']=''
        else:
            selected=reports[['available_at_utc','dispatchable_capacity_mw','file']].rename(columns={'available_at_utc':'capacity_available_at_utc','file':'capacity_source'})
            g=pd.merge_asof(g.sort_values('issue_at_utc'),selected,left_on='issue_at_utc',right_on='capacity_available_at_utc',direction='backward')
        parts.append(g)
    f=pd.concat(parts).sort_values('_row').drop(columns=['_row','_month']).reset_index(drop=True)
    known=f.dispatchable_capacity_mw.notna()
    if not (pd.to_datetime(f.loc[known,'capacity_available_at_utc'],utc=True)<=f.loc[known,'issue_at_utc']).all():raise ValueError('Future MORA report')
    f['dispatchable_capacity_gw']=f.dispatchable_capacity_mw/1000
    f['supply_buffer_gw']=f.dispatchable_capacity_gw-f.forecast_net_load_mw/1000
    supply=f.dispatchable_capacity_mw+f.forecast_wind_mw+f.forecast_solar_mw
    f['supply_buffer_fraction']=(supply-f.forecast_load_mw)/supply
    f['buffer_below_5_gw']=np.maximum(5-f.supply_buffer_gw,0)
    return f


if __name__=='__main__':collect()
