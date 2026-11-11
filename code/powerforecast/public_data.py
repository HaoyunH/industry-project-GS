"""Reproducible public archive acquisition. No credentials are read."""
import hashlib
import io
import json
from datetime import datetime, timezone
from zipfile import ZipFile

import numpy as np
import pandas as pd
from .config import DATA, PROCESSED
from .http import download_file, session


def collect_public_prices():
    client = session()
    listing = 'https://www.ercot.com/misapp/servlets/IceDocListJsonWS?reportTypeId=13060'
    response = client.get(listing, timeout=45)
    response.raise_for_status()
    documents = response.json()['ListDocsByRptTypeRes']['DocumentList']
    root = DATA / 'raw' / 'prices'
    root.mkdir(parents=True, exist_ok=True)
    old_path=root/'manifest.json'
    old={r['file']:r for r in json.loads(old_path.read_text())} if old_path.exists() else {}
    rows = []
    for item in documents:
        doc = item['Document']
        name = doc['FriendlyName']
        if name not in {f'DAMLZHBSPP_{y}' for y in range(2021, 2026)}:
            continue
        url = 'https://www.ercot.com/misdownload/servlets/mirDownload?doclookupId=' + doc['DocID']
        dest = root / (name + '.zip')
        if not dest.exists():
            download_file(client, url, dest)
        rows.append({'file': dest.name, 'url': url, 'publication_timestamp_source': doc['PublishDate'],
                     'retrieved_at_utc': old.get(dest.name,{}).get('retrieved_at_utc',datetime.now(timezone.utc).isoformat()),
                     'checked_at_utc':datetime.now(timezone.utc).isoformat(),
                     'sha256': hashlib.sha256(dest.read_bytes()).hexdigest()})
    if len(rows) != 5:
        raise ValueError('Expected five annual price archives')
    (root / 'manifest.json').write_text(json.dumps(rows, indent=2))
    with ZipFile(root / 'DAMLZHBSPP_2025.zip') as z:
        names = z.namelist()
        b = pd.ExcelFile(io.BytesIO(z.read(names[0])))
        print('price members', names[:3], 'sheets', b.sheet_names)
        print(pd.read_excel(b, nrows=3).to_string(index=False))
    return rows


def fuelmix_hourly():
    root = DATA / 'raw' / 'fuelmix'
    rows = []
    with ZipFile(root / 'FuelMixReport_PreviousYears.zip') as z:
        payloads = [(str(y), io.BytesIO(z.read(f'IntGenbyFuel{y}.xlsx'))) for y in range(2021, 2025)]
    payloads.append(('2025', root / 'IntGenbyFuel2025.xlsx'))
    for year, payload in payloads:
        book = pd.ExcelFile(payload)
        for sheet in ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']:
            data = pd.read_excel(book, sheet_name=sheet)
            selected = data.loc[data.Fuel.isin(['Wind', 'Solar'])]
            interval_cols = [c for c in data.columns if ':' in str(c)]
            for _, row in selected.iterrows():
                values = pd.to_numeric(row[interval_cols], errors='raise')
                if not np.isclose(values.sum(), float(row['Total']), rtol=1e-6, atol=0.1):
                    raise ValueError(f'Fuel total does not reconcile {year} {sheet}')
                for he in range(1, 25):
                    cols = [f'{he-1}:15', f'{he-1}:30', f'{he-1}:45', f'{he}:00' if he < 24 else '0:00']
                    vals = row[cols].astype(float)
                    # Spring's non-existent hour is stored as NaN (or zero).
                    if vals.isna().all():
                        continue
                    if vals.isna().any():
                        raise ValueError('Partially missing fuel hour')
                    rows.append({'delivery_date': pd.Timestamp(row.Date).strftime('%Y-%m-%d'), 'hour_ending': he,
                                 'repeat': False, 'fuel': row.Fuel, 'generation_mw': float(vals.sum()),
                                 'settlement_type': row['Settlement Type'], 'source': f'IntGenbyFuel{year}.xlsx::{sheet}'})
                extra = ['01:15 (DST)','01:30 (DST)','01:45 (DST)','02:00 (DST)']
                if set(extra).issubset(row.index) and row[extra].notna().all():
                    rows.append({'delivery_date': pd.Timestamp(row.Date).strftime('%Y-%m-%d'), 'hour_ending': 2,
                                 'repeat': True, 'fuel': row.Fuel, 'generation_mw': float(row[extra].sum()),
                                 'settlement_type': row['Settlement Type'], 'source': f'IntGenbyFuel{year}.xlsx::{sheet}'})
    result = pd.DataFrame(rows)
    if result.duplicated(['delivery_date','hour_ending','repeat','fuel']).any():
        raise ValueError('Duplicate fuel intervals')
    result.to_parquet(PROCESSED / 'fuelmix_hourly.parquet', index=False)
    return result


def normalize_prices():
    rows = []
    for path in sorted((DATA/'raw'/'prices').glob('DAMLZHBSPP_*.zip')):
        with ZipFile(path) as z:
            for member in z.namelist():
                if not member.endswith('.xlsx'):
                    continue
                book = pd.ExcelFile(io.BytesIO(z.read(member)))
                for sheet in book.sheet_names:
                    data = pd.read_excel(book,sheet_name=sheet)
                    data = data[data['Settlement Point'].eq('HB_NORTH')].copy()
                    if data.empty:
                        raise ValueError('No HB_NORTH prices')
                    hour = data['Hour Ending'].astype(str).str.extract(r'^(\d{1,2}):00$',expand=False)
                    if hour.isna().any() or not data['Repeated Hour Flag'].isin(['N','Y']).all():
                        raise ValueError('Unrecognized price interval label')
                    rows.append(pd.DataFrame({'delivery_date':pd.to_datetime(data['Delivery Date'],format='%m/%d/%Y'),
                        'hour_ending':hour.astype(int),'repeat':data['Repeated Hour Flag'].eq('Y'),
                        'price_usd_mwh':pd.to_numeric(data['Settlement Point Price'],errors='raise'),
                        'price_source':path.name+'::'+member+'::'+sheet}))
    result = pd.concat(rows,ignore_index=True)
    if result.duplicated(['delivery_date','hour_ending','repeat']).any() or not np.isfinite(result.price_usd_mwh).all():
        raise ValueError('Invalid/duplicate price data')
    result.to_parquet(PROCESSED/'north_hub_prices.parquet',index=False)
    return result


def collect_fuelmix():
    root=DATA/"raw"/"fuelmix"
    root.mkdir(parents=True,exist_ok=True)
    client=session()
    urls={"FuelMixReport_PreviousYears.zip":"https://www.ercot.com/files/docs/2021/03/10/FuelMixReport_PreviousYears.zip","IntGenbyFuel2025.xlsx":"https://www.ercot.com/files/docs/2025/02/07/IntGenbyFuel2025.xlsx"}
    records=[]
    for name,url in urls.items():
        path=root/name
        if not path.exists():
            download_file(client,url,path)
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Fuel archive integrity check failed")
        records.append({"file":name,"url":url,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"checked_at_utc":datetime.now(timezone.utc).isoformat()})
    (root/"manifest.json").write_text(json.dumps(records,indent=2))
    return records
