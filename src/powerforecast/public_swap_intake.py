"""Audit public ICE SDR samples without treating reported trades as quotes.

No personal login, stored token, or broker credentials. Raw files remain local.
The reporting date can differ from execution date and contain corrections.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[2]/'output/next_day_trading/raw'
ENDPOINT = 'https://tradevault.ice.com/tvcftc/ticker/webpi/'


def audit(path):
    f = pd.read_csv(path,low_memory=False)
    electricity = f.loc[f['Underlying Asset Subtype or Underlying Contract Subtype Leg 1'].eq('Electricity')]
    texas = electricity.loc[electricity['Pricing Index Region Leg 1'].str.contains('Texas|TRE|ERCOT',case=False,na=False)]
    return dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        records=len(f),electricity_rows=len(electricity),texas_region_rows=len(texas),
        masked_electricity_underliers=int(electricity['Underlier ID Leg 1'].eq('MASKED').sum()),
        action_counts=f['Action Type'].value_counts().to_dict(),
        texas_product_counts=texas['Product Name'].value_counts().to_dict(),
        price_is='reported transaction or amendment; not executable bid/ask',
        availability_clock='Dissemination Timestamp, not earlier Execution timestamp',
        usable_for_era_execution_backtest=False,
        reason='Specific North Hub, RT/DA reference and peak delivery identity are not established; no quotes or displayed size.')


def download(days):
    session = requests.Session()
    r = session.post(ENDPOINT+'getToken',timeout=30)
    r.raise_for_status()
    session.headers['Authorization'] = 'Bearer '+r.json()['token']
    records = []
    for day in days:
        # Validate date syntax, without inventing exchange contract identifiers.
        if pd.Timestamp(day).strftime('%Y-%m-%d') != day:
            raise ValueError('Use ISO reporting dates')
        r = session.get(ENDPOINT+'exportTicks',params={'date':day},timeout=45)
        info = dict(date=day,url=ENDPOINT+'exportTicks?date='+day,status=r.status_code,
                    retrieved_at_utc=pd.Timestamp.now(tz='UTC').isoformat())
        if r.ok:
            path = BASE/f'ice_swap_ticks_{day}.csv'
            path.write_bytes(r.content)
            info.update(path=str(path),sha256=hashlib.sha256(r.content).hexdigest(),bytes=len(r.content))
        else:
            info['error'] = r.text[:300]
        records.append(info)
    session.close()
    (BASE/'ice_swap_sources.json').write_text(json.dumps(records,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--download',nargs='+',metavar='YYYY-MM-DD')
    args = p.parse_args()
    BASE.mkdir(parents=True,exist_ok=True)
    if args.download:
        download(args.download)
    rows = [audit(path) for path in sorted(BASE.glob('ice_swap_ticks_*.csv'))]
    (BASE/'ice_swap_coverage.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows,indent=2))
