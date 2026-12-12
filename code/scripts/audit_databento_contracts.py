"""Read-only Databento metadata audit; never downloads market-data records.

Loads a key locally, never writes it, and reports metadata availability rather
than inferring a subscription entitlement from a catalogue response.
"""
import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
from dotenv import dotenv_values

BASE=Path(__file__).resolve().parents[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file',type=Path,required=True)
    parser.add_argument('--liquidity',action='store_true')
    args=parser.parse_args()
    import os
    key=os.getenv('DATABENTO_API_KEY') or dotenv_values(args.env_file).get('DATABENTO_API_KEY')
    if not key:raise SystemExit('No local DATABENTO_API_KEY; key values are never printed.')
    token=base64.b64encode((key+':').encode()).decode()
    results={'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),'scope':'Metadata only; catalogue/symbol visibility is not proof of download entitlement','requests':[]}
    def call(endpoint,**params):
        query=urllib.parse.urlencode(params)
        req=urllib.request.Request('https://hist.databento.com/v0/'+endpoint+('?' +query if query else ''),headers={'Authorization':'Basic '+token})
        row={'endpoint':endpoint,'parameters':params}
        try:
            with urllib.request.urlopen(req,timeout=30) as response:
                row.update(http_status=response.status,result=json.load(response))
        except urllib.error.HTTPError as err:
            row.update(http_status=err.code,error=err.read(4000).decode(errors='replace').replace(key,'[REDACTED]'))
        except urllib.error.URLError as err:
            row.update(error='Network error: '+type(err.reason).__name__)
        results['requests'].append(row)
        result=row.get('result')
        if isinstance(result,dict) and 'result' in result:
            summary={k:v for k,v in result.items() if k!='result'}
            summary['mapping_count']=sum(len(v) for v in result['result'].values())
        else:summary=result
        print(json.dumps({'endpoint':endpoint,'dataset':params.get('dataset'),'symbols':params.get('symbols'),'http_status':row.get('http_status'),'result':summary,'error':row.get('error')}))
        return row
    if args.liquidity:
        for symbol in ['ERA .FUT','ERN .FUT']:
            call('symbology.resolve',dataset='IFUS.IMPACT',symbols=symbol,stype_in='parent',stype_out='instrument_id',start_date='2026-11-02',end_date='2026-12-04')
        for symbol in ['NDD.FUT','NRK.FUT']:
            for schema in ['mbp-1','trades','statistics','definition']:
                call('metadata.get_record_count',dataset='GLBX.MDP3',symbols=symbol,stype_in='parent',schema=schema,start='2026-11-02T00:00:00Z',end='2026-12-04T00:00:00Z')
        call('metadata.get_cost',dataset='GLBX.MDP3',symbols='NDD.FUT',stype_in='parent',schema='definition',start='2026-12-02T00:00:00Z',end='2026-12-03T00:00:00Z')
    else:
        call('metadata.list_datasets')
        for dataset in ['GLBX.MDP3','IFUS.IMPACT']:
            call('metadata.get_dataset_range',dataset=dataset)
            call('metadata.list_schemas',dataset=dataset)
        for dataset,symbols in [('GLBX.MDP3','NDD.FUT,NRK.FUT'),('IFUS.IMPACT','ERA.FUT,ERN.FUT')]:
            call('symbology.resolve',dataset=dataset,symbols=symbols,stype_in='parent',stype_out='instrument_id',start_date='2026-11-02',end_date='2026-12-04')
        for dataset,symbol in [('GLBX.MDP3','NDD.FUT'),('IFUS.IMPACT','ERA.FUT')]:
            call('metadata.get_cost',dataset=dataset,symbols=symbol,stype_in='parent',schema='mbp-1',start='2026-12-02T14:00:00Z',end='2026-12-02T14:05:00Z')
            call('metadata.get_record_count',dataset=dataset,symbols=symbol,stype_in='parent',schema='mbp-1',start='2026-12-02T14:00:00Z',end='2026-12-02T14:05:00Z')
    out=BASE/'output/databento_contract_audit';out.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(results,indent=2)
    if key in payload:raise RuntimeError('Refusing to save sensitive output')
    (out/('liquidity_audit.json' if args.liquidity else 'metadata_audit.json')).write_text(payload+'\n')

if __name__=='__main__':main()
