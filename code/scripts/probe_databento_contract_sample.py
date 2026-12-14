"""Download only narrowly scoped Databento samples with a zero cost estimate."""
import base64,json,os,urllib.request,urllib.parse,urllib.error
from pathlib import Path
from dotenv import dotenv_values

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'output/databento_contract_audit'

def main():
    key=os.environ.get('DATABENTO_API_KEY') or dotenv_values(BASE/'.env').get('DATABENTO_API_KEY')
    if not key:raise SystemExit('Local API key missing')
    authorization='Basic '+base64.b64encode((key+':').encode()).decode()
    def request(endpoint,parameters):
        url='https://hist.databento.com/v0/'+endpoint+'?'+urllib.parse.urlencode(parameters)
        req=urllib.request.Request(url,headers={'Authorization':authorization})
        with urllib.request.urlopen(req,timeout=45) as response:return response.read()
    audit=[]
    targets=[('NDD.FUT','mbp-1','2026-08-31T00:00:00Z','2026-12-04T00:00:00Z',False),
             ('NDD.FUT','trades','2026-08-31T00:00:00Z','2026-12-04T00:00:00Z',False),
             ('NRK.FUT','mbp-1','2026-11-02T00:00:00Z','2026-12-04T00:00:00Z',True),
             ('NDD.FUT','definition','2026-12-02T00:00:00Z','2026-12-03T00:00:00Z',True),
             ('NDD.FUT','statistics','2026-12-02T00:00:00Z','2026-12-03T00:00:00Z',True)]
    for symbol,schema,start,end,download in targets:
        p=dict(dataset='GLBX.MDP3',symbols=symbol,stype_in='parent',schema=schema,start=start,end=end)
        r=dict(parameters=p)
        try:
            r['count']=json.loads(request('metadata.get_record_count',p))
            r['estimated_usd']=json.loads(request('metadata.get_cost',p))
            if download and r['count']>0 and r['estimated_usd']==0:
                data=request('timeseries.get_range',dict(p,encoding='csv',compression='none',pretty_px='true',pretty_ts='true',map_symbols='true'))
                if key.encode() in data:raise RuntimeError('Refusing sensitive response')
                filename=symbol.split('.')[0]+'_'+schema.replace('-','_')+'_sample.csv'
                (OUT/filename).write_bytes(data);r.update(saved=filename,bytes=len(data))
        except urllib.error.HTTPError as e:r.update(http_status=e.code,error=e.read(2000).decode(errors='replace').replace(key,'[REDACTED]'))
        except urllib.error.URLError as e:r.update(error=type(e.reason).__name__)
        audit.append(r);print(json.dumps(r),flush=True)
    payload=json.dumps(audit,indent=2)
    if key in payload:raise RuntimeError('Refusing sensitive audit')
    (OUT/'sample_audit.json').write_text(payload+'\n')

if __name__=='__main__':main()
