"""Capture current public forecast reports with immutable source metadata."""
import io
import json
import re
from datetime import datetime,timezone
from zipfile import ZipFile
import pandas as pd
from .config import DATA
from .http import session,download_file

def collect_public_forecasts(limit=3):
    client=session()
    rows=[]
    for product in ['NP3-565-CD','NP4-732-CD','NP4-737-CD']:
        url='https://www.ercot.com/mp/data-products/data-product-details'
        page=client.get(url,params={'id':product},timeout=45)
        page.raise_for_status()
        match=re.search(r'var reportTypeID = "(\d+)"',page.text)
        if not match:
            raise ValueError('Cannot verify product report type')
        report=match.group(1)
        response=client.get('https://www.ercot.com/misapp/servlets/IceDocListJsonWS',params={'reportTypeId':report},timeout=45)
        response.raise_for_status()
        docs=response.json()['ListDocsByRptTypeRes']['DocumentList']
        docs=sorted([item['Document'] for item in docs],key=lambda d:d['PublishDate'],reverse=True)
        # Prefer CSV members; save Excel only if CSV is unavailable.
        selected=[d for d in docs if d['Extension']=='zip'][:limit]
        if not selected:
            raise ValueError('No current public ZIP reports')
        root=DATA/'raw'/'public_forecasts'/product
        root.mkdir(parents=True,exist_ok=True)
        for doc in selected:
            dest=root/(doc['DocID']+'.zip')
            url='https://www.ercot.com/misdownload/servlets/mirDownload?doclookupId='+doc['DocID']
            if not dest.exists():
                download_file(client,url,dest)
            import hashlib
            record={'product':product,'report_type_id':report,'doc_id':doc['DocID'],'friendly_name':doc['FriendlyName'],
              'published_at_source':doc['PublishDate'],'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),
              'file':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'url':url,
              'status':'Prospective source capture; not a historical training feature table'}
            rows.append(record)
        with ZipFile(dest) as z:
            members=[n for n in z.namelist() if n.endswith('.csv')]
            if members:
                data=pd.read_csv(io.BytesIO(z.read(members[0])),nrows=2)
                print(product,doc['PublishDate'],data.columns.tolist(),flush=True)
            else:
                print(product,'members',z.namelist()[:3],flush=True)
    manifest=DATA/'raw'/'public_forecasts'/('manifest_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    manifest.write_text(json.dumps(rows,indent=2))
    return rows
