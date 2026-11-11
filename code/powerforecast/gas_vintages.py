"""Public Henry Hub vintages, conservatively frozen before each delivery week."""
import hashlib,io,json,time,os
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
import numpy as np
from .config import ROOT,DATA
from .http import session

URL="https://alfred.stlouisfed.org/graph/alfredgraph.csv"
def parse_vintage(blob,vintage):
    vintage=pd.Timestamp(vintage).normalize()
    table=pd.read_csv(io.BytesIO(blob))
    expected="DHHNGSP_"+vintage.strftime("%Y%m%d")
    if table.columns.tolist()!=["observation_date",expected]:
        raise ValueError("ALFRED did not identify the requested vintage")
    table["observation_date"]=pd.to_datetime(table.observation_date)
    table[expected]=pd.to_numeric(table[expected],errors="raise")
    valid=table.dropna(subset=[expected])
    if valid.empty or valid.observation_date.max()>vintage or not np.isfinite(valid[expected]).all():
        raise ValueError("Missing or future observation in vintage")
    row=valid.sort_values("observation_date").iloc[-1]
    if (vintage-row.observation_date).days>21 or float(row[expected])<=0:
        raise ValueError("Unusable historical gas quote or stale vintage")
    return row.observation_date,float(row[expected])

def collect_weekly(offline=False):
    folder=DATA/"raw/alfred/weekly"; folder.mkdir(parents=True,exist_ok=True)
    output=ROOT/"reports/gas_vintages"; output.mkdir(exist_ok=True)
    dates=pd.date_range("2021-01-01","2025-12-31")
    weeks=sorted(set(d-pd.Timedelta(days=d.dayofweek) for d in dates))
    client=session(); rows=[]; failures=[]
    progress={"status":"running","pid":os.getpid(),"requested_weeks":len(weeks),"checked_weeks":0,
              "started_at_utc":datetime.now(timezone.utc).isoformat()}
    for i,week in enumerate(weeks,1):
        vintage=week-pd.Timedelta(days=3)
        text=str(vintage.date()); path=folder/(text+".csv"); mp=folder/(text+".json")
        try:
            if path.exists() and mp.exists():
                meta=json.loads(mp.read_text()); blob=path.read_bytes()
                if hashlib.sha256(blob).hexdigest()!=meta["sha256"]: raise ValueError("Cached gas-vintage checksum mismatch")
            else:
                if offline: raise ValueError("Offline gas vintage missing from raw cache")
                response=client.get(URL,params={"id":"DHHNGSP","cosd":str((vintage-pd.Timedelta(days=60)).date()),
                    "coed":str(vintage.date()),"vintage_date":text},timeout=45)
                response.raise_for_status(); blob=response.content
                parse_vintage(blob,vintage)
                meta={"url":response.url,"requested_vintage":text,"sha256":hashlib.sha256(blob).hexdigest(),
                      "retrieved_at_utc":datetime.now(timezone.utc).isoformat(),"headers":{"Content-Type":response.headers.get("Content-Type"),"ETag":response.headers.get("ETag")}}
                path.write_bytes(blob); mp.write_text(json.dumps(meta,indent=2))
                time.sleep(1)
            observed,value=parse_vintage(blob,vintage)
            # ALFRED only resolves dates; allow the whole vintage date plus one
            # extra local calendar day before admitting its data.
            available=(vintage+pd.Timedelta(days=2)).tz_localize("America/Chicago").tz_convert("UTC")
            earliest_issue=(week-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize("America/Chicago").tz_convert("UTC")
            if available>earliest_issue: raise ValueError("Weekly gas value after earliest issue")
            rows.append({"week_start":str(week.date()),"vintage_date":text,"observation_date":str(observed.date()),
                         "gas_usd_mmbtu":value,"available_at_utc":available,"source":meta["url"],"version":meta["sha256"],
                         "retrieved_at_utc":meta["retrieved_at_utc"]})
        except Exception as e: failures.append({"week_start":str(week.date()),"reason":repr(e)})
        progress.update({"checked_weeks":i,"admitted_weeks":len(rows),"failures":failures})
        (output/"collection.json").write_text(json.dumps(progress,indent=2,default=str))
        if i%20==0 or i==len(weeks): print("ALFRED weekly vintages",i,"/",len(weeks),"failures",len(failures),flush=True)
    ledger=pd.DataFrame(rows)
    ledger.to_parquet(DATA/"feature_store/henry_hub_weekly_asof.parquet",index=False)
    ledger.to_csv(output/"weekly_vintages.csv",index=False)
    progress.update({"status":"completed" if not failures else "completed_with_missing_weeks","finished_at_utc":datetime.now(timezone.utc).isoformat(),
        "semantics":"One Henry Hub quote known in a specific archived ALFRED vintage before each week; frozen all week. Observation date is separate from publication/availability.",
        "source_documentation":"https://alfred.stlouisfed.org/help/downloaddata",
        "timing_limit":"Day-resolution vintage, conservative vintage+2 local calendar days. Not an exact intraday first-publication timestamp.",
        "target_note":"USD/MMBtu fuel quote; never a future realized daily/week average."})
    (output/"collection.json").write_text(json.dumps(progress,indent=2,default=str))
    return progress

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--offline",action="store_true"); args=parser.parse_args()
    print(json.dumps(collect_weekly(args.offline),indent=2,default=str))
