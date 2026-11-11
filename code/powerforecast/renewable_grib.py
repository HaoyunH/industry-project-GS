"""Original NOAA GRIB fallback for wind/cloud archive days that fail as-of checks."""
import argparse,hashlib,json,time,os
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import numpy as np
import pandas as pd
from .config import ROOT,DATA
from .http import session
from .hrrr import decision_time,prefix_for,historical_availability
from .hrrr_grib import BASE,validate_response

SPECS={"UGRD":("80 m above ground",2,2),"VGRD":("80 m above ground",2,3),"TCDC":("entire atmosphere",6,1)}
def byte_range(text,var):
    lines=[r.split(":") for r in text.splitlines() if r]
    found=[i for i,r in enumerate(lines) if len(r)>5 and r[3]==var and r[4]==SPECS[var][0]]
    if len(found)!=1: raise ValueError("Ambiguous original regional-weather field "+var)
    i=found[0]; start=int(lines[i][1])
    later=[int(r[1]) for r in lines[i+1:] if int(r[1])>start]
    if not later: raise ValueError("No field end boundary")
    end=min(later)-1
    if not 0<end-start<20_000_000: raise ValueError("Invalid GRIB field range")
    return start,end

def fetch(client,cycle,lead,issue,var):
    stamp=cycle.strftime("%Y%m%d"); key=f"hrrr.{stamp}/conus/hrrr.t06z.wrfsfcf{lead:02d}.grib2"
    folder=DATA/"raw/renewable_weather_grib"/stamp; folder.mkdir(parents=True,exist_ok=True)
    path=folder/(f"f{lead:02d}_"+var+".grib2"); metadata=Path(str(path)+".json")
    if path.exists() and metadata.exists():
        record=json.loads(metadata.read_text()); blob=path.read_bytes()
        if hashlib.sha256(blob).hexdigest()!=record["sha256"]: raise ValueError("Original weather checksum changed")
        if pd.Timestamp(record["last_modified_utc"])>issue: raise ValueError("Original GRIB version is after issue")
        return path,record
    ip=folder/f"f{lead:02d}.idx"
    if not ip.exists():
        prior=DATA/"raw/hrrr_grib"/stamp/f"f{lead:02d}.idx"
        if prior.exists(): ip.write_bytes(prior.read_bytes())
        else:
            response=client.get(BASE+key+".idx",timeout=45); response.raise_for_status(); ip.write_bytes(response.content)
    blobidx=ip.read_bytes(); start,end=byte_range(blobidx.decode(),var)
    with client.get(BASE+key,headers={"Range":f"bytes={start}-{end}"},timeout=60,stream=True) as response:
        response.raise_for_status(); validate_response(response.status_code,response.headers.get("Content-Range"),start,end)
        modified=parsedate_to_datetime(response.headers["Last-Modified"]).astimezone(timezone.utc).isoformat()
        if pd.Timestamp(modified)>issue: raise ValueError("Original GRIB version is after issue")
        blob=response.content
        if len(blob)!=end-start+1 or not blob.startswith(b"GRIB") or not blob.endswith(b"7777"): raise ValueError("Invalid GRIB message")
        record={"url":BASE+key,"byte_start":start,"byte_end":end,"last_modified_utc":modified,
                "retrieved_at_utc":datetime.now(timezone.utc).isoformat(),"sha256":hashlib.sha256(blob).hexdigest(),
                "index_sha256":hashlib.sha256(blobidx).hexdigest(),"variable":var}
    temp=Path(str(path)+".part"); temp.write_bytes(blob); temp.replace(path); metadata.write_text(json.dumps(record,indent=2))
    return path,record

def decode(path,var,cycle,valid,grid,check_nearest=False):
    import eccodes as ec
    with path.open("rb") as stream:
        h=ec.codes_grib_new_from_file(stream)
        if h is None: raise ValueError("Empty regional GRIB message")
        try:
            get=lambda k:ec.codes_get(h,k)
            reference=pd.to_datetime(str(get("dataDate"))+str(int(get("dataTime"))).zfill(4),format="%Y%m%d%H%M",utc=True)
            delivery=pd.to_datetime(str(get("validityDate"))+str(int(get("validityTime"))).zfill(4),format="%Y%m%d%H%M",utc=True)
            if reference!=cycle or delivery!=valid or (get("parameterCategory"),get("parameterNumber"))!=SPECS[var][1:]:
                raise ValueError("Incorrect regional GRIB variable or forecast time")
            if var!="TCDC" and (get("typeOfLevel")!="heightAboveGround" or int(get("level"))!=80 or get("units") not in ["m s**-1","m s-1"]):
                raise ValueError("Wrong original wind height/units")
            if var=="TCDC" and get("units")!="%": raise ValueError("Wrong original cloud-cover units")
            if (int(get("Nx")),int(get("Ny"))) != (grid["x_count"],grid["y_count"]) or get("iScansNegatively")!=0 or get("jScansPositively")!=1 or get("jPointsAreConsecutive")!=0:
                raise ValueError("Original GRIB grid orientation differs")
            indices=[s["grid_y"]*grid["x_count"]+s["grid_x"] for s in grid["sites"].values()]
            values=np.asarray(ec.codes_get_elements(h,"values",indices),dtype=float)
            if not np.isfinite(values).all(): raise ValueError("Nonfinite original regional forecast")
            if var=="TCDC" and ((values<0).any() or (values>100).any()): raise ValueError("Original cloud percent out of range")
            if var!="TCDC" and (np.abs(values)>150).any(): raise ValueError("Original wind out of range")
            if check_nearest:
                for site,index,value in zip(grid["sites"].values(),indices,values):
                    nearest=ec.codes_grib_find_nearest(h,site["latitude"],site["longitude"])[0]
                    if int(nearest["index"])!=index or not np.isclose(nearest["value"],value,atol=1e-6):
                        raise ValueError("Independent regional nearest-point check failed")
            if ec.codes_grib_new_from_file(stream) is not None: raise ValueError("Multiple GRIB messages in range")
            return dict(zip(grid["sites"],values))
        finally: ec.codes_release(h)

def recover_day(day):
    day=pd.Timestamp(day).normalize(); cycle,_=prefix_for(day); issue=decision_time(day)
    grid=json.loads((DATA/"raw/renewable_weather/grid.json").read_text())
    times=pd.date_range(day.tz_localize("America/Chicago"),periods=25,freq="h").tz_convert("UTC")
    client=session(); rows=[]; records=[]
    for valid in times:
        lead=int((valid-cycle)/pd.Timedelta(hours=1)); fields={}
        for var in SPECS:
            path,record=fetch(client,cycle,lead,issue,var); records.append(record)
            fields[var]=decode(path,var,cycle,valid,grid,check_nearest=valid==times[0])
        for site in grid["sites"]:
            for feature,value in [("wind_speed_80m_forecast_m_s",np.hypot(fields["UGRD"][site],fields["VGRD"][site])),
                                  ("total_cloud_cover_forecast_pct",fields["TCDC"][site])]:
                rows.append({"delivery_start_utc":valid,"delivery_date":str(day.date()),"issue_at_utc":issue,"model_init_utc":cycle,
                    "feature":feature,"location":site,"value":float(value),"kind":"forecast","source":"Original NOAA HRRR GRIB"})
    available=historical_availability(records,cycle,issue)
    frame=pd.DataFrame(rows); frame["available_at_utc"]=available; frame["published_at_utc"]=available
    frame["version"]=hashlib.sha256("".join(r["sha256"] for r in records).encode()).hexdigest()
    path=DATA/"processed/renewable_weather_daily"/(str(day.date())+".parquet")
    temp=Path(str(path)+".part"); frame.to_parquet(temp,index=False); temp.replace(path)
    folder=DATA/"raw/renewable_weather_grib/days"; folder.mkdir(parents=True,exist_ok=True)
    (folder/(str(day.date())+".json")).write_text(json.dumps({"day":str(day.date()),"available":str(available),"objects":records},indent=2))
    return len(frame)

def recover(watch=False):
    out=ROOT/"reports/renewable_weather"; statepath=out/"grib_recovery.json"
    state=json.loads(statepath.read_text()) if statepath.exists() else {"recovered_days":[],"failures":[]}
    attempted=set(state["recovered_days"])|{r["day"] for r in state["failures"]}
    state.update({"status":"running","pid":os.getpid()})
    while True:
        bulk=json.loads((out/"collection.json").read_text())
        pending=[r["day"] for r in bulk["rejected_days"] if r["day"] not in attempted]
        if pending:
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs={pool.submit(recover_day,d):d for d in pending}
                for future in as_completed(jobs):
                    day=jobs[future]; attempted.add(day)
                    try:
                        if future.result()!=250: raise ValueError("Recovered horizon incomplete")
                        state["recovered_days"].append(day); print("Recovered regional weather",day,flush=True)
                    except Exception as e:
                        state["failures"].append({"day":day,"reason":repr(e)}); print("Regional recovery rejected",day,repr(e),flush=True)
                    statepath.write_text(json.dumps(state,indent=2))
        if not watch or bulk["status"]!="running": break
        time.sleep(10)
    files=sorted((DATA/"processed/renewable_weather_daily").glob("*.parquet"))
    frame=pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
    if frame.duplicated(["issue_at_utc","delivery_start_utc","feature","location"]).any(): raise ValueError("Duplicate recovered regional key")
    frame.sort_values(["issue_at_utc","delivery_start_utc","feature","location"]).to_parquet(DATA/"feature_store/renewable_weather_vintages.parquet",index=False)
    state.update({"status":"completed_with_rejections" if state["failures"] else "completed","rows":len(frame),"finished_at_utc":datetime.now(timezone.utc).isoformat()})
    statepath.write_text(json.dumps(state,indent=2))
    return state

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--watch",action="store_true"); args=p.parse_args()
    print(json.dumps(recover(args.watch),indent=2))
