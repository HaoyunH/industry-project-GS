"""Recover rejected derived-archive dates from original NOAA GRIB forecast fields."""
import hashlib,json
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import numpy as np
import pandas as pd
from .config import ROOT,DATA
from .http import session
from .hrrr import decision_time,prefix_for,historical_availability,SITES

BASE="https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"

def temperature_range(index_text):
    lines=[line.split(":") for line in index_text.splitlines() if line]
    found=[i for i,row in enumerate(lines) if len(row)>5 and row[3]=="TMP" and row[4]=="2 m above ground"]
    if len(found)!=1:
        raise ValueError("Ambiguous or missing 2m temperature index")
    i=found[0]
    start=int(lines[i][1])
    following=[int(row[1]) for row in lines[i+1:] if int(row[1])>start]
    if not following:
        raise ValueError("No end boundary for temperature field")
    end=min(following)-1
    if end<start or end-start>20_000_000:
        raise ValueError("Invalid temperature byte range")
    return start,end

def validate_response(status,content_range,start,end):
    if status!=206 or not content_range or not content_range.startswith(f"bytes {start}-{end}/"):
        raise ValueError("Server did not honor exact GRIB temperature byte range")

def fetch_field(client,cycle,lead,issue):
    text=cycle.strftime("%Y%m%d")
    key=f"hrrr.{text}/conus/hrrr.t06z.wrfsfcf{lead:02d}.grib2"
    folder=DATA/"raw/hrrr_grib"/text
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"f{lead:02d}_2m_temperature.grib2"
    meta=Path(str(path)+".http.json")
    if path.exists() and meta.exists():
        record=json.loads(meta.read_text())
        blob=path.read_bytes()
        if hashlib.sha256(blob).hexdigest()!=record["sha256"]:
            raise ValueError("Cached original GRIB checksum mismatch")
        if pd.Timestamp(record["last_modified_utc"])>issue:
            raise ValueError("Original GRIB version after decision time")
        return path,record
    index=client.get(BASE+key+".idx",timeout=45)
    index.raise_for_status()
    start,end=temperature_range(index.text)
    (folder/f"f{lead:02d}.idx").write_bytes(index.content)
    with client.get(BASE+key,headers={"Range":f"bytes={start}-{end}"},timeout=60,stream=True) as response:
        response.raise_for_status()
        validate_response(response.status_code,response.headers.get("Content-Range"),start,end)
        modified=parsedate_to_datetime(response.headers["Last-Modified"]).astimezone(timezone.utc).isoformat()
        if pd.Timestamp(modified)>issue:
            raise ValueError("Original GRIB version after decision time")
        blob=response.content
        if len(blob)!=end-start+1 or not blob.startswith(b"GRIB") or not blob.endswith(b"7777"):
            raise ValueError("Incomplete or invalid GRIB message")
        record={"url":BASE+key,"key":key,"byte_start":start,"byte_end":end,"last_modified_utc":modified,
                "retrieved_at_utc":datetime.now(timezone.utc).isoformat(),"etag":response.headers.get("ETag"),
                "sha256":hashlib.sha256(blob).hexdigest(),"index_url":BASE+key+".idx",
                "index_sha256":hashlib.sha256(index.content).hexdigest(),"bytes":len(blob)}
    temporary=Path(str(path)+".part")
    temporary.write_bytes(blob)
    temporary.replace(path)
    meta.write_text(json.dumps(record,indent=2))
    return path,record

def decode_points(path,cycle,valid,grid,check_nearest=False):
    import eccodes as ec
    with path.open("rb") as stream:
        handle=ec.codes_grib_new_from_file(stream)
        if handle is None:
            raise ValueError("Empty GRIB field")
        try:
            get=lambda key:ec.codes_get(handle,key)
            reference=pd.to_datetime(str(get("dataDate"))+str(int(get("dataTime"))).zfill(4),format="%Y%m%d%H%M",utc=True)
            delivery=pd.to_datetime(str(get("validityDate"))+str(int(get("validityTime"))).zfill(4),format="%Y%m%d%H%M",utc=True)
            if reference!=cycle or delivery!=valid or get("shortName")!="2t" or get("units")!="K":
                raise ValueError("Wrong GRIB temperature field or forecast time")
            if int(get("Nx"))!=grid["x_count"] or int(get("Ny"))!=grid["y_count"] or int(get("iScansNegatively"))!=0 or int(get("jScansPositively"))!=1 or int(get("jPointsAreConsecutive"))!=0:
                raise ValueError("GRIB scanning/grid does not match verified HRRR coordinates")
            indices=[site["grid_y"]*grid["x_count"]+site["grid_x"] for site in grid["sites"].values()]
            values=np.asarray(ec.codes_get_elements(handle,"values",indices),dtype=float)
            if not np.isfinite(values).all() or (values<180).any() or (values>360).any():
                raise ValueError("Invalid original forecast temperature")
            if check_nearest:
                for name,index,value in zip(grid["sites"],indices,values):
                    site=grid["sites"][name]
                    nearest=ec.codes_grib_find_nearest(handle,site["latitude"],site["longitude"])[0]
                    if int(nearest["index"])!=index or not np.isclose(nearest["value"],value,atol=1e-6):
                        raise ValueError("Independent GRIB nearest-point verification failed")
            if ec.codes_grib_new_from_file(stream) is not None:
                raise ValueError("Range contains multiple GRIB messages")
            return dict(zip(grid["sites"],values-273.15))
        finally:
            ec.codes_release(handle)

def recover_day(day,grid,horizon=None):
    day=pd.Timestamp(day).normalize()
    cycle,_=prefix_for(day)
    issue=decision_time(day)
    index=pd.date_range(day.tz_localize("America/Chicago"),(day+pd.Timedelta(days=1)).tz_localize("America/Chicago"),freq="h",inclusive="left").tz_convert("UTC")
    if horizon is not None:
        index=pd.date_range(day.tz_localize("America/Chicago"),periods=int(horizon),freq="h").tz_convert("UTC")
    client=session()
    points,records={},[]
    for valid in index:
        lead=int((valid-cycle)/pd.Timedelta(hours=1))
        path,record=fetch_field(client,cycle,lead,issue)
        points[valid]=decode_points(path,cycle,valid,grid,check_nearest=valid==index[0])
        records.append(record)
    available=historical_availability(records,cycle,issue)
    rows=[]
    for valid,record in zip(index,records):
        for name,value in points[valid].items():
            rows.append({"delivery_start_utc":valid,"issue_at_utc":issue,"model_init_utc":cycle,"published_at_utc":available,
                         "available_at_utc":available,"feature":"temperature_forecast_c","location":name,"value":value,"kind":"forecast",
                         "source":record["url"],"version":record["sha256"],"source_last_modified_utc":record["last_modified_utc"],
                         "retrieved_at_utc":record["retrieved_at_utc"],"lead_hours":int((valid-cycle)/pd.Timedelta(hours=1)),
                         "delivery_date":str(day.date())})
    frame=pd.DataFrame(rows)
    output=DATA/("processed/hrrr_daily" if horizon is None else "processed/hrrr25_daily")
    output.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(output/(str(day.date())+".parquet"),index=False)
    manifest={"delivery_date":str(day.date()),"source":"Original NOAA GRIB fallback after rejection of derived Zarr version",
              "issue_at_utc":str(issue),"cycle_utc":str(cycle),"available_at_utc":str(available),"objects":records}
    folder=DATA/("raw/hrrr/days" if horizon is None else "raw/hrrr/horizon25_days")
    folder.mkdir(parents=True,exist_ok=True)
    (folder/(str(day.date())+".json")).write_text(json.dumps(manifest,indent=2))
    return len(frame)

def recover_rejected(workers=4):
    collection=json.loads((ROOT/"reports/hrrr_collection.json").read_text())
    grid=json.loads((DATA/"raw/hrrr/grid.json").read_text())
    rejected=collection.get("rejected_days",[])
    state={"status":"running","requested_days":len(rejected),"checked_days":0,"recovered_days":[],"failures":[],"started_at_utc":datetime.now(timezone.utc).isoformat()}
    path=ROOT/"reports/hrrr_grib_recovery.json"
    path.write_text(json.dumps(state,indent=2))
    with ThreadPoolExecutor(max_workers=min(4,max(1,workers))) as pool:
        tasks={pool.submit(recover_day,row["day"],grid):row["day"] for row in rejected}
        for number,completed in enumerate(as_completed(tasks),1):
            day=tasks[completed]
            try:
                completed.result()
                state["recovered_days"].append(day)
            except Exception as error:
                state["failures"].append({"day":day,"reason":str(error),"type":type(error).__name__})
                print("GRIB rejected",day,str(error),flush=True)
            state["checked_days"]=number
            path.write_text(json.dumps(state,indent=2))
            if number%10==0 or number==len(tasks):
                print("GRIB recovery",number,"/",len(tasks),"; recovered",len(state["recovered_days"]),"; rejected",len(state["failures"]),flush=True)
    frames=[pd.read_parquet(p) for p in sorted((DATA/"processed/hrrr_daily").glob("*.parquet"))]
    combined=pd.concat(frames,ignore_index=True).sort_values(["delivery_start_utc","location"])
    if combined.duplicated(["delivery_start_utc","issue_at_utc","location"]).any():
        raise ValueError("Duplicate recovered forecast rows")
    combined.to_parquet(DATA/"feature_store/hrrr_temperature_vintages.parquet",index=False)
    state.update({"status":"completed" if not state["failures"] else "partial_recovery","total_saved_rows":len(combined),"finished_at_utc":datetime.now(timezone.utc).isoformat()})
    path.write_text(json.dumps(state,indent=2))
    return state

if __name__=="__main__":
    print(json.dumps(recover_rejected(),indent=2))
