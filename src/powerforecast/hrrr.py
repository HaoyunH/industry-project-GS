"""Small spatial HRRR forecast downloads with conservative original-object timing.

References: https://registry.opendata.aws/noaa-hrrr-pds/
https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/python_data_loading.html
The default uses 06 UTC forecast cubes; explicit extended-cycle fallbacks must
pass the same availability checks. Analysis files and future observations are excluded.
"""
import argparse,hashlib,json,os
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import numpy as np
import pandas as pd
from numcodecs import get_codec
from pyproj import CRS,Transformer
from .config import ROOT,DATA
from .http import session

BASE="https://hrrrzarr.s3.amazonaws.com/"
SITES={"DFW":(32.896,-97.037),"Houston":(29.984,-95.341),"Austin":(30.197,-97.666),"SanAntonio":(29.534,-98.470)}
PROJECTION={"a":6371229,"b":6371229,"proj":"lcc","lon_0":262.5,"lat_0":38.5,"lat_1":38.5,"lat_2":38.5}

def decode_chunk(blob,meta):
    if meta.get("zarr_format")!=2 or meta.get("filters") or meta.get("order")!="C":
        raise ValueError("Unsupported forecast encoding")
    dtype=np.dtype(meta["dtype"])
    if dtype.kind!="f" or dtype.itemsize not in (2,4,8):
        raise ValueError("Unexpected forecast numeric type")
    chunks=meta["chunks"]
    count=int(np.prod(chunks)) if chunks else 1
    if count>2_000_000:
        raise ValueError("Unexpectedly large forecast chunk")
    compressor=meta.get("compressor")
    if compressor:
        if compressor.get("id")!="blosc":
            raise ValueError("Unapproved forecast compression codec")
        blob=get_codec(compressor).decode(blob)
    result=np.frombuffer(blob,dtype=dtype)
    if result.size!=count:
        raise ValueError("Forecast chunk length disagrees with metadata")
    return result.reshape(chunks if chunks else ())

class Archive:
    def __init__(self):
        self.client=session()
        self.records={}
    def get(self,key):
        path=DATA/"raw/hrrr/objects"/key
        metadata=Path(str(path)+".http.json")
        if path.exists() and metadata.exists():
            record=json.loads(metadata.read_text())
            blob=path.read_bytes()
            if hashlib.sha256(blob).hexdigest()!=record["sha256"]:
                raise ValueError("Cached HRRR checksum mismatch: "+key)
        else:
            response=self.client.get(BASE+key,timeout=60)
            response.raise_for_status()
            blob=response.content
            if "Last-Modified" not in response.headers:
                raise ValueError("Original object Last-Modified unavailable")
            record={"key":key,"url":BASE+key,"sha256":hashlib.sha256(blob).hexdigest(),
                    "last_modified_utc":parsedate_to_datetime(response.headers["Last-Modified"]).astimezone(timezone.utc).isoformat(),
                    "retrieved_at_utc":datetime.now(timezone.utc).isoformat(),"etag":response.headers.get("ETag"),"bytes":len(blob)}
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=Path(str(path)+".part")
            temporary.write_bytes(blob)
            temporary.replace(path)
            metadata.write_text(json.dumps(record,indent=2))
        self.records[key]=record
        return blob
    def metadata(self,key):
        return json.loads(self.get(key))
    def array(self,prefix,chunk="0"):
        meta=self.metadata(prefix+"/.zarray")
        return decode_chunk(self.get(prefix+"/"+chunk),meta),meta

def decision_time(day):
    return (pd.Timestamp(day).normalize()-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize("America/Chicago").tz_convert("UTC")

def prefix_for(day,cycle_hour=6):
    if cycle_hour not in (0,6,12,18):raise ValueError('Expected extended HRRR forecast cycle')
    cycle=(pd.Timestamp(day)-pd.Timedelta(days=1)).normalize().tz_localize("UTC")+pd.Timedelta(hours=cycle_hour)
    text=cycle.strftime("%Y%m%d")
    return cycle,f"sfc/{text}/{text}_{cycle_hour:02d}z_fcst.zarr/2m_above_ground/TMP"

def grid_for(day):
    _,prefix=prefix_for(day)
    archive=Archive()
    x,_=archive.array(prefix+"/projection_x_coordinate")
    y,_=archive.array(prefix+"/projection_y_coordinate")
    for coordinate in ["projection_x_coordinate","projection_y_coordinate"]:
        if archive.metadata(prefix+"/"+coordinate+"/.zattrs").get("units")!="m":
            raise ValueError("Unexpected projection coordinate units")
    crs=CRS.from_dict(PROJECTION)
    forward=Transformer.from_crs("EPSG:4326",crs,always_xy=True)
    inverse=Transformer.from_crs(crs,"EPSG:4326",always_xy=True)
    sites={}
    for name,(lat,lon) in SITES.items():
        sx,sy=forward.transform(lon,lat)
        ix,iy=int(np.abs(x-sx).argmin()),int(np.abs(y-sy).argmin())
        distance=float(np.hypot(x[ix]-sx,y[iy]-sy))
        if distance>2500:
            raise ValueError("Requested weather point is outside or mismatched to HRRR grid")
        cell_lon,cell_lat=inverse.transform(float(x[ix]),float(y[iy]))
        sites[name]={"latitude":lat,"longitude":lon,"grid_x":ix,"grid_y":iy,
                     "cell_latitude":cell_lat,"cell_longitude":cell_lon,"projection_distance_m":distance}
    return {"sites":sites,"x_count":len(x),"y_count":len(y),"projection":PROJECTION,
            "source_objects":list(archive.records.values()),"description":"Four named point covariates; no unvalidated ERCOT load-weighted temperature aggregate."}

def historical_availability(records,cycle,issue):
    modified=[pd.Timestamp(r["last_modified_utc"]) for r in records]
    # MesoWest documents typical complete-cube latency of three hours. Object
    # last-write timestamps conservatively bound this specific archived version.
    available=max(modified+[cycle+pd.Timedelta(hours=3)])
    if available>issue:
        raise ValueError("Archived forecast version was not available before issue")
    return available

def collect_day(day,grid,horizon=None,cycle_hour=6):
    day=pd.Timestamp(day).normalize()
    local=day.tz_localize("America/Chicago")
    end=(day+pd.Timedelta(days=1)).tz_localize("America/Chicago")
    wanted=pd.date_range(local,end,freq="h",inclusive="left").tz_convert("UTC")
    if horizon is not None:
        wanted=pd.date_range(local,periods=int(horizon),freq="h").tz_convert("UTC")
    issue=decision_time(day)
    cycle,prefix=prefix_for(day,cycle_hour)
    archive=Archive()
    reference,_=archive.array(prefix+"/forecast_reference_time")
    reference_attrs=archive.metadata(prefix+"/forecast_reference_time/.zattrs")
    times,_=archive.array(prefix+"/time")
    time_attrs=archive.metadata(prefix+"/time/.zattrs")
    if reference_attrs.get("units")!="hours since 1970-01-01" or time_attrs.get("units")!="hours since 1970-01-01":
        raise ValueError("Unexpected forecast time units")
    reference_time=pd.Timestamp("1970-01-01T00:00:00Z")+pd.Timedelta(hours=float(reference))
    valid_times=pd.to_datetime(times,unit="h",origin="unix",utc=True)
    if reference_time!=cycle or valid_times.duplicated().any() or not valid_times.is_monotonic_increasing:
        raise ValueError("Invalid HRRR model cycle or valid times")
    leads=np.asarray((valid_times-cycle)/pd.Timedelta(hours=1))
    if not np.array_equal(leads,np.arange(1,len(times)+1)) or len(times)!=48:
        raise ValueError("Not the expected 48-hour operational forecast cycle")
    indices=valid_times.get_indexer(wanted)
    if (indices<0).any():
        raise ValueError("Forecast does not cover all physical delivery-day hours")
    meta=archive.metadata(prefix+"/2m_above_ground/TMP/.zarray")
    attrs=archive.metadata(prefix+"/2m_above_ground/TMP/.zattrs")
    if attrs.get("units")!="K" or meta["shape"]!=[48,grid["y_count"],grid["x_count"]] or meta["chunks"][0]!=48:
        raise ValueError("Unexpected HRRR field units, grid or forecast dimensions")
    shape=meta["chunks"]
    cubes={}
    values={}
    used={}
    for name,site in grid["sites"].items():
        cy,cx=site["grid_y"]//shape[1],site["grid_x"]//shape[2]
        key=f"0.{cy}.{cx}"
        if key not in cubes:
            cubes[key]=decode_chunk(archive.get(prefix+"/2m_above_ground/TMP/"+key),meta)
        vector=cubes[key][indices,site["grid_y"]%shape[1],site["grid_x"]%shape[2]].astype(float)
        if not np.isfinite(vector).all() or (vector<180).any() or (vector>360).any():
            raise ValueError("Missing or implausible temperature forecast")
        values[name]=vector-273.15
        used[name]=archive.records[prefix+"/2m_above_ground/TMP/"+key]
    records=list(archive.records.values())
    available=historical_availability(records,cycle,issue)
    output=[]
    for name,vector in values.items():
        for i,time in enumerate(wanted):
            output.append({"delivery_start_utc":time,"issue_at_utc":issue,"model_init_utc":cycle,
                           "published_at_utc":available,"available_at_utc":available,
                           "feature":"temperature_forecast_c","location":name,"value":float(vector[i]),"kind":"forecast",
                           "source":used[name]["url"],"version":used[name]["sha256"],
                           "source_last_modified_utc":used[name]["last_modified_utc"],
                           "retrieved_at_utc":used[name]["retrieved_at_utc"],"lead_hours":float(leads[indices[i]]),
                           "delivery_date":str(day.date())})
    frame=pd.DataFrame(output)
    directory=DATA/("raw/hrrr/days" if horizon is None else "raw/hrrr/horizon25_days")
    directory.mkdir(parents=True,exist_ok=True)
    manifest={"delivery_date":str(day.date()),"issue_at_utc":str(issue),"cycle_utc":str(cycle),
              "available_at_utc":str(available),"objects":records,
              "timing_note":"Conservative max of each current archived object's original Last-Modified and cycle+3h; retrieval is separate. Not a claim to know first publication or every historical revision."}
    (directory/(str(day.date())+".json")).write_text(json.dumps(manifest,indent=2))
    parts=DATA/("processed/hrrr_daily" if horizon is None else "processed/hrrr25_daily")
    parts.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(parts/(str(day.date())+".parquet"),index=False)
    return frame

def collect_hrrr(start="2021-01-01",end="2025-12-31",workers=4):
    days=pd.date_range(start,end,freq="D")
    if not len(days) or days.min()<pd.Timestamp("2021-01-01") or days.max()>pd.Timestamp("2025-12-31"):
        raise ValueError("Research weather collector is restricted to 2021–2025")
    job={"status":"running","pid":os.getpid(),"start":str(days.min().date()),"end":str(days.max().date()),"requested_days":len(days),"checked_days":0,"rejected_days":0,"started_at_utc":datetime.now(timezone.utc).isoformat()}
    progress=ROOT/"reports/hrrr_collection_job.json"
    progress.write_text(json.dumps(job,indent=2))
    grid=grid_for(days[0])
    raw=DATA/"raw/hrrr"
    raw.mkdir(parents=True,exist_ok=True)
    (raw/"grid.json").write_text(json.dumps(grid,indent=2))
    failures=[]
    with ThreadPoolExecutor(max_workers=max(1,min(4,int(workers)))) as pool:
        futures={pool.submit(collect_day,day,grid):day for day in days}
        for number,completed_future in enumerate(as_completed(futures),1):
            day=futures[completed_future]
            try:
                completed_future.result()
            except Exception as error:
                failures.append({"day":str(day.date()),"type":type(error).__name__,"reason":str(error)})
                print("HRRR rejected",day.date(),str(error),flush=True)
            if number%25==0 or number==len(days):
                job.update({"checked_days":number,"rejected_days":len(failures),"updated_at_utc":datetime.now(timezone.utc).isoformat()})
                progress.write_text(json.dumps(job,indent=2))
                print("HRRR",number,"/",len(days),"delivery days checked;",len(failures),"rejected",flush=True)
    frames=[pd.read_parquet(p) for p in sorted((DATA/"processed/hrrr_daily").glob("*.parquet"))]
    result=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    if not result.empty:
        if result.duplicated(["delivery_start_utc","issue_at_utc","location"]).any():
            raise ValueError("Duplicate historical temperature vintages")
        target=DATA/"feature_store"
        target.mkdir(exist_ok=True)
        result.sort_values(["delivery_start_utc","location"]).to_parquet(target/"hrrr_temperature_vintages.parquet",index=False)
    summary={"status":"completed" if not failures else "partial_rejected_days","requested_start":str(days.min().date()),
             "requested_end":str(days.max().date()),"requested_days":len(days),"rejected_days":failures,
             "total_saved_rows":len(result),"sites":grid["sites"],
             "purpose":"Historical point weather forecast covariates; separate ledger, not substituted for missing ERCOT load/wind/solar forecasts.",
             "availability":"Max of source-object Last-Modified and conservative cycle+3h; original first-publication/revision certification is not asserted.",
             "documentation":["https://registry.opendata.aws/noaa-hrrr-pds/","https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/python_data_loading.html"]}
    (ROOT/"reports/hrrr_collection.json").write_text(json.dumps(summary,indent=2))
    job.update({"status":summary["status"],"checked_days":len(days),"rejected_days":len(failures),"finished_at_utc":datetime.now(timezone.utc).isoformat()})
    progress.write_text(json.dumps(job,indent=2))
    return summary

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--start",default="2021-01-01")
    parser.add_argument("--end",default="2025-12-31")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    print(json.dumps(collect_hrrr(args.start,args.end,args.workers),indent=2))
