"""Archived wind/cloud forecasts at prespecified Texas regional proxy points."""
import argparse,hashlib,json,os,time
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import CRS,Transformer
from .config import ROOT,DATA
from .hrrr import Archive,PROJECTION,decode_chunk,prefix_for,decision_time,historical_availability

SITES={"Panhandle":(35.2,-101.8),"WestTexas":(32.5,-100.8),"Coast":(27.8,-97.4),
       "SolarWest":(31.8,-102.4),"SolarCentral":(30.5,-99.0)}
FIELDS=[("80m_above_ground","UGRD",(2,0,2,2)),("80m_above_ground","VGRD",(2,0,2,3)),
        ("entire_atmosphere","TCDC",(2,0,6,1))]
def make_grid():
    archive=Archive(); _,prefix=prefix_for("2025-07-01")
    x,_=archive.array(prefix+"/projection_x_coordinate"); y,_=archive.array(prefix+"/projection_y_coordinate")
    forward=Transformer.from_crs("EPSG:4326",CRS.from_dict(PROJECTION),always_xy=True)
    inverse=Transformer.from_crs(CRS.from_dict(PROJECTION),"EPSG:4326",always_xy=True)
    sites={}
    for name,(lat,lon) in SITES.items():
        sx,sy=forward.transform(lon,lat)
        ix,iy=int(np.abs(x-sx).argmin()),int(np.abs(y-sy).argmin())
        distance=float(np.hypot(x[ix]-sx,y[iy]-sy))
        if distance>2500: raise ValueError("Regional point outside verified grid")
        clon,clat=inverse.transform(float(x[ix]),float(y[iy]))
        sites[name]={"latitude":lat,"longitude":lon,"grid_x":ix,"grid_y":iy,"cell_latitude":clat,"cell_longitude":clon,"distance_m":distance}
    return {"sites":sites,"x_count":len(x),"y_count":len(y),"projection":PROJECTION,
            "purpose":"Prespecified geographic weather proxies, not asset locations or capacity weights.",
            "source_objects":list(archive.records.values())}

def collect_day(day,grid,cycle_hour=6):
    day=pd.Timestamp(day).normalize(); issue=decision_time(day); cycle,_=prefix_for(day,cycle_hour)
    requested=pd.date_range(day.tz_localize("America/Chicago"),periods=25,freq="h").tz_convert("UTC")
    archive=Archive(); fields={}; field_records={}
    stamp=cycle.strftime("%Y%m%d")
    base=f"sfc/{stamp}/{stamp}_{cycle_hour:02d}z_fcst.zarr/"
    for level,var,parameter in FIELDS:
        prefix=base+level+"/"+var
        reference,_=archive.array(prefix+"/forecast_reference_time"); times,_=archive.array(prefix+"/time")
        for name in ["forecast_reference_time","time"]:
            if archive.metadata(prefix+"/"+name+"/.zattrs").get("units")!="hours since 1970-01-01": raise ValueError("Unexpected forecast clock units")
        ref=pd.to_datetime(float(reference),unit="h",origin="unix",utc=True)
        valid=pd.to_datetime(times,unit="h",origin="unix",utc=True)
        if ref!=cycle or not np.array_equal(np.asarray((valid-cycle)/pd.Timedelta(hours=1)),np.arange(1,49)):
            raise ValueError("Not the expected 48-hour forecast cycle")
        inds=valid.get_indexer(requested)
        if (inds<0).any(): raise ValueError("Forecast horizon is incomplete")
        path=prefix+"/"+level+"/"+var
        meta=archive.metadata(path+"/.zarray"); attrs=archive.metadata(path+"/.zattrs")
        if meta["shape"]!=[48,grid["y_count"],grid["x_count"]] or meta["chunks"][0]!=48 or tuple(attrs.get("GRIB_PARAM",[]))!=parameter:
            raise ValueError("Unexpected regional forecast dimensions or variable")
        if var in ["UGRD","VGRD"] and attrs.get("units")!="m s-1": raise ValueError("Wrong wind units")
        # TCDC lacks units in this Zarr attribute. Its exact GRIB parameter
        # matches NOAA's documented entire-atmosphere Total Cloud Cover [%].
        chunks={}; values={}
        for name,site in grid["sites"].items():
            sy,sx=meta["chunks"][1:]; key=f"0.{site['grid_y']//sy}.{site['grid_x']//sx}"
            if key not in chunks: chunks[key]=decode_chunk(archive.get(path+"/"+key),meta)
            v=chunks[key][inds,site["grid_y"]%sy,site["grid_x"]%sx].astype(float)
            if not np.isfinite(v).all(): raise ValueError("Missing regional forecast chunk")
            if var=="TCDC" and ((v<0).any() or (v>100).any()): raise ValueError("Cloud fraction not percent")
            if var!="TCDC" and (np.abs(v)>150).any(): raise ValueError("Invalid regional wind component")
            values[name]=v
        fields[var]=values
        field_records[var]=list(archive.records.values())
    available=historical_availability(list(archive.records.values()),cycle,issue)
    rows=[]
    for location in grid["sites"]:
        wind=np.hypot(fields["UGRD"][location],fields["VGRD"][location])
        for feature,values in [("wind_speed_80m_forecast_m_s",wind),("total_cloud_cover_forecast_pct",fields["TCDC"][location])]:
            for valid,value in zip(requested,values):
                rows.append({"delivery_start_utc":valid,"delivery_date":str(day.date()),"issue_at_utc":issue,
                    "published_at_utc":available,"available_at_utc":available,"model_init_utc":cycle,
                    "feature":feature,"location":location,"value":float(value),"kind":"forecast",
                    "source":"NOAA HRRR via public MesoWest Zarr archive","version":hashlib.sha256("".join(sorted(r["sha256"] for r in archive.records.values())).encode()).hexdigest()})
    frame=pd.DataFrame(rows)
    output=DATA/"processed/renewable_weather_daily"; output.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(output/(str(day.date())+".parquet"),index=False)
    folder=DATA/"raw/renewable_weather/days"; folder.mkdir(parents=True,exist_ok=True)
    (folder/(str(day.date())+".json")).write_text(json.dumps({"day":str(day.date()),"issue":str(issue),"available":str(available),
        "objects":list(archive.records.values()),"notes":"Wind speed derived from archived U/V; cloud units from NOAA inventory. No observed weather or zero-filled solar radiation."},indent=2))
    return len(frame)

def collect(start="2021-01-01",end="2025-12-31",workers=8):
    out=ROOT/"reports/renewable_weather"; out.mkdir(exist_ok=True)
    folder=DATA/"raw/renewable_weather"; folder.mkdir(parents=True,exist_ok=True)
    gp=folder/"grid.json"
    grid=json.loads(gp.read_text()) if gp.exists() else make_grid()
    gp.write_text(json.dumps(grid,indent=2))
    days=pd.date_range(start,end)
    state={"status":"running","pid":os.getpid(),"requested_days":len(days),"checked_days":0,"admitted_days":0,"rejected_days":[],
        "started_at_utc":datetime.now(timezone.utc).isoformat()}
    (out/"collection.json").write_text(json.dumps(state,indent=2))
    with ThreadPoolExecutor(max_workers=min(16,max(1,workers))) as pool:
        jobs={pool.submit(collect_day,d,grid):str(d.date()) for d in days}
        for i,future in enumerate(as_completed(jobs),1):
            try:
                if future.result()!=250: raise ValueError("Missing regional forecast rows")
                state["admitted_days"]+=1
            except Exception as e: state["rejected_days"].append({"day":jobs[future],"reason":repr(e)})
            state["checked_days"]=i
            if i%25==0 or i==len(days):
                (out/"collection.json").write_text(json.dumps(state,indent=2))
                print("Renewable-weather forecasts",i,"/",len(days),"admitted",state["admitted_days"],"rejected",len(state["rejected_days"]),flush=True)
    files=sorted((DATA/"processed/renewable_weather_daily").glob("*.parquet"))
    if files:
        frame=pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
        if frame.duplicated(["issue_at_utc","delivery_start_utc","feature","location"]).any(): raise ValueError("Duplicate regional forecast key")
        frame.sort_values(["issue_at_utc","delivery_start_utc","feature","location"]).to_parquet(DATA/"feature_store/renewable_weather_vintages.parquet",index=False)
    state.update({"status":"completed" if not state["rejected_days"] else "completed_with_rejections","finished_at_utc":datetime.now(timezone.utc).isoformat()})
    (out/"collection.json").write_text(json.dumps(state,indent=2))
    return state

if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--start",default="2021-01-01"); parser.add_argument("--end",default="2025-12-31"); parser.add_argument("--workers",type=int,default=8)
    a=parser.parse_args(); print(json.dumps(collect(a.start,a.end,a.workers),indent=2))
