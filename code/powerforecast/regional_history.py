"""Eight-region historical profiles admitted by source publication, not delivery."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import pandas as pd
import requests
from .config import DATA
from .sources import LOAD_ARCHIVES

ZONES = ["coast","east","far_west","north","north_central","southern","south_central","west"]
FEATURES = ["region_history_"+zone+"_gw" for zone in ZONES]
MANIFEST = DATA / "raw/load_archive/publication_manifest.json"
PROFILES = DATA / "feature_store/regional_load_profiles.parquet"


def build_profiles():
    def verify(year):
        path=DATA/"raw/load_archive"/f"ercot_native_load_{year}.zip"
        response=requests.get(LOAD_ARCHIVES[year],timeout=60)
        response.raise_for_status()
        digest=hashlib.sha256(response.content).hexdigest()
        if digest != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Local/remote native-load version mismatch: {year}")
        published=pd.Timestamp(response.headers["Last-Modified"]).tz_convert("UTC")
        return {"year":year,"url":LOAD_ARCHIVES[year],"sha256":digest,
                "published_at_utc":str(published),"available_at_utc":str(published+pd.Timedelta(days=1)),
                "retrieved_at_utc":str(pd.Timestamp.now(tz="UTC")),
                "availability_basis":"ERCOT index date + matching HTTP Last-Modified; 24h collection buffer",
                "original_historical_object_certified":False}
    records=list(ThreadPoolExecutor(5).map(verify,range(2021,2026)))
    MANIFEST.write_text(json.dumps(records,indent=2))
    history=pd.read_parquet(DATA/"preserved/regional_load_and_storage.parquet")
    local=pd.to_datetime(history.interval_start_utc,utc=True).dt.tz_convert("America/Chicago")
    history=history.assign(source_year=local.dt.year,month=local.dt.month,weekday=local.dt.dayofweek,hour_ending=local.dt.hour+1)
    rows=[]
    for record in records:
        part=history.loc[history.source_year.eq(record["year"])].copy()
        if part[ZONES].isna().any().any():raise ValueError("Incomplete regional history")
        profile=part.groupby(["month","weekday","hour_ending"])[ZONES].mean()/1000
        profile=profile.rename(columns=dict(zip(ZONES,FEATURES))).reset_index()
        profile["region_source_year"]=record["year"]
        profile["region_available_at_utc"]=pd.Timestamp(record["available_at_utc"])
        profile["region_published_at_utc"]=pd.Timestamp(record["published_at_utc"])
        profile["region_history_end_utc"]=pd.to_datetime(part.interval_start_utc,utc=True).max()+pd.Timedelta(hours=1)
        rows.append(profile)
    result=pd.concat(rows,ignore_index=True)
    result.to_parquet(PROFILES,index=False)
    return result


def attach_regions(frame,profiles=None,allow_missing=False):
    profiles=pd.read_parquet(PROFILES) if profiles is None else profiles
    f=frame.copy()
    if any(c in f for c in FEATURES):raise ValueError("Regional features already attached")
    available=profiles[["region_source_year","region_available_at_utc"]].drop_duplicates().sort_values("region_available_at_utc")
    available["region_available_at_utc"]=pd.to_datetime(available.region_available_at_utc,utc=True).astype("datetime64[ns, UTC]")
    issue=pd.to_datetime(f.issue_at_utc,utc=True).astype("datetime64[ns, UTC]").reset_index(drop=True)
    selected=pd.merge_asof(pd.DataFrame({"issue":issue,"row":range(len(f))}).sort_values("issue"),available,
                          left_on="issue",right_on="region_available_at_utc",direction="backward").sort_values("row")
    f["region_source_year"]=selected.region_source_year.to_numpy()
    f["_month"]=f.delivery_date.dt.month
    f["_weekday"]=f.delivery_date.dt.dayofweek
    p=profiles.rename(columns={"month":"_month","weekday":"_weekday"})
    f=f.merge(p,on=["region_source_year","_month","_weekday","hour_ending"],how="left",validate="many_to_one",sort=False)
    f=f.drop(columns=["_month","_weekday"])
    if not allow_missing:validate_regions(f)
    return f


def validate_regions(frame):
    if frame[FEATURES].isna().any().any():raise ValueError("Missing admissible regional features")
    issue=pd.to_datetime(frame.issue_at_utc,utc=True)
    if not (pd.to_datetime(frame.region_available_at_utc,utc=True)<=issue).all():raise ValueError("Regional source unavailable at issue")
    if not (pd.to_datetime(frame.region_history_end_utc,utc=True)<issue).all():raise ValueError("Future regional observations")
    if not (frame.region_source_year<frame.delivery_date.dt.year).all():raise ValueError("Same-year regional actuals admitted")


def regional_columns(frame):
    if not any(c in frame for c in FEATURES):return []
    validate_regions(frame)
    return FEATURES


def optional_regions(frame):
    if os.environ.get("USE_REGIONAL_HISTORY", "1") != "1":
        return frame
    frame = attach_regions(frame)
    if os.environ.get("LOAD_FORECAST_MODE", "regional_sum") == "regional_sum":
        from .regional_load import use_regional_load
        frame = use_regional_load(frame)
    return frame
