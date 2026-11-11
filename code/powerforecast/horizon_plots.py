"""Chronological, unsmoothed price comparisons over extended delivery windows."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import ROOT, REPORTS

def window_frame(predictions, start, end, models):
    """Use local calendar boundaries but count physical elapsed UTC hours."""
    left=pd.Timestamp(start, tz="America/Chicago").tz_convert("UTC")
    right=pd.Timestamp(end, tz="America/Chicago").tz_convert("UTC")
    expected=pd.date_range(left,right,freq="h",inclusive="left")
    result=pd.DataFrame({"delivery_start_utc":expected})
    result["elapsed_hour"]=np.arange(len(expected))
    result["delivery_local"]=expected.tz_convert("America/Chicago").astype(str)
    for i,model in enumerate(models):
        rows=predictions[predictions.model.eq(model)].copy()
        rows["delivery_start_utc"]=pd.to_datetime(rows.delivery_start_utc,utc=True)
        rows=rows[(rows.delivery_start_utc>=left)&(rows.delivery_start_utc<right)]
        if rows.delivery_start_utc.duplicated().any():
            raise ValueError("Duplicate model delivery timestamps")
        rows=rows.set_index("delivery_start_utc").reindex(expected)
        if rows[["actual","prediction"]].isna().any().any() or not np.isfinite(rows[["actual","prediction"]].to_numpy()).all():
            raise ValueError("Incomplete or nonfinite hourly window")
        if i==0:
            result["actual_usd_mwh"]=rows.actual.to_numpy()
            for col in ["issue_at_utc","hour_ending","repeat","track","train_end"]:
                if col in rows:
                    result[col]=rows[col].to_numpy()
        elif not np.allclose(result.actual_usd_mwh,rows.actual.to_numpy(),rtol=0,atol=1e-8):
            raise ValueError("Models have inconsistent actual prices")
        result["prediction_"+model]=rows.prediction.to_numpy()
    return result

def render_multi_day():
    out=ROOT/"reports"
    dest=out/"multi_day"
    dest.mkdir(exist_ok=True)
    figures=out/"figures"
    figures.mkdir(exist_ok=True)
    suite=Path((REPORTS/"latest_suite.txt").read_text().strip())
    metrics=pd.read_csv(suite/"metrics.csv")
    selection=metrics[metrics.target.eq("north_hub_da_usd_mwh")&metrics.split.eq("validation_2024")].sort_values(["mae","model"])
    selected=str(selection.iloc[0].model)
    models=list(dict.fromkeys([selected,"quantile_lightgbm"]))
    predictions=pd.read_csv(out/"hourly_predictions.csv")
    predictions=predictions[predictions.target_name.eq("north_hub_da_usd_mwh")&predictions.split.eq("development_2025")]
    # Calendar windows fixed in advance of computing their errors; no best-window search.
    windows=[
        ("winter_week","2025-02-03","2025-02-10"),
        ("spring_week","2025-04-07","2025-04-14"),
        ("summer_week","2025-07-07","2025-07-14"),
        ("autumn_week","2025-10-06","2025-10-13"),
        ("spring_dst_week","2025-03-03","2025-03-10"),
        ("autumn_dst_week","2025-10-27","2025-11-03"),
    ]
    # Export every complete available development month, rather than a chosen good month.
    for month in range(2,13):
        start=pd.Timestamp(year=2025,month=month,day=1)
        windows.append((start.strftime("%B").lower()+"_month",str(start.date()),str((start+pd.offsets.MonthBegin(1)).date())))
    summaries=[]
    scores=[]
    labels={selected:"Validation-selected weekday/hour median" if selected=="weekday_hour_median" else selected,
            "quantile_lightgbm":"Calendar LightGBM median"}
    for name,start,end in windows:
        frame=window_frame(predictions,start,end,models)
        n=len(frame)
        frame.to_csv(dest/(name+".csv"),index=False)
        fig,(ax,err)=plt.subplots(2,1,figsize=(15,6.8),sharex=True,gridspec_kw={"height_ratios":[3,1]},layout="constrained")
        x=frame.elapsed_hour.to_numpy()
        ax.plot(x,frame.actual_usd_mwh,color="#172333",lw=1.25,label="Actual North Hub DA price",zorder=3)
        colors=["#e08026","#2688b6"]
        for model,color in zip(models,colors):
            y=frame["prediction_"+model].to_numpy()
            ax.plot(x,y,lw=1.05,color=color,label=labels[model],alpha=.95)
            residual=y-frame.actual_usd_mwh.to_numpy()
            err.plot(x,residual,lw=.7,color=color,alpha=.8)
            scores.append({"window":name,"model":model,"hours":n,"mae":float(np.abs(residual).mean()),"rmse":float(np.sqrt(np.mean(residual**2))),"bias":float(residual.mean())})
        ax.set_ylabel("Price (USD/MWh)")
        ax.set_title(f"Actual vs predicted price — {name.replace('_',' ')}\n{start} 00:00 to {end} 00:00 Central • {n} physical hours")
        ax.legend(loc="upper left",ncol=3,fontsize=8)
        err.axhline(0,color="#555",lw=.7)
        err.set_ylabel("Pred − actual\n(USD/MWh)")
        err.set_xlabel("Elapsed physical hours from window start (UTC chronology)")
        ticks=np.arange(0,n+1,24 if n<200 else 168)
        if ticks[-1]!=n:
            ticks=np.append(ticks,n)
        err.set_xticks(ticks)
        err.set_xlim(0,n)
        for axis in (ax,err):
            axis.grid(alpha=.2)
        for suffix in ("png","svg"):
            fig.savefig(figures/("price_"+name+"."+suffix),dpi=160,bbox_inches="tight")
        plt.close(fig)
        summaries.append({"window":name,"start_local":start+"T00:00:00 America/Chicago","end_local_exclusive":end+"T00:00:00 America/Chicago","physical_hours":n,"csv":"multi_day/"+name+".csv","png":"figures/price_"+name+".png","svg":"figures/price_"+name+".svg"})
    pd.DataFrame(scores).to_csv(dest/"window_metrics.csv",index=False)
    pd.DataFrame(summaries).to_csv(dest/"windows.csv",index=False)
    manifest={"selected_on":"validation_2024 MAE, before development-window scoring","selected_model":selected,"models":models,"split":"development_2025","scope":"Frozen calendar-only research predictions; daily issue timestamps are retained. These are not new weekly/monthly forecast horizons.","dst":"Local calendar weeks can contain 167 or 169 physical hours; March has 743 and November 721 hours.","windows":summaries}
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))
    section='<section id="multi-day"><h2>Weekly and monthly price comparisons</h2><p>The horizontal axis now counts consecutive elapsed hours. Standard weeks extend from 0 to 168; every complete development month from February through December 2025 is included. Hourly values are unsmoothed, with prediction errors below each curve.</p><p>These concatenate existing hourly forecasts with their daily issue labels; they are not single forecasts issued a week or month in advance. Models remain frozen under the existing backtest. The comparator was selected using 2024 validation errors. Calendar-only forecasts cannot explain all realized spikes or clustering.</p><p>Daylight-saving weeks contain 167 or 169 physical hours. March contains 743 hours and November 721. Repeated local hours remain separate UTC observations.</p><p><a href="multi_day/windows.csv">Window index CSV</a> · <a href="multi_day/window_metrics.csv">Window errors CSV</a> · <a href="multi_day/manifest.json">Method and provenance</a></p>'
    for item in summaries:
        name=item["window"]
        section+=f'<details open><summary>{name.replace("_"," ").title()} — {item["physical_hours"]} hours</summary><p><a href="{item["csv"]}">Hourly actual/prediction CSV</a> · <a href="{item["svg"]}">Vector plot SVG</a></p><img loading="lazy" src="{item["png"]}" alt="Actual versus predicted price over {name.replace("_"," ")}"></details>'
    section+="</section>"
    return section,manifest

if __name__=="__main__":
    print(json.dumps(render_multi_day()[1],indent=2))
