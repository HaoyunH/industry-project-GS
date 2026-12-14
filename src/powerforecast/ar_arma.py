"""Elementary AR/ARMA forecasting plus explicitly retrospective book-style fits."""
import hashlib,json,time,warnings
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller,kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from .config import ROOT,DATA,PROCESSED
from .benchmark import canonical_load,model_predict,score
from .forecast_engine import admissible_price_rows

ORDERS={"AR1":[1],"AR2":[1,2],"AR24":list(range(1,25)),"seasonal_AR_1_24_168":[1,24,168],
        "ARMA11":(1,1),"ARMA21":(2,1),"ARMA12":(1,2),"ARMA22":(2,2)}

def fit_history(name,history,horizon):
    y=np.asarray(history,dtype=float)/100
    if not np.isfinite(y).all() or int(horizon)!=horizon or horizon<1:
        raise ValueError("Finite historical prices and positive integer horizon required")
    order=ORDERS[name]
    if isinstance(order,list):
        fitted=AutoReg(y,lags=order,trend="c").fit()
        if np.min(np.abs(fitted.roots))<=1:
            raise ValueError("Estimated AR process is unstable")
        prediction=np.asarray(fitted.predict(start=len(y),end=len(y)+horizon-1))
    else:
        fitted=ARIMA(y,order=(order[0],0,order[1]),trend="c",enforce_stationarity=True,enforce_invertibility=True,concentrate_scale=True).fit(method_kwargs={"maxiter":250})
        if not fitted.mle_retvals.get("converged",False):
            raise ValueError("ARMA optimization did not converge")
        prediction=np.asarray(fitted.forecast(horizon))
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite autoregressive forecast")
    return prediction*100,fitted

def stationarity_diagnostics(train,out):
    rows=[]
    for label,values in [("raw_price",train.price_usd_mwh.to_numpy()),("asinh_price_over_100",np.arcsinh(train.price_usd_mwh.to_numpy()/100))]:
        for regression in ["c","ct"]:
            a=adfuller(values,maxlag=24,regression=regression,autolag="AIC")
            with warnings.catch_warnings(record=True) as captured:
                k=kpss(values,regression=regression,nlags="auto")
            rows.append({"series":label,"deterministic_terms":regression,"adf_statistic":a[0],"adf_pvalue":a[1],"adf_selected_lags":a[2],"adf_n":a[3],
                         "kpss_statistic":k[0],"kpss_pvalue":k[1],"kpss_lags":k[2],"kpss_warnings":"; ".join(str(w.message) for w in captured),
                         "interpretation":"ADF null: unit root; KPSS null: level/trend stationarity. Seasonality, extreme events and breaks limit these tests; no automatic proof of stationarity."})
    pd.DataFrame(rows).to_csv(out/"stationarity_tests.csv",index=False)

def book_style_diagnostics(data,out):
    # Actual same-hour demand is intentionally confined to a retrospective fit.
    frame=data.sort_values("delivery_start_utc").copy()
    frame["price_lag1"]=frame.price_usd_mwh.shift(1)
    frame["quantity_gw"]=frame.ercot_load_mw/1000
    frame["quantity_lag1_gw"]=frame.quantity_gw.shift(1)
    frame=frame[frame.delivery_date.dt.year.eq(2024)].dropna(subset=["price_lag1","quantity_lag1_gw"]).copy()
    design=sm.add_constant(frame[["quantity_gw","price_lag1"]])
    fit=sm.OLS(frame.price_usd_mwh,design).fit()
    robust=fit.get_robustcov_results(cov_type="HAC",maxlags=24)
    coefficients=pd.DataFrame({"variable":fit.params.index,"coefficient":fit.params.to_numpy(),"std_error_classical":fit.bse.to_numpy(),"t_classical":fit.tvalues.to_numpy(),"p_classical":fit.pvalues.to_numpy(),
                               "std_error_HAC24":robust.bse,"p_HAC24":robust.pvalues})
    coefficients.to_csv(out/"book_dynamic_regression_coefficients.csv",index=False)
    frame["dynamic_fitted"]=fit.fittedvalues
    frame["dynamic_residual"]=fit.resid
    fit.save(out/"book_dynamic_regression_model.pkl")
    diagnostic={"scope":"Retrospective in-sample ERCOT 2024 analogue, not the book dataset and not a day-ahead forecast",
                "equation":"P_t = intercept + beta * actual_load_t_GW + phi * actual_price_(t-1) + error_t",
                "r_squared":fit.rsquared,"adjusted_r_squared":fit.rsquared_adj,"durbin_watson":durbin_watson(fit.resid),
                "aic":fit.aic,"bic":fit.bic,"n":int(fit.nobs),
                "coefficient_warning":"Classical p-values assume an appropriate error model; HAC24 is also provided. Demand coefficients are associational, not causal.",
                "forecast_warning":"Same-hour realized load and one-hour-lag final price have not been admitted as day-ahead inputs."}
    transfer=sm.tsa.SARIMAX(frame.price_usd_mwh.to_numpy(),exog=frame[["quantity_gw","quantity_lag1_gw"]].reset_index(drop=True),order=(0,0,5),trend="c",enforce_stationarity=True,enforce_invertibility=True).fit(disp=False,maxiter=250)
    transfer.save(out/"book_transfer_MA5_model.pkl")
    frame["transfer_fitted"]=np.asarray(transfer.fittedvalues)
    frame["transfer_residual"]=frame.price_usd_mwh-frame.transfer_fitted
    pd.DataFrame({"variable":transfer.param_names,"coefficient":transfer.params,"std_error":transfer.bse,"pvalue":transfer.pvalues}).to_csv(out/"book_transfer_MA5_coefficients.csv",index=False)
    diagnostic["transfer_function"]={"equation":"P_t = intercept + omega0 * actual_load_t_GW + omega1 * actual_load_(t-1)_GW + MA(5) error",
            "converged":bool(transfer.mle_retvals.get("converged",False)),"aic":transfer.aic,"bic":transfer.bic,
            "scope":"Joint state-space estimation of an in-sample transfer-function analogue, not a replication of the French daily-price study."}
    for name,column,dof in [("dynamic_regression","dynamic_residual",2),("transfer_MA5","transfer_residual",5)]:
        residual=frame[column].to_numpy()[168:]
        ljung=acorr_ljungbox(residual,lags=[1,24,168],model_df=dof,return_df=True)
        ljung.to_csv(out/("book_"+name+"_ljung_box.csv"))
    frame.to_csv(out/"book_in_sample_actual_fitted_residuals.csv",index=False)
    (out/"book_diagnostics.json").write_text(json.dumps(diagnostic,indent=2))
    return frame,diagnostic

def render_ar_plots(predictions,book,selected,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from statsmodels.graphics.tsaplots import plot_acf,plot_pacf
    figures=ROOT/"reports/figures"
    chosen=book[book.delivery_date.between("2024-07-01","2024-07-07")].copy()
    chosen["elapsed_hour"]=np.arange(len(chosen))
    chosen.to_csv(out/"book_july_week.csv",index=False)
    for kind in ["dynamic","transfer"]:
        fig,(price,residual)=plt.subplots(2,1,figsize=(14,6),sharex=True,gridspec_kw={"height_ratios":[3,1]},layout="constrained")
        price.plot(chosen.elapsed_hour,chosen.price_usd_mwh,label="Actual price",color="#152d40")
        price.plot(chosen.elapsed_hour,chosen[kind+"_fitted"],label="In-sample fitted value",color="#e07927",ls="--")
        residual.plot(chosen.elapsed_hour,chosen[kind+"_residual"],color="#303744",lw=.8)
        residual.axhline(0,color="#777",lw=.6)
        price.set(ylabel="Price (USD/MWh)",title="Book-style "+kind+" regression — retrospective 2024 fit, NOT a forecast")
        residual.set(ylabel="Actual − fitted\n(USD/MWh)",xlabel="Hours from week start",xlim=(0,168),xticks=np.arange(0,169,24))
        price.legend()
        for axis in (price,residual):
            axis.grid(alpha=.2)
        for ext in ("png","svg"):
            fig.savefig(figures/("book_"+kind+"_week."+ext),dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,7),layout="constrained")
    for row,(name,values) in enumerate([("Price level",book.price_usd_mwh),("Dynamic-regression residual",book.dynamic_residual)]):
        plot_acf(values,lags=168,ax=axes[row,0],zero=False)
        plot_pacf(values,lags=48,ax=axes[row,1],zero=False,method="ywm")
        axes[row,0].set_title(name+" ACF")
        axes[row,1].set_title(name+" PACF")
    for ext in ("png","svg"):
        fig.savefig(figures/("ar_arma_residual_acf_pacf."+ext),dpi=180)
    plt.close(fig)
    dev=predictions[predictions.split.eq("development_2025")]
    for name,start,end in [("ar_arma_winter_week","2025-02-03","2025-02-10"),("ar_arma_july_month","2025-07-01","2025-08-01")]:
        window=dev[dev.delivery_date.ge(start)&dev.delivery_date.lt(end)]
        fig,(ax,err)=plt.subplots(2,1,figsize=(15,6),sharex=True,gridspec_kw={"height_ratios":[3,1]},layout="constrained")
        truth=window[window.model.eq("weekday_hour_median")].copy()
        truth["elapsed_hour"]=np.arange(len(truth))
        ax.plot(truth.elapsed_hour,truth.actual,label="Actual",color="#132b3f",lw=1)
        for model in dict.fromkeys(["AR1","ARMA11",selected,"weekday_hour_median"]):
            p=window[window.model.eq(model)]
            if len(p)!=len(truth):
                continue
            ax.plot(truth.elapsed_hour,p.prediction,label=model,lw=.9)
            err.plot(truth.elapsed_hour,p.prediction.to_numpy()-p.actual.to_numpy(),lw=.7)
        ax.set(ylabel="Price (USD/MWh)",title="Out-of-sample frozen-history "+name.replace("_"," "))
        ax.legend(fontsize=8,ncol=4)
        err.axhline(0,color="#555",lw=.6)
        err.set(xlabel="Elapsed physical hours",ylabel="Pred − actual\n(USD/MWh)",xlim=(0,len(truth)))
        err.set_xticks(np.arange(0,len(truth)+1,24 if len(truth)<200 else 168))
        window.to_csv(out/(name+".csv"),index=False)
        for ext in ("png","svg"):
            fig.savefig(figures/(name+"."+ext),dpi=180)
        plt.close(fig)

def run_ar_arma():
    out=ROOT/"reports/ar_arma"
    out.mkdir(parents=True,exist_ok=True)
    data=canonical_load().merge(pd.read_parquet(PROCESSED/"north_hub_prices.parquet"),on=["delivery_date","hour_ending","repeat"],validate="one_to_one").sort_values("delivery_start_utc")
    data["target"]=data.price_usd_mwh
    archive=json.loads((DATA/"raw/prices/manifest.json").read_text())
    predictions,metrics,parameters,diagnostics,failures=[],[],[],[],[]
    for split,year in [("validation_2024",2024),("development_2025",2025)]:
        train=data[data.delivery_date.lt(f"{year}-01-01")]
        test=data[data.delivery_date.between(f"{year}-02-01",f"{year}-12-31")]
        if len(admissible_price_rows(train,archive,test.issue_at_utc.min()))!=len(train):
            raise ValueError("Historical price source not published before forecast issue")
        offsets=((test.delivery_start_utc-train.delivery_start_utc.max())/pd.Timedelta(hours=1)).astype(int).to_numpy()-1
        horizon=int(offsets.max()+1)
        for name in list(ORDERS)+["frozen_weekly_naive","weekday_hour_median","fourier_ridge","lightgbm_q0.5"]:
            print(split,name,flush=True)
            started=time.monotonic()
            try:
                if name in ORDERS:
                    path,fit=fit_history(name,train.price_usd_mwh,horizon)
                    values=path[offsets]
                    fit.save(out/(split+"_"+name+".pkl"))
                    names=fit.model.exog_names if isinstance(ORDERS[name],list) else fit.param_names
                    for i,(param,value) in enumerate(zip(names,np.asarray(fit.params))):
                        parameters.append({"model":name,"split":split,"parameter":param,"value_price_scaled_by_100":value,"std_error_model_scale":float(np.asarray(fit.bse)[i]),"t_statistic":float(np.asarray(fit.tvalues)[i]),"pvalue":float(np.asarray(fit.pvalues)[i])})
                    residual=np.asarray(fit.resid)[168:]*100
                    lb=acorr_ljungbox(residual,lags=[24,168],model_df=(len(ORDERS[name]) if isinstance(ORDERS[name],list) else sum(ORDERS[name])),return_df=True)
                    for lag,row in lb.iterrows():
                        diagnostics.append({"model":name,"split":split,"lag":lag,"ljung_box":row.lb_stat,"pvalue":row.lb_pvalue,"durbin_watson":durbin_watson(residual)})
                elif name=="frozen_weekly_naive":
                    values=np.resize(train.price_usd_mwh.to_numpy()[-168:],horizon)[offsets]
                else:
                    values=model_predict(name,train,test)
                rows=test[["delivery_date","delivery_start_utc","issue_at_utc","hour_ending","repeat"]].copy()
                rows["actual"],rows["prediction"],rows["model"],rows["split"]=test.price_usd_mwh.to_numpy(),values,name,split
                rows["training_end"]=str(train.delivery_date.max().date())
                rows["track"]="frozen_raw_price_history"
                predictions.append(rows)
                metrics.append({"model":name,"split":split,"seconds":time.monotonic()-started,**score(rows.actual.to_numpy(),values)})
            except Exception as error:
                failures.append({"model":name,"split":split,"reason":str(error),"type":type(error).__name__})
    combined=pd.concat(predictions,ignore_index=True)
    combined.to_csv(out/"hourly_predictions.csv",index=False)
    results=pd.DataFrame(metrics)
    results.to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(parameters).to_csv(out/"parameters.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(out/"residual_diagnostics.csv",index=False)
    pd.DataFrame(failures,columns=["model","split","reason","type"]).to_csv(out/"failures.csv",index=False)
    selected=str(results[results.split.eq("validation_2024")].sort_values(["mae","model"]).iloc[0].model)
    stationarity_diagnostics(data[data.delivery_date.lt("2025-01-01")],out)
    book,book_meta=book_style_diagnostics(data,out)
    render_ar_plots(combined,book,selected,out)
    metadata={"status":"completed" if not failures else "completed_with_model_failures","created_at_utc":datetime.now(timezone.utc).isoformat(),
              "hypothesis":"Elementary AR/ARMA and seasonal price lags provide value beyond robust/calendar/history benchmarks.",
              "orders":ORDERS,"selected_on_validation_2024":selected,"track":"Frozen raw-history research; no daily evaluation-state updates",
              "fit_periods":"2021–2023 for validation 2024; 2021–2024 for development 2025. Same training history for all models in this track.",
              "january_gap":"No delivery-year actual prices supplied, because the modern annual price archive was published the next year. January is recursively forecast internally, not filled with actuals.",
              "comparison_warning":"Fit windows differ from the core calendar suite with a held calibration year. Use this track's own refitted benchmarks. No 2026 data scored.",
              "book_diagnostics":book_meta,"failures":failures,"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/"run.json").write_text(json.dumps(metadata,indent=2))
    print(results[results.split.eq("development_2025")].sort_values("mae").to_string(index=False))
    return metadata

if __name__=="__main__":
    print(json.dumps(run_ar_arma(),indent=2))
