"""Grouped interventional Shapley calculations with auditable additivity."""
import json,math,re
from pathlib import Path
import numpy as np
import pandas as pd

def validate_groups(groups,width):
    flat=[int(i) for group in groups for i in group]
    if sorted(flat)!=list(range(width)):
        raise ValueError("Feature groups must partition every input column exactly once")

def _output(predict,x):
    values=np.asarray(predict(x),dtype=float)
    if values.ndim==1:
        values=values[:,None]
    if values.ndim!=2 or len(values)!=len(x) or not np.isfinite(values).all():
        raise ValueError("Explanation predictor returned invalid values")
    return values

def exact_group_shap(predict,cases,background,groups):
    cases,background=np.asarray(cases),np.asarray(background)
    validate_groups(groups,cases.shape[1])
    p=len(groups)
    if p>10 or not len(background):
        raise ValueError("Exact enumeration requires at most 10 groups and a nonempty background")
    n,b=len(cases),len(background)
    games={}
    for mask in range(1<<p):
        values=np.tile(background,(n,1)).copy()
        for group,indices in enumerate(groups):
            if mask&(1<<group):
                values[:,indices]=np.repeat(cases[:,indices],b,axis=0)
        games[mask]=_output(predict,values).reshape(n,b,-1).mean(axis=1)
    shape=games[0].shape
    result=np.zeros((n,p,shape[1]))
    for group in range(p):
        for mask in range(1<<p):
            if mask&(1<<group):
                continue
            size=mask.bit_count()
            weight=math.factorial(size)*math.factorial(p-size-1)/math.factorial(p)
            result[:,group]+=weight*(games[mask|(1<<group)]-games[mask])
    return result,games[0],games[(1<<p)-1],None

def permutation_group_shap(predict,cases,background,groups,permutations=64,seed=17):
    cases,background=np.asarray(cases),np.asarray(background)
    validate_groups(groups,cases.shape[1])
    n,b,p=len(cases),len(background),len(groups)
    base=_output(predict,background).mean(axis=0)
    outcome=_output(predict,cases)
    values=np.zeros((n,p,outcome.shape[1]))
    squares=np.zeros_like(values)
    rng=np.random.default_rng(seed)
    for repeat in range(permutations):
        current=np.tile(background,(n,1)).copy()
        previous=_output(predict,current).reshape(n,b,-1)
        attribution=np.zeros_like(values)
        for group in rng.permutation(p):
            indices=groups[group]
            current[:,indices]=np.repeat(cases[:,indices],b,axis=0)
            after=_output(predict,current).reshape(n,b,-1)
            attribution[:,group]=(after-previous).mean(axis=1)
            previous=after
        values+=attribution
        squares+=attribution**2
    mean=values/permutations
    variance=np.maximum(0,squares/permutations-mean**2)
    stderr=np.sqrt(variance/max(1,permutations-1))
    return mean,np.repeat(base[None,:],n,axis=0),outcome,stderr

def save_explanation(out,model_id,names,values,base,prediction,display,metadata):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    values=np.asarray(values)
    base=np.asarray(base).reshape(-1)
    prediction=np.asarray(prediction).reshape(-1)
    display=np.asarray(display,dtype=float)
    if values.ndim!=2 or values.shape!=display.shape or values.shape[1]!=len(names):
        raise ValueError("Invalid SHAP plot dimensions")
    error=float(np.max(np.abs(base+values.sum(axis=1)-prediction)))
    tolerance=max(1e-4,float(np.max(np.abs(prediction)))*1e-5)
    if error>tolerance:
        raise ValueError(f"SHAP additivity failed: {error} > {tolerance}")
    explanation=shap.Explanation(values=values,base_values=base,data=display,feature_names=names)
    ax=shap.plots.beeswarm(explanation,max_display=min(20,len(names)),show=False,plot_size=(11,max(4,len(names)*.42+1.8)),s=12,alpha=.85)
    ax.set_xlabel("SHAP value — contribution to predicted price (USD/MWh)")
    ax.set_title(model_id.replace("_"," ")+"\n"+metadata.get("scope",""),fontsize=11,pad=15)
    fig=ax.figure
    fig.tight_layout()
    for ext in ("png","svg"):
        fig.savefig(out/("beeswarm."+ext),dpi=180,bbox_inches="tight")
    plt.close(fig)
    order=np.argsort(np.mean(np.abs(values),axis=0))
    fig,ax=plt.subplots(figsize=(10,max(3,len(names)*.32+1.3)),layout="constrained")
    ax.barh(np.asarray(names)[order],np.abs(values).mean(axis=0)[order],color="#287f9e")
    ax.set(xlabel="Mean absolute SHAP contribution (USD/MWh)",title=model_id.replace("_"," "))
    for ext in ("png","svg"):
        fig.savefig(out/("importance."+ext),dpi=180,bbox_inches="tight")
    plt.close(fig)
    table=pd.DataFrame(values,columns=["shap_"+name for name in names])
    for i,name in enumerate(names):
        table["feature_"+name]=display[:,i]
    table["baseline_usd_mwh"],table["prediction_usd_mwh"]=base,prediction
    table.to_csv(out/"values.csv",index=False)
    pd.DataFrame({"feature":names,"mean_absolute_shap_usd_mwh":np.abs(values).mean(axis=0)}).sort_values("mean_absolute_shap_usd_mwh",ascending=False).to_csv(out/"global_importance.csv",index=False)
    np.savez_compressed(out/"explanation.npz",shap_values=values,base_values=base,predictions=prediction,feature_values=display)
    metadata={**metadata,"model_id":model_id,"features":names,"samples":len(values),"max_additivity_error_usd_mwh":error,
              "interpretation":"Interventional model attribution relative to the declared reference set; not a causal effect. Correlated calendar, lag and weather features can share or redistribute credit."}
    (out/"method.json").write_text(json.dumps(metadata,indent=2))
    return metadata
