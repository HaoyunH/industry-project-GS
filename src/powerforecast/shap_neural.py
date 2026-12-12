"""SHAP output metadata shared by the physical models."""
from .config import ROOT

def catalog_record(folder,meta):
    return {"model_id":meta["model_id"],"status":"completed","scope":meta["scope"],
            **{key:str((folder/file).relative_to(ROOT/"reports")) for key,file in
               [("beeswarm","beeswarm.png"),("importance","importance.png"),("values_csv","values.csv"),("method","method.json")]},
            "max_additivity_error_usd_mwh":meta["max_additivity_error_usd_mwh"]}
