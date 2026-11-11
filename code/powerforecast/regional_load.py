"""Annual out-of-sample regional load forecasts for downstream price inputs."""
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from .config import DATA, ROOT
from .regional_history import ZONES, FEATURES, MANIFEST, attach_regions

FORECASTS = DATA / "feature_store/regional_load_forecasts.parquet"
OUT = ROOT / "reports/regional_history/load_inputs"


def build():
    from .physical_price import component_x, daylight
    from .linear_fuel import prepare
    from .renewable_weather import SITES
    OUT.mkdir(parents=True, exist_ok=True)
    base, frame = prepare()
    ledger = pd.read_parquet(DATA / "feature_store/renewable_weather_vintages.parquet")
    ledger["column"] = ledger.feature + "_" + ledger.location
    wide = ledger.pivot(index=["issue_at_utc", "delivery_start_utc"], columns="column", values="value").reset_index()
    frame = frame.merge(wide, on=["issue_at_utc", "delivery_start_utc"], validate="one_to_one")
    counts = frame.groupby("delivery_date").size()
    expected = base.groupby("delivery_date").size()
    frame = frame.loc[frame.delivery_date.isin(counts[counts.eq(expected.reindex(counts.index))].index)].copy()
    for name, (lat, lon) in SITES.items():
        frame["daylight_" + name] = daylight(frame.delivery_start_utc, lat, lon)
        frame["cloud_daylight_" + name] = frame["daylight_" + name] * (1 - frame["total_cloud_cover_forecast_pct_" + name] / 100)
    actual = pd.read_parquet(DATA / "preserved/regional_load_and_storage.parquet")
    frame = frame.merge(actual[["interval_start_utc"] + ZONES], left_on="delivery_start_utc",
                        right_on="interval_start_utc", validate="one_to_one")
    frame = attach_regions(frame, allow_missing=True).dropna(subset=FEATURES)
    historical = pd.read_parquet(DATA / "feature_store/own_physical_forecasts.parquet")
    final = pd.read_parquet(ROOT / "reports/physical_price/final2026/physical_inputs_before_prices.parquet")
    future = attach_regions(pd.concat([historical, final], ignore_index=True))
    publications = {r["year"]: pd.Timestamp(r["available_at_utc"]) for r in json.loads(MANIFEST.read_text())}
    outputs, audit = [], []
    for year, test in future.groupby(future.delivery_date.dt.year):
        first_issue = test.issue_at_utc.min()
        admitted = [y for y, stamp in publications.items() if y < year and stamp <= first_issue]
        train = frame.loc[frame.delivery_date.dt.year.isin(admitted)].copy()
        if train.empty or train.delivery_start_utc.max() >= first_issue:
            raise ValueError("Regional load training unavailable at issue")
        x, xt = component_x(train), component_x(test)
        result = test[["delivery_start_utc", "issue_at_utc"]].copy()
        for zone in ZONES:
            means = train.groupby(train.delivery_date.dt.year)[zone].mean()
            slope = float(np.polyfit(means.index.to_numpy(), means.to_numpy(), 1)[0]) if len(means) > 1 else 0.
            level = max(1., float(means.iloc[-1]) + slope)
            model = LGBMRegressor(objective="regression_l1", n_estimators=250, num_leaves=15,
                                  min_child_samples=72, learning_rate=.04, n_jobs=2, verbosity=-1, random_state=17)
            model.fit(x, train[zone].to_numpy() / train.delivery_date.dt.year.map(means).to_numpy())
            result["forecast_" + zone + "_mw"] = np.maximum(0, model.predict(xt) * level)
            joblib.dump({"model": model, "features": list(x), "level_mw": level,
                         "train_end": str(train.delivery_date.max()), "forecast_year": int(year)},
                        OUT / f"{year}_{zone}.joblib")
        result["forecast_load_mw"] = result[["forecast_" + z + "_mw" for z in ZONES]].sum(axis=1)
        result["load_train_end_utc"] = train.delivery_start_utc.max()
        result["load_labels_available_at_utc"] = max(publications[y] for y in train.delivery_date.dt.year.unique())
        result["load_forecast_method"] = "sum_of_eight_regional_forecasts"
        outputs.append(result)
        audit.append({"year": int(year), "n_train": len(train), "n_forecast": len(test),
                      "train_years": sorted(map(int, train.delivery_date.dt.year.unique())),
                      "last_training_delivery": str(train.delivery_start_utc.max()), "first_issue": str(first_issue)})
    forecasts = pd.concat(outputs, ignore_index=True)
    forecasts.to_parquet(FORECASTS, index=False)
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2))
    return forecasts


def use_regional_load(frame, forecasts=None):
    forecasts = pd.read_parquet(FORECASTS) if forecasts is None else forecasts
    keys = ["delivery_start_utc", "issue_at_utc"]
    if forecasts.duplicated(keys).any():
        raise ValueError("Duplicate regional load forecasts")
    payload = [c for c in forecasts if c not in keys]
    result = frame.drop(columns=[c for c in payload if c in frame]).merge(
        forecasts, on=keys, how="left", validate="one_to_one", sort=False)
    zones = ["forecast_" + z + "_mw" for z in ZONES]
    if result[zones].isna().any().any():
        raise ValueError("Missing regional load forecast; rebuild regional_load first")
    if not (pd.to_datetime(result.load_train_end_utc, utc=True) < result.issue_at_utc).all():
        raise ValueError("In-sample regional load prediction")
    if not (pd.to_datetime(result.load_labels_available_at_utc, utc=True) <= result.issue_at_utc).all():
        raise ValueError("Regional load labels unavailable at issue")
    np.testing.assert_allclose(result.forecast_load_mw, result[zones].sum(axis=1), rtol=0, atol=1e-8)
    result["forecast_net_load_mw"] = result.forecast_load_mw - result.forecast_wind_mw - result.forecast_solar_mw
    return result


if __name__ == "__main__":
    build()
