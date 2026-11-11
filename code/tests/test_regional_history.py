import numpy as np
import pandas as pd
import pytest

from powerforecast.regional_history import attach_regions,validate_regions,FEATURES,ZONES


def cases():
    dates=pd.to_datetime(["2024-01-08","2024-01-11"])
    return pd.DataFrame({"delivery_date":dates,"hour_ending":12,
        "issue_at_utc":(dates-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize("America/Chicago").tz_convert("UTC")})


def test_last_published_annual_version_selected_at_each_issue():
    frame=attach_regions(cases())
    assert frame.region_source_year.tolist()==[2022,2023]
    validate_regions(frame)
    assert frame[FEATURES].notna().all().all()


def test_unknown_same_delivery_actuals_do_not_change_history_features():
    frame=cases()
    before=attach_regions(frame)[FEATURES]
    for column in ZONES:frame[column]=1e12
    frame["target"]=-1e12
    np.testing.assert_array_equal(before,attach_regions(frame)[FEATURES])


def test_future_or_unavailable_versions_fail_closed():
    frame=attach_regions(cases())
    frame["region_available_at_utc"]=pd.Timestamp("2025-01-01",tz="UTC")
    with pytest.raises(ValueError,match="unavailable"):validate_regions(frame)
    early=cases().iloc[:1].copy()
    early["delivery_date"]=pd.Timestamp("2021-07-01")
    early["issue_at_utc"]=pd.Timestamp("2021-06-30T14:00Z")
    with pytest.raises(ValueError,match="Missing admissible"):attach_regions(early)


def test_future_profile_values_cannot_affect_earlier_issues():
    from powerforecast.regional_history import PROFILES
    profiles=pd.read_parquet(PROFILES)
    before=attach_regions(cases(),profiles)[FEATURES]
    profiles.loc[profiles.region_source_year.eq(2024),FEATURES]=1e12
    np.testing.assert_array_equal(before,attach_regions(cases(),profiles)[FEATURES])


def test_price_design_includes_only_validated_regional_features():
    from test_physical_price import example
    from powerforecast.physical_price import price_x
    frame=example()
    frame["issue_at_utc"]=(frame.delivery_date-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).dt.tz_localize("America/Chicago").dt.tz_convert("UTC")
    frame=attach_regions(frame)
    x=price_x(frame,"components")
    assert len(x.columns)==46
    assert all(c in x for c in FEATURES)
    assert not any(c in x for c in ZONES)
    assert not any(c.startswith("storage") for c in x)
