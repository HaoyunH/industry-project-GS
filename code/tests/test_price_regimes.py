import numpy as np
import pandas as pd
import pytest
from powerforecast.capacity_buffer import attach_capacity,BUFFER_FEATURES
from powerforecast.price_regimes import load_gate
from powerforecast.price_models import panel,design


def sample():
    return pd.DataFrame({'delivery_date':pd.to_datetime(['2025-02-01']),
        'issue_at_utc':pd.to_datetime(['2025-01-31T15:00Z']),
        'forecast_load_mw':[60000.], 'forecast_wind_mw':[10000.],
        'forecast_solar_mw':[5000.], 'forecast_net_load_mw':[45000.]})


def ledger():
    return pd.DataFrame({'report_month':pd.to_datetime(['2025-02-01','2025-02-01']),
        'available_at_utc':pd.to_datetime(['2024-12-10T00:00Z','2025-02-02T00:00Z']),
        'dispatchable_capacity_mw':[70000.,999999.], 'file':['published.xlsx','future_revision.xlsx']})


def test_capacity_is_selected_by_publication_not_report_month_alone():
    result=attach_capacity(sample(),ledger())
    assert result.capacity_source.iloc[0]=='published.xlsx'
    assert result.supply_buffer_gw.iloc[0]==25
    future=ledger();future.loc[1,'dispatchable_capacity_mw']=1e15
    np.testing.assert_array_equal(result[BUFFER_FEATURES],attach_capacity(sample(),future)[BUFFER_FEATURES])


def test_target_and_storage_actuals_cannot_enter_capacity_features():
    before=attach_capacity(sample(),ledger())
    f=sample();f['target']=1e9;f['actual_load_mw']=1e15;f['storage_charging_mw']=1e15
    np.testing.assert_array_equal(before[BUFFER_FEATURES],attach_capacity(f,ledger())[BUFFER_FEATURES])


def test_missing_publication_is_not_backfilled_from_future():
    result=attach_capacity(sample(),ledger().iloc[1:])
    assert result[BUFFER_FEATURES].isna().all().all()


def test_gate_threshold_ignores_test_distribution_and_realized_outcomes():
    train=pd.DataFrame({'forecast_load_mw':[10.,20.,30.,40.]})
    future=pd.DataFrame({'forecast_load_mw':[25.,35.],'actual_load_mw':[999.,999.],'target':[999.,999.]})
    cutoff,members,routing=load_gate(train,future)
    assert cutoff==32.5
    assert routing.tolist()==[False,True]
    future['target']=-1e9;future['actual_load_mw']=-1e9
    assert load_gate(train,future)[0]==cutoff
    np.testing.assert_array_equal(load_gate(train,future)[2],routing)


def test_expert_masks_keep_full_dst_sequences():
    dates=pd.to_datetime(['2025-03-09']*23+['2025-11-02']*25)
    values=np.arange(48.)[:,None]
    x,valid=panel(values,dates)
    gate,_=panel((values>30).astype(float),dates)
    assert x.shape==(2,25,1)
    assert valid.sum()==48
    assert np.logical_and(valid,gate[:,:,0].astype(bool)).sum()==17
    assert x[1,24,0]==47


def test_saved_expert_routing_does_not_read_evaluation_labels():
    import joblib
    from powerforecast.config import ROOT
    from powerforecast.price_models import predict_bundle
    path=ROOT/'reports/market_regimes_extended/runs/DA_2025_full_split_physical_lightgbm.joblib'
    if not path.exists():pytest.skip('Run the saved experiment first')
    frame=pd.read_parquet(ROOT/'reports/market_regimes_extended/model_inputs.parquet')
    frame=frame.loc[frame.delivery_date.eq(pd.Timestamp('2025-02-01'))].reset_index(drop=True)
    bundle=joblib.load(path);expected=predict_bundle(bundle,frame)
    frame['target']=1e12;frame['da_actual']=-1e12;frame['rt_price_usd_mwh']=1e12
    frame['actual_load_mw']=1e12;frame['actual_solar_mw']=1e12;frame['storage_charging_mw']=1e12
    np.testing.assert_array_equal(expected,predict_bundle(bundle,frame))


def test_buffer_additions_do_not_reintroduce_exact_linear_redundancy():
    from powerforecast.config import ROOT
    from sklearn.preprocessing import StandardScaler
    p=ROOT/'reports/market_regimes_extended/model_inputs.parquet'
    if not p.exists():pytest.skip('Collect publication-admitted capacity first')
    frame=pd.read_parquet(p);frame=frame.loc[frame.year.eq(2024)].reset_index(drop=True)
    x=design(frame,'DA',buffer=True)
    matrix=np.column_stack([np.ones(len(x)),StandardScaler().fit_transform(x)])
    assert np.linalg.matrix_rank(matrix)==matrix.shape[1]


def test_sara_uses_expected_capacity_and_month_specific_outages(tmp_path):
    from powerforecast.capacity_buffer import parse_sara
    capacity=pd.DataFrame([
        ['Thermal Resources, Installed Spring-rated Capacity',90000,60000],
        ['Hydroelectric, Peak Average Capacity Contribution',1000,400],
        ['Switchable Capacity Total',4000,3000],
        ['Less Switchable Capacity Unavailable to ERCOT',-1000,-500],
        ['Available Mothballed Capacity',200,100],
        ['Capacity from Private Use Networks',10000,2000],
        ['Operational Co-located Resources with Large Flexible Loads (LFLs)',2000,1000],
        ['Planned Thermal Resources with Signed IA, Air Permits and Adequate Water Supplies',500,300],
        ['Storage, Peak Average Capacity Contribution',1e9,1e9],
        ['Solar Utility-Scale, Peak Average Capacity Contribution',1e9,1e9],
        ['Non-Synchronous Ties, Capacity Contribution',1e9,1e9]])
    outages=pd.DataFrame([['Typical Planned Outages, Thermal',5000],
        ['Typical Unplanned Outages, Thermal',10000],
        ['Typical Planned Outages, Thermal',2000],['Typical Unplanned Outages, Thermal',10000]])
    path=tmp_path/'SARA_Spring2023.xlsx'
    with pd.ExcelWriter(path) as book:
        capacity.to_excel(book,sheet_name='Forecasted Capacity',index=False,header=False)
        outages.to_excel(book,sheet_name='Base & Moderate Risk Scenarios',index=False,header=False)
    rows=parse_sara(path,'2023-03-08','2023-03-09T00:00Z')
    assert [r['report_month'].month for r in rows]==[3,4,5]
    assert rows[0]['dispatchable_capacity_mw']==51300
    assert rows[-1]['dispatchable_capacity_mw']==54300
    assert rows[0]['available_at_utc']==pd.Timestamp('2023-03-10T06:00Z')


def test_sara_season_does_not_fill_uncovered_months_or_prepublication_hours(tmp_path):
    from powerforecast.capacity_buffer import LEDGER
    if not LEDGER.exists():pytest.skip('Collect planning reports first')
    reports=pd.read_parquet(LEDGER)
    sara=reports.loc[reports.report_family.eq('SARA')]
    assert set(sara.report_month.dt.month)==set(range(3,12))
    f=sample();f['delivery_date']=pd.Timestamp('2023-04-01')
    f['issue_at_utc']=pd.Timestamp('2023-03-01T15:00Z')
    assert attach_capacity(f,sara).supply_buffer_gw.isna().all()
    f['issue_at_utc']=pd.Timestamp('2023-03-31T14:00Z')
    assert attach_capacity(f,sara).supply_buffer_gw.notna().all()
    f['delivery_date']=pd.Timestamp('2023-12-01')
    assert attach_capacity(f,sara).supply_buffer_gw.isna().all()
