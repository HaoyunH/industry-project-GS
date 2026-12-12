import numpy as np
import pandas as pd
from powerforecast.trading_ensemble import FAMILIES, BASES, attach_readiness, fold_membership, consensus_quantities


def sample():
    days=pd.date_range('2024-06-27',periods=8)
    return attach_readiness(pd.DataFrame({
        'delivery_date':days,
        'issue_at_utc':(days-pd.Timedelta(days=1,hours=-9)).tz_localize('America/Chicago').tz_convert('UTC'),
        'delivery_start_utc':days.tz_localize('America/Chicago').tz_convert('UTC'),
    }))


def test_meta_fold_purges_unavailable_labels_and_never_reads_holdout_targets():
    f=sample();f['rt_price_usd_mwh']=1.
    a,b,cutoff=fold_membership(f,'2024-07-01','2024-07-03')
    assert f.loc[a,'labels_available_at_utc'].max()<=cutoff
    assert not (a&b).any()
    assert f.loc[a,'delivery_date'].max()==pd.Timestamp('2024-06-29')
    f.loc[~a,'rt_price_usd_mwh']=1e10
    changed=fold_membership(f,'2024-07-01','2024-07-03')
    np.testing.assert_array_equal(a,changed[0])
    np.testing.assert_array_equal(b,changed[1])


def test_agreement_counts_families_instead_of_correlated_models():
    f=sample()
    for n in BASES:f[n+'_spread']=10.
    for n in FAMILIES['neural']:f[n+'_spread']=-10.
    q,votes=consensus_quantities(f,np.ones(len(f))*5)
    np.testing.assert_array_equal(q,.5)
    np.testing.assert_array_equal(votes,3)
    # One additional family disagrees: no position even though six models agree.
    f['recent_spread']=-10.
    q,votes=consensus_quantities(f,np.ones(len(f))*5)
    np.testing.assert_array_equal(q,0.)
    np.testing.assert_array_equal(votes,2)


def test_consensus_size_uses_forecasts_not_realized_prices():
    f=sample()
    for n in BASES:f[n+'_spread']=-20.
    f['da_actual']=1.;f['rt_price_usd_mwh']=1.
    a,votes=consensus_quantities(f,-np.ones(len(f))*5)
    f['da_actual']=1e9;f['rt_price_usd_mwh']=-1e9
    b,_=consensus_quantities(f,-np.ones(len(f))*5)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(a,1.)
    np.testing.assert_array_equal(votes,4)
