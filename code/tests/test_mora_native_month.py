import pandas as pd
import pytest
from powerforecast.capacity_buffer import parse_workbook


def test_mora_native_excel_month_retains_real_publication_requirement(tmp_path):
    p=tmp_path/'MORA_December2026.xlsx'
    with pd.ExcelWriter(p) as w:
        pd.DataFrame([['Reporting Month:',pd.Timestamp('2026-12-01T08:00')]]).to_excel(w,sheet_name='Cover',header=False,index=False)
        pd.DataFrame([['Thermal, excluding RMR',73000.],['Hydro',400.],['Expected Thermal Outages',12000.]]).to_excel(w,sheet_name='Monthly Outlook',header=False,index=False)
    with pytest.raises(ValueError,match='publication'):parse_workbook(p)
    r=parse_workbook(p,index_date='2026-10-02')
    assert r['report_month']==pd.Timestamp('2026-12-01')
    assert r['report_date']==pd.Timestamp('2026-10-02') and r['dispatchable_capacity_mw']==61400.
