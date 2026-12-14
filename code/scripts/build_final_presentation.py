"""Create the expanded offline HTML and a matching vector PDF.

Reads corrected saved evidence only. Does not refit, trade, publish or push.
Install the optional presentations dependencies to rebuild PDF output.
"""
from pathlib import Path
import sys
import html,json,math,textwrap,hashlib,shutil
import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

B=Path(__file__).resolve().parents[2]
R=B/'output/trading_physical_history'
DEST=B/'presentations/final';DEST.mkdir(exist_ok=True)
BUILD=B/'output/final_presentation';BUILD.mkdir(exist_ok=True)
W,H=1600,900
NAVY='#132e40';INK='#233d4c';MUTED='#607582';LIGHT='#edf2f5';GRID='#d9e2e8'
BLUE='#226d9f';GREEN='#16806c';PURPLE='#9c5c83';RED='#b45147';WHITE='#ffffff'
if Path('/System/Library/Fonts/Supplemental/Arial.ttf').exists():
    pdfmetrics.registerFont(TTFont('Arial','/System/Library/Fonts/Supplemental/Arial.ttf'))
    pdfmetrics.registerFont(TTFont('ArialBold','/System/Library/Fonts/Supplemental/Arial Bold.ttf'))
else:
    pdfmetrics.registerFont(pdfmetrics.Font('Arial','Helvetica','WinAnsiEncoding'))
    pdfmetrics.registerFont(pdfmetrics.Font('ArialBold','Helvetica-Bold','WinAnsiEncoding'))
PDF=canvas.Canvas(str(DEST/'FINAL_PRESENTATION.pdf'),pagesize=(W,H))
PDF.setTitle('ERCOT Power Forecasting: Final Project Review')
PDF.setAuthor('Industry project research')
PAGES=[]


def rgb(color):return tuple(int(color[i:i+2],16)/255 for i in [1,3,5])


class Slide:
    def __init__(self,title,kicker='',subtitle='',dark=False):
        self.number=len(PAGES)+1;self.title=title;self.svg=[];self.notes=[];self.sources=[]
        self.dark=dark;self.bounds=[];self.rect(0,0,W,H,NAVY if dark else WHITE)
        if self.number>1:
            self.text(72,42,kicker.upper(),18,GREEN if not dark else '#8dd3c0',bold=True)
            self.text(72,88,title,43,WHITE if dark else NAVY,bold=True,width=1450)
            if subtitle:self.text(72,151,subtitle,25,'#c4d5df' if dark else MUTED,width=1450)

    def rect(self,x,y,w,h,fill,stroke=None):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"'+(f' stroke="{stroke}"' if stroke else '')+'/>')
        PDF.setFillColorRGB(*rgb(fill));PDF.setStrokeColorRGB(*rgb(stroke or fill));PDF.rect(x,H-y-h,w,h,fill=1,stroke=int(stroke is not None))

    def line(self,x1,y1,x2,y2,color=GRID,width=1,dash=False):
        self.svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"'+(' stroke-dasharray="9 6"' if dash else '')+'/>')
        PDF.setStrokeColorRGB(*rgb(color));PDF.setLineWidth(width);PDF.setDash([9,6] if dash else []);PDF.line(x1,H-y1,x2,H-y2);PDF.setDash([])

    def path(self,points,color=BLUE,width=3,dash=False):
        if not points:return
        self.svg.append('<polyline points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in points)+f'" fill="none" stroke="{color}" stroke-width="{width}"'+(' stroke-dasharray="9 6"' if dash else '')+'/>')
        p=PDF.beginPath();p.moveTo(points[0][0],H-points[0][1])
        for x,y in points[1:]:p.lineTo(x,H-y)
        PDF.setStrokeColorRGB(*rgb(color));PDF.setLineWidth(width);PDF.setDash([9,6] if dash else []);PDF.drawPath(p);PDF.setDash([])

    def text(self,x,y,value,size=26,color=INK,bold=False,width=None,leading=1.28,align='left'):
        font='ArialBold' if bold else 'Arial';lines=[]
        for para in str(value).split('\n'):
            current=''
            for word in para.split(' '):
                candidate=(current+' '+word).strip()
                if width and current and pdfmetrics.stringWidth(candidate,font,size)>width:lines.append(current);current=word
                else:current=candidate
            lines.append(current)
        for i,line in enumerate(lines):
            yy=y+i*size*leading;ww=pdfmetrics.stringWidth(line,font,size)
            xx=x-ww if align=='right' else x-ww/2 if align=='center' else x
            self.bounds.append((xx,yy,ww,size*1.12,line))
            self.svg.append(f'<text x="{xx:.2f}" y="{yy+size*.82:.2f}" font-size="{size}" font-family="Arial, sans-serif" fill="{color}" font-weight="{700 if bold else 400}">{html.escape(line)}</text>')
            PDF.setFont(font,size);PDF.setFillColorRGB(*rgb(color));PDF.drawString(xx,H-yy-size*.82,line)
        return y+len(lines)*size*leading

    def para(self,x,y,head,body,width=600,size=26):
        bottom=self.text(x,y,head,28,WHITE if self.dark else NAVY,bold=True,width=width)
        return self.text(x,bottom+12,body,size,'#c4d5df' if self.dark else INK,width=width)+24

    def finish(self,source):
        color='#a7bfcd' if self.dark else MUTED
        self.text(72,842,source,16,color,width=1370,leading=1.18)
        if self.number>1:self.text(1528,850,str(self.number),19,color,align='right')
        svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(self.title,quote=True)}">'+''.join(self.svg)+'</svg>'
        (BUILD/f'slide-{self.number:02d}.svg').write_text(svg)
        bad=[b for b in self.bounds if b[0]<0 or b[1]<0 or b[0]+b[2]>W+1 or b[1]+b[3]>H+1]
        if bad:raise ValueError(f'Out of bounds slide {self.number}: {bad}')
        PAGES.append(dict(title=self.title,svg=svg,notes=self.notes,sources=self.sources))
        PDF.showPage()


def legend(s,x,y,items,size=20,gap=270):
    for i,(label,color,dash) in enumerate(items):
        xx=x+i*gap;s.line(xx,y+10,xx+33,y+10,color,3,dash);s.text(xx+43,y,label,size,MUTED)


def chart(s,x,y,w,h,series,xticks,xlabel,ylabel,ylim=None,yticks=None,verticals=()):
    left=90;bottom=66;top=20;right=15
    vals=[v for _,_,vs,_ in series for _,v in vs if np.isfinite(v)]
    lo,hi=ylim if ylim else (min(0,min(vals)),max(vals))
    if hi<=lo:hi=lo+1
    if ylim is None:hi+=(hi-lo)*.08
    xs=[a for _,_,vs,_ in series for a,_ in vs];xmin,xmax=min(xs),max(xs)
    X=lambda t:x+left+(t-xmin)/(xmax-xmin)*(w-left-right)
    Y=lambda v:y+top+(hi-v)/(hi-lo)*(h-top-bottom)
    for v in (yticks if yticks is not None else np.linspace(lo,hi,5)):
        yy=Y(v);s.line(x+left,yy,x+w-right,yy,GRID,1)
        label=f'{v/1000:g}k' if max(abs(lo),abs(hi))>=10000 else f'{v:,.0f}'
        s.text(x+left-15,yy-10,label,19,MUTED,align='right')
    for v in verticals:s.line(X(v),y+top,X(v),y+h-bottom,GRID,1,True)
    for t,label in xticks:
        xx=X(t);s.text(xx,y+h-bottom+17,label,19,MUTED,align='center')
    s.text(x+left,y-20,ylabel,20,MUTED)
    s.text(x+w/2,y+h-17,xlabel,20,MUTED,align='center')
    for _,color,values,dash in series:s.path([(X(a),Y(v)) for a,v in values if np.isfinite(v)],color,3,dash)


def main():
    assert json.loads((R/'shared_account_correction.json').read_text())['status']=='corrected'
    assert json.loads((R/'verification.json').read_text())['status']=='passed'
    ranks=pd.read_csv(R/'sharpe_rankings_2013_onward.csv');metrics=pd.read_csv(R/'strategy_metrics.csv')
    accuracy=pd.read_csv(R/'forecast_metrics.csv')
    best=ranks.iloc[0];assert best.model=='lightgbm' and best.group=='physical_history_weather_2021' and best.window=='rolling_3y'
    baseline=ranks.loc[ranks.window.eq('rolling_3y')&ranks['style'].eq('hourly')&ranks.model.eq('median_weekday4')].iloc[0]
    recent_median=ranks.loc[ranks.window.eq('expanding')&ranks['style'].eq('daily_average')&ranks.model.eq('recent_hour_median')].iloc[0]
    native_m=accuracy.loc[accuracy.year.ge(2013)&accuracy.model.eq('recent_hour_median')&accuracy.window.eq('expanding')]
    long_mae=float(np.average(native_m.daily_peak_mae,weights=native_m.hours))
    (DEST/'strategy_rankings.csv').write_bytes((R/'sharpe_rankings_2013_onward.csv').read_bytes())
    (DEST/'all_yearly_trading_results.csv').write_bytes((R/'strategy_metrics.csv').read_bytes())
    (DEST/'all_forecast_results.csv').write_bytes((R/'forecast_metrics.csv').read_bytes())

    s=Slide('Forecasting ERCOT power prices',dark=True)
    s.text(80,90,'FINAL INDUSTRY PROJECT REVIEW',21,'#8dd3c0',bold=True)
    s.text(80,255,'Forecasting ERCOT\npower prices',76,WHITE,bold=True,width=1400,leading=1.15)
    s.text(84,474,'Forecast accuracy and trading value',35,'#c4d5df',width=1300)
    s.line(84,605,225,605,GREEN,5)
    s.text(84,654,'Final presentation, December 7, 2026',25,WHITE)
    s.text(84,704,'Historical data through December 3, 2026',21,'#a7bfcd')
    s.notes=['Open with the distinction between forecasting the settlement price and making profitable orders. The project began with load and price forecasting and progressed to trading tests.',
             'Use the corrected December 6 replay throughout. We retain the intended shared-account risk controls.',
             'This deck summarizes the main results. The companion paper and native CSVs preserve the earlier pilots, horizons and model variants.']
    s.sources=['Corrected native strategy/forecast results in output/trading_physical_history. Full paper: code/reports/final_project/FINAL_PROJECT_REPORT.html.']
    s.finish('Research review. Historical simulations and settlement estimates. No claim of live futures execution.')

    s=Slide('One market, two forecast targets','Research question','ERCOT runs the Texas grid. DA = day-ahead auction. RT = real-time settlement.')
    s.para(72,235,'1. Electricity demand','Forecast hourly system demand in MW. Use predicted demand with wind and solar forecasts to estimate net load.',670)
    s.para(72,465,'2. Wholesale power prices','Forecast North Hub RT prices and RT-minus-DA spreads in $/MWh. Compare hourly prices and the daily peak average.',670)
    s.rect(850,235,678,458,LIGHT)
    s.text(884,265,'Two uses for those forecasts',28,NAVY,bold=True,width=600)
    s.text(884,328,'Next-15-minute RT price',27,NAVY,bold=True)
    s.text(884,376,'Use the latest eligible settlement and system/grid signals to forecast the next quarter-hour price.',25,INK,width=595)
    s.text(884,509,'DA/RT auction strategy',27,NAVY,bold=True)
    s.text(884,557,'Submit tomorrow’s hourly buy or sell limits before the auction. Later DA and RT prices determine cashflows.',25,INK,width=595)
    s.text(72,742,'Net load = forecast demand − forecast wind − forecast solar',29,NAVY,bold=True)
    s.notes=['MW is the rate of electricity use or output. MWh is energy over time. One MW for one hour is one MWh.',
             'DA means day-ahead auction price. RT means real-time settlement price. Tomorrow’s DA clearing price is unknown at the prior-day 09:00 decision.',
             'ICE ERA refers to peak hours ending 07–22 Central, 16 MWh per mini contract. We can calculate its settlement reference, but have no matching executable futures quote history.',
             'Earlier work also forecasts the next 15-minute RT price. That target differs from refreshing the final daily settlement estimate.']
    s.sources=['https://www.ice.com/products/71544051/ERCOT-North-345KV-Hub-Real-Time-Peak-Daily-Mini-Fixed-Price-Future','https://www.ercot.com/content/cdr/html/real_time_spp.html']
    s.finish('Sources: ERCOT North Hub DA/RT settlement prices and ICE ERA specifications. Settlement estimation and auction trading are separate experiments.')

    s=Slide('Physical inputs expand only when history exists','Data and inputs','All price models share a matched calendar and historical-price foundation')
    rows=[('Prices and calendar','Eligible RT/DA lags, recent medians, hour, weekday and seasonal waves.'),
          ('Add physical forecasts','Our own forecasts of demand, wind and solar. Seasonal models use older physical labels.'),
          ('Add physical history','Measured load across eight regions and generation by fuel. Conservative 49-day lag.'),
          ('Add available weather','Original temperature, wind and cloud forecasts. Weather-driven MW corrections and planning buffers where recorded.')]
    for i,(head,body) in enumerate(rows):
        y=225+i*117;s.text(72,y,f'{i+1:02d}',29,GREEN,bold=True);s.text(150,y,head,28,NAVY,bold=True)
        s.text(150,y+43,body,25,INK,width=1350)
    s.line(72,717,1528,717,GRID)
    s.text(72,741,'Price history: Dec 2010 onward. Physical warmup: 2007 onward.',23,MUTED)
    s.text(72,779,'Weather archives start in 2021. Richer price tests start in 2023. Older NWS forecast samples now verified.',23,MUTED,width=1460)
    s.notes=['Comparable nodal prices begin December 1, 2010. January–November 2010 are not spliced from the zonal market.',
             'Physical labels use a declared 45-day availability assumption and 49-day lag inputs. Current annual archives can contain revisions, so original receipt values are not fully certified.',
             'Raw HRRR weather begins 2021. Own annual weather corrections to physical forecasts begin 2022. The richer price variant becomes trainable for the 2023 test; its 2011–2022 predictions explicitly alias physical history.',
             'The later temperature features represent selected major cities, not complete statewide coverage. Wind/cloud inputs use representative sites.',
             'Our physical forecasts are not a recovered full history of ERCOT MW forecast vintages. A separate 13-day direct ERCOT substitution is a short diagnostic.',
             'IEM has original NWS GFS MOS forecasts from 2003. Verified 2005/2010/2019 samples and eight 2019 Texas station samples are saved, but not yet backfilled and retrained.',
             'Battery/outage/news studies have separate coverage limitations. The main long-history model does not include live storage state of charge, current forced outages or a certified news panel.']
    s.sources=['https://www.ercot.com/gridinfo/load/load_hist','https://www.ercot.com/gridinfo/generation','https://mesonet.agron.iastate.edu/mos/','output/trading_physical_history/data_contract.json and recent_rich_features.json']
    s.finish('Sources: ERCOT load/fuel archives, archived HRRR forecasts and saved timing audits. Older richer-input results reuse the simpler model.')

    s=Slide('Simple mathematical models remain serious challengers','Models and interpretation','The project tested linear, stochastic, tree and neural approaches')
    groups=[('Benchmarks and econometrics','Seasonal naive and three median controls. OLS and Fourier seasonality. Ridge and elastic net shrink unstable coefficients. AR/ARMA use past prices and errors.'),
            ('Trees and neural networks','Random Forest averages decision trees. LightGBM/XGBoost add trees that correct earlier errors. ANN learns nonlinear features. RNN/LSTM learn sequence patterns.'),
            ('Additional research studies','Mean reversion, jumps, GARCH and regime diagnostics. Quantiles, two-part price models, blends and revision rules. Volatility and jump-based position sizing.')]
    for i,(head,body) in enumerate(groups):s.para(72+i*498,230,head,body,455,24)
    s.rect(72,550,1456,174,LIGHT)
    s.text(100,572,'Mathematical structure',25,NAVY,bold=True)
    s.text(100,620,'OLS: price = c + seasonal terms + b1 × forecast load + b2 × forecast wind + ...',24,INK)
    s.text(100,666,'ARMA(1,1): P(t) = c + phi × P(t−1) + theta × error(t−1) + error(t)',24,INK)
    s.text(72,743,'Interpretation: regression coefficients and earlier sampled, grouped SHAP contributions for tree/LSTM forecasts.',21,INK,width=1460)
    s.text(72,786,'Long-history suite: 9 fitted types, 6 controls, 2 fixed combinations, 4 input groups and 2 training windows',20,MUTED,width=1460)
    s.notes=['Nine fitted types: OLS, ridge, elastic net, Random Forest, LightGBM, XGBoost, ANN, RNN and LSTM.',
             'Six controls: recent same-hour median, recent weekday/hour median, full-history weekday/hour median, Fourier OLS, AR(1), ARMA(1,1). Mean and median combinations average the nine native forecasts.',
             'The grid has 128 annual input/window configurations, including 24 early rich-input aliases. It creates 100 model/input/window alternatives, each under two trading policies. These counts are not independent statistical trials.',
             'AR/ARMA in the long-history suite model daily peak means. At prior-day 09:00, the last completed peak is D−2, so state forecasting takes two transitions.',
             'Neural long-history fits use a delivery-day covariate sequence with past-price lag features, 400 steps and one seed. They are finite-budget references, not extensively tuned architectures.',
             'OLS offers coefficients. Earlier grouped Shapley studies explain sampled hourly forecasts and LSTM profiles, but are not causal analyses or newly fitted global SHAP explanations of the winning trading model.',
             'Earlier diagnostic or short-horizon models do not all share the long-history cohort. GAM, canonical LEAR, Transformers and news embeddings remain roadmap items unless a scored artifact establishes otherwise.']
    s.sources=['Fiorenzani (2006), Quantitative Methods for Electricity Trading and Risk Management.','code/reports/final_project/FINAL_PROJECT_REPORT.md, sections 5–9 and 27.','https://doi.org/10.1016/j.apenergy.2021.116983']
    s.finish('Sources: saved model registry and retained artifacts. Diagnostic and early pilot studies have separate horizons. SHAP contributions describe associations.')

    s=Slide('Every forecast must use information known at its cutoff','Evaluation design','Train on the past, select trading rules on a later year, then replay the following year')
    y=245
    for x,w,label,dates,color in [(72,660,'Train','2022–2024',BLUE),(760,350,'Validate','2025',GREEN),(1138,390,'Test','2026 through Dec 3',PURPLE)]:
        s.rect(x,y,w,125,color);s.text(x+24,y+20,label,25,WHITE,bold=True);s.text(x+24,y+65,dates,29,WHITE,bold=True,width=w-40)
    s.text(72,402,'Example: rolling three-year model for 2026',28,NAVY,bold=True)
    s.para(72,473,'Two historical windows','Expanding keeps all eligible training history. Rolling retains three training years before validation.',660,25)
    s.para(850,473,'One prior-morning decision','At 09:00 Central, freeze tomorrow’s features and orders. Admit later information only in the separate intraday experiment.',660,25)
    s.text(72,684,'Annual tests: 2011–2026. Main robustness comparison: 2013 onward.',27,NAVY,bold=True)
    s.text(72,736,'Keep forecast MAE separate from trading PnL. Keep explored history separate from a genuinely untouched future test.',25,INK,width=1450)
    s.notes=['The actual fold boundaries purge labels that are not ready by the next first decision. For 2026, training ends December 30, 2024 and validation ends December 30, 2025.',
             'December 2010 initializes the comparable price history. 2011/12 have limited initial training and are provisional. Main results use 2013–December 3, 2026: 5,084 scored days.',
             'The 2026 sample has 337 days. One incomplete 2013 operating day is excluded. No random train/test shuffling is used.',
             'Tomorrow’s realized load, weather and RT/DA prices cannot be predictors at the previous-morning cutoff. Forecast weather is acceptable if already issued and available.',
             'We already explored these historical years and selected versions after inspecting outcomes. This is out-of-training replay, not an untouched final OOS period.']
    s.sources=['output/trading_physical_history/model_grid_design.json, model_run_status.csv and verification.json.']
    s.finish('Source: saved annual folds and label-readiness checks. Publication delays and archival revisions remain declared assumptions.')

    s=Slide('Next-15-minute RT price: compare the actual forecasts','Short-horizon model results','Fixed Jan–Jun 2026 training, matched Jul–Nov test. 13,155 quarters for every model')
    rt=pd.read_csv(B/'output/rt15_basis_model_comparison/metrics.csv');rt=rt.loc[rt.phase.eq('all')]
    labels={'older_settlement':'Older settlement','ar_1_price':'AR(1)','arma_1_1_price':'ARMA(1,1)','system_plus_arma_basis':'System + ARMA basis','direct_lightgbm':'Direct LightGBM','ann_direct':'ANN','rnn_direct':'RNN','lstm_direct':'Direct LSTM','two_part_lightgbm':'Two-part LightGBM','two_part_lstm':'Two-part LSTM'}
    s.text(72,220,'Model',24,NAVY,bold=True);s.text(690,220,'1-minute delay',23,NAVY,bold=True,align='right');s.text(930,220,'5-minute delay',23,NAVY,bold=True,align='right')
    for i,(model,label) in enumerate(labels.items()):
        y=270+i*44;c=BLUE if 'lightgbm' in model else PURPLE if 'lstm' in model else INK
        s.text(72,y,label,24,c,bold=model.startswith('two_part'))
        for lag,x in [(1,690),(5,930)]:
            value=float(rt.loc[rt.model.eq(model)&rt.lag_assumption_minutes.eq(lag),'mae'].iloc[0]);s.text(x,y,f'${value:.2f}',25,c,bold=model.startswith('two_part'),align='right')
        s.line(72,y+34,930,y+34,GRID)
    s.para(1050,222,'What the models predict','The next 15-minute North Hub RT settlement price in $/MWh.',465,24)
    s.para(1050,388,'Two-part model','Predict the system component and North Hub premium/discount separately, then add them.',465,24)
    s.para(1050,577,'Available inputs','Older settlements, eligible SCED/system updates, grid signals, cleared DA and calendar. Inputs differ by model.',465,23)
    s.text(72,755,'HTML controls include the earlier 2015 and 2025 studies, event phases and the full historical hourly MAE grid.',23,NAVY,bold=True,width=1450)
    s.notes=['This replaces the daily contract valuation experiment. The target is a future quarter-hour price, not the daily average.',
             '2026 tree/neural training uses 17,199 matched Jan–Jun quarters and eight consecutive issue snapshots. All models score 13,155 Jul–Nov quarters.',
             'One/five-minute dispatch delays and two-quarter settlement delay are declared archive assumptions. Original publication timestamps are not certified over the whole sample.',
             'The interactive table includes fixed 2014-to-2015 and 2023/24-to-2025 studies. Their locations, inputs and sample coverage differ. Compare only within a selected study.',
             'Only the historical hourly grid has completed rolling/expanding annual fits. Do not describe the fixed 15-minute studies as rolling or expanding.',
             'The 2014–15 study does not reproduce the original paper node and exact evaluation rows, so it does not establish a replication of $1.03/MWh.',
             'The small LSTM/tree difference has a paired day-block confidence interval spanning zero. Reversal errors remain large.']
    s.sources=['output/rt15_basis_model_comparison/README.md and metrics.csv','output/rt15_historical_model_families/README.md and delay_1min/metrics.csv','output/rt15_paper_exogenous/metrics.csv']
    s.finish('MAE in $/MWh. Delay refers to assumed dispatch publication. All rows share a cohort within each study. Interactive tables retain cohort and split labels.')

    s=Slide('Trade only after the forecast clears a buffer','Trading rules','The main backtest uses virtual DA/RT auction orders with a maximum request of 1 MW per hour')
    s.para(72,225,'Hourly direction and limits','Predict the block RT-minus-DA spread. Select buy, sell or no trade. Set each hourly limit from its RT forecast and a validation-selected buffer.',690,25)
    s.para(72,466,'Daily-average quote strategy','Center buy/sell quotes on one predicted daily RT average. Individual hourly DA prices determine which quotes fill.',690,25)
    s.rect(850,225,678,444,LIGHT)
    s.text(884,255,'Illustrative sell trade, 1 MW for 1 hour',27,NAVY,bold=True,width=595)
    for yy,label,value in [(326,'Forecast RT','$30/MWh'),(383,'Minimum selling price','$31/MWh'),(440,'Later DA auction clearing','$50/MWh'),(497,'Actual RT settlement','$30/MWh')]:
        s.text(884,yy,label,24,INK);s.text(1490,yy,value,25,NAVY,bold=True,align='right')
    s.line(884,555,1490,555,GRID)
    s.text(884,586,'Net profit = $50 − $30 − $1 = $19',28,GREEN,bold=True,width=595)
    s.text(72,723,'A buy reverses the payoff: RT − DA − cost. An unfilled order has no position.',27,NAVY,bold=True,width=1450)
    s.notes=['This example illustrates the mechanics, not an asserted historical trade. The sell limit is decided first. We do not know the $50 auction clearing price at order time.',
             'DA clears later. An offer fills only when the later clearing price exceeds the submitted limit. For a virtual sell, the RT settlement is the offset; it does not require the model to place a new discretionary RT order.',
             'Buy and sell buffers are selected using prior validation data. The hourly policy uses one block direction and varying per-hour limits.',
             'The daily-average strategy still uses independently clearing hourly auction orders. It is not an all-or-none block or an ICE futures transaction.',
             'Account rules: continuous $10m research account, max request 1 MW/hour, integer sizing, 2% daily and 10% pending stress reserve budgets, $9,000 positive stress scenario, assumed 7-day cash delay and 10% settled-cash drawdown stop.',
             'The December 6 correction removed an unintended extra standalone $100k-account stop. We retained the shared account risk rules. Orders are not chosen after seeing fills.']
    s.sources=['code/powerforecast/trading_physical_history.py, trading_daily_quotes.py and trading_quote_account.py.','output/trading_physical_history/shared_account_correction.json.']
    s.finish('Illustrative numbers. Costs are an assumed $1/MWh. Funding, fixed access charges and actual margin are unverified. Futures execution requires a separate quote dataset.')

    s=Slide('LightGBM leads the corrected trading Sharpe comparison','Trading results','2013–December 3, 2026, after assumed $1/MWh costs and including no-trade days')
    picks=[('LightGBM + physical/weather','Rolling, hourly','rolling_3y','physical_history_weather_2021','lightgbm','hourly'),
           ('LightGBM + physical history','Rolling, hourly','rolling_3y','physical_seasonal_history','lightgbm','hourly'),
           ('ARMA(1,1)','Expanding, hourly','expanding','prices_calendar','arma11','hourly'),
           ('Elastic net','Expanding, daily quotes','expanding','prices_calendar','elastic_net','daily_average'),
           ('Recent-hour median','Daily quotes','expanding','prices_calendar','recent_hour_median','daily_average'),
           ('Weekday/hour median','Hourly benchmark','rolling_3y','prices_calendar','median_weekday4','hourly')]
    table_rows=[]
    s.text(72,224,'Strategy version',23,NAVY,bold=True);s.text(690,224,'Profit',23,NAVY,bold=True,align='right');s.text(805,224,'Sharpe',23,NAVY,bold=True,align='right');s.text(985,224,'Drawdown',23,NAVY,bold=True,align='right')
    for i,(name,desc,window,group,model,style) in enumerate(picks):
        q=ranks.loc[ranks.window.eq(window)&ranks.group.eq(group)&ranks.model.eq(model)&ranks['style'].eq(style)].iloc[0];y=277+i*72
        if i==0:s.rect(60,y-10,944,69,LIGHT)
        c=BLUE if model=='lightgbm' else GREEN if 'median' in model else INK
        s.text(72,y,name,25,c,bold=True);s.text(72,y+34,desc,19,MUTED)
        s.text(690,y+10,f'${q.net_pnl/1000:.1f}k',26,c,bold=True,align='right')
        s.text(805,y+10,f'{q.sharpe_active_daily_annualized:.2f}',27,c,bold=True,align='right')
        s.text(985,y+10,f'${q.max_drawdown/1000:.1f}k',24,INK,align='right');table_rows.append(dict(label=name,description=desc,**q.to_dict()))
        s.line(72,y+63,985,y+63,GRID)
    curves=[]
    for w,g,m,label,color in [('rolling_3y','physical_history_weather_2021','lightgbm','LightGBM',BLUE),('rolling_3y','prices_calendar','median_weekday4','Median',GREEN)]:
        d=pd.read_csv(R/f'ledgers/{w}/{g}/{m}/hourly_daily.csv',parse_dates=['delivery_date']);d=d.loc[d.delivery_date.dt.year.ge(2013)]
        tx=(d.delivery_date-pd.Timestamp('2013-01-01')).dt.total_seconds()/86400/365.25+2013
        curves.append((label,color,list(zip(tx,d.net_pnl.cumsum())),False))
    legend(s,1050,225,[('LightGBM',BLUE,False)],gap=200);legend(s,1050,264,[('Hourly median',GREEN,False)],gap=200)
    chart(s,1025,350,503,365,curves,[(2013,'2013'),(2019,'2019'),(2026,'2026')],'Delivery year','Cumulative profit ($)',ylim=(-5000,250000),yticks=[0,50000,100000,150000,200000,250000])
    s.text(72,759,f'Leader: {best.sharpe_active_daily_annualized:.2f} conventional Sharpe, {best.sharpe_hac7_annualized:.2f} after a 7-day dependence adjustment.',25,NAVY,bold=True,width=1460)
    s.notes=['Ranks are retrospective across the 100 model/input/window alternatives and two policies. This table selects informative leading versions and the median references, not a portfolio.',
             'Sharpe uses daily settlement PnL divided by fixed initial capital, a zero cash benchmark and 365-day annualization. Idle days remain. The dependence adjustment allows correlation across nearby days; it does not adjust for choosing the best of many variants.',
             f'The leading path earned ${best.net_pnl:,.2f}, worst day ${best.worst_day:,.2f}, max drawdown ${best.max_drawdown:,.2f}. It filled {best.filled_mwh:,.0f} MWh. The request cap is 1 MW/hour.',
             'The $10m account is research backing, not a demonstrated minimum capital requirement. $217,285 is 2.17% of that initial backing in total over the displayed 2013–2026 span, before funding and fixed access costs. Scaling economics are unproven.',
             'The cumulative chart starts its displayed PnL at 2013, but account sizing follows the continuous path initialized in 2011. No new capital is injected at 2013.',
             'Both daily-quote and hourly rules operate in the DA auction. Their threshold/limit choices and filled exposure differ, so their returns are not exposure-matched.',
             'The old 0.81 leader and all-hourly-2019-loss statement are superseded by the corrected single-account replay. Forecast scores did not change.']
    s.sources=['output/trading_physical_history/sharpe_rankings_2013_onward.csv and full daily ledgers.','output/trading_physical_history/shared_account_correction.json.']
    s.finish('Source: corrected account replay. $10m backing, 1 MW/hour cap. Funding, access fees and minimum required capital remain unverified.')

    s=Slide('A few scarcity hours can dominate an entire year','Event study: August 2019','High demand, reduced wind and generator outages left very little spare supply')
    orders=pd.read_parquet(R/'ledgers/rolling_3y/physical_history_weather_2021/lightgbm/hourly_orders.parquet')
    day=orders.loc[orders.delivery_date.eq('2019-08-13')].sort_values('hour_ending')
    legend(s,72,225,[('Forecast RT',BLUE,False),('DA clearing',MUTED,False),('Realized RT',RED,False)],gap=255)
    chart(s,58,323,975,385,[('Forecast RT',BLUE,list(zip(day.hour_ending,day.predicted_rt)),False),('DA clearing',MUTED,list(zip(day.hour_ending,day.da_actual)),False),('Realized RT',RED,list(zip(day.hour_ending,day.rt_price_usd_mwh)),False)],[(7,'07'),(10,'10'),(13,'13'),(16,'16'),(19,'19'),(22,'22')],'Hour ending, Central Time','August 13 price ($/MWh)',ylim=(0,10000))
    daily=pd.read_csv(R/'ledgers/rolling_3y/physical_history_weather_2021/lightgbm/hourly_daily.csv',parse_dates=['delivery_date']);daily=daily.loc[daily.delivery_date.dt.year.eq(2019)]
    event=daily.delivery_date.isin(pd.to_datetime(['2019-08-12','2019-08-13']))
    for y,label,v,color in [(237,'August 12–13',daily.loc[event,'net_pnl'].sum(),RED),(355,'Other 2019 days',daily.loc[~event,'net_pnl'].sum(),GREEN),(473,'Corrected 2019 net',daily.net_pnl.sum(),NAVY)]:
        s.text(1100,y,label,25,MUTED);s.text(1100,y+43,('−' if v<0 else '+')+f'${abs(v)/1000:.1f}k',38,color,bold=True)
    s.text(1100,632,'Same model, different rule:',24,NAVY,bold=True,width=420)
    s.text(1100,677,'Daily-average quotes earned +$25.5k in 2019.',25,INK,width=420)
    s.text(72,755,'The 2019 model had no weather forecasts. At HE17 its seasonal load estimate was 59.5 GW versus 74.3 GW actual.',24,NAVY,bold=True,width=1456)
    s.notes=['At prior-day 09:00 on August 12, the hourly RT forecast for August 13 HE17 was $156.99/MWh and the sell limit $157.99. Later DA cleared $2,717.23, then RT averaged $8,829.05: a $6,112.82 net loss for 1 MW in that hour.',
             'ERCOT’s summer review and the FERC demand-response assessment describe high demand, reduced wind and thermal outages behind August 13/15 reserve shortages. Official notices explain the event, but do not prove a counterfactual model fix.',
             'The August 13 afternoon notice was unavailable for August 14 orders decided August 13 morning. It could support later decisions only after verified first-publication time.',
             'This rich-input model aliases physical history in 2019 because forecast-weather training is unavailable. Our seasonal load estimate for August 13 HE17 was 59,537.58 MW, actual 74,293.07 MW.',
             'The daily-average rule also lost on August 12/13. It earned more elsewhere, with different limits and fills. Averaging does not itself protect against scarcity.',
             'After removing the duplicate standalone stop, 73/100 hourly versions and 72/100 daily-average versions profited in 2019. The intended shared-account stop remains.',
             'Temperature alone is insufficient. The missing historical operational information includes current usable reserves, forced outages and renewable forecast shortfalls. It must be available before the relevant decision.']
    s.sources=['https://www.ercot.com/files/docs/2019/10/28/Review_of_ERCOT_Summer_2019_-_PUC_Workshop_-_FINAL_10-8-19.pdf','https://ferc.gov/sites/default/files/2020-04/DR-AM-Report2019_2.pdf','https://www.oncor.com/content/oncorwww/wire/en/home/newsroom/update-5pm-08-13-19--ercot-returns-to-normal-grid-conditions.html','output/trading_2019_event_review/event_audit.json and original order ledgers.']
    s.finish('Sources: ERCOT/FERC event reports and corrected LightGBM ledger. Weather-informed price tests start in 2023. The 2019 path uses the simpler physical-history version.')

    from final_rl_slides import add_flowchart,add_slides
    add_flowchart(Slide)
    add_slides(Slide,PDF,chart,legend,DEST,B)

    s=Slide('Next steps: strengthen the evidence and write the paper','Future work','Retain the strongest trading baseline and test frozen versions on new market data',dark=True)
    y=s.para(72,240,'Keep two reference models','Keep the median as a forecast and trading benchmark. Retain rolling physical/weather LightGBM as the leading auction strategy candidate.',670,27)
    s.para(72,y+33,'Explain why the objectives differ','Small average forecast errors and profitable, controlled trade selection are different goals. Scarcity events reveal the difference.',670,27)
    y=s.para(870,240,'Write the empirical research paper','Study whether better price forecasts produce better trades. Document the model search, RL results, event studies and feature timing.',650,26)
    y=s.para(870,y+18,'Strengthen validation','Test more RL seeds and rolling folds under a fixed budget. Add timestamped outages and reserves. Use block uncertainty estimates and a new forward test.',650,26)
    s.text(72,737,'Current choice: physical/weather LightGBM for trading. RL remains a research challenger.',30,WHITE,bold=True,width=1456)
    s.notes=['The defensible paper question is: Do more accurate settlement forecasts produce better ERCOT trading signals? The project provides a reproducible comparison, feature-availability audit and event attribution.',
             'A Sharpe of 0.95 is encouraging, not a publication threshold or proof of significance. Many alternatives and analyst iterations increase selection risk. Dependence-adjusted Sharpe of 0.76 is still not a multiple-testing adjustment.',
             'Bailey and López de Prado’s Deflated Sharpe Ratio motivates accounting for selection bias and non-normality. We have not computed a certified DSR or probability of backtest overfitting for the full research history.',
             'For publishable inference, retain paired forecasts, resample days in blocks, disclose the full search, test sensitivity to costs/availability, and evaluate a frozen strategy in a genuinely new period.',
             'Actual ICE futures PnL requires dated bid/ask, timestamps, sizes, actual fees and margin. ERCOT settlement values alone do not establish executable futures profits.',
             'Older IEM forecasts are a verified data opportunity, not an already completed retraining result. Current archives may contain revisions. Model version changes and coverage differences must remain explicit.',
             'Future paper: forecast accuracy versus trading value in ERCOT. Preserve full search records, compare paired cohorts, disclose selection risk, and freeze a new forward test. Existing pilot paper is a starting draft, not a submitted or certified publication.']
    s.sources=['https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf','https://mesonet.agron.iastate.edu/mos/','code/reports/final_project/FINAL_PROJECT_REPORT.html and model orchestration READMEs.']
    s.finish('Research limitations: explored historical tests, revised archives, assumed costs/availability and unverified funding/access terms. No demonstrated live futures execution.')

    PDF.save()
    assert len(PAGES)>=20
    data={'prepared':'2026-12-07','presentation_date':'2026-12-07','data_through':'2026-12-03',
          'leader':best.to_dict(),'median_hourly':baseline.to_dict(),'median_daily_quotes':recent_median.to_dict(),
          'next_quarter_summary':rt.to_dict(orient='records'),'selected_strategy_rows':table_rows,
          'correction':json.loads((R/'shared_account_correction.json').read_text())}
    (DEST/'presentation_evidence.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    notes=[]
    for i,p in enumerate(PAGES,1):
        notes.append(f'<section><h2>{i}. {html.escape(p["title"])}</h2><ul>'+''.join(f'<li>{html.escape(n)}</li>' for n in p['notes'])+'</ul><h3>Sources</h3><ul>'+''.join(f'<li><a href="{html.escape(u)}">{html.escape(u)}</a></li>' if u.startswith('https://') else f'<li>{html.escape(u)}</li>' for u in p['sources'])+'</ul></section>')
    (DEST/'PRESENTER_NOTES.html').write_text('<!doctype html><meta charset="utf-8"><title>Presenter notes</title><style>body{font:18px/1.6 Arial;max-width:1000px;margin:40px auto;padding:0 24px;color:#233d4c}section{margin-bottom:55px}li{margin:12px 0}a{color:#226d9f}</style><h1>Final presentation: speaker notes</h1><p>Prepared December 7, 2026. Figures use the corrected shared-account replay.</p>'+''.join(notes))
    sections=''.join(f'<section class="slide" id="slide-{i}" aria-label="Slide {i}: {html.escape(p["title"],quote=True)}">{p["svg"]}</section>' for i,p in enumerate(PAGES,1))
    meta=[dict(title=p['title'],notes=p['notes'],sources=p['sources']) for p in PAGES]
    template=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ERCOT Power Forecasting — Final Presentation</title><style>*{box-sizing:border-box}body{margin:0;background:#dde5ea;font-family:Arial,sans-serif;color:#233d4c}header{height:52px;display:flex;align-items:center;gap:12px;padding:0 20px;background:#132e40;color:white;font-size:15px}header strong{margin-right:auto}button,a.button{font:inherit;color:inherit;background:transparent;border:1px solid #819aa8;border-radius:3px;padding:6px 11px;cursor:pointer;text-decoration:none}button:focus-visible{outline:2px solid #8dd3c0}.slide{display:none;max-width:calc((100vh - 60px)*16/9);width:100%;margin:4px auto;background:white}.slide.active{display:block}svg{display:block;width:100%;height:auto}body.read .slide{display:block;max-width:1600px;margin:20px auto}aside{display:none;position:fixed;right:20px;bottom:15px;width:590px;max-height:72vh;overflow:auto;background:white;border:1px solid #819aa8;padding:22px;font-size:17px;line-height:1.5}aside.open{display:block}aside h2{font-size:21px;margin-top:0}aside li{margin:9px 0}aside a{color:#226d9f}body:fullscreen header{height:45px}@media print{@page{size:16in 9in;margin:0}header,aside{display:none!important}body{background:white}.slide,body.read .slide{display:block!important;width:16in;max-width:none;height:9in;margin:0;break-after:page}svg{width:16in;height:9in}}</style></head><body><header><strong>ERCOT Power Forecasting</strong><button id="prev" aria-label="Previous slide">Previous</button><span id="counter">1 / __COUNT__</span><button id="next" aria-label="Next slide">Next</button><button id="mode">Read all</button><button id="notes">Notes</button><button id="full">Full screen</button><a class="button" href="FINAL_PRESENTATION.pdf">PDF</a></header><main>__SLIDES__</main><aside id="speaker" aria-label="Speaker notes"></aside><script>const META=__META__;let current=0,read=false;const $=id=>document.getElementById(id);function esc(t){return String(t).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}function go(n){current=Math.max(0,Math.min(META.length-1,n));document.querySelectorAll('.slide').forEach((s,i)=>s.classList.toggle('active',i===current));$('counter').textContent=(current+1)+' / '+META.length;history.replaceState(null,'','#slide-'+(current+1));const p=META[current];$('speaker').innerHTML='<h2>'+esc(p.title)+'</h2><ul>'+p.notes.map(n=>'<li>'+esc(n)+'</li>').join('')+'</ul><h3>Sources</h3><ul>'+p.sources.map(s=>'<li>'+(s.startsWith('https://')?'<a target="_blank" rel="noopener" href="'+esc(s)+'">'+esc(s)+'</a>':esc(s))+'</li>').join('')+'</ul>';if(read)$('slide-'+(current+1)).scrollIntoView({behavior:'smooth'})}function toggleNotes(){$('speaker').classList.toggle('open')}function toggleMode(){read=!read;document.body.classList.toggle('read',read);$('mode').textContent=read?'Present slides':'Read all';go(current)}$('prev').onclick=()=>go(current-1);$('next').onclick=()=>go(current+1);$('mode').onclick=toggleMode;$('notes').onclick=toggleNotes;$('full').onclick=()=>{if(!document.fullscreenElement)document.documentElement.requestFullscreen();else document.exitFullscreen()};document.addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();go(current+1)}if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();go(current-1)}if(e.key.toLowerCase()==='n')toggleNotes();if(e.key==='Escape')$('speaker').classList.remove('open');if(e.key==='Home')go(0);if(e.key==='End')go(META.length-1)});const match=location.hash.match(/slide-(\d+)/);go(match?+match[1]-1:0);</script></body></html>'''
    (DEST/'FINAL_PRESENTATION.html').write_text(template.replace('__SLIDES__',sections).replace('__COUNT__',str(len(PAGES))).replace('__META__',json.dumps(meta).replace('</','<\\/')))
    manifest=[]
    for p in [DEST/'FINAL_PRESENTATION.html',DEST/'FINAL_PRESENTATION.pdf',DEST/'PRESENTER_NOTES.html',DEST/'presentation_evidence.json',DEST/'strategy_rankings.csv',DEST/'all_yearly_trading_results.csv',DEST/'all_forecast_results.csv']:
        manifest.append(dict(file=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(slides=len(PAGES),html=str(DEST/'FINAL_PRESENTATION.html'),pdf=str(DEST/'FINAL_PRESENTATION.pdf')),indent=2))


if __name__=='__main__':
    main()
    from upgrade_final_interactivity import main as interactive
    interactive()
    from final_rl_interactivity import main as rl_interactive
    rl_interactive()
    from compact_final_presentation import main as compact
    compact()
