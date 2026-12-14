"""Expanded native SVG/PDF slides for the RL and annual-return research."""
from pathlib import Path
import json,base64,html
import numpy as np,pandas as pd
N='#132e40';I='#233d4c';M='#607582';L='#edf2f5';B='#226d9f';G='#16806c';P='#9c5c83';R='#b45147'
LABELS={'dqn':'DQN','a2c':'A2C','ppo':'PPO','lightgbm_rule':'LightGBM rule','median_rule':'Recent-hour median','always_sell_5':'Always sell, $5 buffer','always_buy_5':'Always buy, $5 buffer','supervised_lightgbm':'LightGBM','supervised_median_weekday4':'Weekday/hour median','supervised_arma11':'ARMA(1,1)','supervised_lstm':'LSTM','supervised_xgboost':'XGBoost','supervised_combined_mean':'Mean model combination'}


def attach_picture(s,pdf,path,x,y,w,h):
    from PIL import Image
    from reportlab.lib.utils import ImageReader
    path=Path(path);iw,ih=Image.open(path).size;scale=min(w/iw,h/ih);ww,hh=iw*scale,ih*scale;x+=(w-ww)/2;y+=(h-hh)/2
    s.svg.append(f'<image x="{x}" y="{y}" width="{ww}" height="{hh}" href="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}"/>')
    pdf.drawImage(ImageReader(str(path)),x,900-y-hh,width=ww,height=hh)


def add_flowchart(Slide):
    s=Slide('From published data to forecasts and trading decisions','Research pipeline','Each arrow preserves the information available at the forecast decision time')
    boxes=[(72,230,440,130,'1. Collect and timestamp','ERCOT prices, physical archives and archived weather forecasts.'),(580,230,440,130,'2. Build eligible inputs','Calendar, price lags, forecast MW, 49-day physical history and weather.'),(1088,230,440,130,'3. Split by time','2026 rolling: train 2022–24, validate 2025, test 2026.')]
    for x,y,w,h,head,body in boxes:s.rect(x,y,w,h,L);s.text(x+18,y+15,head,26,N,bold=True,width=w-36);s.text(x+18,y+58,body,22,I,width=w-36)
    for x in [521,1029]:s.line(x,295,x+46,295,B,3);s.line(x+35,287,x+46,295,B,3);s.line(x+35,303,x+46,295,B,3)
    s.line(1310,370,1310,414,B,3);s.line(1302,403,1310,414,B,3);s.line(1318,403,1310,414,B,3)
    s.rect(72,430,1456,145,L);s.text(94,447,'4. Fit competing models and preserve matched test rows',27,N,bold=True)
    s.text(94,492,'Median controls, OLS/Fourier, ridge/elastic net, AR/ARMA, Random Forest, LightGBM/XGBoost, ANN/RNN/LSTM and blends.',23,I,width=1405)
    s.line(360,584,360,626,B,3);s.line(1190,584,1190,626,B,3)
    for xx in [360,1190]:s.line(xx-8,615,xx,626,B,3);s.line(xx+8,615,xx,626,B,3)
    s.para(72,640,'5A. Forecast evaluation','Measure price and spread MAE. Inspect spikes, reversals and SHAP.',690,24)
    s.para(850,640,'5B. Trading evaluation','Rules or DQN/A2C/PPO choose orders. Replay fills, costs and one shared risk account.',670,24)
    s.notes=['Main historical model: rolling training Y−4 through Y−2 or expanding through Y−2, validation Y−1, test Y. Boundary label readiness is purged.', 'The annual RL extension uses rolling three-year training only. Original pilot trains2021–2023, validates2024 and freezes2025–2026.', 'Fifteen-minute RT studies are separate fixed chronological experiments, not the prior-day auction state. Forecast weather is allowed only under declared publication assumptions.']
    s.sources=['output/trading_physical_history/model_grid_design.json','output/trading_rl_history/protocol.json']
    s.finish('Sources: saved input contracts, annual model folds and RL protocol. Tomorrow’s actual prices, weather and generation stay out of predictors.')


def add_slides(Slide,PDF,chart,legend,DEST,ROOT):
    pilot=ROOT/'output/trading_rl';hist=ROOT/'output/trading_rl_history';m=pd.read_csv(pilot/'metrics.csv');hm=pd.read_csv(hist/'metrics.csv');sm=pd.read_csv(hist/'supervised_metrics.csv');allm=pd.concat([hm,sm],ignore_index=True)
    # Remove duplicate labels with identical underlying rules from ranked views.
    rank=allm[allm.cost.eq(1)&allm.year.eq(0)&~allm.model.isin(['supervised_lightgbm','supervised_recent_hour_median'])].sort_values('sharpe_active_daily_annualized',ascending=False)
    s=Slide('Forecast accuracy and trading profit answer different questions','Actual LightGBM decision','January 24, 2026 at 09:00 Central, deciding orders for January 25. Annual-refit strategy.')
    s.para(72,235,'Inputs available at the decision','For HE19: forecast load 74.7 GW, wind 10.6 GW, solar 5.6 GW and DFW temperature −8.8°C, alongside eligible price history.',690,25)
    s.para(850,235,'Two LightGBM predictions','HE19 RT price: $218.36/MWh. Peak-block RT-minus-DA: −$32.25/MWh. The negative spread selects a DA sell.',670,25)
    s.rect(72,459,1456,195,L)
    s.text(100,482,'Submit minimum sale price: $218.36 + $0 selected buffer + $1 cost = $219.36.',26,N,bold=True,width=1400)
    s.text(100,536,'Later DA clears at $1,148.59. Next-day RT settles at $1,031.33. The order fills.',26,I,width=1400)
    s.text(100,587,'Net for 1 MWh: $1,148.59 − $1,031.33 − $1 = $116.26.',27,G,bold=True,width=1400)
    s.text(72,724,'The RT price forecast misses badly. The trade profits because DA still clears above RT.',27,N,bold=True,width=1456)
    s.notes=['Forecasts: saved2026rollingphysical/weatherLightGBM, trained2022–2024, prior2025validation selects zero sellbuffer. Inputs and forecast are frozen before clearing.', 'For this hour the forecast RT price is218.363602, spread−61.442755. Blockmean spread−32.253672. DA1148.59 and actualRT1031.3325 give116.2575net for 1 MWh.', 'The matched annual strategy earns4719.185over all16filled peak hours that day. This differs from frozenpilotLightGBM that stayedout.', 'This is a selected historical illustration, not an unbiased accuracy or return estimate.']
    s.sources=['output/trading_physical_history/models/c5762f2afe44/2026/rolling_3y/physical_history_weather_2021/predictions.parquet','output/trading_rl_history/lightgbm_rule_daily.csv and supervised_validation_choices.csv']
    s.finish('Actual annual-refit LightGBM example. Tomorrow’s auction price is unknown when the limit is submitted. Assumed $1/MWh cost.')

    s=Slide('RL chooses trades around a LightGBM price forecast','Reinforcement learning','The agent learns which side and buffer to choose. Historical prices determine profit.')
    s.para(72,230,'What is known','Eligible price history, physical forecasts/history, weather and account state. LightGBM supplies the hourly RT price reference.',680,26)
    s.para(850,230,'What the agent controls','Nine actions: wait, or buy/sell with a 0, 5, 20 or 40 $/MWh buffer. Maximum request is 1 MW/hour.',675,26)
    s.rect(72,453,1456,209,L);s.text(100,477,'Actor: choose an action',28,N,bold=True)
    s.text(100,528,'Convert the available state into nine action probabilities. Choose the most likely action in the test.',24,I,width=650)
    s.text(850,477,'Critic: estimate future reward',28,N,bold=True)
    s.text(850,528,'Learn from actual delayed profits and update the actor when choices work better or worse than expected.',24,I,width=640)
    s.text(100,617,'Train on past years, select on validation, then freeze test weights. Reward comes from settlement PnL.',23,N,bold=True,width=1400)
    s.text(72,718,'LightGBM sets the reference. RL selects the action. The auction sets the fill price.',28,N,bold=True,width=1456)
    s.notes=['Original pilot A2C state has832numbers, two64-unit layers and nine actions. The critic produces one value. A2Cupdates every32steps;8192trainingsteps perseed. DQN learns action values and PPO limits actor/critic policy updates.', 'Fixed sell means sell every eligible day at the LightGBM hourly RT forecast plus5USD/MWhbuffer and1USD/MWhassumedcost. It skips the learned spread-direction filter.', 'The neural network does not invent the reward. The simulator calculates it from the eventual historical DA and RT settlement prices, less the assumed cost.', 'Cash reaches the account after the seven-day assumption. Profit becomes an observation only at delivery+1day09Central. Future realized outcomes are absent at decision time.', 'The RL agents inherit the LightGBM anchor. This is a forecasting-plus-policy system, not an independent RL price forecaster.']
    s.sources=['code/powerforecast/trading_rl.py, AuctionEnv.step and _advance']
    s.finish('Game: prior-day virtual DA/RT auction decisions. Same 0/1 MW, reserve and drawdown rules for all matched policies.')

    s=Slide('Actor–critic learns decisions from delayed historical rewards','How A2C learns','The actor chooses an action. The critic estimates the future reward from the current state.')
    s.para(72,235,'Actor network','For the original pilot: 832 inputs, two 64-unit layers, then nine action probabilities. Test decisions choose the largest probability.',690,25)
    s.para(850,235,'Critic network','The same information enters a separate value network. Its single output estimates discounted future reward.',675,25)
    s.rect(72,440,1456,184,L);s.text(100,463,'State batch S has 32 rows × 832 columns in the original pilot.',27,N,bold=True)
    s.text(100,511,'First actor layer: h = tanh(Ws + b), where W has 64 rows × 832 columns.',26,I,width=1400)
    s.text(100,558,'Learning signal: rewards that arrive + estimated remaining reward − critic estimate.',25,I,width=1400)
    s.text(72,671,'Collect 32 daily steps, update the actor and critic, then continue. Train 8,192 steps per seed.',25,N,bold=True,width=1456)
    s.text(72,728,'DQN learns action values. PPO uses an actor and critic with constrained policy updates.',25,I,width=1456)
    s.notes=['Original pilot state:146hourly inputs aggregated by mean/min/max/std gives584features. Two LightGBM means give586. Training imputation/missing indicators give826, plus6account values gives832. Historical folds can have different indicator counts.', 'A2C updates from n-step rewards and bootstrapped critic values. The action is stochastic while training, deterministic in test. Gamma0.99. Two seeds17/43. No gradients update test weights.', 'Monday chooses Tuesday orders. The result from Tuesday delivery is withheld until Wednesday09Central. Cash is separately delayed. Thirty-two steps can span many delayed outcomes.', 'Eight no-order tail steps flush the reward and settlement queues. The code and saved clock tests reconcile reward and account PnL.', 'A2C is the synchronous advantage actor–critic implementation, related to the actor–critic family in Mnih etal2016.']
    s.sources=['https://arxiv.org/abs/1602.01783','https://arxiv.org/abs/1707.06347','code/powerforecast/trading_rl.py']
    s.finish('State scaling uses training data only. Historical teacher forecasts precede their target years. No test learning or test-seed selection.')

    s=Slide('A2C wins the original recent-period pilot','Frozen 2025–2026 pilot','Train 2021–2023, select on 2024, then freeze through December 3, 2026')
    p=m[m.year.eq(0)].set_index('model');headers=[(72,'Policy'),(785,'Profit'),(1040,'Sharpe'),(1340,'Drawdown')]
    for x,h in headers:s.text(x,230,h,25,N,bold=True,align='left' if x==72 else 'right')
    for j,n in enumerate(['a2c','ppo','dqn','lightgbm_rule','always_sell_5','median_rule']):
        q=p.loc[n];y=287+j*63;c=B if n=='a2c' else I
        s.text(72,y,LABELS[n],27,c,bold=n=='a2c');s.text(785,y,f'${q.net_pnl:,.0f}',27,c,align='right');s.text(1040,y,f'{q.sharpe_active_daily_annualized:.2f}',27,c,align='right');s.text(1340,y,f'${q.max_drawdown:,.0f}',27,c,align='right');s.line(72,y+45,1450,y+45,'#d9e2e8')
    s.text(72,715,'January 25–26 contributes $8,910, or 83% of A2C’s net profit.',29,R,bold=True,width=1456)
    s.text(72,764,'A strong short sample motivates earlier-year tests. It does not establish a universal winner.',25,I,width=1456)
    s.notes=['The matched median is recent same-hour RT/DA medians. It is not the stronger recent weekday/hour median version that wins some older periods.', 'A2C profits2025 and2026 but its two largest profitable days dominate the total. Removing its best day leaves6239profit; removing those two January days leaves1849.', 'All values after assumed1USD/MWh variable costs. Fixed10m account, max1MW/hour. Net10759 is0.1076%of initial backing over the full pilot, not an annualized capital-efficient ROI.', 'The pilot LightGBM fit is frozen2021–2023. The annual extension refits both teacher and policy, and must stay separately labelled.']
    s.sources=['output/trading_rl/metrics.csv and daily ledgers']
    s.finish('Same 702 test days and continuous account. Previously explored test years. Funding, access and actual executable futures quotes remain unverified.')

    s=Slide('Earlier-year tests favor LightGBM over RL','Matched 2015–2026 extension','Rolling train Y−4 to Y−2, validate Y−1, test Y. One continuous account from 2015.')
    selected=['lightgbm_rule','supervised_median_weekday4','supervised_xgboost','dqn','ppo','a2c','always_sell_5','median_rule']
    a=rank.set_index('model');s.text(72,224,'Model / trading policy',24,N,bold=True)
    for x,h in [(820,'Profit'),(1060,'Sharpe'),(1400,'Drawdown')]:s.text(x,224,h,24,N,bold=True,align='right')
    for j,n in enumerate(selected):
        q=a.loc[n];y=278+j*53;c=B if n=='lightgbm_rule' else P if n in ['dqn','ppo','a2c'] else I
        s.text(72,y,LABELS.get(n,n),25,c,bold=True);s.text(820,y,f'${q.net_pnl:,.0f}',25,c,align='right');s.text(1060,y,f'{q.sharpe_active_daily_annualized:.2f}',25,c,align='right');s.text(1400,y,f'${q.max_drawdown:,.0f}',25,c,align='right');s.line(72,y+39,1450,y+39,'#d9e2e8')
    s.text(72,745,'A2C loses $17.0k in 2019 and $18.7k in 2021. Recent success does not hold across all regimes.',25,R,bold=True,width=1456)
    s.notes=['Twelve annual folds,3RLalgorithms×2seeds×12years=72policies,8192steps perpolicy. Same prespecified hyperparameters as original pilot. Each seed selected only on validation; negative best validation disables that family.', 'Seventeen supervised families/controls/blends receive their own prior-validation buy/sell buffers, own price anchors, identical action thresholds and one continuous2015account. All share the same test delivery dates and risk rules.', 'Original main grid begins2011, not2015. This new comparison restarts all matched accounts together in2015; avoid mixing aggregate results with the main2013onward ranking.', 'Earlier raw weather is missing. Richer supervised teacher forecasts alias physical history before2023. Weather availability is not fabricated.','PPO has the highest RL net profit, DQN the highest RL Sharpe. LightGBM leads both among these policies.']
    s.sources=['output/trading_rl_history/metrics.csv, supervised_metrics.csv, selections.csv and protocol.json']
    s.finish('Primary cost $1/MWh. Same common test dates, chronological selection and account rules. Annual policy retraining differs from the frozen recent pilot.')

    s=Slide('RL returns vary substantially from year to year','Annual RL comparison','Cells show net profit in $1,000, followed by return on the opening proxy account (%)')
    names=['lightgbm_rule','dqn','a2c','ppo','median_rule','always_sell_5'];xs=[320,545,770,995,1220,1450]
    s.text(72,224,'Year',24,N,bold=True)
    for x,n in zip(xs,names):s.text(x,224,LABELS[n].replace('Always sell, $5 buffer','Fixed sell').replace('Recent-hour median','Recent median').replace('LightGBM rule','LightGBM'),22,N,bold=True,align='right')
    for j,y in enumerate(range(2015,2027)):
        yy=274+j*42;s.text(72,yy,str(y)+('*' if y==2026 else ''),22,I)
        for x,n in zip(xs,names):
            q=hm[hm.model.eq(n)&hm.year.eq(y)&hm.cost.eq(1)].iloc[0];c=G if q.net_pnl>0 else R if q.net_pnl<0 else M
            s.text(x,yy,f'{q.net_pnl/1000:+.1f}k  ({q.period_return*100:+.3f}%)',19,c,align='right')
    s.text(72,800,'2026* ends Dec 3. Zero reflects a disabled/no-fill year. Returns use $10m plus earlier cumulative PnL.',20,M,width=1456)
    s.notes=['Each annual policy uses earlier training/validation only. Opening account equals10m plus prior delivered PnL on the same continuous strategy path. This proxy return is not leveraged trading ROI or annual CAGR.', 'DQN earns the highest net profit among the compared policies in2022, narrowly ahead ofLightGBM. RL does not lead every recent year.', '2025–2026 annual-refit results differ from the original frozen pilot and must not replace its metric labels.']
    s.sources=['output/trading_rl_history/metrics.csv and continuous daily ledgers']
    s.finish('All policies request at most1MW/hour and pay assumed $1/MWh variable cost. Every row uses a full year except 2026.')

    # Compact static annual tables remain readable in PDF. HTML selectors expose every saved main-grid strategy.
    native=pd.read_csv(DEST/'interactive_strategy_metrics.csv') if (DEST/'interactive_strategy_metrics.csv').exists() else None
    picks=[('LightGBM physical/weather','rolling_3y','physical_history_weather_2021','lightgbm','hourly'),('ARMA(1,1)','expanding','prices_calendar','arma11','hourly'),('Elastic net daily quotes','expanding','prices_calendar','elastic_net','daily_average'),('Recent-hour median quotes','expanding','prices_calendar','recent_hour_median','daily_average'),('Weekday/hour median','rolling_3y','prices_calendar','median_weekday4','hourly'),('LSTM physical/weather','rolling_3y','physical_history_weather_2021','lstm','hourly')]
    for years in [list(range(2013,2020)),list(range(2020,2027))]:
        s=Slide(f'Yearly strategy returns, {years[0]}–{years[-1]}','Full historical strategy grid','Return = net delivery profit / opening proxy account. HTML controls include every tested main-grid strategy.')
        s.text(72,233,'Strategy',25,N,bold=True)
        for j,y in enumerate(years):s.text(590+j*153,233,str(y)+('*' if y==2026 else ''),24,N,bold=True,align='right')
        for i,(label,w,g,m0,style) in enumerate(picks):
            yy=303+i*70;s.text(72,yy,label,23,N,bold=True,width=375)
            for j,y in enumerate(years):
                q=native[native.window.eq(w)&native.group.eq(g)&native.model.eq(m0)&native['style'].eq(style)&native.cost.eq(1)&native.period.astype(str).eq(str(y))].iloc[0];v=q.net/q.start*100
                s.text(590+j*153,yy,f'{v:+.3f}%',24,G if v>0 else R,align='right')
            s.line(72,yy+46,1528,yy+46,'#d9e2e8')
        s.text(72,768,'Use the HTML filters for models, inputs, rolling/expanding windows, costs, profit and Sharpe.',23,N,bold=True,width=1456)
        s.notes=['These are main-grid account paths initialized2011. All-year tables preserve each model/input/window/style as a separate alternative account.', 'Return denominator is opening10m plus previous net delivered PnL, not minimum margin. Costs0sensitivity holds the recorded positions fixed. Annual percentage returns differ from annualized CAGR in partial2026.', 'HTML overlay exposes all model and fixed combination variants and both policies. Static PDF shows six informative versions.']
        s.sources=['presentations/final/interactive_strategy_metrics.csv and original daily ledgers']
        s.finish('Proxy account returns after $1/MWh costs. Early rich-input variants reuse physical history. 2026* is partial through Dec3.')

    s=Slide('SHAP explains price forecasts and trading actions separately','Model interpretation','The same physical information can influence the price anchor and the trading policy differently')
    attach_picture(s,PDF,pilot/'explanations/lightgbm_anchor/beeswarm.png',65,225,740,415)
    attach_picture(s,PDF,pilot/'explanations/a2c_direction.png',812,225,740,415)
    s.para(72,668,'Left: LightGBM price anchor','SHAP units are $/MWh. Contributions move the predicted RT price above or below its reference.',690,23)
    s.para(850,668,'Right: A2C side preference','SHAP changes P(sell) minus P(buy). Positive favors selling relative to buying. It does not explain profit.',670,23)
    s.notes=['Frozen original2025–2026pilot. Ninety-six sampled hourly price cases and96sampled daily actor states,16training references each. Exact grouped Shapley enumeration,additivity checked.', 'Color summarizes standardized feature values within each group. Mixed groups combine several units and do not support a literal hot/cold physical interpretation.', 'A2C ranking: seasonalphysicalforecasts,physicalhistory,weather/supply,calendar,pricehistory,LightGBMforecastmeans,account. The LightGBM anchor also changes every hourly quote, a path outside the actor-probability explanation.', 'Interventional masking can form unrealistic correlated combinations. Values explain model behavior relative to background, not causality or the effect on realized PnL.']
    s.sources=['output/trading_rl/explanations/method.json','output/trading_rl/explanations/lightgbm_anchor/method.json','https://arxiv.org/abs/1705.07874']
    s.finish('Original pilot policies only. Separate output units. Exact group additivity verified. SHAP does not measure the profitability of a feature.')

    s=Slide('DQN and PPO attend to different input groups','Additional RL explanations','The plotted outputs describe action preferences. They are not forecast prices or realized returns.')
    attach_picture(s,PDF,pilot/'explanations/dqn_direction.png',65,225,740,415);attach_picture(s,PDF,pilot/'explanations/ppo_direction.png',812,225,740,415)
    s.para(72,668,'DQN','Explains the greedy direction score: −1 buy, 0 wait, +1 sell. Weather/supply and physical history dominate this sample.',690,23)
    s.para(850,668,'PPO','Explains sell probability minus buy probability. Physical history and weather/supply dominate this sample.',670,23)
    s.notes=['Scores use different functions and cannot be ranked by their absolute attribution sizes. Policy output attribution does not rank model quality.', 'Chosenbuffer probability and critic value explanations are saved in the companion RL evidence. The side score can hide changes between different buffers on the same side.', 'Current samples characterize the original frozen policies. Annual fold agents have different weights and are not explained by these plots.']
    s.sources=['output/trading_rl/explanations/method.json and global_importance.csv']
    s.finish('Same exact seven-group method and training reference design. DQN score and PPO probability have different scales.')

    w=pd.read_csv(ROOT/'output/trading_rl_weather_ablation/metrics.csv');s=Slide('Weather helps this pilot, but it is not the only driver','Weather ablation','Retrain A2C without archived weather inputs and without a weather-informed LightGBM anchor')
    for j,(label,model0) in enumerate([('Full weather/physical pipeline','a2c_with_weather'),('Physical history and seasonal forecasts','a2c_without_weather')]):
        q=w[w.model.eq(model0)&w.year.eq(0)].iloc[0];x=72+j*778;s.para(x,235,label,f'Net profit ${q.net_pnl:,.0f}\nSharpe {q.sharpe_active_daily_annualized:.2f}\nMaximum drawdown ${q.max_drawdown:,.0f}',680,31)
    s.text(72,538,'2022 inputs: demand/wind/solar forecasts, net load and older regional/fuel generation.',27,N,bold=True,width=1456)
    s.text(72,603,'Physical history has a 49-day lag. Forecast weather includes temperature, wind and cloud cover.',26,I,width=1456)
    s.text(72,680,'Capacity/buffer features are absent in 2022 and partly available from 2023.',25,I,width=1456)
    s.text(72,745,'Both the actor inputs and LightGBM price anchor change. This is a whole-pipeline comparison.',25,R,bold=True,width=1456)
    s.notes=['Same2021–2023train,2024validation,2025–Dec3,2026test,2seeds and8192steps. Selectseeds using2024only. Do not interpret as a pure causal estimate of weather.', 'Noarchivedweatherpipeline retains calendar/market features, own seasonalphysicalforecasts and49dayphysicalhistory. It removes HRRR and weather-derived features and uses the simplerLightGBMteacher.', 'LivebatterySOC,currentoutagesandnewsarenotinputsintheRLpilot. AvailableHRRRforecastsstart2021; richMWforecastsstart2022.']
    s.sources=['output/trading_rl_weather_ablation/metrics.csv and protocol.json']
    s.finish('A small two-seed test on previously explored years. Weather removal changes feature dimensions, learned policies and the forecast anchor.')

    ev=pd.read_csv(pilot/'explanations/event_comparison.csv');s=Slide('Actual trades show how A2C and the median differ','Decision examples','Original frozen pilot. Both rules decide before the later DA auction clears.')
    for j,day in enumerate(['2025-02-19','2026-01-25','2026-04-24']):
        q=ev[ev.delivery_date.eq(day)].iloc[0];x=72+j*498
        s.text(x,235,day,30,N,bold=True)
        s.para(x,300,'A2C action',f'{q.side_a2c.title()}, ${q.buffer_a2c:.0f} buffer\n{q.filled_mwh_a2c:.0f} MWh filled\nNet ${q.net_pnl_a2c:,.0f}',455,26)
        s.para(x,495,'Median action',f'{q.side_median.title()}, ${q.buffer_median:.0f} buffer\n{q.filled_mwh_median:.0f} MWh filled\nNet ${q.net_pnl_median:,.0f}',455,26)
    s.text(72,737,'A higher buffer can avoid bad fills, but can also miss profitable trades. Physical data does not guarantee the right action.',25,N,bold=True,width=1456)
    s.notes=['Eventcomparison.csv preserves forecast load/wind/solar/netload,temperature andcapacityvalues available under the declared cutoff, plus localSHAP for side preference and chosenactionprobability.', 'Examples selected retrospectively to illustrate large disagreements and an RLloss. They are not an unbiased estimate of performance.', 'January 25–26 dominates the recentpilotnetprofit. April24shows that RL can introduce a loss the median avoids. February19hasoppositetradesides.','LocalSHAP explains actionprobability deviations from training references. It does not show that a specificweatherinput caused realizedprofits.']
    s.sources=['output/trading_rl/explanations/event_comparison.csv and original daily ledgers']
    s.finish('Actual historical simulator records after $1/MWh costs. Clock-valid inputs retain the project’s declared archival/publication assumptions.')
