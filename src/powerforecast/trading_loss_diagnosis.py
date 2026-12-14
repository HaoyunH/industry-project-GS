"""Package existing frozen-strategy losses without changing trading rules."""
from pathlib import Path
import shutil
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[2]

def run():
    from .trading_full_report import REPORT,table,money
    source=BASE/'output/trading_diagnosis';dest=REPORT/'loss_diagnosis';dest.mkdir(exist_ok=True)
    for p in source.glob('*.csv'):shutil.copyfile(p,dest/p.name)
    f=pd.read_csv(source/'loss_decomposition.csv')
    median=f.loc[f.model.eq('recent')]
    h=pd.read_csv(source/'hourly_pnl.csv');h=h.loc[h.model.eq('recent')]
    fig,ax=plt.subplots(figsize=(10,4.5))
    for year,offset,color in [(2025,-.19,'#19827d'),(2026,.19,'#c45050')]:
        g=h.loc[h.year.eq(year)];ax.bar(g.hour_ending+offset,g.net_pnl,width=.38,label=str(year),color=color)
    ax.set(title='Recent-median strategy: where yearly profit and loss occurred',xlabel='ERCOT local hour ending (HE)',ylabel='Net simulated P&L (USD), $1/MWh assumed cost')
    ax.axhline(0,color='black',lw=.7);ax.legend();ax.set_xticks(range(7,23));ax.grid(axis='y',alpha=.15)
    fig.tight_layout();fig.savefig(dest/'median_hour_losses.png',dpi=160);plt.close(fig)
    rows=[[int(r.year),money(r.net_pnl),f'{100*r.hit_ratio:.1f}%',money(r.average_win),money(r.average_loss),money(r.gross_pnl),money(r.cost),money(r.net_excluding_worst_five)] for r in median.itertuples()]
    text='''## 25. Why a high hit ratio still loses: the 2026 diagnosis

This section diagnoses the **original frozen median strategy**, on the same physical-input-filtered cohort as sections 20–22. It does not substitute the new annual walk-forward model versions or retrospectively remove bad trades from the actual reported score.

'''+table(['Year','Net P&L','Winning filled days','Average win','Average loss','Before variable costs','Assumed costs','Net excluding worst five days'],rows)+'''

The median earns $2.62 per filled MWh after assumed cost in 2025, but loses $4.35 in 2026. Across 2026 selected fills, weighted DA is $40.20/MWh and weighted RT $43.55/MWh. Selling DA and paying RT therefore loses about $3.35/MWh even before cost. Adding the $1/MWh scenario costs another $1,481.55 over 1,481.55MWh. The gross trading loss is $4,961.39; costs exacerbate rather than create the problem.

This is **not evidence DA ceased to carry any market-wide average premium**. Across the broader 337-day 2026 peak-price panel, average DA-minus-RT is still +$1.37/MWh, versus +$1.25 in 2025. The median's selected hours have a different, negative conditional payoff. The broader market and strategy-filled cohorts are distinct. A pattern that looks profitable unconditionally need not remain profitable after the model's trigger and offer-fill conditions.

The median represents a typical recent price; it does not estimate how much a stress event could cost. Its daily block signal can submit an offer for an individual hour whose predicted spread has the other sign. For example, the January 31 HE21 record has an hourly predicted RT-minus-DA spread of +$3.84, but the negative block signal still submits sells across the peak block. This is a concrete mismatch between a block-level direction and independent hourly outcomes. Requiring each hourly forecast to agree is a possible future experiment, not a historical fix already validated here.

A high DA clearing price can exceed our sell offer and make it fill precisely on a stressed hour. The offer is a minimum sale price, **not a stop loss on tomorrow's RT purchase obligation**. On March 23, 2026, HE22, the median predicts RT $22.99/MWh and submits a $23.99 minimum sell price. DA clears at $105.12, so 1MW fills; realized hourly RT is $899.3925. Net payoff is $105.12−$899.3925−$1 = **−$795.2725**. This is an observed simulation record. The underlying physical cause of that price spike is not established by this accounting alone.

The four hours HE19–22, approximately 18:00–22:00 Central, contribute **−$4,319.52**, about 67% of the median's 2026 net loss. Its five worst delivery days are September16, August26, March23, January31 and September17. Removing them would still leave **−$612.39**. These exclusions diagnose concentration; they are not a tradable rule because we do not know the worst dates ahead of time.

![Figure 8. Original recent-median net trading P&L by local hour ending. Both years use the original matched cohort, shared-account caps and $1/MWh cost; evening losses dominate 2026.](loss_diagnosis/median_hour_losses.png)

Other models are different. Several make positive 2026 headline profits, but their gains depend on January25–26. For example, original two-sided Random Forest earns $9,179.85 overall and only $71.26 excluding those two dates; physical LightGBM earns $9,033.43 overall and loses $913.14 excluding them. One model's large exceptional wins and another's large exceptional losses do not establish a systematic, repeatable advantage. Conversely, positive profit in both years is not the same as beating the median in both years: the original physical LightGBM is profitable in 2025 and 2026 but underperforms the median in 2025.

The practical research question is whether a model can identify **before the cutoff** the hours where selling exposes us to RT scarcity, and abstain or reduce size without also losing most of its profitable opportunities. The longer chronological test in section 24 measures whether any apparent advantage repeats across years. Do not infer certainty from the hit ratio or select a new evening gate using these 2026 losses and call that same 2026 period untouched.

Audit records: [yearly loss/cost decomposition](loss_diagnosis/loss_decomposition.csv), [largest hourly losses and their forecasts](loss_diagnosis/largest_hourly_losses.csv), [hour-by-hour P&L](loss_diagnosis/hourly_pnl.csv), and [monthly P&L](loss_diagnosis/monthly_pnl.csv). No strategy signals, parameters or remote PR contents were changed by this diagnosis.
'''
    path=REPORT/'FINAL_PROJECT_REPORT.md';content=path.read_text()
    if '## 25. Why a high hit ratio' in content:
        before,tail=content.split('## 25. Why a high hit ratio',1);_,after=tail.split('## Appendix A.',1);content=before+text+'\n\n## Appendix A.'+after
    else:content=content.replace('## Appendix A.',text+'\n\n## Appendix A.',1)
    path.write_text(content)

if __name__=='__main__':run()
