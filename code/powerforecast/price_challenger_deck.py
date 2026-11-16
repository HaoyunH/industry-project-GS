"""Render the price challenger results to a self-contained local HTML deck."""
import argparse
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = "https://arxiv.org/pdf/1805.05431"
ERCOT = "https://www.ercot.com/mktinfo/prices"
SCED = "https://www.ercot.com/mp/data-products/data-product-details?id=NP6-788-CD"
RTD = "https://www.ercot.com/mp/data-products/data-product-details?id=NP6-970-CD"


def source(label, link):
    return f'<a href="{link}">{label}</a>'


def table(headers, rows):
    head = "".join(f"<th scope='col'>{escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def line_plot(series, width_ticks, unit, label):
    width, height = 1050, 285
    left, right, top, bottom = 73, 1026, 13, 240
    values = np.concatenate([values for _, values, _ in series])
    lo = min(0, float(np.nanmin(values)))
    hi = max(10, float(np.nanmax(values)))
    length = len(series[0][1])

    def x(axis):
        return left + axis * (right - left) / length

    def y(prices):
        return bottom - (prices - lo) / (hi - lo) * (bottom - top)

    h_lines = []
    for mark in np.linspace(lo, hi, 5):
        pos = y(mark)
        h_lines.append(f'<path d="M{left} {pos:.1f}H{right}" stroke="#d9dedb"/>'
                       f'<text x="{left-9}" y="{pos+4:.1f}" text-anchor="end">{mark:.0f}</text>')
    v_lines = [f'<text x="{x(t):.1f}" y="{bottom+21}" text-anchor="middle">{t}</text>'
               for t in width_ticks]

    def path(numbers, color):
        coords = [(x(i), y(price)) for i, price in enumerate(numbers)]
        points = " ".join(f"{a:.1f},{b:.1f}" for a, b in coords)
        return f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'

    legend = "".join(f'<span><b style="color:{color}">━</b> {escape(name)}</span>'
                     for name, _, color in series)
    label = escape(label)
    return (f'<div class="legend">{legend}<span>USD/MWh</span></div>'
            f'<svg role="img" aria-label="{label}" viewBox="0 0 {width} {height}" '
            'xmlns="http://www.w3.org/2000/svg">'
            + "".join(h_lines + v_lines + [path(p, c) for _, p, c in series])
            + f'<text x="{(left+right)/2}" y="{height-3}" text-anchor="middle">{unit}</text></svg>')


def get_row(metrics, **conditions):
    match = metrics
    for key, value in conditions.items():
        match = match.loc[match[key].eq(value)]
    if len(match) != 1:
        raise ValueError(f"Could not find unique metric for {conditions}")
    return match.iloc[0]


def hourly_winner(metrics, target, year):
    cohort = metrics.loc[metrics.target.eq(target) & metrics.year.eq(year)]
    return cohort.loc[~cohort.model.str.startswith("previous_")].sort_values("mae").iloc[0]


def prior_winner(metrics, target, year):
    cohort = metrics.loc[metrics.target.eq(target) & metrics.year.eq(year)]
    prior = cohort.loc[cohort.model.str.startswith("previous_")]
    return None if prior.empty else prior.sort_values("mae").iloc[0]


def number(row, metric="mae"):
    return f"{row[metric]:.2f}"


def gain(old, new):
    return 100 * (old.mae - new.mae) / old.mae


def model_label(row):
    name = row.model
    if name.startswith("spread_"):
        return "Blend with forecast auction-to-real-time spread" if "blend" in name else "Forecast auction-to-real-time spread"
    if name.startswith("direct_capacity_"):
        return "Recent-history LightGBM with capacity"
    if name.startswith(("recent_", "blend_")):
        if "simple_residual" in name:
            label = "Recent profile + market adjustment"
        elif "residual" in name:
            label = "Recent profile + boosted adjustment"
        else:
            label = "Recent-history LightGBM"
        if "q55" in name:
            label += " (55th percentile)"
        if "rolling_bias" in name:
            label += f" + {name.split('_')[-1]} bias correction"
        return label
    return name.replace("_", " ")


STYLE = """
:root{--bg:#f5f5ee;--ink:#122c32;--muted:#425b5e;--accent:#086c59;--line:#ccd5ce}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,sans-serif}
main{max-width:1220px;margin:auto;padding:3.4vh 52px 85px}
section[hidden],.chart[hidden]{display:none}
h1,h2{font:500 clamp(35px,5.3vw,72px)/1.03 Georgia,serif;letter-spacing:-.035em;margin:12px 0 21px}
h2{font-size:clamp(31px,4.4vw,57px)}
h3{font-size:20px;margin:0 0 8px}
p,li{font-size:clamp(15px,1.65vw,20px);line-height:1.45}
p{margin:8px 0 16px} li{margin:9px 0}
a{color:var(--accent)} .sub{color:var(--muted);max-width:66ch}
.topline{border-bottom:1px solid var(--line);padding:10px 0;color:var(--muted);font-size:14px;font-weight:650}
.columns{display:grid;grid-template-columns:1fr 1fr;gap:32px}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin:24px 0 18px}
.metrics>div{border-top:2px solid var(--accent);padding:14px 0}
.big{font:500 clamp(28px,3.8vw,56px)/1 Georgia,serif;color:var(--accent)}
small,.foot{color:var(--muted);font-size:14px;line-height:1.45}
table{width:100%;border-collapse:collapse;margin:16px 0 12px;font-size:clamp(13px,1.35vw,17px)}
th,td{text-align:left;padding:10px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-size:.92em}
.chartbar,.legend{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.chartbar{margin:11px 0 13px} .legend{font-size:14px;color:var(--muted)}
svg{width:100%;max-height:39vh;display:block} svg text{font:12px system-ui;fill:var(--muted)}
nav{position:fixed;bottom:0;left:0;right:0;background:#edf1e9;border-top:1px solid var(--line);display:flex;align-items:center;justify-content:center;gap:18px;padding:12px 8px}
button{font:inherit;padding:7px 12px;border:1px solid #709288;background:transparent;border-radius:3px;color:var(--ink);cursor:pointer}
button[aria-pressed="true"]{background:var(--accent);color:white} button:disabled{opacity:.4;cursor:default}
#counter{min-width:68px;text-align:center;font-variant-numeric:tabular-nums}
@media(max-width:780px){main{padding:2vh 20px 78px}.columns,.metrics{grid-template-columns:1fr;gap:12px}.metrics>div{padding:5px 0}}
@media print{nav,.chartbar{display:none!important}main{padding:0}section[hidden]{display:block}section{min-height:90vh;break-after:page}.chart[hidden]{display:none}}
"""

SCRIPT = """
const slides = [...document.querySelectorAll('main section')];
let index = 0;
function show(i) {
  index = Math.max(0, Math.min(slides.length - 1, i));
  slides.forEach((slide, at) => slide.hidden = at !== index);
  document.querySelector('#counter').textContent = (index + 1) + ' / ' + slides.length;
  document.querySelector('#prev').disabled = index === 0;
  document.querySelector('#next').disabled = index === slides.length - 1;
  history.replaceState(null, '', '#slide-' + (index + 1));
  window.scrollTo(0, 0);
}
document.querySelector('#prev').onclick = () => show(index - 1);
document.querySelector('#next').onclick = () => show(index + 1);
addEventListener('keydown', e => {
  if (['ArrowRight','PageDown','ArrowLeft','PageUp','Home','End'].includes(e.key)) {
    e.preventDefault();
    show(e.key === 'Home' ? 0 : e.key === 'End' ? slides.length - 1 :
      index + (['ArrowRight','PageDown'].includes(e.key) ? 1 : -1));
  }
});
document.querySelectorAll('[data-chart]').forEach(button => button.onclick = () => {
  const parent = button.closest('section');
  parent.querySelectorAll('[data-chart]').forEach(item => item.setAttribute('aria-pressed', item === button));
  parent.querySelectorAll('.chart').forEach(chart => chart.hidden = chart.id !== button.dataset.chart);
});
show((Number(location.hash.replace('#slide-', '')) || 1) - 1);
"""


def run(source_dir, output):
    hourly = pd.read_csv(source_dir / "hourly/metrics.csv")
    h_pred = pd.read_parquet(source_dir / "hourly/predictions.parquet")
    hourly = pd.concat([hourly, pd.read_csv(source_dir / "spread/metrics.csv")], ignore_index=True)
    h_pred = pd.concat([h_pred, pd.read_parquet(source_dir / "spread/predictions.parquet")],
                       ignore_index=True)
    paper = pd.read_csv(source_dir / "paper/metrics.csv")
    dispatch = pd.read_csv(source_dir / "dispatch/metrics.csv")
    fixed = pd.read_csv(source_dir / "dispatch/fixed_rule_metrics.csv")
    q = pd.read_csv(source_dir / "quarter/metrics.csv")
    d_pred = pd.read_csv(source_dir / "dispatch/fixed_rule_predictions.csv")
    d_prev, d_median = [get_row(dispatch, model=n) for n in
                        ("previous_lightgbm", "rtd_median_regression")]
    f_prev, f_sced = [get_row(fixed, model=n) for n in ("previous_lightgbm", "sced_last")]
    rt, da = [hourly_winner(hourly, t, 2025) for t in ("RT", "DA")]
    rt_old, da_old = [prior_winner(hourly, t, 2025) for t in ("RT", "DA")]
    slides = []

    def slide(title, body, cover=False):
        tag = "h1" if cover else "h2"
        slides.append(f"<section id='slide-{len(slides)+1}'><{tag}>{title}</{tag}>{body}</section>")

    slide("Forecasting ERCOT<br>North Hub prices", f"""
<p class="sub">A reproduction attempt and three forecast tests. Error is mean absolute error in USD/MWh, with lower values indicating more accurate forecasts.</p>
<div class="metrics"><div><div class="big">{gain(f_prev,f_sced):.0f}% lower</div><p>15-minute real-time</p><small>{number(f_prev)} to {number(f_sced)} over 476 matched intervals</small></div>
<div><div class="big">{gain(rt_old,rt):.0f}% lower</div><p>Next-day real-time</p><small>{number(rt_old)} to {number(rt)} over 7,992 hours in 2025</small></div>
<div><div class="big">{gain(da_old,da):.0f}% lower</div><p>Day-ahead auction</p><small>{number(da_old)} to {number(da)} over the same 2025 hours</small></div></div>
<p class="foot">The paper’s $1.03/MWh result remains unreplicated. The latest gains come from different forecast settings and test windows.</p>""", cover=True)

    rows = [["Published study", "$1.03", "$5.38", "Unidentified ERCOT network node"]]
    for split, label in [("random_close_assumed", "2014–15 random 70/30"),
                          ("2015_close_assumed", "Train 2014, test 2015"),
                          ("2015_delayed_price", "Train 2014, test 2015, delayed input")]:
        rows.append([label, number(get_row(paper, split=split, model="bagged_60")),
                     number(get_row(paper, split=split, model="three_layer_rnn")), "North Hub"])
    slide("The paper’s $1.03 came from bagging", table(
        ["Test", "60-tree MAE", "RNN MAE", "Price target"], rows) + f"""
<div class="columns"><p><b>Bagging</b> averages 60 trees trained on resampled history. The paper’s best RNN used three hidden layers to summarize sequences of recent observations.</p><p><b>Our reconstruction</b> uses 70,080 quarter-hour prices from 2014–15, prices and calendar inputs, and a price-sequence RNN trained with Adam.</p></div>
<p class="foot">{source("Fata, Kadota and Schneider, Sections II, IV and V", PAPER)} · {source("ERCOT historical real-time archives", ERCOT)}</p>""")

    slide("The two datasets differ in measurable ways", table(
        ["Difference", "Paper", "Our reproduction"],
        [["Location and price distribution", "Single node. Mean $20.15, SD $59.22, max $5,040.40",
          "North Hub. Mean $30.11, SD $59.99, max $5,258.88"],
         ["Inputs", "Price, 15-minute demand, hourly wind, demand forecasts and day-ahead prices",
          "Settlement price lags and calendar. The original aligned feeds and forecast vintages are unavailable here"],
         ["Timing and test records", "Random 70% selection described for the single-tree experiment. Bagging split and original rows unspecified",
          "Seeded random replay and later-year replay. A separate later-year test drops the just-ended quarter from the inputs"],
         ["RNN training", "MATLAB, scaled conjugate gradient, early stopping and exogenous data",
          "Three recurrent layers with 16 known prices and a calendar/price history head. PyTorch Adam"]]) +
        f'<p class="foot">{source("Study dataset and RNN details", PAPER)}</p>')

    slide("Three prices from two forecast clocks", table(
        ["Setting", "Forecast issued", "Target", "New inputs"],
        [["15-minute real-time", "Start of the quarter hour", "The coming quarter’s North Hub settlement price",
          "Latest published five-minute price and ERCOT dispatch projections"],
         ["Next-day real-time", "Previous day, 09:00 Central", "Tomorrow’s hourly average of four North Hub real-time settlements",
          "Recent market prices, calendar, weather and forecast load, wind, solar and net load"],
         ["Day-ahead auction", "Previous day, 09:00 Central", "Tomorrow’s hourly North Hub auction price",
          "Same input families. Past auction prices only"]]) +
        "<p class='sub'>Quarter-hour inputs are checked against the original posting timestamp. The hourly research uses finalized archives under stated timing assumptions.</p>")

    plot_hours = pd.to_datetime(d_pred.issue_at_utc, utc=True).dt.tz_convert("America/Chicago")
    plot_start = pd.Timestamp("2026-11-11 12:00", tz="America/Chicago")
    plot = d_pred.loc[plot_hours.ge(plot_start) & plot_hours.lt(plot_start + pd.Timedelta(hours=18))]
    quarter_chart = line_plot([("Actual", plot.actual.to_numpy(), "#152b34"),
                               ("Last SCED", plot.sced_last.to_numpy(), "#07816d"),
                               ("Previous LightGBM", plot.previous_lightgbm.to_numpy(), "#bd6542")],
                              [0, 12, 24, 36, 48, 60, 72], "Quarter-hours from November 11, noon Central",
                              "November 11 spike and model predictions")
    slide("Fresher data improved quarter-hour forecasts", table(
        ["Test window", "Previous LightGBM", "New model", "Price spikes above $200"],
        [["Nov 12–14 · 288 quarters", number(d_prev),
          f"{number(d_median)} · median regression", "No spikes in this holdout"],
         ["Nov 10–14 · 476 quarters", number(f_prev),
          f"{number(f_sced)} · last SCED price", "7 of 8 detected with 1 false alarm. Prior model detected 3 with 0 false alarms"]]) +
        quarter_chart + f'<p class="foot">The chart covers the November 11 Central Time spike. The wider-window SCED rule has no fitted parameters. {source("SCED source", SCED)} · {source("Indicative prices source", RTD)}</p>')

    for target, name in [("RT", "Next-day real-time"), ("DA", "Day-ahead auction")]:
        choices = []
        for year in [2024, 2025, 2026]:
            new, before = hourly_winner(hourly, target, year), prior_winner(hourly, target, year)
            median = get_row(hourly, target=target, year=year, model="weekday_hour_median")
            choices.append([year, f"{int(new.n):,}", number(median),
                            number(before) if before is not None else "Unavailable",
                            number(new), model_label(new)])
        headline = ("Next-day real-time still misses spikes" if target == "RT" else
                    "Recent market prices improved the auction forecast")
        best = hourly_winner(hourly, target, 2025)
        before = prior_winner(hourly, target, 2025)
        q_same = q.loc[q.run.eq("2025_archive_lag2")].sort_values("mae").iloc[0]
        explanation = ("The 2025 winner averages a direct RT prediction and a second prediction formed by adding an estimated spread to the forecast auction price."
                       if target == "RT" else "The 2025 winner combines recent market and physical forecasts in LightGBM and adjusts recent signed forecast errors using completed days.")
        slide(headline, table(["Test", "Hours", "Weekday/hour median", "Best prior", "Best new", "New model"],
                              choices) + f"""
<p>{explanation} It averaged <b>{best.bias:+.2f}/MWh</b> signed error and detected <b>{int(best.above_200_detected)} of {int(best.above_200_count)}</b> hours above $200.</p>
<p class="foot">Average error improved {gain(before,best):.1f}% versus the best prior 2025 model. The hourly lagged-price replay assumes original observations were similar to final archives. The 2026 hourly sample covers Sep 21–Oct 20.</p>""")

    charts, buttons = [], []
    for hours, ticks in [(24, [0, 6, 12, 18, 24]), (168, list(range(0, 169, 24))),
                         (720, list(range(0, 721, 120)))]:
        buttons.append(f'<button data-chart="h{hours}" aria-pressed="{str(hours==168).lower()}">{hours} hours</button>')
        panel = []
        for target, name in [("RT", "Next-day real-time"), ("DA", "Day-ahead auction")]:
            best = hourly_winner(hourly, target, 2026)
            rows = h_pred.loc[h_pred.target.eq(target) & h_pred.year.eq(2026) &
                              h_pred.model.eq(best.model)].sort_values("delivery_start_utc").iloc[:hours]
            panel.append(line_plot([("Actual", rows.actual.to_numpy(), "#152b34"),
                                    (name + " prediction", rows.prediction.to_numpy(), "#07816d")],
                                   ticks, "Hours from September 21, 00:00 Central", name))
        charts.append(f'<div class="chart" id="h{hours}" {"hidden" if hours != 168 else ""}>{"".join(panel)}</div>')
    slide("Predictions over a day, a week and a month",
          '<div class="chartbar">' + "".join(buttons) + "</div>" + "".join(charts) +
          '<p class="foot">Each curve joins forecasts issued at 09:00 Central on successive days. The horizontal axis shows elapsed delivery hours.</p>')

    slide("What the evidence supports", f"""
<div class="columns"><div><h3>15-minute real-time</h3><p>The last published SCED price improved both average error and spike detection on this five-day window. With archived settlement prices alone, the best delayed-input 2025 result was {q_same.mae:.2f}/MWh. The shorter fresh-data test answers a different question.</p>
<h3>Next-day real-time</h3><p>The no-gas challenger improved typical error modestly in 2025 and still missed extreme hours. Forecasts of reserves and outages with original posting times would directly test the remaining gap.</p></div>
<div><h3>Day-ahead auction</h3><p>Recent-price history improved the 2025 auction model. The 2026 replay gives a second window for typical prices. It has no auction hours above $200.</p>
<h3>Evaluation</h3><p>The annual tests use earlier years for training, with a separate 30-day 2026 replay. These results come from research comparisons on previously inspected periods. A fresh locked test would measure how well the chosen models travel.</p></div></div>
<p class="foot">{source("Original study", PAPER)} · {source("ERCOT price archives and data products", ERCOT)}</p>""")

    page = ("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' "
            "content='width=device-width, initial-scale=1'><title>ERCOT North Hub price forecasts</title>"
            f"<style>{STYLE}</style><main><div class='topline'>ERCOT price forecasting research</div>"
            + "".join(slides) + "</main><nav aria-label='Slide navigation'><button id='prev'>← Previous</button>"
            "<span id='counter' aria-live='polite'></span><button id='next'>Next →</button></nav>"
            f"<script>{SCRIPT}</script></html>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
