// Exercise offline chart code with a minimal DOM. This is not a browser render.
const fs = require('fs');
const vm = require('vm');
const path = require('path');
const root = path.resolve(__dirname, '../..');
const html = fs.readFileSync(path.join(root, 'presentations/da_rt_review/HISTORY_FROM_2010.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const defaults = {model:'lightgbm',window:'expanding',style:'hourly',cost:'1',range:'2013',
  rankmetric:'profit',rankyear:'0',rankwindow:'expanding',rankstyle:'hourly',rankcost:'1'};
const elements = {};
function el(id) {
  return elements[id] ??= {value:defaults[id] || '',innerHTML:'',textContent:'',
    classList:{toggle(){}},scrollIntoView(){}};
}
const ctx = {document:{getElementById:el,
  querySelectorAll:()=>Array.from({length:10},(_,i)=>el('slide-'+(i+1))),
  addEventListener(){},body:{classList:{toggle(){}}}},
  history:{replaceState(){}},window:{scrollTo(){},print(){}},console};
vm.createContext(ctx);
vm.runInContext(script,ctx);
const models = vm.runInContext('Object.keys(MN)',ctx);
let charts = 0;
function validate(ids) {
  for (const id of ids) {
    const value=el(id).innerHTML;
    if(!value || /NaN|undefined|Infinity/.test(value)) throw Error('Invalid output '+id);
    if(['annual','equity'].includes(id) && !value.includes('<svg')) throw Error('Missing SVG '+id);
    charts++;
  }
}
for(const model of models) for(const window of ['expanding','rolling_3y'])
  for(const style of ['hourly','daily_average']) for(const cost of ['0','1'])
    for(const range of ['2011','2013','2025']) {
      for(const [id,v] of Object.entries({model,window,style,cost,range}))el(id).value=v;
      vm.runInContext('render()',ctx);validate(['annual','equity','risk','tail','finding']);
    }
for(const year of ['0',...Array.from({length:16},(_,i)=>String(2011+i))])
  for(const window of ['expanding','rolling_3y'])for(const style of ['hourly','daily_average'])
    for(const cost of ['0','1'])for(const metric of ['profit','rt_mae','daily_peak_mae','spread_mae','spike_recall']) {
      for(const [id,v] of Object.entries({rankyear:year,rankwindow:window,rankstyle:style,rankcost:cost,rankmetric:metric}))el(id).value=v;
      vm.runInContext('rank()',ctx);validate(['rankchart','ranktable']);
    }
for(let i=0;i<10;i++)vm.runInContext(`go(${i},false)`,ctx);
const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
if(new Set(ids).size!==ids.length)throw Error('Duplicate HTML ids');
if((html.match(/<section class="slide/g)||[]).length!==10)throw Error('Not 10 slides');
if(/<script[^>]+src=|<link[^>]+(?:href="https:|href="http:)/.test(html))throw Error('Remote dependency');
const results={status:'passed',slides:10,models:models.length,validated_outputs:charts,
  validation:'DOM-stub execution of all selector combinations; not browser rendering'};
fs.writeFileSync(path.join(root,'output/trading_physical_history/deck_verification.json'),JSON.stringify(results,null,2)+'\n');
fs.writeFileSync('/tmp/ercot_history_checked_svgs.json',JSON.stringify(Object.fromEntries(['annual','equity','rankchart'].map(id=>[id,el(id).innerHTML]))));
console.log(JSON.stringify(results));
