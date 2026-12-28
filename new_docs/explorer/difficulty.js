"use strict";
// Raw instance-level descriptors from main_difficulty.analyse, independent of the selected plan.
let difficultyMode='profile';
function sceneName(s){
  const size=fmt(s.satCount)+tr(' sats',' 星')+' · '+fmt(s.taskCount)+tr(' tasks',' 目标');
  const repeated=scenarios.some(o=>o!==s&&o.taskCount===s.taskCount&&o.satCount===s.satCount);
  return size+(repeated?' · '+(s.subsetSeed!=null?'s'+s.subsetSeed:s.id):'');
}
function descriptors(){
  return [
    ['Γ_ao',false,tr('Opportunities per task','平均可用机会数'),tr('Mean number of feasible candidate placements per task. One window may allow many starts.','每个任务平均拥有的候选观测位置数。同一窗口可能允许多个开始时刻。')],
    ['Γ_oc',true,tr('Opportunity-constrained tasks','机会受限任务占比'),tr('Tasks with at most two candidate placements.','候选观测位置不超过两个的任务占比。')],
    ['Γ_ti',true,tr('Task interference','任务干扰率'),tr('Task pairs with at least one conflicting pair of placements, as a share of all task pairs.','全部任务对中，至少有一组候选观测相互冲突的任务对占比。')],
    ['Γ_at',true,tr('Mean pair conflict ratio','任务对平均冲突率'),tr('Conflict share among comparable placements, averaged over comparable task pairs.','对有可比候选位置的任务对，分别计算冲突比例，再取平均。')],
    ['Γ_te',false,tr('Task elasticity','任务弹性'),tr('Mean of the number of eligible satellites multiplied by the number of windows per task.','逐任务计算可观测卫星数与窗口数的乘积，再取平均。')],
    ['Λ_oc',false,tr('Observation contention','观测竞争指数'),tr('Concurrent task pairs integrated over time relative to demand, accounting for idle time. Can exceed one.','按持续时间累计同星并发任务对数，以计入空闲时段的需求量归一化。可大于 1。')],
    ['Λ_cs',true,tr('Satellites in conflict','冲突卫星占比'),tr('Share of satellites with at least one conflict during the horizon.','规划时域内至少出现过一次冲突的卫星占比。')],
    ['Λ_to',true,tr('Timeline overload','时间线过载比例'),tr('Time with competing tasks as a share of total satellite time.','同一卫星上多个任务竞争的时长，占全部卫星总时长的比例。')],
    ['Λ_ac',false,tr('Tasks per conflict','平均冲突任务数'),tr('Mean number of competing tasks during periods of conflict.','仅在发生冲突的时段内，统计同时竞争的平均任务数。')],
    ['Λ_ed',true,tr('Excess demand','超额需求比例'),tr('Excess demand over conflict periods relative to the peak excess sustained for those periods.','冲突时段内的超额需求，按这些时段持续处于峰值超额需求时的总量归一化。')]
  ];
}
function difficultyRows(){
  const keys=descriptors().map(x=>x[0]);
  return [['Scenario','Satellites','Tasks','Hours','Windows','Subset seed',...keys],
    ...scenarios.map(s=>[s.name,s.satCount,s.taskCount,s.duration/3600,s.windows,s.subsetSeed,...keys.map(k=>s.difficulty?.[k])])];
}
function seriesColour(i){
  const palette=['#5ee2c5','#ffb969','#87baff','#d29aff','#ff849d','#b3d978','#5ed4fc','#f1dd81'];
  return palette[i]||`hsl(${Math.round(i*137.508)%360} 75% 72%)`;
}
function difficulty(){
  const metrics=descriptors();
  const list=scenarios.map((s,i)=>({s,i})).sort((a,b)=>a.s.satCount-b.s.satCount||a.s.taskCount-b.s.taskCount);
  const groups=[tr('Task opportunities & conflicts','任务侧 · 机会与冲突'),tr('Satellite contention','卫星侧 · 资源竞争')];
  const symbol=k=>`<span class="dsSymbol">${k[0]}<sub>${k.slice(2)}</sub></span>`;
  const value=(v,m)=>!Number.isFinite(v)?'—':fmt(v*(m[1]?100:1),m[1]&&m[0]!=='Γ_at'?2:3)+(m[1]?'%':'');
  const tag=n=>('0'+(n+1)).slice(-Math.max(2,String(n+1).length));
  const key=({s,i},n)=>`<button class="dsKey" data-open-scene="${i}" style="--ds:${seriesColour(n)}" title="${esc(s.name)}">
    <b>${tag(n)}</b><span>${esc(sceneName(s))}<small>${fmt(s.windows)} ${tr('windows','个窗口')} · ${fmt(s.duration/3600,s.duration%3600?2:0)} h · ${s.planCount} ${tr('plans','份方案')}</small></span></button>`;
  function profile(m){
    const [code,,title,info]=m;
    const max=list.reduce((x,{s})=>Math.max(x,s.difficulty?.[code]??0),0);
    return `<div class="dsLine">
      <div class="dsText"><h3>${symbol(code)}${title}</h3><p>${info}</p></div>
      <div class="dsBars">${list.map(({s},n)=>{
        const v=s.difficulty?.[code],label=esc(sceneName(s))+' · '+value(v,m);
        return `<div class="dsMeasure" style="--ds:${seriesColour(n)}" title="${label}" aria-label="${label}">
          <em>${tag(n)}</em><span><i style="width:${max&&Number.isFinite(v)?100*v/max:0}%"></i></span><b>${value(v,m)}</b></div>`;
      }).join('')}</div>
    </div>`;
  }
  function table(){
    return `<section class="panel dsNumbers"><div class="dsScroll"><table>
      <thead><tr><th>${tr('Descriptor','指标')}</th>${list.map((o,i)=>`<th>${key(o,i)}</th>`).join('')}</tr></thead>
      <tbody>${groups.map((name,i)=>`<tr><th class="dsSection" colspan="${list.length+1}">${name}</th></tr>`+
      metrics.slice(i*5,i*5+5).map(m=>`<tr><th scope="row" title="${esc(m[3])}">${symbol(m[0])}${m[2]}</th>${list.map(({s},n)=>`<td style="color:${seriesColour(n)}">${value(s.difficulty?.[m[0]],m)}</td>`).join('')}</tr>`).join('')).join('')}</tbody>
    </table></div></section>`;
  }
  const plot=difficultyMode==='profile';
  const note=plot?tr('Bars start at zero and scale to the largest value for each descriptor.','各指标独立定标，条形从零起，最长条表示本项最大值。'):'';
  $('other').innerHTML=`<div class="dsRoot">
    <div class="dsHead"><div><h2>${tr('All scenarios','全部场景')}</h2>
      <p class="dsNote">${tr('Calculated before scheduling. Select a scenario to open its orbit view.','指标基于规划前的实例计算。点击场景可进入轨道视图。')} ${note}</p></div>
      <div class="dsToggle">${[['profile',tr('Profiles','指标对比')],['table',tr('All values','数值表')]].map(([mode,title])=>`<button type="button" id="ds_${mode}" aria-pressed="${difficultyMode===mode}">${title}</button>`).join('')}</div>
    </div>
    ${scenarios.some(s=>!s.difficulty)?`<p class="dsNotice">${tr('A dash indicates unavailable analysis. Check the generation log.','短横线表示指标暂不可用，请检查生成日志。')}</p>`:''}
    ${plot?`<div class="dsKeys">${list.map(key).join('')}</div><div class="dsGrid">${groups.map((title,i)=>`<section class="panel dsGroup"><h2>${icon(i?'sat':'target',21)}${title}</h2>
      ${metrics.slice(i*5,i*5+5).map(profile).join('')}</section>`).join('')}</div>`:table()}
  </div>`;
  for(const mode of ['profile','table'])$('ds_'+mode).onclick=()=>{difficultyMode=mode;difficulty()};
  for(const b of $('other').querySelectorAll('[data-open-scene]'))b.onclick=()=>changeScenario(+b.dataset.openScene,'orbit');
}
