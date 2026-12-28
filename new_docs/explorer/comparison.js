"use strict";
// All views share the report's recorded schedules. No requests or external libraries.
let chart='overview', peer=-1, curveMetric='TCR', selectedTime=null, workload='seconds', loadPage=0;
const compareTabs=()=>[
  ['overview',tr('Overview','指标全览'),'M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z'],
  ['curve',tr('Progress','累计进度'),'M3 3v18h18M5 16h4v-5h4V7h6V4'],
  ['loads',tr('Workload','卫星负载'),'M3 4h18v16H3zM9 4v16m6-16v16M3 10h18M3 15h18'],
  ['diff',tr('Assignments','任务差异'),'M4 5h16v5H4zM4 14h16v5H4zM10 5v5m5 4v5'],
  ['rank',tr('Ranking','指标排名'),'M4 6h16M4 12h11M4 18h6'],
  ['trade',tr('Trade-offs','时间权衡'),'M3 3v18h18M7 14a1.6 1.6 0 1 0 .1 0M12 6a1.6 1.6 0 1 0 .1 0M18 9a1.6 1.6 0 1 0 .1 0'],
  ['table',tr('Table','数据表'),'M3 4h18v16H3zM3 9h18M3 14h18M10 4v16']
];
const planLabel=i=>esc(labelRun(i));
const planMetric=(i,k)=>D.runs[i].m[k];
let showDelta=false;
function comparisonLabel(){
  return chart==='diff'||(showDelta&&['rank','table'].includes(chart))?tr('Reference plan','参考方案'):
    chart==='overview'?tr('Radar plan A','雷达图方案 A'):tr('Highlighted plan','高亮方案');
}
function planSelector(ids){
  const opts=planOrder(eligibleRuns());
  return `<section class="panel pickGroup" id="pickGroup" hidden>
    <div class="pickTools"><strong>${tr('Choose plans','多选方案')}</strong>
    <button id="allPlans">${tr('Select all','全选')}</button><button id="clearPlans">${tr('Clear','清空')}</button>
    <button id="closeGroup">${tr('Cancel','取消')}</button><button id="applyGroup"></button></div>
    <div class="pickGrid">${opts.map(i=>`<label><input type="checkbox" value="${i}" ${ids.includes(i)?'checked':''}><span>${planLabel(i)}</span></label>`).join('')}</div>
  </section>`;
}
function bindPlanSelector(){
  const panel=$('pickGroup'),toggle=$('toggleGroup'),apply=$('applyGroup');
  const inputs=Array.from(panel.querySelectorAll('input'));
  const selection=()=>inputs.filter(el=>el.checked).map(el=>+el.value);
  const count=()=>{
    const n=selection().length;
    apply.disabled=!n;apply.textContent=tr('Apply','应用')+' ('+n+')';
  };
  const open=on=>{
    panel.hidden=!on;toggle.setAttribute('aria-expanded',String(on));
    if(on){for(const el of inputs)el.checked=!chosenPlans||chosenPlans.has(+el.value);count()}
  };
  toggle.onclick=()=>open(panel.hidden);
  $('closeGroup').onclick=()=>open(false);
  $('allPlans').onclick=()=>{for(const el of inputs)el.checked=true;count()};
  $('clearPlans').onclick=()=>{for(const el of inputs)el.checked=false;count()};
  panel.onchange=count;
  apply.onclick=()=>{
    const selected=selection();
    if(!selected.length)return;
    chosenPlans=selected.length===inputs.length?null:new Set(selected);
    if(!selected.includes(runIndex))changePlan(selected[0]);else show('compare');
  };
}
function planOrder(ids){
  // Keep variants of each solver together in the matrices.
  const family=['MIP','Greedy','SA','GA','ACO','ALNS','PPO'];
  const goals=['TP','TCR','TM','BD','ALL'];
  return [...ids].sort((a,b)=>{
    const x=D.runs[a],y=D.runs[b];
    return family.indexOf(x.solver)-family.indexOf(y.solver)||
      x.solver.localeCompare(y.solver)||goals.indexOf(x.objective)-goals.indexOf(y.objective);
  });
}
function formatDiff(k,x,y){
  if(x==null||y==null)return '—';
  const v=(x-y)*(k==='TCR'?100:1);
  return (v>0?'+':'')+fmt(v,k==='TCR'?1:k==='TP'&&Number.isInteger(v)?0:3);
}
function metricScales(){
  // Constant across objective filters. Missing values stay missing; ties share the same colour.
  return Object.fromEntries(metrics.map(k=>{
    const values=D.runs.map(r=>r.m[k]).filter(Number.isFinite);
    const log=k==='RT'&&Math.min(...values)>0&&Math.max(...values)>50*Math.min(...values);
    const tx=log?Math.log10:x=>x;
    const lo=tx(Math.min(...values)),hi=tx(Math.max(...values));
    return [k,{log,value(x){
      if(!Number.isFinite(x))return null;
      if(lo===hi)return 1;
      const fraction=(tx(x)-lo)/(hi-lo);
      return lower(k)?1-fraction:fraction;
    }}];
  }));
}
function tone(f){
  if(f==null)return 'class="void"';
  const steps=['#1b293d','#223855','#27496a','#275979','#236881','#1a747f','#21868a','#38a99e','#50c6b2','#73e4c7'];
  const n=Math.min(9,Math.max(0,Math.floor(f*10)));
  return `style="background:${steps[n]};color:${n<6?'#f0f7ff':'#041b25'}"`;
}
const scaleLegend=(left,right)=>`<span class="scaleKey">${left}<i></i>${right}</span>`;
function sheetHead(title,description,tools=''){
  return `<div class="sheetHead"><div><h2>${title}</h2><p>${description}</p></div>${tools}</div>`;
}
function peerSelect(ids){
  const choices=ids.filter(i=>i!==runIndex);
  return choices.length?`<label class="peerPick">${tr('Radar plan B','雷达图方案 B')}<select id="peer">${select(choices.map(i=>[i,labelRun(i)]),peer)}</select></label>`:'';
}
function peerLegend(){
  return `<div class="pairLegend"><span>${planLabel(runIndex)}</span>${peer>=0?`<span>${planLabel(peer)}</span>`:''}</div>`;
}
function radar(scales){
  const ids=peer<0?[runIndex]:[runIndex,peer];
  const slots=metrics.map((k,j)=>[Math.sin(j*2*Math.PI/5),-Math.cos(j*2*Math.PI/5)]);
  const coords=(j,f)=>slots[j].map(t=>+(112*f*t).toFixed(2));
  const ring=f=>slots.map((_,j)=>coords(j,f).join(',')).join(' ');
  const line=i=>{
    const values=metrics.map(k=>scales[k].value(planMetric(i,k)));
    const pts=values.map((f,j)=>f==null?null:coords(j,f));
    return `<g class="${i===runIndex?'profileRef':'profilePeer'}">
      ${pts.every(Boolean)?`<polygon points="${pts.join(' ')}"/>`:''}
      ${pts.map((pt,j)=>pt?`<circle cx="${pt[0]}" cy="${pt[1]}" r="4" data-hint="${planLabel(i)} · ${metrics[j]}  ${metric(metrics[j],planMetric(i,metrics[j]))}"/>`:'').join('')}
      </g>`;
  };
  return `<svg class="radar" viewBox="-169 -145 338 276" role="img" aria-label="${tr('Relative performance across five metrics','五指标相对表现')}">
    <g class="net">${[1,.75,.5,.25].map(f=>`<polygon points="${ring(f)}"/>`).join('')}
    ${slots.map((_,j)=>`<line x1="0" y1="0" x2="${coords(j,1)[0]}" y2="${coords(j,1)[1]}"/>`).join('')}</g>
    ${[...ids].reverse().map(line).join('')}
    ${metrics.map((k,j)=>`<text x="${coords(j,1.26)[0]}" y="${coords(j,1.16)[1]}" data-hint="${names()[j]}">${k}</text>`).join('')}
    </svg>`;
}
function overview(ids){
  const scales=metricScales(), unit=k=>k==='RT'?' (s)':'';
  const caption=tr('All selected plans. Select a row for radar plan A.','展示已选方案。点击行将其设为雷达图方案 A。');
  const head=metrics.map((k,j)=>`<th scope="col" title="${names()[j]}">${k}${unit(k)} <span>${lower(k)?'↓':'↑'}</span></th>`).join('');
  const rows=ids.map((i,n)=>{
    const split=n>0&&D.runs[ids[n-1]].solver!==D.runs[i].solver;
    return `<tr data-run="${i}" class="${split?'divide ':''}${runIndex===i?'selected':i===peer?'peerRow':''}">
      <th scope="row"><button class="plain" aria-pressed="${i===runIndex}">${planLabel(i)}</button></th>
      ${metrics.map((k,j)=>{
        const x=planMetric(i,k);
        const hint=labelRun(i)+' · '+names()[j]+'  '+metric(k,x);
        const display=k==='RT'&&x!=null?fmt(x,x<1?3:2):metric(k,x);
        return `<td ${tone(scales[k].value(x))} data-hint="${esc(hint)}">${display}</td>`;
      }).join('')}</tr>`;
  }).join('');
  const note=tr('Per metric, the best recorded value is on the outer ring and the worst at the centre.','各轴按全部方案的取值范围归一化，最优在外圈，最差在中心。')+
    (scales.RT.log?tr(' RT uses a log scale.','运行时间采用对数刻度。'):'');
  return `<div class="overviewGrid">
   <section class="panel">${sheetHead(tr('Performance matrix','五指标热力图'),caption,scaleLegend(tr('Lower','较弱'),tr('Better','较优')))}
    <div class="matrixScroll"><table class="heatTable"><thead><tr><th>${tr('Plan','方案')}</th>${head}</tr></thead><tbody>${rows}</tbody></table></div>
    <div class="chartNote">${tr('↑ Higher is better · ↓ Lower is better. Colours compare values within each metric.','↑ 越大越好，↓ 越小越好。颜色只在同一指标内比较。')}</div>
   </section>
   <section class="panel profile">
    ${sheetHead(tr('Metric profile','五维雷达图'),tr('Further out is better.','越靠近外圈，表现越好。'),peerSelect(ids))}
    ${peerLegend()}${radar(scales)}
    <div class="pairsGrid"><div><span>${tr('Metric','指标')}</span><span>${tr('Plan A','方案 A')}</span>${peer<0?'':`<span>${tr('Plan B','方案 B')}</span>`}</div>
    ${metrics.map((k,j)=>`<div><span>${names()[j]} <small>${k}</small></span><span>${metric(k,run.m[k])}</span>${peer<0?'':`<span>${metric(k,planMetric(peer,k))}</span>`}</div>`).join('')}</div>
    <div class="chartNote">${note}</div>
   </section></div>`;
}

function seriesFor(r,k){
  const blocked=new Set(r.blocked);
  const events=r.a.filter(a=>!blocked.has(a[0])).sort((a,b)=>a[3]-b[3]);
  const points=[[0,0]];
  let total=0;
  for(const [i,,,end] of events){
    total+=k==='TP'?T[i].priority:1;
    points.push([end,k==='TCR'?total/T.length:total]);
  }
  return points;
}
function atTime(series,second){
  let lo=0,hi=series.length;
  while(hi-lo>1){
    const mid=(hi+lo)>>1;
    if(series[mid][0]<=second)lo=mid;else hi=mid;
  }
  return series[lo][1];
}
function curve(ids){
  const k=curveMetric;
  const lines=new Map(ids.map(i=>[i,seriesFor(D.runs[i],k)]));
  const ceiling=k==='TP'?Math.max(1,...ids.map(i=>lines.get(i).at(-1)[1])):k==='TCR'?1:T.length;
  const val=x=>k==='TCR'?pct(x):fmt(x);
  const times=[0,.25,.5,.75,1];
  const path=i=>{
    let d='M0 300';
    for(const [second,v] of lines.get(i))d+='H'+(900*second/H).toFixed(2)+'V'+(300*(1-v/ceiling)).toFixed(2);
    const dash=['','7 3','2 3'][Math.floor(i/8)%3];
    return `<path id="tracePath${i}" stroke="${seriesColour(i)}" stroke-dasharray="${dash||'none'}" vector-effect="non-scaling-stroke" d="${d}H900" class="${i===runIndex?'traceMain':'traceSeries'}"/>`;
  };
  const choices=[['TCR',tr('Completion rate','任务完成率')],['TP',tr('Task profit','任务收益')],['count',tr('Completed tasks','完成任务数')]];
  const title=tr('Cumulative observations','累计观测进度');
  const order=ids.filter(i=>i!==runIndex).concat(runIndex);
  const html=`<div class="curveGrid"><section class="panel">
   ${sheetHead(title,tr('Each line is one plan. Drag the cursor to compare all values at a time.','一条曲线代表一份方案。拖动游标，查看同一时刻的各方案数值。'),`<select id="curveMetric" aria-label="${title}">${select(choices,k)}</select>`)}
   <div class="trace">
    ${times.map(f=>`<span class="tickY" style="bottom:${100*f}%">${val(f*ceiling)}</span>
      <span class="tickX" style="left:${100*f}%">${fmt(f*H/3600,Number.isInteger(f*H/3600)?0:2)} h</span>`).join('')}
    <svg viewBox="0 0 900 300" preserveAspectRatio="none" role="img" aria-label="${title}">${order.map(path).join('')}</svg>
    <i id="tracePointer"></i>${order.map(i=>`<span id="traceDot${i}" style="background:${seriesColour(i)}" class="traceDot${i===runIndex?' activeDot':''}"></span>`).join('')}
    <input id="traceRange" type="range" min="0" max="${H}" value="${selectedTime??H/2}" step="1" aria-label="${tr('Time in scenario','场景内时刻')}">
   </div>
   <div class="timeStrip"><time id="traceStamp"></time><span>${tr('Range','取值范围')} <b id="traceSpread"></b></span></div>
   <div class="chartNote">${tr('Elapsed time since the start of the scenario. Only completed observations count.','横轴为场景内经过的时间，按曝光结束时刻累计。')}</div>
  </section><section class="panel">
   ${sheetHead(tr('At the cursor','游标时刻对比'),tr('Hover or focus a row to isolate its curve.','悬停或聚焦方案名可突出对应曲线。'))}
   <div class="traceList">${ids.map(i=>`<button data-run="${i}" id="traceKey${i}" class="${i===runIndex?'selected':''}"><span><svg width="22" height="10" aria-hidden="true"><line x1="0" y1="5" x2="22" y2="5" stroke="${seriesColour(i)}" stroke-width="3" stroke-dasharray="${['none','7 3','2 3'][Math.floor(i/8)%3]}"/></svg>${planLabel(i)}</span><b id="traceResult${i}"></b></button>`).join('')}</div>
  </section></div>`;
  function bind(){
    const highlight=idx=>{
      for(const j of ids){
        $('tracePath'+j).style.opacity=idx==null?'':idx===j?'1':'.09';
        $('traceDot'+j).style.opacity=idx==null||idx===j?'1':'.09';
      }
    };
    for(const i of ids){
      const btn=$('traceKey'+i);
      btn.onpointerenter=btn.onfocus=()=>highlight(i);
      btn.onpointerleave=btn.onblur=()=>highlight(null);
    }
    $('curveMetric').onchange=e=>{curveMetric=e.target.value;compare()};
    const input=$('traceRange');
    function update(){
      const s=selectedTime=+input.value;
      $('tracePointer').style.left=100*s/H+'%';
      $('traceStamp').textContent=stamp(s)+' UTC';
      input.setAttribute('aria-valuetext',stamp(s)+' UTC');
      let max=-Infinity,min=Infinity;
      for(const [i,series] of lines){
        const v=atTime(series,s);
        $('traceResult'+i).textContent=val(v);
        min=Math.min(min,v);max=Math.max(max,v);
        $('traceDot'+i).style.left=100*s/H+'%';
        $('traceDot'+i).style.bottom=100*v/ceiling+'%';
      }
      $('traceSpread').textContent=val(min)+' – '+val(max);
    }
    input.oninput=update;
    update();
  }
  return {html,bind};
}

function loadTable(ids){
  const size=20,sec=workload==='seconds';
  const unit=sec?tr('Exposure (s)','曝光秒数'):tr('Tasks','任务数');
  const totals=ids.map(i=>{
    const cols=Array(S.length).fill(0);
    for(const [,sat,b,e] of D.runs[i].a)cols[sat]+=sec?e-b:1;
    return cols;
  });
  const max=totals.reduce((m,v)=>v.reduce((a,b)=>Math.max(a,b),m),0);
  const first=loadPage*size;
  const sats=S.slice(first,first+size).map((_,j)=>j+first);
  const pages=Array.from({length:Math.ceil(S.length/size)},(_,j)=>[j,`${j*size+1}–${Math.min((j+1)*size,S.length)}`]);
  const head=`<div class="filter">${pages.length>1?`<select id="loadPage" aria-label="${tr('Satellite group','卫星分组')}">${select(pages,loadPage)}</select>`:''}
    <select id="workload" aria-label="${tr('Measure','指标')}">${select([['seconds',tr('Exposure (s)','曝光秒数')],['count',tr('Tasks','任务数')]],workload)}</select></div>`;
  return `<section class="panel">
    ${sheetHead(tr('Workload by satellite','各卫星观测负载'),tr('Each cell is the scheduled load for one satellite, including cloud-blocked observations.','每格表示一颗卫星在该方案中的计划负载，含已安排但受云遮挡的观测。'),head)}
    <div class="matrixScroll"><table class="heatTable loadsTable"><thead><tr><th>${unit}</th>
     ${sats.map(j=>`<th title="${esc(S[j].id)}"><span>${esc(idName(j))}</span></th>`).join('')}</tr></thead><tbody>
     ${ids.map((i,n)=>`<tr class="${i===runIndex?'selected ':''}${n&&D.runs[i].solver!==D.runs[ids[n-1]].solver?'divide':''}" data-run="${i}">
      <th scope="row"><button class="plain">${planLabel(i)}</button></th>
      ${sats.map(j=>{
        const x=totals[n][j],v=fmt(x,Number.isInteger(x)?0:1);
        return `<td ${tone(max?x/max:0)} data-hint="${planLabel(i)} · ${esc(S[j].id)}&#10;${unit}: ${v}">${v}</td>`;
      }).join('')}</tr>`).join('')}
    </tbody></table></div>
    <div class="chartNote row">${tr('Same scale across satellites.','所有卫星使用相同色标。')}${scaleLegend('0',fmt(max)+(sec?' s':''))}</div></section>`;
}
function differences(r){
  // Disjoint categories: satellite changes take priority over time changes.
  const result=[0,0,0,0,0];
  for(const [task,sat,begin,end] of r.a){
    const base=byTask.get(task);
    const type=!base?3:base[1]!==sat?2:base[2]!==begin||base[3]!==end?1:0;
    result[type]++;
  }
  result[4]=byTask.size-result[0]-result[1]-result[2];
  return result;
}
function differenceChart(ids){
  const keys=cn?['同星同时段','同星改时段','更换卫星','仅该方案','仅参考方案']:['Unchanged','Retimed','Reassigned','Plan only','Reference only'];
  const shade=['#5ee2c5','#80b4ff','#b29aff','#ffc36c','#f489a5'];
  return `<section class="panel">
    ${sheetHead(tr('Assignment differences','任务安排差异'),tr('Compared with ','对照 ')+planLabel(runIndex)+tr('. Bar length shows the union of scheduled tasks.','。条形长度为两份方案安排过的任务并集。'))}
    <div class="diffLegend">${keys.map((x,j)=>`<span><i style="background:${shade[j]}"></i>${x}</span>`).join('')}</div>
    <div class="matrixScroll"><div class="diffSheet">
    <div class="diffRow diffTop"><span>${tr('Plan','方案')}</span><span class="row"><span>0</span><span>${fmt(T.length)} ${tr('tasks','个任务')}</span></span>
     ${keys.map(k=>`<span>${k}</span>`).join('')}</div>
    ${ids.map(i=>{
      const counts=differences(D.runs[i]);
      const hint=keys.map((k,j)=>k+': '+counts[j]).join('\n');
      return `<button class="diffRow ${runIndex===i?'selected':''}" data-run="${i}" data-hint="${planLabel(i)}&#10;${esc(hint)}">
       <span>${planLabel(i)}</span><span class="diffBar">${counts.map((n,j)=>`<i style="width:${100*n/T.length}%;background:${shade[j]}"></i>`).join('')}</span>
       ${counts.map((x,j)=>`<span style="color:${x?shade[j]:'#879db6'}">${fmt(x)}</span>`).join('')}</button>`;
    }).join('')}</div></div>
    <div class="chartNote">${tr('A task with both a satellite and a time change counts only as reassigned. Tasks absent from both plans are excluded.','卫星和时间都改变的任务只计入“更换卫星”。两份方案均未安排的任务不计入图中。')}</div></section>`;
}

function ranking(ids){
  const top=Math.max(0,...ids.map(i=>D.runs[i].m[sort]??0));
  const ref=showDelta?run.m[sort]:null;
  const diff=x=>formatDiff(sort,x,ref);
  const width=x=>top&&x!=null?100*x/top:0;
  return `<div class="rankingView">
    <div class="rankLine axis"><span>${names()[metrics.indexOf(sort)]} ${lower(sort)?'↓':'↑'}</span>
    <span class="row"><span>0</span><span>${metric(sort,top)}</span></span><span>${sort}</span><span>${showDelta?'Δ '+sort:tr('Rank','名次')}</span></div>
    ${ids.map(i=>{
      const x=D.runs[i].m[sort],sel=i===runIndex;
      const rank=x==null?'—':1+ids.filter(n=>planMetric(n,sort)!=null&&(lower(sort)?planMetric(n,sort)<x:planMetric(n,sort)>x)).length;
      return `<button data-run="${i}" class="rankLine ${sel?'chosen':''}" title="${esc(labelRun(i))} · ${metric(sort,x)}">
        <span>${esc(labelRun(i))}</span>
        <span class="barScale"><i style="width:${width(x)}%"></i>${ref!=null&&ref<=top?`<b style="left:${width(ref)}%"></b>`:''}</span>
        <strong>${metric(sort,x)}</strong><span>${showDelta?(sel?tr('Ref','参考'):diff(x)):rank}</span></button>`
    }).join('')}</div>`;
}
function tradeoff(ids){
  const yKey=sort==='RT'?'TP':sort;
  const valid=ids.filter(i=>D.runs[i].m.RT!=null&&D.runs[i].m[yKey]!=null);
  if(!valid.length)return `<p class="pad muted">${tr('No plans have both metrics.','没有同时记录两项指标的方案。')}</p>`;
  const xs=valid.map(i=>D.runs[i].m.RT),ys=valid.map(i=>D.runs[i].m[yKey]);
  const log=Math.min(...xs)>0&&Math.max(...xs)>50*Math.min(...xs);
  const tx=x=>log?Math.log10(x):x;
  function scale(values){
    const lo=Math.min(...values),hi=Math.max(...values);
    const pad=(hi-lo||Math.abs(hi)||1)*.10;
    return [Math.max(0,lo-pad),hi+pad];
  }
  const [x0,x1]=scale(xs),[y0,y1]=scale(ys);
  // Keep the padding around dots without labelling rates above 100%.
  const top=yKey==='TCR'?Math.min(1,y1):y1;
  const xsAt=f=>log?10**(tx(x0||Math.min(...xs)*.8)*(1-f)+tx(x1)*f):x0+(x1-x0)*f;
  const ticks=[0,.25,.5,.75,1];
  const title=i=>labelRun(i)+' · RT '+metric('RT',D.runs[i].m.RT)+' · '+yKey+' '+metric(yKey,D.runs[i].m[yKey]);
  const efficient=valid.map((i,j)=>!valid.some((p,l)=>{
    const dv=(ys[l]-ys[j])*(lower(yKey)?-1:1);
    return xs[l]<=xs[j]&&dv>=0&&(xs[l]<xs[j]||dv>0);
  }));
  const mark=i=>(i===runIndex?'chosen ':'')+(efficient[valid.indexOf(i)]?'efficient':'');
  const coords=valid.map((i,j)=>[100*(tx(xs[j])-tx(xsAt(0)))/(tx(x1)-tx(xsAt(0))),100*(ys[j]-y0)/(y1-y0)]);
  const front=coords.filter((p,j)=>efficient[j]).sort((a,b)=>a[0]-b[0]);
  return `<div class="trade">
    <div><h3>${names()[metrics.indexOf(yKey)]} · ${yKey} ${lower(yKey)?'↓':'↑'}</h3>
    <div class="plot" style="background-size:25% ${25*(top-y0)/(y1-y0)}%;background-position:left bottom">
      <svg class="front" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
      <polyline points="${front.map(([x,y])=>x+','+(100-y)).join(' ')}" vector-effect="non-scaling-stroke"/></svg>
      ${ticks.map(f=>`<span class="tickX" style="left:${100*f}%">${fmt(xsAt(f),x1>100&&xsAt(f)>5?1:3)}</span>
      <span class="tickY" style="bottom:${100*f*(top-y0)/(y1-y0)}%">${metric(yKey,y0+(top-y0)*f)}</span>`).join('')}
      ${valid.map((i,j)=>{
        const [x,y]=coords[j];
        return `<button data-run="${i}" class="plotDot ${mark(i)}" data-hint="${esc(title(i))}" aria-label="${esc(title(i))}" style="left:${x}%;bottom:${y}%">${j+1}</button>`
      }).join('')}
    </div>
    <div class="plotLabel">${tr('Runtime (s)','运行时间（秒）')} ↓ ${log?tr('· log scale','· 对数轴'):''}</div></div>
    <div class="plotKey">${valid.map((i,j)=>`<button class="${mark(i)}" data-run="${i}" title="${esc(title(i))}"><b>${j+1}</b><span>${esc(labelRun(i))}<small>${metric('RT',xs[j])} · ${yKey} ${metric(yKey,ys[j])}</small></span></button>`).join('')}</div>
  </div>`;
}
function resultTable(ids){
  const max=Math.max(0,...ids.map(i=>D.runs[i].m[sort]||0));
  const rows=ids.map(i=>{
    const r=D.runs[i],x=r.m[sort],base=run.m[sort];
    const diff=formatDiff(sort,x,base);
    const common=showDelta&&r.a.reduce((n,a)=>n+Number(byTask.has(a[0])),0);
    return `<tr class="clickable ${runIndex===i?'chosen':''}" data-run="${i}"><td><button title="${esc(r.file)}" class="plain">${esc(labelRun(i))}</button></td>
    ${metrics.map(k=>`<td class="num ${k===sort?'high':''}">${metric(k,r.m[k])}</td>`).join('')}
    ${showDelta?`<td class="num">${diff}</td>`:''}<td class="ranking"><div class="track"><i style="width:${max&&x!=null?100*x/max:0}%"></i></div></td>${showDelta?`<td class="num">${r.a.length-common} / ${byTask.size-common}</td>`:''}</tr>`
  }).join('');
  return `<div class="scroller"><table><thead><tr><th>${tr('Plan','方案')}</th>
    ${metrics.map((k,i)=>`<th class="num"><button class="plain ${sort===k?'high':''}" title="${names()[i]}" data-sort="${k}">${k}${k==='RT'?' (s)':''} ${lower(k)?'↓':'↑'}</button></th>`).join('')}
    ${showDelta?`<th class="num">Δ ${sort}</th>`:''}<th>${sort} · ${tr('relative to max','相对最大值')}</th>${showDelta?`<th class="num">${tr('Added / dropped','新增 / 缺少')}</th>`:''}</tr></thead><tbody>${rows}</tbody></table></div>`;
}

function definitions(){
  return `<details><summary>${tr('Metric definitions and data sources','指标定义与数据来源')}</summary>
    <p>${tr('TP is the sum of completed task priorities. TCR divides the completed task count by all tasks. A cloud mask affects these two outcomes, not exposure time.','TP 为完成任务的优先级之和，TCR 为完成任务数占全部任务的比例。启用云掩膜时，两个指标采用实际成功观测结果，曝光时长不变。')}</p>
    <p>${tr('BD measures workload balance by exposure duration. TM is the mean normalised time to start, counting unassigned tasks at the horizon end. RT is the recorded solver runtime in seconds.','BD 按观测时长衡量负载均衡度。TM 是任务开始时间相对于时域的平均归一化值，未安排的任务按时域结束计。RT 为记录的求解时间（秒）。')}</p>
    <p>${tr('Added / dropped counts the scheduled task IDs unique to this plan and to the reference plan, respectively, before cloud losses.','新增 / 缺少分别统计本方案独有和参考方案独有的已安排任务数，按任务编号比较，不扣除云层遮挡。')}</p>
    <p>${tr('A plan is non-dominated when no other filtered plan is at least as good on both runtime and the selected metric and strictly better on one of them.','在当前筛选范围内，如果没有其他方案在运行时间和所选指标上都不差于该方案，且至少有一项更优，则该方案为非支配方案。')}</p>
    <p>${tr('The values come from each saved plan. ALL denotes equal objective weights. Missing values are not ranked.','数据来自每个方案文件。ALL 表示各目标等权。缺失值不参与排序。')}</p><p>${esc(run.file)}</p>
    <p>${[run.seed!=null?'Seed: '+esc(run.seed):'',run.gap!=null?'MIP gap: '+pct(run.gap):'',run.version?'Version: '+esc(run.version):''].filter(Boolean).join(' · ')}</p>
    </details>`;
}

function metricPanel(ids){
  const title={rank:tr('Metric ranking','指标排名'),trade:tr('Runtime and performance','运行时间与方案表现'),table:tr('Recorded results','指标数据表')}[chart];
  const note=chart==='trade'?tr('The dashed line joins the non-dominated plans. Use the legend to select overlapping points.','金色虚线连接当前筛选范围内的非支配方案。散点重叠时可从图例选取。'):
    !showDelta?tr('All selected plans. Use the metric selector to change the ordering.','展示已选方案，切换指标可调整排序。'):
    'Δ '+sort+' = '+tr('plan minus ','本方案减去 ')+planLabel(runIndex)+(sort==='TCR'?tr(' (percentage points)','（百分点）'):'');
  const fields=metrics.filter(k=>chart!=='trade'||k!=='RT');
  const picker=`<div class="metricTools">${chart==='trade'?'':`<button id="deltaMode" aria-pressed="${showDelta}">${tr('Show differences','显示差值')}</button>`}<select id="metric" aria-label="${tr('Metric','指标')}">${select(fields.map(k=>[k,names()[metrics.indexOf(k)]+' · '+k]),sort)}</select></div>`;
  const body=chart==='trade'?tradeoff(ids):chart==='rank'?ranking(ids):resultTable(ids);
  return `<section class="panel">${sheetHead(title,note,picker)}${body}</section>`;
}
function compare(){
  tip();
  // Switching plans on another screen may leave the previous filter out of date.
  if(objective&&run.objective!==objective)objective='';
  if(chart==='trade'&&sort==='RT'){sort='TP';reverse=false}
  const ids=sortedRuns(), ordered=planOrder(ids);
  $('planLabel').textContent=comparisonLabel();
  $('plan').innerHTML=select(ordered.map(i=>[i,labelRun(i)]),runIndex);
  if(chart==='overview'&&(!ids.includes(peer)||peer===runIndex)){
    const candidates=ids.filter(i=>i!==runIndex);
    candidates.sort((a,b)=>(planMetric(b,'TP')??-Infinity)-(planMetric(a,'TP')??-Infinity)||
      (planMetric(a,'RT')??Infinity)-(planMetric(b,'RT')??Infinity));
    peer=candidates[0]??-1;
  }
  const options=[['',tr('All objectives','全部优化目标')],...[...new Set(D.runs.map(r=>r.objective).filter(Boolean))].map(k=>[k,k])];
  const tabs=compareTabs().map(([k,v,path])=>`<button data-chart="${k}" aria-pressed="${chart===k}">
    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="${path}"/></svg>${v}</button>`).join('');
  const scroll=$('chartTabs')?.scrollLeft||0;
  const scroller=$('other').querySelector('.matrixScroll,.rankingView,.scroller');
  const reuseScroll=$('other').dataset.mode===chart&&scroller&&{top:scroller.scrollTop,left:scroller.scrollLeft};
  const trace=chart==='curve'?curve(ordered):null;
  const body=trace?trace.html:chart==='overview'?overview(ordered):chart==='diff'?differenceChart(ordered):
     chart==='loads'?loadTable(ordered):metricPanel(ids);
  $('other').dataset.mode=chart;
  $('other').innerHTML=`<div class="compareWrap">
    <div class="compareBar"><div id="chartTabs">${tabs}</div><div class="compareFilter">
      <button id="toggleGroup" aria-expanded="false" aria-controls="pickGroup">${tr("Plans","多选方案")} · ${ids.length}/${eligibleRuns().length}</button>
      <select id="objective" aria-label="${tr('Objective','优化目标')}">${select(options,objective)}</select>
    </div></div>
    ${planSelector(ids)}
    ${body}
    <div class="panel methodNotes">${definitions()}</div>
  </div>`;
  bindPlanSelector();
  if(reuseScroll){
    const next=$('other').querySelector('.matrixScroll,.rankingView,.scroller');
    next.scrollTop=reuseScroll.top;next.scrollLeft=reuseScroll.left;
  }
  $('chartTabs').scrollLeft=scroll;
  $('chartTabs').onclick=e=>{
    const b=e.target.closest('[data-chart]');
    if(!b||chart===b.dataset.chart)return;
    chart=b.dataset.chart;compare();
    $('chartTabs').querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  };
  $('objective').onchange=e=>{
    objective=e.target.value;chosenPlans=null;
    if(objective&&run.objective!==objective)changePlan(sortedRuns()[0]);
    else compare();
  };
  if($('metric'))$('metric').onchange=e=>{sort=e.target.value;reverse=false;compare()};
  if($('deltaMode'))$('deltaMode').onclick=()=>{showDelta=!showDelta;compare()};
  if($('peer'))$('peer').onchange=e=>{peer=+e.target.value;compare()};
  if($('workload'))$('workload').onchange=e=>{workload=e.target.value;compare()};
  if($('loadPage'))$('loadPage').onchange=e=>{loadPage=+e.target.value;compare()};
  if(chart==='trade'){
    for(const el of $('other').querySelectorAll('.trade [data-run]')){
      const highlight=on=>{for(const p of $('other').querySelectorAll('.trade [data-run="'+el.dataset.run+'"]'))p.classList.toggle('highlight',on)};
      el.onpointerenter=el.onfocus=()=>highlight(true);
      el.onpointerleave=el.onblur=()=>highlight(false);
    }
  }
  if(trace)trace.bind();
}
