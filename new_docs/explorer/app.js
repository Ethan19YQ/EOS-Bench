"use strict";
const $=id=>document.getElementById(id);
const scenarios=globalThis.EOS_CATALOG?.scenarios||[];
let sceneIndex=0,D=null,T=[],S=[],start=0,H=0,globe=null,land=null,loadRequest=0;
let chosenPlans=null;
function readPacket(file){
  return new Promise((resolve,reject)=>{
    const script=document.createElement('script');
    const fail=()=>{script.remove();reject(new Error(file))};
    script.src=file;
    script.onload=()=>{
      const data=script.eosPacket;
      script.remove();
      if(data)resolve(data);else reject(new Error(file));
    };
    script.onerror=fail;
    document.head.appendChild(script);
  });
}
const fmt=(n,d=0)=>n==null?'—':n.toLocaleString('en-GB',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=n=>n==null?'—':fmt(n*100,1)+'%';
const esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const idName=i=>S[i].id.replace(/_\d{4,6}$/,'').replaceAll('_',' ');
const iso=t=>new Date(start+1000*t).toISOString();
const clock=t=>iso(t).slice(11,19);
const stamp=t=>(iso(t).slice(0,10)===iso(0).slice(0,10)?'':iso(t).slice(5,10)+' ')+clock(t);
const tick=t=>(H>86400?iso(t).slice(5,10)+' ':'')+clock(t).slice(0,5);
let cn=globalThis.navigator?.language?.startsWith('zh')||false;
const tr=(en,zh)=>cn?zh:en;
const icons={
  globe:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M2 12h20 M12 2C6 7 6 17 12 22C18 17 18 7 12 2',
  timeline:'M3 4v16h18 M7 6h7v2H7z M13 11h8v2h-8z M8 16h9v1H8z',
  tasks:'M9 5h12M9 12h12M9 19h12M2 5l1 1 2-2M2 12l1 1 2-2M2 19l1 1 2-2',
  compare:'M4 20V9h4v11zM11 20V3h4v17zM18 20V13h3v7z',
  difficulty:'M3 19h18M3 5v14M4 15l5-6 4 3 7-8M15 4h5v5',
  export:'M12 3v12m-5-5 5 5 5-5 M4 15v5h16v-5',
  sat:'m8 8 5-5 8 8-5 5zM12 4 9 1 5 5l3 3m12 4 3 3-4 4-3-3M8 11l-2 2 5 5 2-2M2 13a9 9 0 0 0 9 9',
  target:'M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M1 12h6m10 0h6M12 1v6m0 10v6M13 12a1 1 0 1 1-2 0 1 1 0 0 1 2 0',
  time:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2',
  layers:'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  label:'M3 3h9l10 10-9 9L3 12zM9 8a1 1 0 1 1-2 0 1 1 0 1 1 2 0',
  plus:'M5 12h14M12 5v14',minus:'M5 12h14',reset:'M3 10a9 9 0 1 1 1 7 M3 4v6h6',
  play:'M7 4v16l13-8z', pause:'M6 4h4v16H6zM14 4h4v16h-4z',close:'M6 6l12 12M18 6 6 18',
  window:'M4 5h16v14H4zM4 10h16M10 10v9'
};
const icon=(k,n=18)=>`<svg width="${n}" height="${n}" viewBox="0 0 24 24" fill="${['play','pause'].includes(k)?'currentColor':'none'}" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[k]}"/></svg>`;
const colors=['#52e5c0','#ffb666','#9fafd0','#fa7e9b','#87c1ff'];
const dot=i=>`<i class="dot" style="--c:${colors[i]}"></i>`;
const statuses=()=>[tr('Scheduled','已安排'),tr('Unscheduled','未安排'),tr('No window','无窗口'),tr('Cloud blocked','云层遮挡'),tr('Available','有窗口')];
const metrics=['TP','TCR','BD','TM','RT'];
const names=()=>[tr('Task profit','任务收益'),tr('Completion rate','任务完成率'),tr('Balance degree','负载均衡度'),tr('Timeliness','时效指标'),tr('Runtime','运行时间')];
const metric=(k,v)=>v==null?'—':k==='TCR'?pct(v):k==='RT'?fmt(v,3)+' s':k==='TP'?fmt(v,Number.isInteger(v)?0:2):fmt(v,3);
const runName=r=>[r.solver,r.objective,r.weather?tr('Cloud ','云量 ')+pct(r.weather.blocked_fraction):''].filter(Boolean).join(' · ');
const labelRun=i=>{const name=runName(D.runs[i]);return D.runs.filter(r=>runName(r)===name).length>1?name+' #'+(i+1):name};
const select=(values,value)=>values.map(([k,v])=>`<option value="${esc(k)}" ${String(value)===String(k)?'selected':''}>${esc(v)}</option>`).join('');
let view='orbit',runIndex=0,run,byTask,bySat,state,counts,loadKind='count',focus=-1;
let t=0,playing=false,last=0,zoom=1,offset=0,sort='TP',reverse=false,filter='all',q='',page=0,satFilter=-1,objective='';
const screens=()=>({orbit:tr('Orbit view','轨道视图'),timeline:tr('Timeline','甘特图'),tasks:tr('Tasks','任务明细'),compare:tr('Comparison','方案对比'),difficulty:tr('Difficulty','场景难度')});
function initRun(){
  run=D.runs[runIndex];
  byTask=new Map();bySat=S.map(()=>[]);
  for(const a of run?.a||[]){byTask.set(a[0],a);bySat[a[1]].push(a)}
  const blocked=new Set(run?.blocked||[]);
  state=T.map((task,i)=>blocked.has(i)?3:byTask.has(i)?0:!task.windows?2:run?1:4);
  counts=colors.map((_,i)=>state.filter(x=>x===i).length);
  focus=-1;page=0;
}
function tip(e,message){
  const el=$('tip');
  el.hidden=!message;
  if(!message)return;
  el.textContent=message;
  el.style.left=Math.max(4,Math.min(innerWidth-el.offsetWidth-8,e.clientX+13))+'px';
  el.style.top=Math.max(4,Math.min(innerHeight-el.offsetHeight-8,e.clientY+14))+'px';
}
function issue(i){
  return {window:tr('Outside access window','未匹配到观测窗口'),sampling:tr('Missing orbit sample','轨道采样不足'),elevation:tr('Ground elevation too low','地面仰角过低'),attitude:tr('Attitude limit exceeded','姿态角超限')}[run?.issues?.[i]];
}
function taskTip(i){
  const a=byTask.get(i);
  return T[i].id+' · '+(issue(i)||statuses()[state[i]])+'\n'+tr('Priority ','优先级 ')+T[i].priority+' · '+T[i].windows+tr(' windows',' 个窗口')+(a?'\n'+idName(a[1])+'  '+stamp(a[2])+' – '+clock(a[3]):'');
}
const makeGlobe=data=>createGlobe($('earth'),data,h=>h.task!=null?detail(h.task):focusSat(h.sat),(h,e)=>{
  tip(e,!h?'':h.task!=null?taskTip(h.task):S[h.sat].id+'\n'+fmt(h.geo[2],1)+' km · '+bySat[h.sat].length+tr(' tasks',' 项任务'))
});
function heading(){
  const all=view==='difficulty',onCompare=view==='compare';
  const n=Object.keys(run?.issues||{}).length;
  $('audit').hidden=all||(!n&&!D?.archive);
  $('audit').textContent=(D?.archive?tr('Archive: the original windows disagree with the UTC orbits. ','历史示例：原始窗口与 UTC 轨道不一致。'):'')+
    (n?tr(n+' exposures failed verification. Metrics are as recorded. ',n+' 次观测未通过核验，指标保留原始记录。'):'')+
    (D?.archive?tr('Use the UTC instances in the public explorer for verified tracks.','可在公开演示页中查看已核验轨迹的 UTC 实例。'):'');
  document.documentElement.lang=cn?'zh-CN':'en';
  $('lang').textContent=cn?'EN':'中文';
  $('title').textContent=screens()[view];
  $('title').title=all?'':D.name;
  if(view==='compare')$('title').textContent=tr('Schedule comparison','方案对比');
  if(view==='difficulty')$('title').textContent=tr('Scenario difficulty','场景难度');
  $('meta').innerHTML=all?`<span>${icon('layers',16)}${scenarios.length} ${tr('scenarios','个场景')}</span><span>${icon('target',16)}${tr('5 task descriptors','5 项任务侧指标')}</span><span>${icon('sat',16)}${tr('5 satellite descriptors','5 项卫星侧指标')}</span>`:[['sat',fmt(S.length)+tr(' satellites',' 颗卫星')],['target',fmt(T.length)+tr(' tasks',' 个任务')],['time',fmt(H/3600,H%3600?2:0)+' h'],['window',fmt(D.windows)+tr(' windows',' 个窗口')]].map(([k,v])=>`<span>${icon(k,16)}${v}</span>`).join('');
  $('nav').innerHTML=Object.entries(screens()).map(([k,v])=>`<button data-tab="${k}" class="${view===k?'on':''}" aria-pressed="${view===k}">${icon(k==='orbit'?'globe':k)}${v}</button>`).join('');
  const options=scenarios.map((s,i)=>[i,sceneName(s)]);
  $('scenePicker').hidden=all||scenarios.length<2;
  $('sceneLabel').textContent=tr('Scenario','当前场景');
  $('scenarioPick').innerHTML=select(options,sceneIndex);
  $('picker').hidden=!run||all;
  $('planLabel').textContent=onCompare?comparisonLabel():tr('Schedule','调度方案');
  const list=onCompare&&run?planOrder(sortedRuns()):(D?.runs||[]).map((r,i)=>i);
  $('plan').innerHTML=select(list.map(i=>[i,labelRun(i)]),runIndex);
  $('plan').title=run?.file||'';
  $('export').innerHTML=icon('export')+'<span>'+tr('Export CSV','导出 CSV')+'</span>';
  $('export').title=tr('Export ','导出')+(['compare','difficulty'].includes(view)?screens()[view]:screens().tasks);
  $('export').disabled=!all&&!run&&['timeline','compare'].includes(view);
  $('foot').innerHTML=all?'<span>EOS-Bench · '+tr('Instance descriptors','实例难度指标')+'</span><span>EOS-Bench · Characterisation</span>':`<span>${esc(D.name)} · ${iso(0).slice(0,10)} · UTC</span><span>${D.runs.length} ${tr('plans','份方案')}${D.trackSource?' · '+tr('Tracks: ','轨道：')+esc(D.trackSource):''}</span>`;
}
function score(){
  const m=run?.m;
  const pairs=m?['TP','BD','TM','RT'].map(k=>[names()[metrics.indexOf(k)]+' · '+k,metric(k,m[k])]):
    [[tr('Satellites with windows','有窗口的卫星'),S.filter(s=>s.windows).length],[tr('Total priority','总优先级'),fmt(T.reduce((v,x)=>v+x.priority,0))]];
  const done=run?counts[0]:counts[4];
  $('score').innerHTML=`<div class="row"><h2>${run?tr('Plan performance','方案表现'):tr('Task coverage','任务覆盖')}</h2><span class="muted">${run?'TCR':''}</span></div>
    <div class="row scoreline"><strong class="bignum">${pct(m?m.TCR:done/T.length)}</strong>
    <span class="muted">${fmt(done)} / ${fmt(T.length)} ${run?tr('completed','已完成'):tr('accessible','可观测')}</span></div>
    <div class="track"><i style="width:${100*done/T.length}%"></i></div>
    ${run?.weather?`<p class="muted">${run.a.length} ${tr('planned','已安排')} · ${counts[3]} ${tr('blocked','被遮挡')}</p>`:''}
    <div class="kpis">${pairs.map(([k,v])=>`<div><span class="muted">${k}</span><b>${v}</b></div>`).join('')}</div>`;
}
function fleet(){
  const opts=run?[['count',tr('Tasks','任务数')],['seconds',tr('Exposure (s)','曝光秒数')],['windows',tr('Windows','窗口数')]]:[['windows',tr('Windows','窗口数')]];
  if(!run)loadKind='windows';
  $('fleetHead').innerHTML=`<div class="row"><h2>${tr('Satellite load','卫星负载')}</h2><select aria-label="${tr('Load metric','负载指标')}" id="loadKind">${select(opts,loadKind)}</select></div>`;
  $('loadKind').onchange=e=>{loadKind=e.target.value;fleet()};
  const list=S.map((s,i)=>[i,loadKind==='count'?bySat[i].length:loadKind==='windows'?s.windows:bySat[i].reduce((v,a)=>v+a[3]-a[2],0)]).sort((a,b)=>b[1]-a[1]);
  const max=list[0][1]||1;
  $('loads').innerHTML=list.map(([i,n])=>`<button data-sat="${i}" title="${esc(S[i].id)} · ${S[i].windows} ${tr('windows','窗口')}" class="load ${focus===i?'active':''}"><span>${esc(idName(i))}</span><span class="track"><i style="width:${100*n/max}%"></i></span><b>${!S[i].windows&&!n?tr('N/A','无窗'):fmt(n)}</b></button>`).join('');
}

function focusSat(i){
  focus=focus===i?-1:i;
  globe.satellite(focus);
  $('focus').hidden=focus<0;
  if(focus>=0){
    const s=S[i];
    $('focus').innerHTML=`<b>${esc(s.id)}</b> <button class="plain" data-sat="${i}" aria-label="${tr('Close','关闭')}">${icon('close',15)}</button>
      <div>${s.windows} ${tr('windows','个窗口')} · ${bySat[i].length} ${tr('scheduled','项安排')}</div>
      ${bySat[i].length?`<button class="plain high" id="inspectSat">${tr('View tasks','查看任务')}</button>`:''}`;
    if($('inspectSat'))$('inspectSat').onclick=()=>{satFilter=i;q='';filter='all';page=0;show('tasks')};
  }
  for(const btn of $('loads').children)btn.classList.toggle('active',Number(btn.dataset.sat)===focus);
}
function playback(){
  $('tools').innerHTML=[['plus',tr('Zoom in','放大')],['minus',tr('Zoom out','缩小')],['reset',tr('Reset view','恢复视角')],...(D.tracks?[['layers',tr('Orbit paths','轨迹')],['label',tr('Satellite labels','卫星名称')]]:[])].map(([i,n])=>`<button data-tool="${i}" title="${n}" aria-label="${n}" class="${['layers','label'].includes(i)?'enabled':''}">${icon(i)}</button>`).join('');
  for(const key of ['layers','label']){
    const button=$('tools').querySelector('[data-tool="'+key+'"]');
    if(button)button.classList.toggle('enabled',layers[key]);
  }
  $('legend').innerHTML=counts.map((n,i)=>n?`<span class="key">${dot(i)}${statuses()[i]} · ${fmt(n)}</span>`:'').join('')+(D.tracks?`<span class="key">${icon('sat',15)}${tr('Satellite','卫星')}</span>`:'');
  const bars=Array(96).fill(0);
  for(const a of run?.a||[])bars[Math.min(95,Math.floor(a[2]*96/H))]++;
  const max=Math.max(...bars,1);
  $('hist').innerHTML=bars.map(n=>`<i style="height:${n/max*100}%"></i>`).join('');
  $('ticks').innerHTML=Array.from({length:H>86400?3:5},(_,i)=>`<span>${tick(H*i/(H>86400?2:4))}</span>`).join('');
  $('cursor').max=H;
  $('cursor').setAttribute('aria-label',tr('Playback time','回放时间'));
  $('speed').setAttribute('aria-label',tr('Playback speed','回放速度'));
  $('cursor').onpointermove=e=>{
    const i=Math.min(95,Math.max(0,Math.floor(e.offsetX/e.target.clientWidth*96)));
    tip(e,stamp(i*H/96)+' – '+clock((i+1)*H/96)+(run?'\n'+bars[i]+tr(' observation starts',' 次观测开始'):''))
  };
  $('cursor').onpointerleave=()=>tip();
  $('play').disabled=!D.tracks&&!run;
  globe.update(t,state.map(x=>colors[x]));seek(t);playIcon();
}
const layers={layers:true,label:true};
$('tools').onclick=e=>{
  const b=e.target.closest('button');if(!b)return;
  const k=b.dataset.tool;
  if(k==='plus'||k==='minus')globe.scale(k==='plus'?1.2:1/1.2);
  else if(k==='reset'){focusSat(focus);globe.reset()}
  else {layers[k]=globe.toggle(k==='layers'?'paths':'labels');b.classList.toggle('enabled',layers[k])}
};
let liveKey='',watch=-1;
const axes=()=>[tr('Roll','滚转'),tr('Pitch','俯仰'),tr('Yaw','偏航')];
function attitudeAt(i,instant){
  const a=byTask.get(i),samples=run?.attitudes?.[i];
  if(!a||!samples?.length||instant<a[2]||instant>=a[3])return null;
  return samples.length===1?samples[0]:samples[Math.floor(instant-a[2])];
}
function seek(v){
  t=Math.min(H,Math.max(0,v));
  $('clock').textContent=clock(t);
  $('date').textContent=new Date(start+t*1000).toLocaleDateString(cn?'zh-CN':'en-GB',{day:'2-digit',month:'short',year:'numeric',timeZone:'UTC'});
  $('cursor').value=t;
  $('cursor').setAttribute('aria-valuetext',stamp(t)+' UTC');
  const bars=$('hist').children;
  for(let i=0;i<bars.length;i++)bars[i].classList.toggle('past',i/96<t/H);
  const a=run?.a||[];
  let lo=0,hi=a.length;
  while(lo<hi){const mid=(lo+hi)>>1;if(a[mid][2]<=t)lo=mid+1;else hi=mid}
  const active=[];
  for(let i=lo-1;i>=0&&t-a[i][2]<=maxExposure;i--){
    if(a[i][3]>t&&!run.issues?.[a[i][0]])active.push(a[i][0]);
  }
  const key=[cn,runIndex,lo,...active].join(':');
  if(key!==liveKey){
    let nextAt=lo;
    while(nextAt<a.length&&run.issues?.[a[nextAt][0]])nextAt++;
    const next=a[nextAt];
    $('live').innerHTML=active.length?`<button class="plain" data-task="${active[0]}">${tr('Imaging','观测中')} · ${esc(T[active[0]].id)}${active.length>1?' +'+(active.length-1):''}</button>`:
      next?`<button class="plain" id="jump">${tr('Next','下一项')} · ${esc(T[next[0]].id)} · ${clock(next[2])}</button>`:'';
    if($('jump'))$('jump').onclick=()=>{stop();focusSat(focus);seek(next[2]);globe.task(next[0],next[1])};
    liveKey=key
  }
  globe.update(t,null,active.map(i=>[i,byTask.get(i)[1]]));
  if(watch>=0&&$('attNow')){
    const at=attitudeAt(watch,t);
    $('attNow').textContent=at?at.map((v,k)=>axes()[k]+' '+fmt(v,2)+'°').join('  '):'';
  }
}
function playIcon(){
  $('play').innerHTML=icon(playing?'pause':'play');
  $('play').title=playing?tr('Pause','暂停'):tr('Play','播放');
  $('play').setAttribute('aria-label',$('play').title);
}
function frame(now){
  if(!playing)return;
  if(now-last>=32){seek(t+Math.min(200,now-last)*parseInt($('speed').value)/1000);last=now}
  if(t>=H)stop();else requestAnimationFrame(frame);
}
function stop(){playing=false;playIcon()}
$('play').onclick=()=>{
  if(playing)return stop();
  if(t>=H)seek(0);
  playing=true;playIcon();last=performance.now();requestAnimationFrame(frame)
};
$('cursor').oninput=e=>{stop();seek(+e.target.value)};
function detail(i){
  stop();tip();
  const task=T[i],a=byTask.get(i);
  const pairs=[[tr('Status','状态'),issue(i)||statuses()[state[i]]],[tr('Priority','优先级'),task.priority],
    [tr('Coordinates','经纬度'),fmt(task.lon,3)+'°, '+fmt(task.lat,3)+'°'],
    [tr('Access windows','观测窗口数'),task.windows],[tr('Eligible satellites','可观测卫星数'),task.satellites],
    [tr('Required exposure','所需时长'),task.duration+' s']];
  if(a)pairs.push([tr('Satellite','卫星'),S[a[1]].id],[tr('Orbit number','轨道圈次'),a[4]??'—'],
    [tr('Start · UTC','开始 · UTC'),iso(a[2]).slice(0,19).replace('T',' ')],[tr('End · UTC','结束 · UTC'),stamp(a[3])]);
  if(run?.elevation?.[i]!=null)pairs.push([tr('Ground elevation · min sample / limit','地面仰角 · 最低采样值 / 下限'),
    fmt(run.elevation[i],2)+'° / '+Math.max(S[a[1]].minElevation,task.minElevation)+'°']);
  const samples=run?.attitudes?.[i];
  let sample=a&&t>=a[2]&&t<a[3]?Math.floor(t-a[2]):0;
  const attitude=!a?'':!samples?.length?`<p class="muted">${tr('No recorded attitude','无姿态记录')}</p>`:
    `<div class="angles">
      <div class="row"><strong>${tr('Recorded attitude','记录姿态角')}</strong><time id="attTime"></time></div>
      <div id="angles"></div>
      ${samples.length>1?`<input id="attSlider" type="range" min="0" max="${samples.length-1}" step="1" value="${sample}" aria-label="${tr('Exposure sample','曝光采样时刻')}">`:''}
    </div>`;
  const access=task.access.length?`<details>
      <summary>${tr('Access windows','可用窗口')} · UTC (${task.access.length}/${task.windows})</summary>
      ${task.access.length<task.windows?`<p>${tr('Earliest windows shown.','这里只展示最早的一批窗口。')}</p>`:''}
      <div class="access">${task.access.map(([b,e,s],k)=>`<button data-window="${k}" class="plain ${a&&a[1]===s&&b<=a[2]&&e>=a[3]?'high':''}"><span>${esc(idName(s))}</span><time>${stamp(b)} – ${stamp(e)}</time></button>`).join('')}</div></details>`:'';
  $('detail').innerHTML=`<div class="row"><h2>${esc(task.id)}</h2><button class="plain" id="close" aria-label="${tr('Close','关闭')}">${icon('close')}</button></div>
    ${pairs.map(([k,v])=>`<div class="pair"><span>${k}</span><strong>${esc(v)}</strong></div>`).join('')}
    ${attitude}${access}
    <div class="filter"><button id="locate">${icon('target')}${a&&!issue(i)&&D.tracks?tr('View observation','查看观测'):tr('Locate target','定位目标')}</button>${a?`<button id="exposure">${icon('timeline')}${tr('Show exposure','定位时间轴')}</button>`:''}</div>`;
  $('detail').showModal();$('detail').scrollTop=0;$('close').onclick=()=>$('detail').close();
  if(samples?.length){
    const refresh=()=>{
      $('attTime').textContent=stamp(a[2]+sample)+' UTC';
      $('angles').innerHTML=attitudeAt(i,a[2]+sample).map((v,k)=>{
        const limit=S[a[1]].limits[k];
        return `<span>${axes()[k]}<b>${fmt(v,2)}°</b>${limit!=null?'±'+limit+'°':''}</span>`;
      }).join('');
    };
    refresh();
    if(samples.length>1)$('attSlider').oninput=e=>{sample=+e.target.value;refresh()};
  }
  function locate(sat,time,status){
    $('detail').close();t=time;show('orbit');globe.task(i,sat);
    $('focus').hidden=false;$('focus').innerHTML=`<b>${esc(task.id)}</b> · ${esc(status)}${sat>=0?' · '+esc(idName(sat)):''} <button class="plain" data-tool-close="1" aria-label="${tr('Close','关闭')}">${icon('close',14)}</button>`;
    if(a&&sat===a[1]&&time>=a[2]&&time<a[3]&&!issue(i)){
      watch=i;
      $('speed').value='1×';
      $('focus').innerHTML+='<div id="attNow"></div>';
      seek(time);
    }
    $('focus').querySelector('button').onclick=()=>{watch=-1;$('focus').hidden=true;globe.reset()};
  }
  $('locate').onclick=()=>locate(a&&!issue(i)?a[1]:-1,a?a[2]+sample:t,issue(i)||statuses()[state[i]]);
  $('detail').onclick=e=>{
    const btn=e.target.closest('[data-window]');
    if(!btn)return;
    const [b,end,s]=task.access[+btn.dataset.window];
    locate(s,Math.floor((b+end)/2),tr('Window preview','窗口预览'));
  };
  if(a)$('exposure').onclick=()=>{
    $('detail').close();t=a[2];zoom=Math.min(H/60,Math.max(1,H/600));offset=Math.min(H-H/zoom,Math.max(0,t-H/zoom/2));satFilter=a[1];show('timeline');
  };
}
function satOptions(){
  return select([[-1,tr('All satellites','全部卫星')],...S.map((s,i)=>[i,idName(i)])],satFilter)
}
function timeline(){
  const scales=[1,2,4,12,48,144,720,1440,zoom].filter(x=>x<=H/60||x===1);
  $('other').innerHTML=`<div class="panel"><div class="toolbar">
    <div><h2>${tr('Observation timeline','观测时间轴')}</h2><p>${tr('UTC · Select an exposure for details.','UTC · 点击色块查看观测详情。')}</p></div>
    <div class="filter"><select id="satFilter" aria-label="${tr('Satellite','卫星')}">${satOptions()}</select>
    <select id="zoom" aria-label="${tr('Zoom','缩放')}">${select([...new Set(scales)].sort((a,b)=>a-b).map(z=>[z,z===1?tr('Full horizon','全部时域'):fmt(z)+'×']),zoom)}</select></div></div>
    <div class="pad" style="padding-top:0"><div class="filter muted">${tr('Priority','优先级')} <span class="key">${dot(2)}1–3</span><span class="key">${dot(4)}4–7</span><span class="key">${dot(0)}8–10</span>${counts[3]?`<span class="key">${dot(3)}${statuses()[3]}</span>`:''}</div>
    <input aria-label="${tr('Pan time','移动时间范围')}" id="pan" type="range" min="0" max="${H-H/zoom}" step="1" value="${offset}" ${zoom===1?'hidden':''}></div>
    <div class="scroller"><div class="gantt" id="rows"></div></div>
    <div class="pages"><span id="range"></span><span>${tr('Minimum mark width: 3 px. Zoom for exact timing.','色块最小宽度 3 像素，放大可查看具体时间。')}</span></div></div>`;
  $('satFilter').onchange=e=>{satFilter=+e.target.value;lanes()};
  $('zoom').onchange=e=>{const c=offset+H/zoom/2;zoom=+e.target.value;offset=Math.max(0,Math.min(H-H/zoom,c-H/zoom/2));timeline()};
  $('pan').oninput=e=>{offset=+e.target.value;lanes()};
  lanes();
}
function lanes(){
  const span=H/zoom;
  const list=S.map((s,i)=>i).filter(i=>satFilter<0||i===satFilter);
  let n=0;
  $('rows').innerHTML=`<div class="grow"><span>${tr('Satellite','卫星')}</span><div class="row">${Array.from({length:7},(_,j)=>`<span>${span<600?clock(offset+span*j/6):tick(offset+span*j/6)}</span>`).join('')}</div><span class="num">#</span></div>`+
  list.map(i=>{
    const obs=bySat[i].filter(a=>a[2]<offset+span&&a[3]>offset);n+=obs.length;
    const marks=obs.map(([j,s,b,e])=>{
      const l=Math.max(b-offset,0),w=Math.min(e-offset,span)-l;
      const tone=state[j]===3?3:T[j].priority>=8?0:T[j].priority>=4?4:2;
      return `<button aria-label="${esc(taskTip(j))}" data-task="${j}" style="left:${100*l/span}%;width:${100*w/span}%;background:${colors[tone]}">${w/span>.085?esc(T[j].id):''}</button>`
    }).join('');
    const marker=t>=offset&&t<offset+span?`<i class="marker" style="left:${(t-offset)/span*100}%"></i>`:'';
    return `<div class="grow"><span title="${esc(S[i].id)}">${esc(idName(i))}</span><div class="lane">${marks}${marker}</div><span class="num">${obs.length}</span></div>`
  }).join('');
  $('range').textContent=fmt(n)+tr(' exposures · ',' 次观测 · ')+stamp(offset)+' – '+stamp(offset+span)+' UTC';
}

function filterTasks(){
  const query=q.trim().toLowerCase();
  return T.map((_,i)=>i).filter(i=>{
    const a=byTask.get(i);
    return (filter==='all'||state[i]===Number(filter))&&(satFilter<0||a?.[1]===satFilter)&&
      (!query||String(T[i].id).toLowerCase().includes(query)||(a&&S[a[1]].id.toLowerCase().includes(query)));
  })
}
function tasks(){
  const opts=[['all',tr('All statuses','全部状态')],...statuses().map((n,i)=>[i,n+' ('+counts[i]+')']).filter(([i])=>counts[i])];
  $('other').innerHTML=`<div class="panel">
  <div class="toolbar"><div><h2>${tr('Task register','任务清单')}</h2><p>${tr('Select a task to inspect it on the globe or timeline.','选择任务查看位置及观测时间。')}</p></div>
  <div class="filter">
    <input type="search" id="query" aria-label="${tr('Search tasks','搜索任务')}" placeholder="${tr('Task or satellite','任务或卫星')}" value="${esc(q)}">
    <select id="filter" aria-label="${tr('Status','状态')}">${select(opts,filter)}</select>
    ${run?`<select id="satFilter" aria-label="${tr('Assigned satellite','执行卫星')}">${satOptions()}</select>`:''}
    <button id="clear">${tr('Reset','重置')}</button>
  </div></div>
  <div class="scroller" id="taskTable"><table><thead><tr>${[tr('Task','任务'),tr('Status','状态'),tr('Priority','优先级'),tr('Windows','窗口数'),tr('Eligible sats','可观测卫星数'),tr('Assigned satellite','执行卫星'),tr('Start · UTC','开始 · UTC'),tr('Duration','时长')].map(k=>'<th>'+k+'</th>').join('')}</tr></thead><tbody id="taskRows"></tbody></table></div>
  <div class="pages"><span id="pageInfo"></span><div class="control"><button id="prev">${tr('Previous','上一页')}</button><button id="next">${tr('Next','下一页')}</button></div></div></div>`;
  $('query').oninput=e=>{q=e.target.value;page=0;taskRows()};
  $('filter').onchange=e=>{filter=e.target.value;page=0;taskRows()};
  if(run)$('satFilter').onchange=e=>{satFilter=+e.target.value;page=0;taskRows()};
  $('clear').onclick=()=>{q='';filter='all';satFilter=-1;page=0;tasks()};
  $('prev').onclick=()=>{page--;taskRows()};
  $('next').onclick=()=>{page++;taskRows()};
  taskRows();
}
function taskRows(){
  const all=filterTasks(),from=page*50,ids=all.slice(from,from+50);
  $('taskRows').innerHTML=ids.map(i=>{
    const a=byTask.get(i),k=state[i],x=T[i];
    return `<tr class="clickable" data-task="${i}"><td><button class="plain">${esc(x.id)}</button></td>
    <td><span class="status">${dot(k)}${issue(i)||statuses()[k]}</span></td>
    <td>${x.priority}</td><td>${x.windows}</td><td>${x.satellites}</td>
    <td>${a?esc(idName(a[1])):'—'}</td><td>${a?stamp(a[2]):'—'}</td><td>${a?a[3]-a[2]:x.duration} s</td></tr>`
  }).join('')||`<tr><td colspan="8">${tr('No matching tasks.','没有符合条件的任务。')}</td></tr>`;
  $('pageInfo').textContent=(all.length?from+1:0)+'–'+(from+ids.length)+' / '+fmt(all.length);
  $('prev').disabled=page===0;$('next').disabled=from+ids.length>=all.length;
  $('taskTable').scrollTop=0;
}
const lower=k=>['TM','RT'].includes(k);
function eligibleRuns(){
  return D.runs.map((r,i)=>i).filter(i=>!objective||D.runs[i].objective===objective);
}
function sortedRuns(){
  return eligibleRuns().filter(i=>!chosenPlans||chosenPlans.has(i))
    .sort((a,b)=>{
      const x=D.runs[a].m[sort],y=D.runs[b].m[sort];
      return x==null?(y==null?0:1):y==null?-1:(x-y)*(lower(sort)?1:-1)*(reverse?-1:1)
    });
}
function show(k){
  if(!D&&k!=='difficulty')return changeScenario(sceneIndex,k);
  ++loadRequest;$('loadStatus').hidden=true;
  if(k==='compare'&&run){
    if(objective&&run.objective!==objective)objective='';
    if(chosenPlans&&!chosenPlans.has(runIndex))chosenPlans=null;
  }
  stop();tip();watch=-1;view=k;heading();
  const orbital=k==='orbit';
  $('orbit').hidden=!orbital;$('other').hidden=orbital;
  if(!run&&['compare','timeline'].includes(k)){
    $('other').innerHTML='<div class="panel pad">'+tr('No saved plans for this scenario. Select another scenario or run main_scheduler.py.','此场景暂无已完成的方案，请切换场景或运行 main_scheduler.py。')+'</div>';
    return;
  }
  if(orbital){
    $('other').replaceChildren();$('focus').hidden=true;focus=-1;
    globe.satellite(-1);score();fleet();playback();
  }else if(k==='timeline')timeline();else if(k==='tasks')tasks();else if(k==='difficulty')difficulty();else compare()
}
async function changeScenario(i,screen=view){
  const item=scenarios[i];
  if(!item)return;
  if(D&&i===sceneIndex)return show(screen);
  const ticket=++loadRequest;
  stop();tip();
  const notice=$('loadStatus');
  notice.hidden=false;notice.className='';
  notice.textContent=tr('Loading ','正在读取 ')+sceneName(item)+'…';
  try{
    const [model,map]=await Promise.all([readPacket(item.file),land||readPacket(globalThis.EOS_CATALOG.land)]);
    if(ticket!==loadRequest)return;
    if(model.id!==item.id||model.tasks.length!==item.taskCount||model.sats.length!==item.satCount||
       model.runs.length!==item.planCount||model.windows!==item.windows)throw new Error(item.file);
    land=map;
    if(!globe)globe=makeGlobe({...model,land});
    else globe.scenario(model);
    sceneIndex=i;D=model;T=D.tasks;S=D.sats;start=Date.parse(D.start);H=D.duration;
    runIndex=Math.max(0,D.runs.findIndex(r=>r.solver===run?.solver&&r.objective===run?.objective));
    peer=-1;selectedTime=null;loadPage=0;objective='';chosenPlans=null;filter='all';q='';satFilter=-1;
    t=offset=0;zoom=1;liveKey='';watch=-1;maxExposure=exposureLength();
    initRun();
  }catch(err){
    if(ticket!==loadRequest)return;
    notice.className='loadError';
    notice.textContent=tr('Cannot load this scenario. Check the data folder and refresh: ','场景读取失败。请检查 data 文件夹并刷新：')+err.message;
    $('scenarioPick').value=sceneIndex;
    return;
  }
  show(screen);
}
$('scenarioPick').onchange=e=>changeScenario(+e.target.value);
function changePlan(i){
  if(view==='compare'&&objective&&D.runs[i].objective!==objective)objective='';
  if(view==='compare'&&i===peer)peer=runIndex;
  runIndex=i;initRun();filter='all';show(view)
}
$('lang').onclick=()=>{cn=!cn;show(view)};
$('plan').onchange=e=>changePlan(+e.target.value);
document.addEventListener('click',e=>{
  const el=e.target.closest('[data-tab],[data-sat],[data-task],[data-sort],[data-run]');
  if(!el)return;
  const d=el.dataset;
  if(d.tab){satFilter=-1;page=0;show(d.tab)}
  if(d.sat!=null)focusSat(+d.sat);
  if(d.task!=null)detail(+d.task);
  if(d.run!=null)changePlan(+d.run);
  if(d.sort){reverse=sort===d.sort?!reverse:false;sort=d.sort;compare()}
});
$('other').onpointermove=e=>{
  if(view==='compare'){
    tip(e,e.target.closest('[data-hint]')?.dataset.hint);
    return;
  }
  const el=e.target.closest('.lane button');
  tip(e,el?taskTip(+el.dataset.task):'')
};
$('other').onpointerleave=()=>tip();
$('export').onclick=()=>{
  const compareMode=view==='compare';
  const rows=view==='difficulty'?difficultyRows():compareMode?[['Scenario','File','Solver','Objective','Weather',...metrics,'MIP gap'],...sortedRuns().map(i=>{
    const r=D.runs[i];return [D.name,r.file,r.solver,r.objective,r.weather?.blocked_fraction,...metrics.map(k=>r.m[k]),r.gap]
  })]:[['Scenario','File','Task','Status','Priority','Longitude','Latitude','Windows','Eligible satellites','Satellite','Start UTC','End UTC','Orbit','Required seconds'],
    ...(view==='tasks'?filterTasks():T.map((x,i)=>i)).map(i=>{
      const x=T[i],a=byTask.get(i);
      return [D.name,run?.file,x.id,statuses()[state[i]],x.priority,x.lon,x.lat,x.windows,x.satellites,
        a?S[a[1]].id:'',a?iso(a[2]):'',a?iso(a[3]):'',a?.[4],x.duration]
    })];
  const csv=rows.map(row=>row.map(v=>{
    let s=String(v??'');if(typeof v==='string'&&/^\s*[=+@-]/.test(s))s="'"+s;
    return '"'+s.replaceAll('"','""')+'"'
  }).join(',')).join('\r\n');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));
  a.download=view==='difficulty'?'scenario_difficulty.csv':D.name+(compareMode?'_comparison':'_tasks')+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
};
const exposureLength=()=>D.runs.reduce((n,r)=>r.a.reduce((k,a)=>Math.max(k,a[3]-a[2]),n),0);
let maxExposure=0;
const initialView=Object.keys(screens()).find(k=>'#'+k===globalThis.location?.hash)||'orbit';
if(!scenarios.length){
  $('loadStatus').className='loadError';
  $('loadStatus').textContent=tr('Missing scenario catalogue. Keep the data folder beside index.html.','未找到场景目录，请将 data 文件夹与 index.html 保存在一起。');
}else{
  $('export').disabled=true;
  show(initialView);
}
