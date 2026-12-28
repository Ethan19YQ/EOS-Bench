"use strict";
// Earth-fixed orthographic view. Coastlines and orbit samples are embedded by Python.
function createGlobe(canvas, data, pick, inspect) {
  const pi=Math.PI, rad=pi/180, tau=pi*2, ctx=canvas.getContext('2d');
  const surface=document.createElement('canvas'), map=document.createElement('canvas');
  const mw=3072,mh=mw/2;
  map.width=mw;map.height=mh;
  const m=map.getContext('2d');
  m.fillStyle='#0b2545';m.fillRect(0,0,mw,mh);
  m.fillStyle='#295879';m.strokeStyle='#6096ae';m.lineWidth=1.6;
  m.beginPath();
  for(const ring of data.land){
    ring.forEach(([lon,lat],i)=>m[i?'lineTo':'moveTo']((lon+180)*mw/360,(90-lat)*mh/180));
    m.closePath();
  }
  m.fill('evenodd');m.stroke();
  m.strokeStyle='rgba(139,204,245,.19)';m.lineWidth=1;
  m.beginPath();
  for(let x=0;x<=mw;x+=mw/24){m.moveTo(x,0);m.lineTo(x,mh)}
  for(let y=0;y<=mh;y+=mh/12){m.moveTo(0,y);m.lineTo(mw,y)}
  m.stroke();
  const pixels=m.getImageData(0,0,mw,mh).data;
  map.width=0;
  let lon=52,lat=12,zoom=1,drag=null,cache='',x0,y0,R,W,H,dpr;
  let labels=true,paths=true,focus=-1,point=-1,spots=[],time=0,status=[],frame=0,active=new Map();
  let ca,sa,cb,sb;
  function xyz(lon,lat,h=0){
    const phi=lat*rad,lambda=lon*rad,r=1+h/6371;
    return [r*Math.cos(phi)*Math.cos(lambda),r*Math.cos(phi)*Math.sin(lambda),r*Math.sin(phi)];
  }
  let targets=data.tasks.map(t=>xyz(t.lon,t.lat));
  function project([x,y,z]){
    const d=x*ca+y*sa,u=y*ca-x*sa,v=z*cb-d*sb,depth=d*cb+z*sb;
    return [x0+R*u,y0-R*v,depth>=0||u*u+v*v>1.000001];
  }
  // Only repaint the expensive relief/lighting layer on camera changes.
  function texture(){
    const n=Math.ceil(Math.min(drag?395:1450,R*2*dpr)),token=[n,lon,lat].join(':');
    if(cache===token)return;
    cache=token;surface.width=surface.height=n;
    const g=surface.getContext('2d'),im=g.createImageData(n,n),buf=im.data;
    for(let j=0;j<n;j++){
      const y=1-(2*j+1)/n;
      for(let i=0;i<n;i++){
        const x=(2*i+1)/n-1,z2=1-x*x-y*y;
        if(z2<0)continue;
        const z=Math.sqrt(z2),phi=Math.asin(y*cb+z*sb);
        const mx=(((Math.atan2(x,z*cb-y*sb)+lon*rad)/tau+.5)%1+1)%1;
        const at=(Math.min(mh-1,Math.floor(mh*(.5-phi/pi)))*mw+Math.floor(mx*mw))*4;
        const o=4*(j*n+i),lum=.5+.61*Math.max(0,-.53*x+.42*y+.77*z),rim=(1-z)**3;
        const noise=((i*1531+j*2687)%17-8)*.31;
        buf[o]=pixels[at]*lum+rim*40+noise;
        buf[o+1]=pixels[at+1]*lum+rim*115+noise;
        buf[o+2]=pixels[at+2]*lum+rim*175+noise;
        buf[o+3]=255;
      }
    }
    g.putImageData(im,0,0);
  }
  function position(line,t){
    let l=0,h=line.length/4-1;
    while(h-l>1){const q=(l+h)>>1;if(line[4*q]<=t)l=q;else h=q}
    const i=l*4,f=Math.max(0,Math.min(1,(t-line[i])/(line[i+4]-line[i])));
    const d=((line[i+5]-line[i+1]+540)%360)-180;
    return [line[i+1]+d*f,line[i+2]+(line[i+6]-line[i+2])*f,line[i+3]+(line[i+7]-line[i+3])*f];
  }
  function dot(x,y,r,c){
    ctx.beginPath();ctx.arc(x,y,r,0,tau);ctx.fillStyle=c;ctx.fill();
  }
  function orbit(line,selected){
    const span=selected?3100:1280;
    const a=Math.max(time-span,0),b=Math.min(time+span,data.duration);
    ctx.beginPath();
    let prev=false;
    for(let t=a;t<=b;t+=32){
      let [x,y,vis]=project(xyz(...position(line,t)));
      if(vis){if(prev)ctx.lineTo(x,y);else ctx.moveTo(x,y)}
      prev=vis;
    }
    ctx.strokeStyle=selected?'#b0edff':focus<0?'rgba(121,184,249,.38)':'rgba(113,174,240,.12)';
    ctx.lineWidth=selected?1.8:1;ctx.stroke();
  }
  function beam(x,y,u,v){
    const dx=u-x,dy=v-y,d=Math.hypot(dx,dy);
    ctx.save();
    ctx.shadowBlur=12;ctx.shadowColor='#50ffdf';
    if(d>1){
      const w=Math.min(7,d*.19),a=dy*w/d,b=-dx*w/d;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u+a,v+b);ctx.lineTo(u-a,v-b);
      ctx.closePath();ctx.fillStyle='#5effd955';ctx.fill();
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);
      ctx.lineWidth=2;ctx.strokeStyle='#d9fff6';ctx.stroke();
      const f=time-Math.floor(time);
      dot(x+dx*f,y+dy*f,2.5,'#fff');
    }
    dot(u,v,7,'#4affcb62');dot(u,v,3,'#e9fff8');
    ctx.restore();
  }
  function draw(){
    frame=0;
    W=canvas.clientWidth;H=canvas.clientHeight;
    if(!W||!H)return;
    dpr=Math.min(2,window.devicePixelRatio||1);
    if(canvas.width!==Math.round(W*dpr)||canvas.height!==Math.round(H*dpr)){
      canvas.width=Math.round(W*dpr);canvas.height=Math.round(H*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,W,H);
    x0=W*.49;y0=H*(W<600?.525:.49);R=Math.min(W*.371,H*.393)*zoom;
    ca=Math.cos(lon*rad);sa=Math.sin(lon*rad);cb=Math.cos(lat*rad);sb=Math.sin(lat*rad);
    let seed=8734;const rand=()=>((seed=seed*16807%2147483647)/2147483647);
    for(let j=0;j<W*H/940;j++)dot(W*rand(),H*rand(),.25+rand()*.65,'rgba(174,208,251,'+(.08+rand()*.53)+')');
    const halo=ctx.createRadialGradient(x0,y0,R*.997,x0,y0,R*1.3);
    halo.addColorStop(0,'#4496e476');halo.addColorStop(.14,'#266edf35');halo.addColorStop(1,'#0d346000');
    dot(x0,y0,R*1.3,halo);
    texture();
    ctx.drawImage(surface,x0-R,y0-R,2*R,2*R);
    ctx.beginPath();ctx.arc(x0,y0,R,0,tau);ctx.lineWidth=1.2;ctx.strokeStyle='#83caffb3';ctx.stroke();
    const lines=data.tracks||[];
    if(paths){
      const stride=Math.max(1,Math.ceil(lines.length/22));
      for(let j=0;j<lines.length;j+=stride)if(j!==focus)orbit(lines[j],false);
      if(lines[focus])orbit(lines[focus],true);
    }
    spots=[];
    for(const [task,sat] of active){
      if(!lines[sat])continue;
      const [x,y,vis]=project(xyz(...position(lines[sat],time)));
      const [u,v,onScreen]=project(targets[task]);
      if(vis&&onScreen)beam(x,y,u,v);
    }
    const r=targets.length>2000?1.45:2.65;
    for(let i=0;i<targets.length;i++){
      const [x,y,visible]=project(targets[i]);if(!visible)continue;
      const c=status[i]||'#86bef8';
      dot(x,y,r+2,c+'27');dot(x,y,r,c);
      if(i===point||active.has(i)){ctx.beginPath();ctx.arc(x,y,9,0,tau);ctx.strokeStyle='white';ctx.lineWidth=1.6;ctx.stroke()}
      spots.push({x,y,task:i});
    }
    const placed=[],small=W<600;
    const order=lines.map((_,i)=>i);
    if(focus>=0&&lines[focus]){order.splice(focus,1);order.unshift(focus)}
    for(const i of order){
      const p=position(lines[i],time),[x,y,v]=project(xyz(...p));
      if(!v||x<0||x>=W||y<0||y>=H)continue;
      const selected=i===focus;
      spots.push({x,y,sat:i,geo:p});
      ctx.save();ctx.translate(x,y);ctx.rotate(-.48);
      ctx.shadowColor=selected?'#5ee2c5':'#4b96ff';ctx.shadowBlur=7;
      const size=selected?1.35:lines.length>100?.52:.94;ctx.scale(size,size);
      ctx.fillStyle=selected?'#5ee2c5':'#eff7ff';ctx.strokeStyle='#152d4a';ctx.lineWidth=1;
      for(const [l,w,h] of [[-9,5,5],[-3,6,9],[4,5,5]]){
        ctx.fillRect(l,-h/2,w,h);ctx.strokeRect(l,-h/2,w,h)
      }
      ctx.restore();
      if(!labels||(!selected&&placed.length>=(small?2:5)))continue;
      const name=data.sats[i].id.replace(/_\d{4,6}$/,'').replaceAll('_',' ');
      ctx.font='12px "Segoe UI", sans-serif';
      const w=ctx.measureText(name).width+16, side=x>x0?1:-1;
      let left=side>0?x+27:x-27-w,top=y-30;
      if(left<5||left+w>W-55||top<8||top>H-68||top<76&&left<150||
          placed.some(([u,f,b])=>Math.abs(f-top)<28&&left<u+b+6&&left+w+6>u))continue;
      placed.push([left,top,w]);ctx.lineWidth=1;ctx.strokeStyle='#9bcfff9a';
      ctx.beginPath();ctx.moveTo(x+side*6,y-5);ctx.lineTo(x+side*19,y-18);ctx.lineTo(x+side*27,y-18);ctx.stroke();
      ctx.beginPath();ctx.roundRect(left,top,w,24,5);ctx.fillStyle='#081426eb';ctx.fill();ctx.strokeStyle='#416283';ctx.stroke();
      ctx.fillStyle=selected?'#5ee2c5':'#ecf6ff';ctx.fillText(name,left+8,top+16);
    }
  }
  function redraw(){if(!frame)frame=requestAnimationFrame(draw)}
  function nearest(e){
    let hit=null,best=110;
    for(const p of spots){const d=(p.x-e.offsetX)**2+(p.y-e.offsetY)**2;if(d<best){hit=p;best=d}}
    return hit;
  }
  canvas.onpointerdown=e=>{
    drag={x:e.clientX,y:e.clientY,lon,lat,moved:false};canvas.setPointerCapture(e.pointerId);
    inspect(null);
  };
  canvas.onpointermove=e=>{
    if(!drag){const hit=nearest(e);canvas.style.cursor=hit?'pointer':'grab';inspect(hit,e);return}
    const x=e.clientX-drag.x,y=e.clientY-drag.y;
    if(Math.abs(x)+Math.abs(y)>3)drag.moved=true;
    if(drag.moved){
      lon=drag.lon-x/R*66;lat=Math.max(-89,Math.min(89,drag.lat+y/R*66));redraw()
    }
  };
  canvas.onpointerleave=()=>inspect(null);
  canvas.onpointercancel=()=>{drag=null;redraw()};
  canvas.onpointerup=e=>{if(drag&&!drag.moved){const hit=nearest(e);if(hit)pick(hit)}drag=null;redraw()};
  function scale(v){zoom=Math.max(.6,Math.min(4,zoom*v));redraw()}
  canvas.onwheel=e=>{if(e.ctrlKey||e.metaKey)return;e.preventDefault();scale(e.deltaY<0?1.14:1/1.14)};
  new ResizeObserver(redraw).observe(canvas);
  return {
    scale,redraw,
    scenario(next){
      data=next;targets=data.tasks.map(t=>xyz(t.lon,t.lat));
      focus=point=-1;spots=[];time=0;status=[];active.clear();drag=null;
      lon=52;lat=12;zoom=1;cache='';
    },
    update(t,colors,pairs){time=t;if(colors)status=colors;if(pairs)active=new Map(pairs);redraw()},
    reset(){lon=52;lat=12;zoom=1;focus=point=-1;redraw()},
    toggle(name){if(name==='paths')paths=!paths;else labels=!labels;redraw();return name==='paths'?paths:labels},
    task(i,sat=-1){
      point=i;focus=sat;lon=data.tasks[i].lon;lat=data.tasks[i].lat;zoom=1.45;
      // Tilt the camera away from the sub-satellite point so the two ends
      // of a near-nadir sightline do not merge in the orthographic view.
      if(data.tracks?.[sat]){
        const [slon,slat]=position(data.tracks[sat],time);
        const dx=((slon-lon+540)%360-180)*Math.cos(lat*rad),dy=slat-lat;
        if(Math.abs(dy)>Math.abs(dx)&&Math.abs(lat-Math.sign(dy)*26)<86)lat-=Math.sign(dy)*26;
        else lon-=Math.sign(dx||1)*Math.min(70,26/Math.max(.2,Math.cos(lat*rad)));
        zoom=1.65;
      }
      redraw();
    },
    satellite(i){point=-1;focus=i;if(data.tracks?.[i]){[lon,lat]=position(data.tracks[i],time);zoom=1}redraw()}
  }
}
