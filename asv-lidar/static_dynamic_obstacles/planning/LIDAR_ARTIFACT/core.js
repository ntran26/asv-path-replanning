/* The perception chain of lidar_steps.py in the browser. Every widget below runs on these functions. */
const N=720,RES=.5,RMIN=1,RMAX=16,AHEAD=.8625,EPS=.35,TOL=.25,NEAR=.3,TGATE=.6977386892736415,USC=1.1163819028378263;
const rad=d=>d*Math.PI/180,deg=r=>r*180/Math.PI,mod=(a,b)=>((a%b)+b)%b,wrap=a=>mod(a+180,360)-180,clip=(x,a,b)=>Math.min(b,Math.max(a,x));
const BEAR=Array.from({length:N},(_,i)=>wrap(i*RES));
const EDGES=[-135,-112.5,-90,-78.75,-67.5,-56.25,...Array.from({length:15},(_,i)=>-45+6*i),45,56.25,67.5,78.75,90,112.5,135];
const SECTOR=BEAR.map(b=>{if(b<-135||b>=135)return -1;let k=0;while(b>=EDGES[k+1])k++;return k});
const sensor=p=>[p[0]+AHEAD*Math.sin(rad(p[2])),p[1]+AHEAD*Math.cos(rad(p[2]))];
const world=(r,p,b=BEAR)=>{const o=sensor(p);return r.map((d,i)=>{const a=rad(p[2]+b[i]);return[o[0]+d*Math.sin(a),o[1]+d*Math.cos(a)]})};
const edges=q=>q.map((a,i)=>[a,q[(i+1)%q.length]]);
function raycast(p,polys,b=BEAR){
  const o=sensor(p),E=polys.flatMap(edges);
  return b.map(be=>{const a=rad(p[2]+be),dx=RMAX*Math.sin(a),dy=RMAX*Math.cos(a);let best=1;
    for(const[[x0,y0],[x1,y1]]of E){const ex=x1-x0,ey=y1-y0,wx=x0-o[0],wy=y0-o[1],d=dx*ey-dy*ex;if(!d)continue;
      const t=(wx*ey-wy*ex)/d,s=(wx*dy-wy*dx)/d;if(t>=0&&t<=best&&s>=0&&s<=1)best=t}
    const r=best*RMAX;return r<RMIN?RMAX:r})}
const inside=(p,q)=>{let c=false;for(const[[x0,y0],[x1,y1]]of edges(q))if((y0>p[1])!==(y1>p[1])&&p[0]<(x1-x0)*(p[1]-y0)/(y1-y0)+x0)c=!c;return c};
const outline=(p,q)=>Math.min(...edges(q).map(([a,b])=>{const ex=b[0]-a[0],ey=b[1]-a[1],t=clip(((p[0]-a[0])*ex+(p[1]-a[1])*ey)/(ex*ex+ey*ey),0,1);return Math.hypot(p[0]-a[0]-t*ex,p[1]-a[1]-t*ey)}));
const gate=(r,p,nav,m=.3)=>{const w=world(r,p);return r.map((d,i)=>d<RMAX-1e-6&&!inside(w[i],nav)&&outline(w[i],nav)>m?RMAX:d)};
function level(beams,xi,sp){ /* widest opening at one level, and where it lies; the code stops as soon as one exceeds the width */
  const arc=sp*xi;let o=.5*arc,best=0,s=0,at=[0,0];
  beams.forEach((r,i)=>{o+=r>xi?arc:.5*arc;if(o>best){best=o;at=[s,i]}if(r<=xi){o=0;s=i}});return{arc,best,at}}
function feasible(beams,width,sp){for(const xi of[...beams].sort((a,b)=>a-b))if(level(beams,xi,sp).best<=width)return xi;return Math.max(...beams)}
const pool=r=>Array.from({length:27},(_,k)=>feasible(orderedBeams(k).map(i=>r[i]),.8,rad(RES)));
const orderedBeams=k=>BEAR.map((b,i)=>i).filter(i=>SECTOR[i]===k); /* index order, as the code groups them */
const BEAR2=Array.from({length:225},(_,i)=>-135+270*i/224);
const pool2=r=>Array.from({length:25},(_,k)=>feasible(r.slice(9*k,9*k+9),.5,rad(270/224)));
const close=d=>clip(1-d/RMAX,0,1);
function segment(r,p,eps=EPS){
  const w=world(r,p),hit=[];r.forEach((d,i)=>{if(d<RMAX-1e-6)hit.push(i)});if(!hit.length)return[];
  const ok=(i,j)=>Math.hypot(w[j][0]-w[i][0],w[j][1]-w[i][1])<=eps+rad(RES)*r[j],g=[[hit[0]]];
  for(let k=1;k<hit.length;k++)hit[k]===hit[k-1]+1&&ok(hit[k-1],hit[k])?g[g.length-1].push(hit[k]):g.push([hit[k]]);
  if(g.length>1&&hit[0]===0&&hit[hit.length-1]===N-1&&Math.hypot(w[0][0]-w[N-1][0],w[0][1]-w[N-1][1])<=eps+rad(RES)*r[N-1])g[0]=g.pop().concat(g[0]);
  return g.filter(c=>c.length>=4).map(c=>c.map(i=>w[i]))}
const mean=c=>[c.reduce((a,p)=>a+p[0],0)/c.length,c.reduce((a,p)=>a+p[1],0)/c.length];
class Scan{
  constructor(r,p,n){this.r=r;this.h=p[2];this.o=sensor(p);this.n=n;this.p=world(r,p).filter((_,i)=>r[i]<RMAX-1e-6)}
  sawThrough(q){const dx=q[0]-this.o[0],dy=q[1]-this.o[1],rho=Math.hypot(dx,dy),k=mod(Math.round(mod(deg(Math.atan2(dx,dy))-this.h,360)/RES),N);
    if(rho<RMIN||this.r[k]>=RMAX-1e-6||this.r[k]<=rho+TOL)return false;
    const half=clip(Math.ceil(deg(Math.atan2(TOL,rho))/RES),1,30);
    for(let j=1;j<=half;j++)if(this.r[(k+j)%N]<=rho+TOL||this.r[mod(k-j,N)]<=rho+TOL)return false;return true}
  near(q){return this.p.some(a=>(a[0]-q[0])**2+(a[1]-q[1])**2<=NEAR*NEAR)}}
const evidence=(np,ns,op,os)=>({appear:np.filter(q=>os.sawThrough(q)&&!os.near(q)),vacate:op.filter(q=>ns.sawThrough(q)&&!ns.near(q)),n:np.length+op.length});
/* Kalman filter: x and y never mix (F, H, Q and R treat them alike), so one 2x2 covariance serves both */
class Track{constructor(z,id){this.id=id;this.s=[z[0],z[1],0,0];this.P=[.0025,0,.5];this.hits=1;this.misses=0;this.hist=[];this.moving=false;this.run=0;this.quiet=0;this.last=null}
  predict(){const[a,b,c]=this.P,t=.5,q=.01;this.s=[this.s[0]+t*this.s[2],this.s[1]+t*this.s[3],this.s[2],this.s[3]];this.P=[a+2*t*b+t*t*c+q*t**4/4,b+t*c+q*t**3/2,c+q*t*t]}
  update(z){const[a,b,c]=this.P,k=a/(a+.0025),l=b/(a+.0025),ix=z[0]-this.s[0],iy=z[1]-this.s[1];this.s=[this.s[0]+k*ix,this.s[1]+k*iy,this.s[2]+l*ix,this.s[3]+l*iy];this.P=[(1-k)*a,(1-k)*b,c-l*b];this.hits++;this.misses=0}}
class Tracker{constructor(){this.t=[];this.next=1}
  update(cl,scan){this.t.forEach(t=>t.predict());const c=cl.map(mean),pairs=[];
    this.t.forEach((t,i)=>c.forEach((z,j)=>pairs.push([Math.hypot(t.s[0]-z[0],t.s[1]-z[1]),i,j])));pairs.sort((a,b)=>a[0]-b[0]);
    const m=new Map,used=new Set;for(const[d,i,j]of pairs)if(d<=TGATE&&!m.has(i)&&!used.has(j)){m.set(i,j);used.add(j)}
    this.t.forEach((t,i)=>{if(!m.has(i)){t.misses++;t.last=null;return}const j=m.get(i);t.update(c[j]);t.z=c[j];const[op,os]=t.hist[0];t.last=null;
      if(scan.n-os.n<=5){const e=evidence(cl[j],scan,op,os),v=e.appear.length+e.vacate.length;t.last={...e,op,np:cl[j],os,ns:scan};
        if(v>=3&&v>=.1*e.n){t.run++;t.quiet=0}else{t.run=0;t.quiet++}t.moving=t.run>=2||(t.moving&&t.quiet<4)}
      t.hist=[...t.hist,[cl[j],scan]].slice(-4)});
    cl.forEach((q,j)=>{if(!used.has(j)){const t=new Track(c[j],this.next++);t.hist=[[q,scan]];t.z=c[j];this.t.push(t)}});
    this.t=this.t.filter(t=>t.misses<=3)}}
function features(s,p,v){
  const px=s[0]-p[0],py=s[1]-p[1],vx=s[2]-v[0],vy=s[3]-v[1],course=mod(deg(Math.atan2(s[2],s[3])),360),dist=Math.hypot(px,py),U=Math.hypot(s[2],s[3]);
  const al=mod(deg(Math.atan2(px,py))-p[2],360),be=mod(deg(Math.atan2(-px,-py))-course,360),ct=mod(course-p[2],360),vv=vx*vx+vy*vy;
  const T=-(px*vx+py*vy)/vv,D=Math.hypot(px+vx*T,py+vy*T),ca=Math.cos(rad(al)),R=1/Math.hypot(ca/(ca>=0?3.14:1.57),Math.sin(rad(al))/1.25);
  const dd=Math.max(0,dist-R),Dd=Math.max(0,D-R),off=Math.abs(wrap(be));let cri=Math.exp(-Dd/4)*Math.exp(-Math.abs(T)/(T>=0?20:6));if(off<45)cri*=1+.3*(1-off/45);cri=dd<=0?1:Math.min(1,Math.max(cri,Math.exp(-dd/5)));
  const u=Math.hypot(...v),M=.15*USC/2,arc=(x,a,b)=>x>=a&&x<=b;let c=0;
  if(Math.abs(wrap(ct))<=67.5&&arc(be,112.5,247.5)&&u>U+M)c=3;else if(Math.abs(wrap(ct))<=67.5&&arc(al,112.5,247.5)&&U>u+M)c=4;
  else if(Math.abs(wrap(al))<=10&&Math.abs(ct-180)<=10)c=1;else if(arc(al,10,112.5)&&arc(ct,190,292.5)||arc(al,247.5,350)&&arc(ct,67.5,170))c=2;
  const f=[Math.min(dd/16,1),Math.sin(rad(al)),ca,Math.sin(rad(ct)),Math.cos(rad(ct)),Math.min(U/USC,1),Math.min(Math.sqrt(vv)/USC,1),Math.min(Dd/1.25,12.8)/12.8,clip(T,-40,40)/40,cri,0,0,0,0,0,1];f[10+c]=1;return f}
function hull(x,y,h,L=1.725,B=.5){const a=rad(h),s=Math.sin(a),c=Math.cos(a);return[[1,-1],[1,1],[-1,1],[-1,-1]].map(([i,j])=>[x+i*L/2*s+j*B/2*c,y+i*L/2*c-j*B/2*s])}
function runScene(D,panel,shift,margin=.3,eps=EPS){ /* all twelve scans of the example, in order */
  const tr=new Tracker;return D.frames.map((f,n)=>{const tg=hull(f.target[0]+shift[0],f.target[1]+shift[1],f.target[2]),raw=raycast(f.true,[panel,D.person,tg,D.walls]);
    const gated=gate(raw,f.est,D.nav,margin),pooled=pool(gated),clusters=segment(gated,f.est,eps);tr.update(clusters,new Scan(raw,f.est,n));
    const tracks=tr.t.map(t=>({id:t.id,s:[...t.s],P:[...t.P],z:t.z,last:t.last,moving:t.moving,hits:t.hits,misses:t.misses})),mv=tracks.find(t=>t.moving&&t.hits>1);
    return{f,tg,raw,gated,pooled,clusters,tracks,feat:mv?features(mv.s,f.est,f.v_own):Array(16).fill(0),mv}})}
