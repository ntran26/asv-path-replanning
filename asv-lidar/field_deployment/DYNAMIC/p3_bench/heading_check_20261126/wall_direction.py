"""Dominant wall direction of each scan in base_link, modulo 90 deg, deskewed with the odometry's yaw rate."""
import numpy as np, sys, json
f=sys.argv[1]; z=np.load(f+".npz"); s=z["/scan"]; R=z["ranges"]; o=z["/odometry/filtered"]; m=json.load(open(f+".json"))["scan_meta"]
amin,ainc,rmin,rmax,_,tinc,n=m; ang=amin+ainc*np.arange(R.shape[1])+3.1415; oy=np.unwrap(o[:,4]); k=np.arange(R.shape[1])*tinc
grid=np.radians(np.arange(0,90,0.25)); B=np.full(len(s),np.nan); Q=np.zeros((len(s),4))
for i in range(len(s)):
    r=R[i]; ok=np.isfinite(r)&(r>0.3)&(r<rmax-0.1)
    if ok.sum()<60: continue
    dpsi=np.interp(s[i,0]+k,o[:,0],oy)-np.interp(s[i,0],o[:,0],oy); a=ang+dpsi
    x,y=(r*np.cos(a))[ok],(r*np.sin(a))[ok]; ib=np.where(ok)[0]; seg=[]
    # split at gaps, then split-and-merge into straight pieces
    cut=np.where((np.hypot(np.diff(x),np.diff(y))>0.25+0.03*r[ok][1:])|(np.diff(ib)>6))[0]+1
    stack=[c for c in np.split(np.arange(len(x)),cut) if len(c)>=8]
    while stack:
        c=stack.pop(); px,py=x[c],y[c]; dx,dy=px[-1]-px[0],py[-1]-py[0]; L=np.hypot(dx,dy)
        if L<0.8: continue
        d=np.abs(dx*(py-py[0])-dy*(px-px[0]))/L; j=int(np.argmax(d))
        if d[j]>0.10 and 4<=j<=len(c)-5: stack+= [c[:j+1],c[j:]]; continue
        P=np.c_[px-px.mean(),py-py.mean()]; w,V=np.linalg.eigh(P.T@P); rms=np.sqrt(w[0]/len(c))
        if len(c)>=8 and rms<0.05: seg.append((np.arctan2(V[1,1],V[0,1]),L,len(c),rms))
    if not seg: continue
    seg=np.array(seg); h=np.mod(seg[:,0],np.pi/2); w=seg[:,1]**2
    dd=np.abs((h[None]-grid[:,None]+np.pi/4)%(np.pi/2)-np.pi/4); sc=(w*np.exp(-(dd/np.radians(2))**2)).sum(1); g=grid[np.argmax(sc)]
    e=(h-g+np.pi/4)%(np.pi/2)-np.pi/4; u=np.abs(e)<np.radians(4); b=g+(w[u]*e[u]).sum()/w[u].sum()
    B[i]=np.degrees(b)%90; Q[i]=(seg[u,1].sum(),seg[:,1].max(),u.sum(),w[u].sum()/w.sum())
np.savez(f+"_walls.npz",t=s[:,0],B=B,Q=Q); print(f,"scans",len(s),"with walls",np.isfinite(B).sum(),"line length p5/50/95",np.nanpercentile(Q[:,0],[5,50,95]).round(1),"share of dominant",np.percentile(Q[:,3],[5,50]).round(2))
