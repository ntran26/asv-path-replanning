import numpy as np, time, calendar, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
z=np.load("pool.npz"); d=np.load("pool_res.npz"); m,o=z["/map_odom"],z["/odometry/filtered"]; ts,T,r,q=d["ts"],d["T"],d["r"],d["q"]; W=d["O"]-r
ep=lambda s: calendar.timegm(time.strptime("2026-11-26 "+s,"%Y-%m-%d %H:%M:%S"))
c=lambda v:np.degrees(np.angle(np.mean(np.exp(1j*v))))
print("D0-1 (rest at S by the plan), 00:13:10-00:15:11 UTC; raw yaw")
for a in range(0,120,20):
    t=ep("00:13:11")+a; s=(m[:,0]>=t)&(m[:,0]<t+20); so=(o[:,0]>=t)&(o[:,0]<t+20); w=(ts>=t)&(ts<t+20)
    print("  +%3d s map %7.1f odom %7.1f | wall-based yaw change since start %6.1f | map pos %.2f %.2f"%(a,c(m[s,4]),c(o[so,4]),np.median(W[w])-W[np.searchsorted(ts,ep("00:13:11"))],m[s,2].mean(),m[s,3].mean()))
# pool outline in the settled map frame
s=z["/scan"]; R=z["ranges"]; import json; am,ai,_,_,_,ti,n=json.load(open("pool.json"))["scan_meta"]; ang=am+ai*np.arange(R.shape[1])+3.1415
P=[]; my=np.unwrap(m[:,4])
for i in range(0,len(s),25):
    if not 1080<s[i,0]-s[0,0]<1680: continue
    tt=s[i,0]+ti*np.arange(R.shape[1]); x,y,h=(np.interp(tt,m[:,0],v) for v in(m[:,2],m[:,3],my)); rr=R[i]; k=np.isfinite(rr)&(rr>.4)&(rr<15.5); a=ang+h
    P.append(np.c_[x+.63*np.cos(h)+rr*np.cos(a),y+.63*np.sin(h)+rr*np.sin(a)][k])
P=np.vstack(P); best=[]
for a in np.radians(np.arange(0,90,.25)):
    u,v=P@[np.cos(a),np.sin(a)],P@[-np.sin(a),np.cos(a)]; hu,_=np.histogram(u,np.arange(-40,40,.1)); hv,_=np.histogram(v,np.arange(-40,40,.1)); best.append(((hu.astype(float)**2).sum()+(hv.astype(float)**2).sum(),a))
a=max(best)[1]; u,v=P@[np.cos(a),np.sin(a)],P@[-np.sin(a),np.cos(a)]
for n,x in(("u",u),("v",v)):
    h,e=np.histogram(x,np.arange(-40,40,.1)); pk=np.argsort(h)[::-1][:12]; print(n,"axis at %.2f deg: strongest lines (m, points):"%(np.degrees(a)+(90 if n=="v" else 0)),sorted((round(float(e[j]),1),int(h[j])) for j in pk),"1-99 pct",np.percentile(x,[1,99]).round(1))
fig,ax=plt.subplots(3,1,figsize=(11,10),constrained_layout=True,gridspec_kw={"height_ratios":[2,2,2]})
mi=T/60; w=lambda x:(x+180)%360-180
diff=np.interp(ts,np.load("pool_pairs.npz")["O"][:,0],np.load("pool_pairs.npz")["U"])
for y,l,co in((w(d["O"]),"/odometry/filtered","#2a78d6"),(w(d["O"]+diff),"/map_odom","#eb6834")): ax[0].plot(mi,y,".",ms=1.2,color=co,label=l)
ax[0].set_ylabel("raw ROS yaw (deg)"); ax[0].legend(markerscale=8,loc="upper right"); ax[0].set_title("Pool bag, 26 November 2026: heading of the two topics",loc="left")
ax[1].plot(mi,diff,color="#444",lw=1.2); ax[1].set_ylabel("map minus odometry (deg)"); ax[1].set_title("Their difference: every step is a SLAM correction",loc="left")
t0=np.median(r[(mi>11)&(mi<12)]); ax[2].plot(mi,r-t0,color="#2a78d6",lw=1.2,label="/odometry/filtered"); ax[2].plot(mi[mi>10],(q-np.median(q[mi>11]))[mi>10],color="#eb6834",lw=1.2,label="/map_odom (from min 10, map settled)")
ax[2].set_ylabel("yaw minus wall direction (deg)"); ax[2].set_xlabel("minutes from 11:08:31"); ax[2].legend(loc="upper left"); ax[2].set_title("Heading error against the pool walls (zero at min 11-12)",loc="left")
for x in ax: x.grid(alpha=.25); x.spines[["top","right"]].set_visible(False); x.set_xlim(0,28)
fig.savefig("yaw_comparison_pool.png",dpi=130)
