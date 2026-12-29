import numpy as np, sys, time
f=sys.argv[1]; z=np.load(f+".npz"); p=np.load(f+"_pairs.npz"); t,O,M,U,t0=p["t"],p["O"],p["M"],p["U"],float(p["t0"]); W=lambda a:(a+180)%360-180
print("==",f,"t0 (receive)",time.strftime("%H:%M:%S",time.localtime(t0)),"yaw diff over all: median %.2f p5 %.2f p95 %.2f min %.2f max %.2f"%(np.median(U),*np.percentile(U,[5,95]),U.min(),U.max()))
# steps of the difference: consecutive paired samples
dU=np.diff(U); s=np.where(np.abs(dU)>2)[0]; print("steps >2 deg:",len(s),"; all steps >0.05:",(np.abs(dU)>0.05).sum(),"sum of steps",dU[np.abs(dU)>0.05].sum().round(2),"rest",dU[np.abs(dU)<=0.05].sum().round(3))
print("  "+", ".join("%d:%04.1f %+.1f"%(t[k+1]//60,t[k+1]%60,dU[k]) for k in s))
# tf map->odom steps
k=z["tf map->odom"]; ky=np.degrees(np.unwrap(k[:,4])); print("tf map->odom yaw range",ky.min().round(2),ky.max().round(2),"distinct",len(np.unique(np.round(ky,3))))
T=np.interp(O[:,0],k[:,0],ky); print("difference minus tf map->odom yaw: median %.3f, 95 pct |.| %.3f"%(np.median(U-T),np.percentile(np.abs(U-T-np.median(U-T)),95)))
def jumps(a,n):
    dt=np.diff(a[:,0]); dp=np.hypot(np.diff(a[:,2]),np.diff(a[:,3])); dy=np.abs(W(np.degrees(np.diff(a[:,4])))); T=(a[-1,0]-a[0,0])/60; ok=dt<0.05
    kp,ky=np.argmax(np.where(ok,dp,0)),np.argmax(np.where(ok,dy,0)); tt=a[:,1]-t0
    print("%s: largest step %.2f m (dx %.2f dy %.2f at %.1f s), yaw %.2f deg (at %.1f s); per min >0.2 m %.2f, >2 deg %.2f; steps over gaps >0.05 s: n %d max %.2f m %.1f deg"%(n,dp[kp],a[kp+1,2]-a[kp,2],a[kp+1,3]-a[kp,3],tt[kp+1],dy[ky],tt[ky+1],(ok&(dp>.2)).sum()/T,(ok&(dy>2)).sum()/T,(~ok).sum(),dp[~ok].max(initial=0),dy[~ok].max(initial=0)))
    return dp
jumps(z["/odometry/filtered"],"odom"); jumps(z["/map_odom"],"map ")
o=z["/odometry/filtered"]; near=(np.hypot(o[:,2],o[:,3])<0.05)&(np.abs(np.degrees(o[:,4]))<1); print("odom samples at zero pose:",near.sum(), "first",o[0,2:5].round(3))
# item 2
ox,oy,mx,my=O[:,2],O[:,3],M[:,2],M[:,3]; sp=np.concatenate([[0],np.cumsum(np.hypot(np.diff(ox),np.diff(oy)))])
for H in(10,20,30,60):
    e=[];ey=[]
    for a in np.arange(0,t[-1]-H,2.0):
        i,j=np.searchsorted(t,[a,a+H]); j=min(j,len(t)-1)
        g=t[i:j+1:20]; L=np.hypot(np.interp(g+1,t,ox)-np.interp(g,t,ox),np.interp(g+1,t,oy)-np.interp(g,t,oy))
        if t[j]-t[i]<H-.5 or L.mean()<0.2: continue
        th=np.radians(U[i]); dx,dy=mx[j]-mx[i],my[j]-my[i]; rx,ry=np.cos(th)*dx+np.sin(th)*dy,-np.sin(th)*dx+np.cos(th)*dy
        e.append(np.hypot(rx-(ox[j]-ox[i]),ry-(oy[j]-oy[i]))); ey.append(abs(U[j]-U[i]))
    if e: print("window %2d s: n %d  dist median %.2f p95 %.2f m | yaw diff change median %.1f p95 %.1f deg"%(H,len(e),np.median(e),np.percentile(e,95),np.median(ey),np.percentile(ey,95)))
    else: print("window",H,"none moving")
i=z["/imu/data_raw"]; print("imu gz still bias check")
