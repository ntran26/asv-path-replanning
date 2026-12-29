import numpy as np, sys, calendar, time
f=sys.argv[1]; d=np.load(f+"_res.npz"); z=np.load(f+".npz"); T,ts,r,q,O,M=[d[k] for k in("T","ts","r","q","O","M")]; o=z["/odometry/filtered"]; true=O-r
qu=np.degrees(np.unwrap(np.radians(q*4)))/4
im=z["/imu/data_raw"]; g=np.concatenate([[0],np.cumsum(np.degrees(im[:-1,2])*np.clip(np.diff(im[:,0]),0,.05))]); G=np.interp(ts,im[:,0],g)
ep=lambda x:calendar.timegm(time.strptime("2026-11-26 "+x,"%Y-%m-%d %H:%M:%S"))
parts=[("whole bag",ts[0],ts[-1])]
if f=="pool": parts+=[("before D0-4",ts[0],ep("00:18:55")),("D0-1",ep("00:13:11"),ep("00:15:11")),("D0-2",ep("00:16:41"),ep("00:17:45")),("D0-4",ep("00:18:55"),ep("00:22:34")),("D0-5",ep("00:24:59"),ep("00:29:13")),("D0-6",ep("00:29:54"),ep("00:34:48")),("from D0-4 on",ep("00:18:55"),ts[-1])]
else: parts+=[("stand at rest, from 4:00",ts[0]+240,ts[-1])]
print("==",f,"largest gap between wall scans %.2f s"%np.diff(ts).max())
for n,a,b in parts:
    k=(ts>=a)&(ts<=b); sl=np.polyfit(ts[k],(G-true)[k],1)[0]
    print("%s: turned %.0f deg; odom error start->end %+.1f, map %+.1f; gyro bias %.3f deg/s"%(n,np.abs(np.diff(true[k][::5])).sum(),(r[k][-1]-r[k][0]),(qu[k][-1]-qu[k][0]),sl))
    for H in(30,60,90):
        t=ts[k]; j=np.searchsorted(t,t+H); ok=j<len(t)
        if ok.sum()<50: continue
        cs=[np.abs(v[k][j[ok]]-v[k][ok]) for v in(r,qu,G-sl*ts-true)]
        print("   %2d s: "%H+" | ".join("%s med %.1f p95 %.1f max %.1f"%(m,np.median(c),np.percentile(c,95),c.max()) for m,c in zip(("odom","map","gyro-bias"),cs))+" | odom >10 deg: %.0f %%"%(100*(cs[0]>10).mean()))
# what drives the odometry error: 5 s blocks
A=(ep("00:18:55") if f=="pool" else ts[0]); e=[];tr=[];ab=[];st=[]
t=np.arange(A,ts[-1]-5,5.0); I=lambda v,x:np.interp(x,ts,v); de=I(r,t+5)-I(r,t); dt_=I(true,t+5)-I(true,t)
sp=np.interp(t+2.5,o[:,0],np.hypot(o[:,5],o[:,6]))
print("5 s blocks n %d: corr of odom error change with signed turn %.2f, |change| with |turn| %.2f, |change| with speed %.2f"%(len(t),np.corrcoef(de,dt_)[0,1],np.corrcoef(abs(de),abs(dt_))[0,1],np.corrcoef(abs(de),sp)[0,1]))
for lo,hi in((0,1),(1,3),(3,6),(6,20)):
    k=(abs(dt_)/5>=lo)&(abs(dt_)/5<hi)
    if k.sum()>3: print("   |rate| %d-%d deg/s: n %d mean change %+.2f, mean |change| %.2f deg per 5 s"%(lo,hi,k.sum(),de[k].mean(),abs(de[k]).mean()))
print("largest 1 s changes of odom error:",[(round((x-ts[0])/60,2),round(v,1)) for v,x in sorted(((I(r,x+1)-I(r,x),x) for x in np.arange(A,ts[-1]-1,1.0)),key=lambda y:-abs(y[0]))[:5]])
L=z["/laser_odom"]; x=np.interp(ts,L[:,0],np.degrees(np.unwrap(L[:,4])))-O; print("laser_odom yaw minus odometry/filtered yaw: sd %.2f, range %.1f..%.1f"%(x.std(),x.min()-np.median(x),x.max()-np.median(x)))
