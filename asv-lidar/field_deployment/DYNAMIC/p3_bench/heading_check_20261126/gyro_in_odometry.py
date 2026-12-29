import numpy as np, sys
for f in("pool","lab"):
    z=np.load(f+".npz"); o,L,Lc,im=z["/odometry/filtered"],z["/laser_odom"],z["/laser_odom_cov"],z["/imu/data_raw"]; d=np.degrees
    print("==",f)
    t=o[1:-1,0]; yo=d(np.unwrap(o[:,4])); yl=d(np.unwrap(L[:,4])); gz=np.interp(t,im[:,0],np.convolve(d(im[:,2]),np.ones(5)/5,"same")); wz=d(o[1:-1,7]); wl=np.interp(t,L[:,0],d(L[:,7]))
    move=np.abs(gz)>4
    for n,k in(("all",np.ones(len(t),bool)),("|gyro|>4",move)):
        if k.sum()<100: continue
        A=np.c_[gz[k],wl[k],np.ones(k.sum())]; c,*_=np.linalg.lstsq(A,wz[k],rcond=None); print(n,"n",k.sum(),"| published rate: corr with gyro %.3f, with laser %.3f; fit = %.2f gyro + %.2f laser %+.3f; rms diff gyro %.2f, laser %.2f"%(np.corrcoef(wz[k],gz[k])[0,1],np.corrcoef(wz[k],wl[k])[0,1],*c,np.sqrt(np.mean((wz-gz)[k]**2)),np.sqrt(np.mean((wz-wl)[k]**2))))
    # high-frequency: rate content above ~1 Hz, where the gyro sees motion the 10 Hz laser smooths
    hp=lambda x,n:x-np.convolve(x,np.ones(n)/n,"same"); n=int(1/np.median(np.diff(t)))
    print("above 1 Hz: corr published rate with gyro %.3f, with laser %.3f"%(np.corrcoef(hp(wz,n),hp(gz,n))[0,1],np.corrcoef(hp(wz,n),hp(wl,n))[0,1]))
    # at rest: mean published rate vs gyro mean vs laser mean
    rest=(t-t[0]>240)&(t-t[0]<400) if f=="lab" else (t-t[0]>290)&(t-t[0]<400)
    a,b=t[rest][0],t[rest][-1]; S=lambda T,y:(np.interp(b,T,y)-np.interp(a,T,y))/(b-a)*60; w=np.load(f+"_res.npz")
    print("rest stretch %.0f s, deg/min: true turn (walls) %.1f | odom yaw %.1f, laser_odom yaw %.1f | mean published rate %.1f, gyro %.1f"%(b-a,S(w["ts"],w["O"]-w["r"]),S(o[:,0],yo),S(L[:,0],yl),wz[rest].mean()*60,gz[rest].mean()*60))
    # yaw between two laser messages: does the odometry's yaw move with the gyro there?
    i=np.searchsorted(o[:,0],L[:,0]); i=i[(i>0)&(i<len(o)-1)]; dy=np.diff(yo); g2=np.interp(o[1:,0],im[:,0],d(im[:,2]))*np.diff(o[:,0]); k=(np.diff(o[:,0])<.03)&(np.abs(np.interp(o[1:,0],im[:,0],d(im[:,2])))>4); print("step-by-step yaw against gyro step: corr %.3f slope %.2f"%(np.corrcoef(dy[k],g2[k])[0,1],np.polyfit(g2[k],dy[k],1)[0]) if k.sum()>100 else "too few")
z=np.load("pool_res.npz"); T=z["T"]; k=(T>=280)&(T<=400); W=z["O"]-z["r"]; print("D0-1 (120 s): vessel really turned %.1f deg; odometry said %.1f; map said %.1f"%(W[k][-1]-W[k][0],z["O"][k][-1]-z["O"][k][0],z["M"][k][-1]-z["M"][k][0]))
g=np.load("pool.npz")["/imu/data_raw"]; ts=z["ts"]; G=np.concatenate([[0],np.cumsum(d(g[:-1,2])*np.clip(np.diff(g[:,0]),0,.05))]); G=np.interp(ts,g[:,0],G); print("gyro said %.1f raw, %.1f with the bias from the rest of the bag (-0.177 deg/s) removed"%(G[k][-1]-G[k][0],G[k][-1]-G[k][0]+.177*(ts[k][-1]-ts[k][0])))
