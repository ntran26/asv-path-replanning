import numpy as np, sys
f=sys.argv[1]; z=np.load(f+".npz"); d=np.load(f+"_res.npz"); T,ts,r,q,O,M,B=[d[k] for k in("T","ts","r","q","O","M","B")]
im=z["/imu/data_raw"]; g=np.concatenate([[0],np.cumsum(np.degrees(im[:-1,2])*np.clip(np.diff(im[:,0]),0,.05))]); G=np.interp(ts,im[:,0],g)
L=z["/laser_odom"]; ly=np.interp(ts,L[:,0],np.degrees(np.unwrap(L[:,4]))); E=z["/Robot_Euler_Orientation"]; iy=np.interp(ts,im[:,0],np.degrees(np.unwrap(im[:,3])))
wall=-(np.degrees(np.unwrap(np.radians(B*4)))/4)   # vessel yaw seen from the walls, unwrapped scan to scan
Wy=O-r                                              # the same, unwrapped with the odometry's help
print("==",f,"largest scan-to-scan wall change %.1f deg; two unwrappings differ by max %.2f"%(np.abs(np.diff(wall)).max(),np.abs((wall-wall[0])-(Wy-Wy[0])).max()))
rate=np.gradient(np.interp(ts,z["/odometry/filtered"][:,0],np.degrees(np.unwrap(z["/odometry/filtered"][:,4]))),ts)
o=z["/odometry/filtered"]; sp=np.hypot(np.interp(ts,o[:,0],o[:,5]),np.interp(ts,o[:,0],o[:,6]))
print("change per minute, deg: wall  odom  map  gyro(raw)  laser_odom  imu-orientation | gyro z mean deg/s, speed m/s")
for k in range(int(T[-1]//60)+1):
    s=np.where((T>=60*k)&(T<60*k+60))[0]
    if len(s)<20: continue
    a,b=s[0],min(s[-1]+1,len(T)-1); print("%2d "%k+" ".join("%8.1f"%(v[b]-v[a]) for v in(Wy,O,M,G,ly,iy))+" | %6.3f %5.2f"%((G[b]-G[a])/(ts[b]-ts[a]),sp[a:b].mean()))
# stats in the sailing part, or all of the lab bag
A,Z=(660,1680) if f=="pool" else (0,1e9); s=(T>=A)&(T<Z); mr=np.convolve(rate,np.ones(5)/5,"same"); turn=np.abs(mr)>5
for n,v in(("odom",r),("map",q)):
    e=v-np.median(v[s])
    for lab,u in(("all",s),("|rate|<2",s&(np.abs(mr)<2)),("turns >5 deg/s",s&turn)):
        x=e[u]
        if len(x): print("%s minus wall, %s: n %d sd %.2f, 95 pct |.| %.2f, max %.2f deg"%(n,lab,len(x),x.std(),np.percentile(np.abs(x),95),np.abs(x).max()))
for H in(10,20,40,60,120):
    out=[]
    for n,v in(("odom",r),("map",q)):
        t=T[s]; x=v[s]; j=np.searchsorted(t,t+H); ok=j<len(t); c=np.abs(x[j[ok]]-x[ok]) 
        if len(c): out.append("%s median %.1f p95 %.1f max %.1f"%(n,np.median(c),np.percentile(c,95),c.max()))
    print("change of (yaw - wall) within %3d s: "%H+" | ".join(out))
# lag: shift each topic against the walls, high-passed over 20 s
def hp(v): 
    k=201; return v-np.convolve(np.pad(v,k//2,"edge"),np.ones(k)/k,"valid")
for n,a in(("odom",o),("map",z["/map_odom"])):
    y=np.degrees(np.unwrap(a[:,4])); w=Wy
    if n=="map": print("map: SLAM steps make the high-passed shift less certain")
    best=[(hp(np.interp(ts+tau,a[:,0],y)-w)[s&turn].std(),tau) for tau in np.arange(-0.4,0.41,0.02)] if (s&turn).sum()>50 else []
    if best: print(n,"best shift %.2f s (positive: topic late), sd %.2f there, %.2f at 0"%(min(best)[1],min(best)[0],[b for b,t in best if abs(t)<.001][0]))
