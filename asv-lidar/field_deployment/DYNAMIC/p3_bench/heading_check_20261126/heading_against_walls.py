import numpy as np, sys
f=sys.argv[1]; z=np.load(f+".npz"); w=np.load(f+"_walls.npz"); o,m=z["/odometry/filtered"],z["/map_odom"]; t0=o[0,1]; ts=w["t"]; good=np.isfinite(w["B"])&(w["Q"][:,0]>3)&(w["Q"][:,3]>0.5)
ts,B=ts[good],w["B"][good]; oy=np.degrees(np.unwrap(o[:,4])); T=np.interp(m[:,0],o[:,0],oy); my=T+np.degrees(np.unwrap(m[:,4]-np.radians(T)))
uw=lambda e:np.degrees(np.unwrap(np.radians(e*4)))/4
O=np.interp(ts,o[:,0],oy); Mi=np.clip(np.searchsorted(m[:,0],ts),0,len(m)-1); M=my[Mi]
def wrap90(e): return (e+45)%90-45
r=uw(wrap90(O+B)); r-=np.median(r[:50]); T=ts-ts[0]; print("==",f,"scans used",len(ts)); 
q=wrap90(M+B); mc=np.degrees(np.angle(np.mean(np.exp(1j*np.radians(q*4)))))/4; q=wrap90(q-mc)
np.savez(f+"_res.npz",T=T,ts=ts,r=r,q=q,O=O,M=M,B=B)
print("min | odom-wall (unwrapped) median sd | map-wall (mod 90, about its mean) median sd")
for k in range(int(T[-1]//60)+1):
    s=(T>=60*k)&(T<60*k+60)
    if s.sum()>20: print("%2d n%4d  %7.2f %5.2f   %7.2f %5.2f  | diff %7.2f"%(k,s.sum(),np.median(r[s]),r[s].std(),np.median(q[s]),q[s].std(),np.median((M-O)[s])))
