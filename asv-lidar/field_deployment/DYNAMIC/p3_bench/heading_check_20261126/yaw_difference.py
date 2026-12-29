import numpy as np, sys
f=sys.argv[1]; z=np.load(f+".npz"); W=lambda a:(a+180)%360-180
o,m=z["/odometry/filtered"],z["/map_odom"]
print("== ",f,"counts",len(o),len(m)); 
for n,a in(("odom",o),("map",m)):
    d=np.diff(a[:,0]); print(n,"header-receive ms p5/50/95",np.round(np.percentile((a[:,1]-a[:,0])*1e3,[5,50,95]),1),"dt median",np.median(d),"dups",(d==0).sum(),"back",(d<0).sum(),"max gap",d.max(),"rate",len(a)/(a[-1,1]-a[0,1]))
mm=m[np.argsort(m[:,0],kind="stable")]; oo=o[np.argsort(o[:,0],kind="stable")]
i=np.clip(np.searchsorted(mm[:,0],oo[:,0]),1,len(mm)-1); i-= (oo[:,0]-mm[i-1,0])<(mm[i,0]-oo[:,0])
ok=np.abs(mm[i,0]-oo[:,0])<=0.02; print("paired",ok.sum(),"of",len(oo),"pair dt p50/max ms",np.median(np.abs(mm[i,0]-oo[:,0])[ok])*1e3)
O,M=oo[ok],mm[i[ok]]; t0=min(o[0,1],m[0,1]); t=O[:,0]-t0
d=np.degrees(M[:,4]-O[:,4]); D=W(d); U=np.degrees(np.unwrap(np.radians(D)))
print("first common t=%.2f diff %.2f (odom %.2f map %.2f)"%(t[0],D[0],np.degrees(O[0,4]),np.degrees(M[0,4])))
c=W(D-np.degrees(np.angle(np.mean(np.exp(1j*np.radians(D)))))); ce=np.degrees(np.angle(np.mean(np.exp(1j*np.radians(D)))))
print("circ mean %.2f median %.2f p5 %.2f p95 %.2f"%(ce,W(ce+np.median(c)),W(ce+np.percentile(c,5)),W(ce+np.percentile(c,95))))
print("minute: median p5 p95 end | odom x y yaw end")
for k in range(int(t[-1]//60)+1):
    s=(t>=60*k)&(t<60*k+60)
    if s.any():
        b=np.median(U[s]); print("%2d %7.2f %7.2f %7.2f  end %7.2f | %6.2f %6.2f %7.1f"%(k,W(b),*(np.percentile(U[s],[5,95])-b),W(U[s][-1]),*O[s][-1,2:4],np.degrees(O[s][-1,4])))
np.savez(f+"_pairs.npz",t=t,O=O,M=M,D=D,U=U,t0=t0)
