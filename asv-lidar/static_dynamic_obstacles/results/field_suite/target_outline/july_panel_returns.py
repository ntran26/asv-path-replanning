"""July logs: where the black panels are, and how often they return, by range.  Run from field_deployment."""
import sys,glob,numpy as np
from scipy import ndimage
sys.path.insert(0,"STATIC")
from log_parser import frames_from_file
R=((-12,22),(-32,42)); B=(170,370)   # 0.2 m cells
def pts(F,off,sg):
    P=[]
    for i,(x,y,h,r) in enumerate(F):
        a=np.radians(h+off+sg*np.arange(len(r))*360/len(r)); k=(r>0.5)&(r<15.9)
        P.append(np.c_[x+r[k]*np.sin(a[k]),y+r[k]*np.cos(a[k]),r[k],np.full(k.sum(),i)])
    return np.vstack(P)
ALL=[]; ALL2=[]; ALLR=[]
for f in sorted(glob.glob("STATIC/2026-07-0[23]/[0-9].log")):
    F=[(q.x_m,q.y_m,q.yaw_deg,np.asarray(q.lidar_m)) for q in frames_from_file(f)]
    best=max(((np.sum(np.histogram2d(*pts(F,o,s)[:,:2].T,bins=B,range=R)[0]**2.),o,s) for o in (0,90,180,270) for s in (1,-1)))
    P=pts(F,*best[1:]); xy=np.array([q[:2] for q in F])
    H=np.histogram2d(P[:,0],P[:,1],bins=B,range=R)[0]
    lo,hi=xy.min(0),xy.max(0)
    print(f[-16:],len(F),"off",best[1:],"x %.1f..%.1f y %.1f..%.1f"%(lo[0],hi[0],lo[1],hi[1]))
    lab,n=ndimage.label(H>=0.12*len(F),np.ones((3,3)))
    for j in range(1,n+1):
        ix,iy=np.where(lab==j); w=H[ix,iy]; x=(ix*w).sum()/w.sum()*.2-11.9; y=(iy*w).sum()/w.sum()*.2-31.9
        if w.sum()<100 or np.ptp(ix)>8 or np.ptp(iy)>8 or not(lo[0]-3<x<hi[0]+3 and 3<y<19): continue
        d=np.hypot(xy[:,0]-x,xy[:,1]-y); near=np.hypot(P[:,0]-x,P[:,1]-y)<.7
        c=np.bincount(P[near,3].astype(int),minlength=len(F))
        ang=np.degrees(np.arctan2(x-xy[:,0],y-xy[:,1])); hid=np.zeros(len(F),bool)
        for k,(X,Y,h,r) in enumerate(F):
            b=int(round(((ang[k]-h-best[1])*best[2]%360)*len(r)/360))%len(r); q=r[(b+np.arange(-1,2))%len(r)]
            hid[k]=np.any((q>.5)&(q<d[k]-1))
        c2=np.bincount(P[np.hypot(P[:,0]-x,P[:,1]-y)<1.5,3].astype(int),minlength=len(F))
        for k in np.where(~hid)[0]:
            X,Y,h,r=F[k]; m=max(1,int(np.degrees(.3/max(d[k],.5))*len(r)/360))
            b=int(round(((ang[k]-h-best[1])*best[2]%360)*len(r)/360)); q=r[(b+np.arange(-m,m+1))%len(r)]
            ALL2.append((d[k],c2[k],((q<=.5)|(q>=15.9)).mean(),((q>.5)&(abs(q-d[k])<1)).mean(),((q>=d[k]+1)&(q<15.9)).mean(),((q>.5)&(q<=d[k]-1)).mean()))
        ALLR.extend(q[3] for q in F)
        for k in np.where(~hid)[0]: ALL.append((d[k],c[k],f[-16:]))
        print("   panel (%.1f, %.1f) %d points"%(x,y,w.sum()))
A=np.array([(a,b) for a,b,_ in ALL])
print("range  scans  >=1  >=4 beams  median")
for a,b in ((1,2),(2,4),(4,6),(6,8),(8,10),(10,13)):
    k=(A[:,0]>=a)&(A[:,0]<b); c=A[k,1]
    if len(c): print("%2d-%2d %6d  %.2f  %.2f  %d"%(a,b,len(c),(c>=1).mean(),(c>=4).mean(),np.median(c)))
print("radius 1.5 m (allows for position error):")
A2=np.array(ALL2)
for a,b in ((2,4),(4,6),(6,8),(8,10),(10,13)):
    k=(A2[:,0]>=a)&(A2[:,0]<b); q=A2[k]
    print("%2d-%2d  >=4 beams %.2f | beams within 0.3 m of centre line: none %.2f, at the panel %.2f, beyond %.2f, short %.2f"%(a,b,(q[:,1]>=4).mean(),*(q[:,j].mean() for j in (2,3,4,5))))
v=np.concatenate(ALLR); v=v[v>.5]
print("all returns by range (share): "+", ".join("%d-%d m %.2f"%(a,b,((v>=a)&(v<b)).mean()) for a,b in ((0,4),(4,6),(6,8),(8,10),(10,13),(13,17))))
print("share of beams with no return overall %.2f"%((np.concatenate(ALLR)>=15.9)|(np.concatenate(ALLR)<=.5)).mean())
