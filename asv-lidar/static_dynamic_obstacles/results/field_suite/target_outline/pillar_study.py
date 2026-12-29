"""A square pillar in the middle of the measured target, with and without the hull drawn from it.  Arguments: project folder, output, every n-th episode, processes, variants."""
import sys, math, json, time, copy
from concurrent.futures import ProcessPoolExecutor
from outline_study import R, OUT, EVERY, PROC, NAMES, T, W, init, rect
BEAM, FAR = 0.5, [(-500.,-500.),(-500.,-499.),(-499.,-499.)]
JULY=((4,.94),(6,.64),(8,.21),(10,.09),(99,.03))   # share of scans with 4 or more beams, by range
# name: (side m, hull drawn, found as often as in July, hull kept for s after the pillar is lost)
V={f"{w}_{k}":(w,*v) for w in (.3,.4,.5) for k,v in
   {"bare":(False,False,0),"hull":(True,False,0),"hull_kept":(True,False,2),"hull_july":(True,True,0),"hull_july_kept":(True,True,2)}.items()}
def width_deg(poly,x,y):
    b=[math.degrees(math.atan2(px-x,py-y)) for px,py in poly]; d=[(q-b[0]+180)%360-180 for q in b]; return max(d)-min(d)
def job(a):
    import common, targets, constants as cfg, numpy as np
    from ship import LIDAR_OFFSET_M
    name,it=a; side,hull,july,keep=V[name]; env=common._WORKER["env"]; pillar=rect(side,side)
    targets.hull_polygon.__defaults__=(T,); r=np.random.default_rng(it["episode_seed"]); dh=r.uniform(-10,10)
    L=env.lidar; orig=type(L).scan; last={}; n_scan=[0]; found=[]; keep_n=cfg.steps_for(keep) if keep else 0
    def scan(pos,h,obstacles=None):
        o=list(obstacles); n=len(env.obstacles); n_scan[0]+=1
        sx,sy=pos[0]+LIDAR_OFFSET_M*math.sin(math.radians(h)),pos[1]+LIDAR_OFFSET_M*math.cos(math.radians(h))
        for k,t in enumerate(env.targets):
            p=targets.hull_polygon(t.x,t.y,t.heading,pillar); d=math.hypot(t.x-sx,t.y-sy); e=r.normal(0,.05,2); u=r.random()
            seen=width_deg(p,sx,sy)>=4*BEAM and (not july or u<next(q for m,q in JULY if d<m))
            if seen: last[k]=n_scan[0]
            if d<10: found.append(seen)
            o[n+k]=p if seen or not july else FAR
            if hull and k in last and n_scan[0]-last[k]<=keep_n: o.append(targets.hull_polygon(t.x+e[0],t.y+e[1],t.heading+dh,T))
        return orig(L,pos,h,obstacles=o)
    L.scan=scan
    try: row=common.run_episode(env,copy.deepcopy(it["built"]),it["episode_seed"],"model",common._WORKER["model"])
    finally: del L.scan
    return dict(variant=name,test_id=it["test_id"],cls=it["class"] if "class" in it else it["cell"],source=it["source"],outcome=row["outcome"],hit_target=bool(row["collided_target"]),rng=float(row["min_target_range"]),found=sum(found)/max(len(found),1))
if __name__=="__main__":
    from test_set_builder import build
    kept,_=build("4.0"); S=[i for i in kept if i["variant"] in("CV","FIX") and "null" not in i["cell"]][::EVERY]
    print(len(S),"episodes",flush=True); t=time.time(); rows=[]
    with ProcessPoolExecutor(PROC,initializer=init) as ex:
        for n in NAMES or list(V):
            x=list(ex.map(job,[(n,i) for i in S],chunksize=2)); rows+=x; json.dump(rows,open(OUT,"w"))
            print(f"{n:24s} success {sum(q['outcome']=='goal' for q in x)/len(x):.3f} target {sum(q['hit_target'] for q in x)/len(x):.3f} found within 10 m {sum(q['found'] for q in x)/len(x):.2f}  {time.time()-t:.0f}s",flush=True)
