"""What the LiDAR sees of the target is changed, everything else stays.  Arguments: project folder, output, every n-th episode, processes, variants."""
import sys, math, json, time, pickle, copy, os
from concurrent.futures import ProcessPoolExecutor
R=sys.argv[1]; OUT=sys.argv[2]; EVERY=int(sys.argv[3]); PROC=int(sys.argv[4]); NAMES=sys.argv[5:]
for p in ("src","tools/tiers"): sys.path.insert(0,f"{R}/{p}")
MODEL=f"{R}/runs/sac_formulation_seed0_bl3/kept_best_3M/best_model.zip"
def rect(L,B): return ((L/2,B/2),(-L/2,B/2),(-L/2,-B/2),(L/2,-B/2))
def pipe(d,n=12): return tuple((d/2*math.cos(2*math.pi*k/n),d/2*math.sin(2*math.pi*k/n)) for k in range(n))
T=rect(1.48,.65)
# name: (true hull or None, drawn, centre sd m, max heading error deg, drawn within m)
V={"nominal":(None,"true",0,0,99),"pipe_0.11":(None,pipe(.11),0,0,99),"pipe_0.30":(None,pipe(.30),0,0,99),
   "hull_err":(None,"true",.05,10,99),"hull_err_8m":(None,"true",.05,10,8),"hull_err_5m":(None,"true",.05,10,5),
   "size_1.2x0.6":(rect(1.2,.6),"true",.05,10,99),"size_1.2x1.0":(rect(1.2,1.0),"true",.05,10,99),"size_2.2x0.9":(rect(2.2,.9),"true",.05,10,99),
   "measured":(T,"true",.05,10,99),"measured_pipe_0.25":(T,pipe(.25),0,0,99),"measured_box":(T,rect(.92,.65),0,0,99),"measured_plate_long":(T,rect(.92,.02),0,0,99),"measured_plate_across":(T,rect(.02,.65),0,0,99)}
W={}
def init():
    import torch; torch.set_num_threads(1)
    import common, targets
    common._init_worker(MODEL,{"EMERGENCY_STOP_ENABLED":False}); W["D"]=targets.hull_polygon.__defaults__
def job(a):
    import common, targets, numpy as np
    name,it=a; true,drawn,sd,he,rng=V[name]; env=common._WORKER["env"]
    targets.hull_polygon.__defaults__=(true,) if true else W["D"]
    r=np.random.default_rng(it["episode_seed"]); dh=r.uniform(-he,he) if he else 0.
    L=env.lidar; orig=type(L).scan; st=dict(steps=0,seen=0)
    def scan(pos,h,obstacles=None):
        o=list(obstacles); n=len(env.obstacles)
        for k,t in enumerate(env.targets):
            near=math.hypot(t.x-pos[0],t.y-pos[1])<=rng
            e=r.normal(0,sd,2) if sd else (0.,0.)
            off=(true or W["D"][0]) if drawn=="true" else drawn
            o[n+k]=targets.hull_polygon(t.x+e[0],t.y+e[1],t.heading+dh,off) if near else [(-500.,-500.),(-500.,-499.),(-499.,-499.)]
        return orig(L,pos,h,obstacles=o)
    L.scan=scan
    try: row=common.run_episode(env,copy.deepcopy(it["built"]),it["episode_seed"],"model",common._WORKER["model"])
    finally: del L.scan
    return dict(variant=name,test_id=it["test_id"],cls=it["class"] if "class" in it else it["cell"],source=it["source"],outcome=row["outcome"],hit_target=bool(row["collided_target"]),rng=float(row["min_target_range"]))
if __name__=="__main__":
    from test_set_builder import build
    kept,_=build("4.0"); S=[i for i in kept if i["variant"] in("CV","FIX") and "null" not in i["cell"]][::EVERY]
    print(len(S),"episodes",flush=True); t=time.time(); rows=[]
    with ProcessPoolExecutor(PROC,initializer=init) as ex:
        for n in NAMES or list(V):
            x=list(ex.map(job,[(n,i) for i in S],chunksize=2)); rows+=x; json.dump(rows,open(OUT,"w"))
            print(f"{n:14s} success {sum(q['outcome']=='goal' for q in x)/len(x):.3f} target {sum(q['hit_target'] for q in x)/len(x):.3f}  {time.time()-t:.0f}s",flush=True)
