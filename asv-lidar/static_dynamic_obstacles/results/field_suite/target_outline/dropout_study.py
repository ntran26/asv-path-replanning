"""Dropouts of the pillars: a longer hold, and every LiDAR scan instead of two a second.  Closed-loop rehearsal, 0.4 m pillars.

    python dropout_study.py OUT.json july_hold2,july_hold6,july_10hz,nov_hold2,nov_10hz all 10 8      (8 processes, about 9 minutes)

The run folders go to `keep` beside OUT.json.  "10hz" draws a pillar as found if any of five scans has it, the scans being
independent; this flatters it, see README.md."""
import sys,os,json,time
from multiprocessing import get_context
F=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),*[".."]*4,"field_deployment","DYNAMIC"))
sys.path.insert(0,F);os.chdir(F)
JULY=((4,.94),(6,.64),(8,.21),(10,.09),(99,.03))
NOV=((4,.99),(6,.94),(8,.38),(99,.38))              # 0.25 m cylinder, 4+ beams; beyond 9 m not measured
any5=lambda tb:tuple((d,1-(1-p)**5) for d,p in tb)
V={"july_hold2":(JULY,2,6),"july_hold6":(JULY,6,6),"july_hold10":(JULY,10,10),"july_10hz":(any5(JULY),2,6),
   "nov_hold2":(NOV,2,6),"nov_hold6":(NOV,6,6),"nov_10hz":(any5(NOV),2,6)}
def go(a):
    v,job=a
    import p3_closed_loop as c
    table,hold,follow=V[v]
    c.JULY_FOUND=table
    import p3_bridge,target_hull
    target_hull.FOLLOW_S=float(follow)
    j=list(job);j[8]=job[8]+["--hull-hold-s",str(hold)]
    r=c.run(tuple(j));r["variant"]=v;return r
if __name__=="__main__":
    os.environ["PYTHONWARNINGS"]="ignore";os.environ["OMP_NUM_THREADS"]="1"
    ch=json.load(open(os.path.join(F,"..","..","static_dynamic_obstacles","results","field_suite","both_from_rest","summary.json")))["chosen"]
    out,vs,cs,n,pr=sys.argv[1],sys.argv[2].split(","),sys.argv[3],int(sys.argv[4]),int(sys.argv[5])
    cs=list(ch) if cs=="all" else cs.split(",")
    seen={"pillar":.4,"losses":"july","beside":0.,"static":.4,"keep":None}
    KD=os.path.join(os.path.dirname(out),"keep");ex=["--target-hull","--pillar-side","0.4","--static-pillar-side","0.4"]
    jobs=[(v,(k,float(ch[k]["offset_s"]),0.,j,"bridge","received",0.,dict(seen,keep=os.path.join(KD,v)),ex)) for v in vs for k in cs for j in range(n)]
    t=time.time()
    with get_context("spawn").Pool(pr) as pool: rows=pool.map(go,jobs,chunksize=2)
    json.dump(rows,open(out,"w"));print(vs,len(rows),"runs",round(time.time()-t),"s; goal",sum(r["outcome"]=="goal" for r in rows))
