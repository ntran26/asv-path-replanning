"""Summary of the late-view runs: goal and collisions per setting and per case."""
import csv, glob, os
from collections import Counter
D = os.path.dirname(os.path.abspath(__file__)); T = {}
for f in sorted(glob.glob(D + "/static_*.csv")):
    r = list(csv.DictReader(open(f))); k = os.path.basename(f)[:-4]; T[k] = r
    for n, g in (("easy", [q for q in r if q["case"][0] == "e"]), ("medium+hard", [q for q in r if q["case"][0] != "e"])):
        c = Counter(q["outcome"] for q in g); print(f"{k:22s} {n:12s} goal {c['goal']}/{len(g)}  " + "  ".join(f"{a} {b}" for a, b in sorted(c.items()) if a != "goal"))
print("\ncase       " + "  ".join(k.replace("static_", "s").replace("_target_", "/t") for k in T))
for n in sorted({q["case"] for q in r}, key=lambda n: ("emh".index(n[0]), n)):
    print(f"{n:10s} " + "  ".join(f"{sum(q['outcome'] == 'goal' for q in T[k] if q['case'] == n):>{len(k) - 10}d}" for k in T))
