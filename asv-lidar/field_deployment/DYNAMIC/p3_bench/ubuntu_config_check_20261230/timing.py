"""release_to_sent of the runs, ms: median / 99 % / largest."""
import glob, json, os, numpy as np
B = os.path.expanduser("~/bag_check/")
def find(o, k):
    if isinstance(o, dict):
        for a, b in o.items():
            if a == k: yield b
            else: yield from find(b, k)
    elif isinstance(o, list):
        for b in o: yield from find(b, k)
def show(label, p):
    r = [x for d in map(json.loads, open(p + "/decisions.jsonl")) if d["type"] == "decision" for x in find(d, "release_to_sent") if x is not None]
    if not r: print(label, "no decisions"); return
    S = json.load(open(p + "/summary.json")) if os.path.exists(p + "/summary.json") else {}
    print("%-46s %3.0f / %3.0f / %3.0f (n %d)" % (label, *np.percentile(np.array(r) * 1e3, [50, 99]), max(r) * 1e3, len(r)), {k: S.get(k) for k in ("auto_stop", "exit_zero_sent", "errors", "lines_not_decoded", "backlog_max")})
for n in ("runs_first", "runs"):
    for c in ("odom_off", "map_off"):
        if os.path.exists(f"{B}live_corr/{n}/{c}/decisions.jsonl"): show(f"before, {n}, medium_1 {c}", f"{B}live_corr/{n}/{c}")
for p in sorted(glob.glob(B + "config_check/runs*/*/hard_3-r1") + glob.glob(B + "config_check/runs*/*/medium_1-r1")): show("now, " + "/".join(p.split("/")[-3:-1]), p)
