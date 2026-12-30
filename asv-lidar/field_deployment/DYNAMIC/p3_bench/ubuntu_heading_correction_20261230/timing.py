"""release_to_sent of the live runs, ms: median / 99 % / largest, and what the correction did."""
import json, os, sys, numpy as np
H = os.path.expanduser("~/bag_check/live_corr/"); f = lambda v: "%.0f / %.0f / %.0f (n %d)" % (*np.percentile(np.array(v) * 1e3, [50, 99]), max(v) * 1e3, len(v))
def find(o, k):
    if isinstance(o, dict):
        for a, b in o.items():
            if a == k: yield b
            else: yield from find(b, k)
    elif isinstance(o, list):
        for b in o: yield from find(b, k)
for folder in ("runs_first", "runs_battery", "runs"):
    for c in ("odom_off", "odom_corrected", "map_off", "map_corrected", "odom_reset20_corrected", "odom_reset20_off", "odom_bow13_corrected", "map_no_source"):
        p = H + folder + "/" + c
        if not os.path.exists(p + "/decisions.jsonl"): continue
        D = [r for r in map(json.loads, open(p + "/decisions.jsonl")) if r["type"] == "decision"]; r = [x for d in D for x in find(d, "release_to_sent") if x is not None]
        if not r: print(folder, c, "no decisions"); continue
        q = [d["heading_correction"] for d in D if "heading_correction" in d]
        L = [json.loads(l) for l in open(p + "/shadow.jsonl")]; lay = [x for d in L for x in find(d, "layer") if isinstance(x, float)]; S = json.load(open(p + "/summary.json")) if os.path.exists(p + "/summary.json") else {}
        print(folder, c, "| release_to_sent", f(r), "| after the first 5", f(r[5:]), "| shadow layer", f(lay))
        if q: print("    correction deg at start %.1f, at end %.1f, since start: smallest %.1f, largest %.1f; kept %s" % (q[0]["deg"], q[-1]["deg"], min(v["since_start_deg"] for v in q), max(v["since_start_deg"] for v in q), sorted({v["problem"] for v in q if v["problem"]}) or "never"))
        if S: print("   ", {k: S.get(k) for k in ("heading_correction", "auto_stop", "exit_zero_sent", "errors", "lines_not_decoded", "backlog_max", "stale_frames", "target_hull")})
