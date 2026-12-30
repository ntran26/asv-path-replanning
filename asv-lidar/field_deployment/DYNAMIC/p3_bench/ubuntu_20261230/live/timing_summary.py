import json, os, numpy as np
H = os.path.expanduser("~/bag_check/live/"); O = "p3_bench/ubuntu_20261230/live/"
def find(o, k):
    if isinstance(o, dict):
        for a, b in o.items():
            if a == k: yield b
            else: yield from find(b, k)
    elif isinstance(o, list):
        for b in o: yield from find(b, k)
f = lambda v: "%.1f / %.1f / %.1f (n %d)" % (*np.percentile(np.array(v) * 1e3, [50, 99]), max(v) * 1e3, len(v)) if len(v) else "none"
print("Milliseconds: median / 99 % / largest. Relay, bag player, bridge and shadow worker on one laptop (powersave governor, mains).")
print("Window runs: nested display (Xephyr), video on. Decisions counted from the first one.")
for n, p in (("odom, --all-scans, window", O + "odom_all"), ("map, --all-scans, window", O + "map_all"), ("odom, 2 scans/s, window", O + "odom_two"), ("odom, --all-scans, no window", H + "odom_headless"), ("earlier run dry-D-6 (24 December, older code, no hull, desktop window)", "p3_runs/dry-D-6")):
    if not os.path.exists(p + "/decisions.jsonl"): print(n, "missing"); continue
    D = [json.loads(l) for l in open(p + "/decisions.jsonl")]; D = [d for d in D if list(find(d, "release_to_sent"))]; S = json.load(open(p + "/summary.json"))
    g = lambda k: [x for d in D for x in find(d, k) if isinstance(x, (int, float))]; B = [x for d in D for x in find(d, "seconds_between") if isinstance(x, list)]
    keys = sorted({k for d in D[:3] for k in (d.get("timing") or d.get("timing_s") or {})})
    print(f"{n}:\n   release_to_sent {f(g('release_to_sent'))} | seconds_between, one scan {f([y for x in B for y in x])}, all between two decisions {f([sum(x) for x in B])}")
    print("   parts:", {k: f(g(k)) for k in keys if k not in ("release_to_sent",)})
    print("  ", {k: S.get(k) for k in ("decisions", "auto_stop", "errors", "lines_not_decoded", "backlog_frames", "pose_jumps", "target_hull")}, "pauses", [round(q["seconds"], 1) for q in S.get("pauses") or []])
