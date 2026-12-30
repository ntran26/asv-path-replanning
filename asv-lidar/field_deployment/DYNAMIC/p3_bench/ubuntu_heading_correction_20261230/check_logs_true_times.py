"""check_logs.py of ../heading_correction_20261230 on the whole bag, with the decisions at their true times, and one more position check.

    python check_logs_true_times.py                 (the four runs of check_logs.py, saved in ~/bag_check/whole_bag_runs)

`study` puts the first decision on the first scan.  On the whole bag the first decision is 1.0 s after it (the scans before had no
pose), so every decision was compared with the walls 1.0 s too early.  Here the time is the stamp of the decision's own scan; nothing else changes.

Second position check, "fresh start": the script's own keeps the frame of the start of the bag, so without the option its error holds the
whole turn of the frame since then.  A run lasts about a minute and starts with the right heading.  Here each 60 s window starts with the
heading by the walls, and the way made in it is compared with the change of the wall distances.
"""
import collections, json, math, os, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); BRIDGE = os.path.join(HERE, "..", ".."); sys.path[:0] = [BRIDGE, os.path.join(HERE, "..", "heading_correction_20261230")]
import check_logs as cl
from log_parser import _ts_to_seconds
os.chdir(BRIDGE); SAVED = os.path.expanduser("~/bag_check/whole_bag_runs/"); KEEP = {}


def bridge(lines, source, on, rotation):
    rows = [r for r in map(json.loads, open(f"{SAVED}{source}_{'on' if on else 'off'}/decisions.jsonl")) if r["type"] == "decision"]
    R = np.array([[_ts_to_seconds(r["telemetry"]["ts"].strip("[]")), *r["sensor"]["pose"], *r["sensor"]["ego"]] for r in rows])
    c = None
    if on:
        q = [r["heading_correction"] for r in rows]; s = np.array([v["since_start_deg"] for v in q])
        c = types.SimpleNamespace(start=q[0]["reading_deg"] - q[0]["since_start_deg"], counts=collections.Counter(v["problem"] or "followed" for v in q), largest_step=np.abs(np.diff(s)).max())
    return types.SimpleNamespace(correction=c), R, rows


walls_position, reference = cl.walls_position, cl.reference
def keep_reference(*a): KEEP["ref"] = reference(*a); return KEEP["ref"]
def keep_position(*a): KEEP["place"] = walls_position(*a); return KEEP["place"]
cl.bridge, cl.reference, cl.walls_position = bridge, keep_reference, keep_position


def fresh_start(runs, after, span):
    t, T = KEEP["ref"][:2]; place = KEEP["place"]; k = runs[0][:, 0]; h = np.radians(np.interp(k, t, T)); late = k >= after
    print(f"  position, fresh start, change over {span} s: decisions from D0-4 on {late.sum()}; with both walls of a pair, across {np.isfinite(place[late, 0]).sum()}, along {np.isfinite(place[late, 1]).sum()}")
    away = place - cl.position_check.LIDAR_AHEAD_M * np.column_stack([np.sin(h), np.cos(h)])       # base_link by the walls
    out = {}
    for on, R in runs.items():
        for axis in (0, 1):
            ok = np.flatnonzero(np.isfinite(away[:, axis]) & late); j = np.searchsorted(k[ok], k[ok] + span); q = j < len(ok); a, b = ok[q], ok[j[q]]
            near = k[b] - k[a] < span + 2; a, b = a[near], b[near]
            c = h[a] - np.radians(R[a, 3]); dx, dy = R[b, 1] - R[a, 1], R[b, 2] - R[a, 2]       # turned clockwise by c
            way = dx * np.cos(c) + dy * np.sin(c) if axis == 0 else dy * np.cos(c) - dx * np.sin(c)
            out[on, axis] = np.abs(way - (away[b, axis] - away[a, axis])), k[a], np.abs(away[b, axis] - away[a, axis])
    for axis, name in enumerate(("across", "along")):
        off, on = out[0, axis][0], out[1, axis][0]; starts = out[0, axis][1]
        apart = [0] if len(starts) else []
        for i in range(len(starts)):
            if starts[i] - starts[apart[-1]] >= span: apart.append(i)
        if len(off): print(f"    {name:7s} off {cl.three(off)} m, on {cl.three(on)} m; n {len(off)}, not overlapping {len(apart)}: off {np.median(off[apart]):.2f}, on {np.median(on[apart]):.2f} m, nearer with the option in {int((on[apart] < off[apart]).sum())}; way made by the walls, median {np.median(out[0, axis][2]):.2f} m")


for name, path, source in (("odometry", "odom_all.log", "odom"), ("map with the odometry's heading", "map_all.log", "map")):
    runs = cl.study(name, os.path.expanduser("~/bag_check/scans/") + path, source, after=cl.START_D04)
    for span in (30, 60): fresh_start(runs, cl.START_D04, span)
