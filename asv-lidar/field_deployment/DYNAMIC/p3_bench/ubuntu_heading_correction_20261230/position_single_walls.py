"""Does turning the odometry's steps by the wall correction bring x and y nearer to the pool walls?  The whole bag of 2026-11-26, from D0-4 on.

    python position_single_walls.py                 (the runs of check_logs.py saved in ~/bag_check/whole_bag_runs)

Each window is taken as a run of its own: it starts with the heading by the walls.  The way the bridge gives for it is compared with the change of
the distance to a pool wall seen at both ends of the window.  One wall is enough here (check_logs.py needs both walls of a pair, which are rarely
seen along the pool); a wall is a line of at least 5 m.  A window counts only if the way by the walls agrees between two walls of a pair, where both are seen, within 0.4 m.
"Separate" windows do not overlap.  Three tracks: the odometry as received, the odometry turned by the correction, and /map_odom's own steps in the wall frame.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); BRIDGE = os.path.join(HERE, "..", ".."); sys.path[:0] = [BRIDGE, os.path.join(HERE, "..", "heading_correction_20261230")]
import check_logs as cl, pool_walls
from log_parser import _ts_to_seconds
B = os.path.expanduser("~/bag_check/"); CACHE = B + "whole_bag_runs/walls_at_decisions.npz"; NAMES = ("left", "right", "astern", "ahead")


def track(name):
    rows = [r for r in map(json.loads, open(f"{B}whole_bag_runs/{name}/decisions.jsonl")) if r["type"] == "decision"]
    return np.array([[_ts_to_seconds(r["telemetry"]["ts"].strip("[]")), *r["sensor"]["pose"]] for r in rows])


off, on, mp = track("odom_off"), track("odom_on"), track("map_on"); k = off[:, 0]
if not os.path.exists(CACHE):
    os.chdir(BRIDGE); lines, scans = cl.lines_of(B + "scans/odom_all.log"); t, T, _, _ = cl.reference(lines, scans, cl.START_D04); D = []
    for i in np.searchsorted(t, k - 1e-3).clip(0, len(t) - 1):
        h, d = pool_walls.scan_walls(scans[i][1]); d = pool_walls.renamed(d, 0 if h is None else int(round((T[i] - h) / 90.0))); D.append([d.get(n, np.nan) for n in NAMES])
    np.savez(CACHE, T=np.interp(k, t, T), D=np.array(D, float))
z = np.load(CACHE); T, D = z["T"], z["D"]; h = np.radians(T); ahead = cl.position_check.LIDAR_AHEAD_M * np.column_stack([np.sin(h), np.cos(h)])
late = k >= cl.START_D04; print("decisions from D0-4 on:", late.sum(), "| wall seen:", {n: int(np.isfinite(D[late, i]).sum()) for i, n in enumerate(NAMES)})


def wall_way(a, b, axis):
    """The way along the axis by each wall of the pair, base_link; NaN where a wall is not seen at both ends."""
    low, high = 2 * axis, 2 * axis + 1
    return np.column_stack([D[b, low] - D[a, low], D[a, high] - D[b, high]]) - (ahead[b, axis] - ahead[a, axis])[:, None]


def way(R, a, b, axis, turned=True):
    c = h[a] - np.radians(R[a, 3]) if turned else np.zeros(len(a)); dx, dy = R[b, 1] - R[a, 1], R[b, 2] - R[a, 2]
    return dx * np.cos(c) + dy * np.sin(c) if axis == 0 else dy * np.cos(c) - dx * np.sin(c)



def separate(starts, span):
    first, n = -1e9, 0
    for s in starts:
        if s - first >= span: first, n = s, n + 1
    return n


from scipy.stats import wilcoxon
for span in (30, 60):
    b = np.searchsorted(k, k + span); a = np.flatnonzero((b < len(k)) & late); b = b[a]; near = k[b] - k[a] < span + 1.5; a, b = a[near], b[near]
    print(f"\nchange over {span} s, m: median / 95 % / largest")
    for axis, name in enumerate(("across", "along")):
        W = wall_way(a, b, axis); both = np.isfinite(W).all(axis=1); good = np.isfinite(W).any(axis=1) & ~(both & (np.abs(W[:, 0] - W[:, 1]) > 0.4)); w = np.nanmean(W[good], axis=1); A, Z = a[good], b[good]
        e = {"odometry, off": np.abs(way(off, A, Z, axis) - w), "odometry, on": np.abs(way(on, A, Z, axis) - w), "/map_odom": np.abs(way(mp, A, Z, axis, turned=True) - w)}
        first, sep = -1e9, []
        for i, s in enumerate(k[A]):
            if s - first >= span: sep.append(i); first = s
        x, y = e["odometry, off"][sep], e["odometry, on"][sep]
        print(f"  {name}: windows {len(w)} (left out, the two walls disagree: {int((both & (np.abs(W[:, 0] - W[:, 1]) > 0.4)).sum())}), separate {len(sep)}; way by the walls, median {np.median(np.abs(w)):.2f} m")
        for n, v in e.items(): print(f"    {n:14s} {cl.three(v)}   separate windows: median {np.median(v[sep]):.2f}")
        print(f"    separate windows nearer to the walls with the option: {int((y < x).sum())} of {len(sep)}, Wilcoxon p = {wilcoxon(x, y).pvalue:.3g}")
        turn = np.abs(np.array([pool_walls.wrap(q, 180.0) for q in (T[Z] - off[Z, 3]) - (T[A] - off[A, 3])])); big = turn > 5
        if big.sum(): print(f"    windows in which the odometry's heading changed by more than 5 deg against the walls ({big.sum()}, separate {separate(k[A][big], span)}): off {cl.three(e['odometry, off'][big])}, on {cl.three(e['odometry, on'][big])}")
