"""
False moving tracks and pose jumps: their effect on the bridge's runs (bench only).

    python p3_disturbance_study.py --repeats 10 --tag study
    python p3_disturbance_study.py --cases leg --conditions none ghost --repeats 1 --tag try

The closed-loop rehearsal of p3_closed_loop.py (simulated vessel, the real bridge and policy,
simulated time), with the reported pose or the scan disturbed.  The vessel, the target, the walls
and every collision stay the simulator's true ones; only what the bridge receives changes.

    none        the pose noise of training only
    jumps       the reported pose jumps as the SLAM pose did on 2026-11-26: 23 jumps a minute, median
                step 0.13 m and 0.77 deg (p3_bench/ego_estimate_check/summary.json).  Each jump
                draws a new error, so the errors do not add up
    jumps_filt  the same jumps, with the bridge's --ego-jump-m 0.15
    jumps_x3    the jumps three times as large
    shift       one jump of 0.9 m, sideways to the path, 8 s after the start, that stays
    shift_filt  the same, with --ego-jump-m 0.15
    ghost       a small moving return that no ship makes, 0.8 m inside the map's side edge, where
                most false tracks of the July logs were (0.4 m wide, 0.23 to 0.65 m/s as there):
                5 s on, 5 s off.  Its returns also reach the range sectors, as a real one's would

The basin's walls stand 1.5 m outside the map, as in training, so a pose error has to move them by
more than 1.2 m before their returns pass the map gate.

A false track is a moving track more than 1.5 m from the true target, or any without a target.
Output: p3_bench/disturbance/<tag>.json, one row per run; a table per condition.
"""
import p3_closed_loop as cl  # first: through p3_bridge, the simulator's modules

import argparse
import collections
import json
import math
import os
from multiprocessing import get_context

import numpy as np

import udp_live_p3 as live

HERE = cl.HERE
JUMPS_PER_MIN, STEP_M, STEP_DEG = 23.2, 0.129, 0.766
SD_M = STEP_M / (1.1774 * math.sqrt(2))         # per axis: the difference of two draws has this median
SD_DEG = STEP_DEG / (0.6745 * math.sqrt(2))
FALSE_M = 1.5
FILTER = ["--ego-jump-m", "0.15"]
CONDITIONS = ("none", "jumps", "jumps_filt", "jumps_x3", "shift", "shift_filt", "ghost")


def run(job):
    name, offset, repeat, condition = job
    kind = condition.replace("_filt", "")
    # the same draws in every process, and for every condition of one case and repeat
    rng = np.random.default_rng([repeat, sum(map(ord, name)), 77])
    seen = collections.Counter()
    ships, plain_vessel, plain_geometry, plain_setup = [], cl.Vessel, cl.geometry, live.setup

    class Disturbed(plain_vessel):
        error, next_jump, ghost, started = (0.0, 0.0, 0.0), None, None, None

        def __init__(self, *a):
            super().__init__(*a)
            ships.append(self)

        def lines(self, t, scan):
            if self.started is None:
                self.started = t
                self.next_jump = t + rng.exponential(60.0 / JUMPS_PER_MIN)
            since = t - self.started
            if kind.startswith("jumps") and t >= self.next_jump:
                k = 3.0 if kind == "jumps_x3" else 1.0
                self.error = (rng.normal(0, k * SD_M), rng.normal(0, k * SD_M), rng.normal(0, k * SD_DEG))
                self.next_jump = t + rng.exponential(60.0 / JUMPS_PER_MIN)
            if kind == "shift" and since >= 8.0 and self.error == (0.0, 0.0, 0.0):
                self.error = (0.0, 0.9 * (1 if rng.random() < 0.5 else -1), 0.0)
            env, scene = self.env, self.env.obstacles
            if kind == "ghost":
                polygon = self.ghost_polygon(since)
                if polygon is not None:
                    env.obstacles = list(scene) + [polygon]
            try:
                out = super().lines(t, scan)
            finally:
                env.obstacles = scene
            if any(self.error):
                stamp, values = out[0].split("]")
                a, b, c = (float(q) + e for q, e in zip(values.split(","), self.error))
                out[0] = "%s]%+08.3f,%+08.3f,%+08.3f" % (stamp, a, b, (c + 180.0) % 360.0 - 180.0)
            return out

        def ghost_polygon(self, since):
            phase, env = since % 10.0, self.env
            if phase >= 5.0:
                self.ghost = None
                return None
            if self.ghost is None:              # just inside the map's side edge, ahead of the vessel
                side = rng.random() < 0.5
                ahead = 1.0 if math.cos(math.radians(env.asv_h)) >= 0 else -1.0
                self.ghost = (0.8 if side else env.map_width - 0.8, env.asv_y + ahead * rng.uniform(2.0, 7.0),
                              rng.uniform(0.23, 0.65) * (1 if rng.random() < 0.5 else -1))
            x, y, v = self.ghost
            y += v * phase
            return [(x - 0.2, y - 0.2), (x + 0.2, y - 0.2), (x + 0.2, y + 0.2), (x - 0.2, y + 0.2)]

    def setup(args):
        got = plain_setup(args)
        handler, handle = got[0], got[0].handle

        def watched(*a, **k):
            decision = handle(*a, **k)
            if decision is None or handler.stopped is not None:
                return decision
            env, ship = handler.bridge.env, ships[0]
            ex, ey, _ = env.estimated_pose()
            shift = (ex - ship.env.asv_x, ey - ship.env.asv_y)      # the map moves with the pose error
            false, true = 0, 0
            for track in env.tracks:
                x, y = track.position[0] - shift[0], track.position[1] - shift[1]
                if ship.target and math.hypot(x - ship.target.x, y - ship.target.y) <= FALSE_M:
                    true += 1
                else:
                    false += 1
            seen.update(decisions=1, false=bool(false), true=bool(true))
            return decision

        handler.handle = watched
        return got

    cl.Vessel, live.setup = Disturbed, setup
    if condition.endswith("_filt"):
        cl.geometry = lambda n: plain_geometry(n) + FILTER
    try:
        row = cl.run((name, offset, 0.0, repeat, "bridge", "received", 0.0))
    finally:
        cl.Vessel, cl.geometry, live.setup = plain_vessel, plain_geometry, plain_setup
    n = max(1, seen["decisions"])
    row.update(condition=condition, false_track_share=round(seen["false"] / n, 3),
               true_track_share=round(seen["true"] / n, 3))
    return row


def main():
    os.environ["PYTHONWARNINGS"] = "ignore"
    os.environ["OMP_NUM_THREADS"] = "1"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="all", help="all: the 15 field cases")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--tag", default="latest")
    args = ap.parse_args()
    with open(os.path.join(HERE, "..", "..", "static_dynamic_obstacles", "results", "field_suite", "both_from_rest",
                           "summary.json"), encoding="utf-8") as fh:
        chosen = json.load(fh)["chosen"]
    names = list(chosen) if args.cases == "all" else args.cases.split(",")
    jobs = [(n, float(chosen[n]["offset_s"]) if n in chosen else 0.0, j, c)
            for c in args.conditions for n in names for j in range(args.repeats)]
    folder = os.path.join(HERE, "p3_bench", "disturbance")
    os.makedirs(folder, exist_ok=True)
    rows = []
    with get_context("spawn").Pool(min(args.processes, len(jobs))) as pool:
        for row in pool.imap(run, jobs, chunksize=1):
            rows.append(row)
            if len(rows) % 50 == 0 or len(rows) == len(jobs):      # kept as it goes
                with open(os.path.join(folder, args.tag + ".json"), "w", encoding="utf-8") as fh:
                    json.dump(rows, fh, indent=0)
    print("condition    goal      false-track share  max cross-track (median)  not reached")
    for c in args.conditions:
        mine = [r for r in rows if r["condition"] == c]
        middle = sorted(r["max_cross_track_m"] for r in mine)[len(mine) // 2]
        print("%-11s %4d/%-4d  %14.2f  %21.2f    %s" % (
            c, sum(r["outcome"] == "goal" for r in mine), len(mine),
            sum(r["false_track_share"] for r in mine) / len(mine), middle,
            dict(collections.Counter(f"{r['case']} {r['outcome']}" for r in mine if r["outcome"] != "goal"))))


if __name__ == "__main__":
    main()
