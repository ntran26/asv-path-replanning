"""
How well the target's hull is drawn from its pillar (`target_hull.py`), on the bench.

    python p3_target_hull_study.py logs                     every July 2026 log: no target was there, so no hull may appear
    python p3_target_hull_study.py logs --logs "2026-11-26/D0-?-RAW.log" --pose-map nov2026 --scans 10
    python p3_target_hull_study.py episodes --tag try --every 4       test set v4 in the simulator

`logs`: each log is decoded and placed as the bridge does it, and read once with each field case's target,
as if it had been expected there; with the log's own panels known to the drawing, and without.  Known panels also
get their squares: [found in this share of the scans after the first finding, metres from the mark].  A log that names
no test case is placed at the start of the open-basin leg, and has no known panels.  --scans 10: of a log with
every scan, those between two decisions help to find the pillars, as with a relay's --all-scans.

`episodes`: the constant-speed targets of test set v4 (421 episodes), the deployed policy, no safety layer,
the measured hull.  The LiDAR sees the pillar only; the hull is found and drawn from it, at the estimated
pose.  Same episodes, seeds and July losses as results/field_suite/target_outline/pillar_study.py, whose
drawn hull followed the target's true pose.  Variants: <side in cm>[_july][_bare]; bare: no hull drawn.

The field cases through the vessel's own line format, with obstacles beside the target's line:
`p3_closed_loop.py --pillar 0.4 --target-hull`.
Output: p3_bench/target_hull/<tag>.json
"""

from __future__ import annotations

import p3_bridge as pb  # first: the simulator's modules

import argparse
import collections
import contextlib
import copy
import glob
import io
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import constants as cfg
import p3_shadow_replay as replay
import udp_live_p3 as live
from log_parser import BluefinStreamDecoder
from p3_closed_loop import JULY_FOUND
from p3_link import PoseSync
from target_hull import OUTLINE, TargetHull

VARIANTS = ("35", "40", "35_july", "40_july", "40_bare", "40_july_bare")


def log_frames(path, pose_map="july"):
    """[(frame in the map, whether the bridge decides on it: two per second at most)] of the log, and its layout's panels."""
    try:
        built = live.test_case_scenario(replay.log_test_case(path))
    except ValueError:
        built = pb.field_scenario((5.0, 2.0), (5.0, 22.0))
    sync = PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map=pose_map))
    transform, frames, last = None, [], -1.0
    with open(path, errors="ignore") as fh:
        for line in fh:
            t = replay.line_time(line)
            frame = None if t is None else sync.push(line.rstrip("\n"), t)
            if frame is None:
                continue
            if transform is None:
                transform = pb.PoseTransform.anchored((frame.x_m, frame.y_m), live.path_start(built))
            deciding = frame.t_sec - last >= 0.4
            last = frame.t_sec if deciding else last
            frames.append((pb.frame_to_sensor(frame, transform, pose_stale=not sync.last_fresh), deciding))
    return frames, built.flags.get("fixed_obstacles", ())


def logs(args) -> int:
    import field_test_cases as ftc
    case, total = ftc.TestCase(), collections.Counter()
    for path in sorted(glob.glob(os.path.join(pb.HERE, args.logs))):
        with contextlib.redirect_stdout(io.StringIO()):
            every, panels = log_frames(path, args.pose_map)
        frames = [s for s, deciding in every if deciding]
        scans = every if args.scans > 2 else [(s, True) for s in frames]
        for known in (True, False) if len(panels) else (False,):
            drawn = {}
            for name in case.names():
                hull = TargetHull(case.target(name), panels if known else ())
                states = []
                for sensor, deciding in scans:
                    if deciding:
                        hull.draw(sensor)
                        states.append([s["state"] for s in hull.report.get("squares", ())])
                    else:
                        hull.look(sensor)
                squares = []                    # the last case's: they hardly depend on the target
                for mine, square in zip(zip(*states), hull.squares):
                    after = [s for s in mine if s != "not found"]
                    squares.append([round(after.count("found") / len(after), 2), round(math.dist(square.place, square.mark), 2)] if after else "none")
                total[known, "readings"] += len(frames)
                if hull.counts["found"] or hull.counts["kept"]:
                    drawn[name] = hull.counts["found"] + hull.counts["kept"]
            total[known, "drawn"] += sum(drawn.values())
            moving = sum(s.ego[0] > 0.2 for s in frames)
            print(f"{os.path.relpath(path, pb.HERE)}: {len(frames)} decisions, {len(scans)} scans, {moving} under way, panels {'known' if known else 'unknown'}: "
                  f"{'no hull' if not drawn else f'HULL {drawn}'}"
                  + (f"; squares {squares}" if known else ""), flush=True)
    for known in (True, False):
        print(f"panels {'known' if known else 'unknown'}: hull in {total[known, 'drawn']} of {total[known, 'readings']} readings of a decision")
    return int(total[True, "drawn"] + total[False, "drawn"] > 0)


class Fixed:
    """A pose estimate drawn before the scan, for the environment to use after it."""

    def __init__(self, noise):
        self.noise, self.pose = noise, None

    def perturb(self, *true_pose):
        return self.pose

    def __getattr__(self, name):
        return getattr(self.noise, name)


def start_worker():
    sys.path.insert(0, os.path.join(pb.SIM_ROOT, "tools", "tiers"))
    import torch
    torch.set_num_threads(1)
    import common
    import targets
    common._init_worker(pb.DEFAULT_MODEL, {"EMERGENCY_STOP_ENABLED": False})
    targets.hull_polygon.__defaults__ = (OUTLINE,)


def episode(job):
    import common
    import targets
    from ship import LIDAR_OFFSET_M
    variant, item = job
    side, july_losses, bare = 0.01 * int(variant[:2]), "july" in variant, "bare" in variant
    pillar = [(0.5 * side * a, 0.5 * side * b) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    env, rng = common._WORKER["env"], np.random.default_rng(item["episode_seed"])
    lidar, cast = env.lidar, type(env.lidar).scan
    hull, errors, seconds, other = None, {"found": [], "kept": []}, [], 0

    def scan(pos, heading, obstacles=None):
        nonlocal hull, other
        scene, t = list(obstacles), env.targets[0]
        a = math.radians(heading)
        x, y = pos[0] + LIDAR_OFFSET_M * math.sin(a), pos[1] + LIDAR_OFFSET_M * math.cos(a)
        rng.normal(0, 0.05, 2)                  # the draws of pillar_study.py, so that the losses are the same ones
        far, luck = math.hypot(t.x - x, t.y - y), rng.random()
        lost = july_losses and luck >= next(share for below, share in JULY_FOUND if far < below)
        scene[len(env.obstacles)] = [(-500.0, -500.0), (-500.0, -499.0), (-499.0, -499.0)] if lost else \
            targets.hull_polygon(t.x, t.y, t.heading, pillar)
        ranges = cast(lidar, pos, heading, obstacles=scene)
        if bare:
            return ranges
        if not isinstance(env._pose_noise, Fixed):
            env._pose_noise = Fixed(env._pose_noise)
        env._pose_noise.pose = env._pose_noise.noise.perturb(*pos, heading)
        if hull is None:
            hull = TargetHull({"start": (t.x, t.y), "heading_deg": t.heading, "speed_mps": t.speed}, env.obstacles, pillar_m=side, square_m=0.0)
            hull.steps = 0
        hull.steps += 1
        start = time.perf_counter()
        frame = hull.draw(pb.SensorFrame(t=hull.steps * cfg.UPDATE_RATE, ranges=ranges, pose=env._pose_noise.pose, ego=(0, 0, 0)))
        seconds.append(time.perf_counter() - start)
        pose = hull.report["pose"]
        if pose is not None:
            off = math.hypot(pose[0] - t.x, pose[1] - t.y)
            errors[hull.report["state"]].append((round(off, 3), round(abs((pose[2] - t.heading + 180) % 360 - 180), 1)))
            other += min((math.hypot(*(np.mean(p, axis=0) - pose[:2])) for p in env.obstacles), default=99.0) < off
            lidar.ranges = frame.drawn
            lidar._pool()
        return lidar.ranges

    noise = env._pose_noise
    lidar.scan = scan
    try:
        row = common.run_episode(env, copy.deepcopy(item["built"]), item["episode_seed"], "model", common._WORKER["model"])
    finally:
        del lidar.scan
        env._pose_noise = noise.noise if isinstance(noise, Fixed) else noise
    return {"variant": variant, "test_id": item["test_id"], "outcome": row["outcome"], "hit_target": bool(row["collided_target"]),
            "hull": dict(hull.counts) if hull else None, "hull_on_other": int(other), "errors": errors,
            "draw_ms_max": 1e3 * max(seconds, default=0.0), "draw_ms_mean": 1e3 * float(np.mean(seconds or [0.0]))}


def episodes(args) -> int:
    sys.path.insert(0, os.path.join(pb.SIM_ROOT, "tools", "tiers"))
    from test_set_builder import build
    kept, _ = build("4.0")
    chosen = [i for i in kept if i["variant"] in ("CV", "FIX") and "null" not in i["cell"]][::args.every]
    folder, rows, start = os.path.join(pb.HERE, "p3_bench", "target_hull"), [], time.time()
    os.makedirs(folder, exist_ok=True)
    print(len(chosen), "episodes", flush=True)
    with ProcessPoolExecutor(args.processes, initializer=start_worker) as pool:
        for variant in args.variants:
            mine = list(pool.map(episode, [(variant, i) for i in chosen], chunksize=2))
            rows += mine
            with open(os.path.join(folder, args.tag + ".json"), "w", encoding="utf-8") as fh:
                json.dump(rows, fh)
            text = (f"{variant:13s} success {np.mean([r['outcome'] == 'goal' for r in mine]):.3f} "
                    f"target collisions {np.mean([r['hit_target'] for r in mine]):.3f}")
            for state in ("found", "kept"):
                off = np.array([e for r in mine for e in r["errors"][state]])
                if len(off):
                    text += (f"; {state} {len(off)}: centre {np.median(off[:, 0]):.2f}/{np.percentile(off[:, 0], 95):.2f} m, "
                             f"heading {np.median(off[:, 1]):.0f}/{np.percentile(off[:, 1], 95):.0f} deg")
            print(text + f"; on another object {sum(r['hull_on_other'] for r in mine)}; drawing {np.mean([r['draw_ms_mean'] for r in mine]):.1f} ms, "
                  f"at most {max(r['draw_ms_max'] for r in mine):.0f} ms; {time.time() - start:.0f} s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=("logs", "episodes"))
    ap.add_argument("--logs", default="2026-07-0*/*.log", help="glob, relative to field_deployment/DYNAMIC/")
    ap.add_argument("--pose-map", choices=("july", "nov2026"), default="july", help="the logs' pose layout")
    ap.add_argument("--scans", type=int, choices=(2, 10), default=2, help="logs: per second")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--every", type=int, default=1, help="every n-th episode")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--tag", default="latest")
    args = ap.parse_args()
    return logs(args) if args.part == "logs" else episodes(args)


if __name__ == "__main__":
    raise SystemExit(main())
