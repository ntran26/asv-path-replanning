"""
Position of /odometry/filtered and /map_odom against the pool walls, for one run or several (2026-12-27).

    python position_check.py p3_runs/S1-PF-odom-r1 p3_runs/S1-PF-map-r1

Each run folder's telemetry.log holds both topics, so every run compares them on the same motion, whichever
one it was flown on.  Both are placed as the bridge does: x and y zeroed at SPACE, the heading from the
odometry.  The reference is the LiDAR's distance to the pool walls in the last 3 s before SPACE and in the last
3 s of the log: the run is ended (Esc) once the vessel lies still, before it is brought back.

Printed per topic: the end position in the map, its distance from the goal (to compare with the tape), the
error against the walls, and the largest step the vessel cannot have made, from SPACE to the end.  The line "bridge" is the
pose the policy was given at the end (`decisions.jsonl`), and with it the error of its heading against the walls: a replay of the run
with --correct-heading (`p3_shadow_replay.py`) beside the run itself shows what the correction does.
"""

import argparse
import json
import math
import os

import numpy as np

import log_parser
import p3_bridge as pb
import pool_walls
from field_common import SECOND_POSE_LINE
from log_parser import BluefinStreamDecoder
from udp_live_p3 import EgoWindow

POOL_M = (14.3, 26.7)       # between the side walls and between the end walls, from the July scans; tape it
LIDAR_AHEAD_M = 0.63        # of base_link, on the vessel (/tf_static, 2026-12-03)
HALF_STEP_M = 0.05          # LiDAR ranges are cut to 0.1 m
SPAN_S = 3.0


def read(path):
    """(config, time of SPACE, {topic: rows of t, x, y, heading}, [(t, ranges)]) of a run's telemetry.log."""
    decoder = BluefinStreamDecoder(pose_map="nov2026")
    config, t, t_start, poses, scans, own = {}, None, None, {"odom": [], "map": []}, [], "odom"
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("#P3CONFIG,"):
                config = json.loads(line.split(",", 1)[1])
                own = config["args"]["pose_source"]
                if own not in poses or config["args"]["origin"] != "start":
                    raise SystemExit(f"[CHECK] {path}: not a run with --pose-source and --origin start")
            elif line.startswith("#P3START,"):
                t_start = t
            second, pose = SECOND_POSE_LINE.match(line), BluefinStreamDecoder._re_pose.match(line)
            if second or pose:
                t = log_parser._ts_to_seconds((second or pose).group("ts"))
                a, b, c = (float(v) for v in (second.group("a", "b", "c") if second else pose.group("y", "x", "yaw")))
                topic = second.group("name").lower() if second else own
                poses[topic].append((t, *log_parser.POSE_MAPS["nov2026"](a, b, c)))
            if line.startswith("[") and not second:
                frame = decoder.feed(line)
                if frame is not None:
                    t = log_parser._ts_to_seconds(frame.ts_str.strip("[]"))
                    scans.append((t, frame.lidar_m))
    if t_start is None:
        raise SystemExit(f"[CHECK] {path}: no start with SPACE in it")
    return config, t_start, {k: np.array(v) for k, v in poses.items() if v}, scans


def by_walls(ranges, yaw_deg, rotation, beam0_deg, pool):
    """(base_link in the pool, m from its left and near walls; heading in the pool), or None where a direction has no wall."""
    walls = pool_walls.WallHeading(0.0, beam0_deg, rotation)
    walls.add(0.0, ranges, yaw_deg)
    _, _, off, d = walls.scans[0]
    place = []
    for low, high, size in (("left", "right", pool[0]), ("astern", "ahead", pool[1])):
        seen = ([d[low] + HALF_STEP_M] if low in d else []) + ([size - d[high] - HALF_STEP_M] if high in d else [])
        if not seen:
            return None
        place.append(sum(seen) / len(seen))
    return np.array(place) - LIDAR_AHEAD_M * np.array([math.sin(math.radians(off)), math.cos(math.radians(off))]), off


def check(run_dir, pool=POOL_M):
    """{topic, "walls" or "bridge": end, to_goal_m, error_m, heading_error_deg, jump_m, jumps} of one run."""
    config, t_start, poses, scans = read(os.path.join(run_dir, "telemetry.log"))
    args, start = config["args"], np.array(config["start_xy"], dtype=float)
    goal = np.array([float(v) for v in args["goal"].split(",")]) if args.get("goal") else None
    if "odom" not in poses:
        raise SystemExit(f"[CHECK] {run_dir}: no /odometry/filtered in telemetry.log, so no heading")
    at = lambda topic, t: poses[topic][np.argmin(np.abs(poses[topic][:, 0] - t))]
    rotation = float(args["map_rotation"])
    if args["heading"] == "walls" or args.get("correct_heading"):
        with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as fh:
            rotation = float(json.load(fh)["anchor_rotation_deg"])
    place = {}
    for topic in poses:
        _, x, y, h = at(topic, t_start)
        place[topic] = pb.PoseTransform.anchored((x, y), start, rotation + at("odom", t_start)[3] - h)
    spots = {"start": [], "end": []}
    for t, ranges in scans:
        when = "start" if t_start - SPAN_S <= t <= t_start else "end" if t >= scans[-1][0] - SPAN_S and t > t_start else None
        spot = by_walls(ranges, at("odom", t)[3], rotation, args["lidar_index0_deg"], pool) if when else None
        if spot is not None:
            spots[when].append((t, *spot))
    out = {}
    if spots["start"] and spots["end"]:
        zero = np.median([s for _, s, _ in spots["start"]], axis=0) - start
        true = [(t, s - zero) for t, s, _ in spots["end"]]
        out["walls"] = {"end": np.median([s for _, s in true], axis=0)}
    for topic, rows in poses.items():
        def spot(t):
            return np.array(place[topic].apply(*at(topic, t)[1:])[:2])
        steps = EgoWindow(0.5)
        for t, x, y, h in rows[rows[:, 0] >= t_start]:
            steps._jump(t, x, y, h)
            steps._update(t, x, y, h)
            steps._poses.append((t, x, y, h))
        out[topic] = {"end": spot(scans[-1][0]), "jump_m": steps.jump_max_m, "jumps": steps.jumps}
        if "walls" in out:
            out[topic]["end"] = np.median([spot(t) for t, _ in true], axis=0)
            out[topic]["error_m"] = float(np.hypot(*np.median([spot(t) - s for t, s in true], axis=0)))
    if "walls" in out:
        with open(os.path.join(run_dir, "decisions.jsonl"), encoding="utf-8") as fh:
            used = [r["sensor"]["pose"] + [r["telemetry"]["ts"]] for r in map(json.loads, fh) if r["type"] == "decision"]
        used = {log_parser._ts_to_seconds(ts.strip("[]")): (np.array([x, y]), h) for x, y, h, ts in used}
        pairs = [(used[t], s, h) for (t, s), (_, _, h) in zip(true, spots["end"]) if t in used]
        if pairs:
            out["bridge"] = {"end": np.median([p for (p, _), _, _ in pairs], axis=0),
                             "error_m": float(np.hypot(*np.median([p - s for (p, _), s, _ in pairs], axis=0))),
                             "heading_error_deg": float(np.median([pool_walls.wrap(own - h) for (_, own), _, h in pairs]))}
    for row in out.values():
        row["to_goal_m"] = None if goal is None else float(np.hypot(*(row["end"] - goal)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders of udp_live_p3.py")
    ap.add_argument("--pool", default="%g,%g" % POOL_M, help="the pool's width and length, m")
    args = ap.parse_args()
    pool = tuple(float(v) for v in args.pool.split(","))
    number = lambda v, form="%.2f": "-" if v is None else form % v
    for run in args.runs:
        try:
            out = check(run, pool)
        except SystemExit as exc:               # a run ended before its start, among others: the next one is still read
            print(exc)
            continue
        print(f"{os.path.basename(os.path.normpath(run))}\n  {'':6s}{'end x, y (m)':>16s}{'to goal (m)':>13s}{'error (m)':>11s}{'largest jump (m)':>18s}{'jumps':>7s}{'heading error (deg)':>21s}")
        if "walls" not in out:
            print("  walls not read at the start or at the end: no error can be given")
        for name, row in out.items():
            print(f"  {name:6s}{'%.2f, %.2f' % tuple(row['end']):>16s}{number(row['to_goal_m']):>13s}{number(row.get('error_m')):>11s}"
                  f"{number(row.get('jump_m')):>18s}{number(row.get('jumps'), '%d'):>7s}{number(row.get('heading_error_deg'), '%+.1f'):>21s}")


if __name__ == "__main__":
    main()
