"""The real target of run D0-6 (26 November 2026, a white cylinder of 0.25 m), with its hull drawn from 2 and from 10 scans a second.
    python p3_bench/target_hull/d0_6_target.py          (from field_deployment/DYNAMIC; writes d0_6_target.txt beside this file)
Where the target is comes from results/field_suite/target_outline/november_target_returns.py.  For every stretch in which it went
straight, a line through its places stands for the field case: start mark, heading, speed.  The map is laid so that the stretch is in
its middle, one axis along the pool.  Which of the ten scans a second are the decisions is not known: all five choices are read."""
import collections, contextlib, io, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIELD = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(FIELD, "DYNAMIC"))
import p3_bridge as pb
import constants as cfg
import pool_walls
import tracking
from log_parser import BluefinStreamDecoder
from p3_link import PoseSync
from target_hull import TargetHull

STRETCHES = ((117, 131), (173, 197), (197, 206), (210, 229), (255, 263))          # s; residuals of the line up to 0.2 m
OUT = open(os.path.join(HERE, "d0_6_target.txt"), "w", encoding="utf-8")


def say(text):
    print(text)
    OUT.write(text + "\n")


os.chdir(FIELD)
found, script = {}, os.path.join(FIELD, "..", "static_dynamic_obstacles", "results", "field_suite", "target_outline", "november_target_returns.py")
with contextlib.redirect_stdout(io.StringIO()):
    exec(open(script, encoding="utf-8").read(), found)
sync, frames = PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS)), []
with contextlib.redirect_stdout(io.StringIO()):
    for line in open(found["LOG"], errors="ignore"):
        frame = sync.push(line.rstrip("\n"), 0.0)
        if frame is not None:
            frames.append(frame)
t, first = found["t"], len(found["t"]) - len(frames)         # the scans before the first pose have no frame
stamps = np.array([f.t_sec for f in frames])
assert np.allclose(np.diff(stamps), np.diff(t[first:]), atol=1e-3)
place = found["place"][first:]                                # A ahead, B to port of the odometry's axes, relative to the LiDAR
beams, t = found["beams"][first:], t[first:]
total = collections.Counter()
for lo, hi in STRETCHES:
    k = np.flatnonzero((t >= lo) & (t < hi))
    walls = [(w, frames[i].yaw_deg) for i in k for w in [pool_walls.scan_walls(frames[i].lidar_m)[0]] if w is not None]
    rotation = float(np.median([pool_walls.wrap(w - yaw, 90.0) for w, yaw in walls]))
    turned = pb.PoseTransform(rotation)
    # the target in turned axes: x to the right, y ahead
    sees = [turned.apply(frames[i].x_m, frames[i].y_m, frames[i].yaw_deg) for i in k]
    where = np.array([np.array(tracking.sensor_origin(*pose)) + turned.apply(-place[i, 1], place[i, 0], 0.0)[:2] for i, pose in zip(k, sees)])
    shift = np.array([5.0, 12.5]) - 0.5 * (where.min(axis=0) + where.max(axis=0))
    where += shift
    velocity, start = np.polyfit(t[k] - lo, where, 1)
    sheet = {"start": tuple(start), "heading_deg": math.degrees(math.atan2(*velocity)) % 360.0, "speed_mps": float(np.hypot(*velocity))}
    transform = pb.PoseTransform(rotation, *shift)
    say(f"{lo}-{hi} s: {sheet['speed_mps']:.2f} m/s, range {np.hypot(*place[k].T).min():.1f}-{np.hypot(*place[k].T).max():.1f} m, "
        f"four beams or more in {(beams[k] >= 4).mean():.2f} of the scans")
    for scans in (2, 10):
        rows = []
        for phase in range(5):
            hull, last = TargetHull(sheet, (), pillar_m=0.25), -9.0
            for n, i in enumerate(k[phase:]):
                sensor = pb.frame_to_sensor(frames[i], transform)
                if sensor.t - last >= 0.45:
                    hull.draw(sensor)
                    pose, last = hull.report["pose"], sensor.t
                    rows.append((phase, t[i] - lo, pose is not None, math.dist(pose[:2], where[phase + n]) if pose else np.nan))
                elif scans == 10:
                    hull.look(sensor)
        rows = np.array(rows)
        firsts = [min([q[1] for q in rows if q[0] == p and q[2]], default=math.nan) for p in range(5)]
        off = rows[rows[:, 2] > 0, 3]
        total[scans, "decisions"] += len(rows)
        total[scans, "hull"] += len(off)
        say(f"  {scans:2d} scans/s: hull in {len(off) / len(rows):.2f} of the decisions, first after "
            + ", ".join("never" if math.isnan(v) else f"{v:.1f}" for v in firsts) + " s"
            + (f"; from the followed place {np.median(off):.2f} m, 95 % {np.percentile(off, 95):.2f} m" if len(off) else ""))
say("all: " + ", ".join(f"{total[s, 'hull'] / total[s, 'decisions']:.2f} of the decisions with {s} scans/s" for s in (2, 10)))
