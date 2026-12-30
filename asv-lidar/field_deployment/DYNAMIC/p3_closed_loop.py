"""
Closed-loop rehearsal of the Paper 3 bridge (bench only): the simulator plays the vessel and the
target, the bridge drives it.  Unlike the replays, the vessel answers the bridge's commands.

    python p3_closed_loop.py                     the 20 m pool leg and the 15 field cases
    python p3_closed_loop.py --cases leg,easy_1 --heading-error 3

The vessel starts from rest at the start mark and reports its pose from there (x along the pool, y left,
3 decimals, 10 Hz) and a 2 Hz scan in the vessel's line format; the bridge's own `setup`, `take` and
`handle` read the lines and its `$CMD` text drives the identified model.  The target starts from
rest with the release offsets of results/field_suite/both_from_rest.  Time is simulated: decisions
take effect at once and no socket is opened.  --live is the whole program instead: `udp_live_p3.py`
started as on the water (headless, shadow layer in its worker) against the simulated vessel over
UDP on free loopback ports, in real time.  --link-down FROM TO: nothing passes either way between
these seconds after the first command, and --silence says what the vessel then does with its last
command (question Q6): hold it, or go to neutral after 1 s.
--heading-error: the vessel's heading off the path at the start, deg clockwise.
--frame-turn: the pose frame turned against the pool, deg clockwise.  --heading walls (the bridge's
default) measures it; --heading received (the default here, for an ideal pose) does not.
--drift: the odometry's heading drifts by this much in 60 s, deg, from the own ship's release on, to starboard in the even
repeats and to port in the odd ones; its x and y are steps along that heading, as on 2026-11-26.  --pose-source map: x and y from a
map without errors, the heading from that odometry.  --correct-heading is the bridge's option.  The rows then hold the error of the
bridge's heading (heading_error_med_deg, _max_), and with the option the scans without walls and those with a wrong one (over 5 deg).
--repeats runs each case with that many noise draws: the pose at each decision carries the noise
the policy was trained with (0.03 m, 0.2 deg), as in the simulator's own runs.
--ego: the own-motion input of the policy.
    bridge     the bridge as it is: pose differences over 0.5 s
    gyro       turn rate from the last 10 Hz GYRO sample instead (0.1 s old; noise and bias as
               measured on 2026-11-26, p3_bench/ego_estimate_check)
    gyro+mid   and the speeds resolved at the heading in the middle of the 0.5 s, not at its end
    true       the simulator's values with its training noise (the reference)
Only this script applies the last three; the bridge has no such option.
--pillar: the target as built for the field, 1.48 x 0.65 m with a square pillar of this side in its middle; the
LiDAR sees the pillar only.  --target-hull draws the hull into the scan (the bridge's option).  --losses july:
the pillar is missing from the scan as often as the black obstacles were in July 2026, by range; november: as
often as the white cylinder of 2026-11-26.  Each scan is drawn on its own; --losses-in-runs: as one after the other
in D0-6, where a lost pillar mostly stays lost for seconds.
--scans 10: the scans between two decisions too, as a relay with --all-scans sends them, each cast from where the
ships are then.  The decisions' scans have the same losses and noise as with --scans 2, as long as the ships are in the same places.
--obstacle-beside: one more pillar like the target's, at rest this far beside the target's line, which the
bridge does not know of.  The rows then hold how far the drawn hull was from the target, hull_first (s after
the target's release and its range when the hull was first drawn), and hull_on_other: decisions with a hull
nearer to a static obstacle than to the target.
--static-pillar: the layout's obstacles as square pillars of this side on the same marks, for the LiDAR and for
contacts; with --losses july each is missing from the scan on its own.  The rows then hold the clearance of the
own hull to the pillars and to 1 m squares in their place, how far the drawn squares were from the pillars, when
each was found (s after the own ship's release, and its range), and square_on_target: decisions with a square nearer to
the target than to its pillar.
--keep DIR: each run's folder stays there, with truth.jsonl (the true poses and shapes per decision) beside the
decision log, which has the scan before drawing, the drawn beams and the drawn shapes (`p3_bridge.logged_sensor`,
`target_hull.shapes`).
Output: p3_bench/closed_loop/<tag>.json
"""
import argparse
import collections
import contextlib
import copy
import gc
import io
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GYRO_SD, GYRO_BIAS = 0.27, -0.37   # deg/s; GYRO is counter-clockwise positive
K_TAU = 5.29                    # as field_suite_both_from_rest.py
STAMP0 = 36000.0
JULY_FOUND = ((4, 0.94), (6, 0.64), (8, 0.21), (10, 0.09), (99, 0.03))     # share of scans, by range below (m):
                                # static_dynamic_obstacles/results/field_suite/target_outline/README.md
NOVEMBER_FOUND = ((4, 0.99), (6, 0.94), (99, 0.38))     # the same; beyond 9 m not measured
SLOW_SHARE, RENEWED = 0.65, 0.01    # --losses-in-runs: this share of the scans follows a luck drawn anew in 1 % of them.  At 6-8 m it
                                # gives D0-6's 0.70 for any of five scans, and a correlation of 0.4 from 0.1 to 1 s


class Vessel:
    """The simulated own ship and target of one case, from rest, on the simulator's 0.1 s step."""

    def __init__(self, built, seed, repeat, offset, heading_error, frame_turn=0.0, pillar=0.0, losses="none", beside=0.0,
                 static=0.0, scans=2, in_runs=False, drift=0.0, source=None):
        import constants as cfg
        from env import ASVLidarEnv
        from p3_parity_replay import _ts, telemetry_lines
        import targets
        from target_hull import OUTLINE
        self.cfg, self._ts, self._telemetry = cfg, _ts, telemetry_lines
        self.pillar, self.losses, self.missing = pillar, losses, np.random.default_rng(5000 + repeat)
        self.scans, self.in_runs, self.more = scans, in_runs, np.random.default_rng(6000 + repeat)      # more: draws that --scans 2 lacks
        self.slow = self.luck = None
        self.square = lambda x, y, h, side=pillar: targets.hull_polygon(x, y, h, [
            (0.5 * side * a, 0.5 * side * b) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
        if pillar:
            targets.hull_polygon.__defaults__ = (OUTLINE,)      # the hull that collides, in this process
        env = self.env = ASVLidarEnv(render_mode=None, emergency_stop=False, low_speed_start_frac=0.0,
                                     vessel_randomisation=None)
        env.reset(seed=int(seed or 0) + 10000 * repeat, options={"generated": copy.deepcopy(built), "initial_speed": 0.0})
        self.x0, self.y0 = env.asv_x, env.asv_y
        if heading_error:
            env.asv_h += heading_error
            env.model._s[3, 0] += math.radians(heading_error)
        self.a0 = math.radians(frame_turn)
        self.drift, self.source = drift * (-1) ** repeat / 60.0, source         # deg/s
        self.odom, self.was = [0.0, 0.0], (self.x0, self.y0)        # ahead and left as a drifting odometry has them
        self.target = env.targets[0] if env.targets else None
        self.v_target, self.box = 0.0, None
        if self.target:
            t = self.target
            self.v_target, self.box, self.mark = float(t.speed), t.stop_box, (t.x, t.y)
            t.speed, t.stop_box = 0.0, None
            if beside:                          # half-way to the closest approach, on the side away from the own ship's path
                a, along = math.radians(t.heading), 0.5 * self.v_target * 12.0
                spots = [(t.x + along * math.sin(a) + side * beside * math.cos(a),
                          t.y + along * math.cos(a) - side * beside * math.sin(a)) for side in (1, -1)]
                spot = max(spots, key=lambda p: abs(env.path.project(*p, 0.0).cross_track_error))
                env.obstacles = list(env.obstacles) + [self.square(*spot, t.heading + 20.0, 0.4)]
        if static:
            env.obstacles = [self.square(*np.mean(poly, axis=0), 0.0, static) for poly in env.obstacles]
        self.static = static
        self.own_release, self.target_release = max(0.0, -offset), max(0.0, offset)
        self.command = [0.0, 0.0]               # simulator rudder %, rpm

    def obey(self, message, rudder_sign, s2_to_rpm):
        _, rudder, s2 = message.split(",")
        self.command = [float(rudder) / rudder_sign, s2_to_rpm(float(s2))]

    def lines(self, t, scan):
        """The pose line, and the LiDAR line when a scan is due; with 10 scans a second the ones between, named."""
        env, a0 = self.env, self.a0
        dx, dy = env.asv_x - self.x0, env.asv_y - self.y0
        ahead, left = dx * math.sin(a0) + dy * math.cos(a0), -dx * math.cos(a0) + dy * math.sin(a0)
        yaw = -((math.degrees(a0) * -1 + env.asv_h + 180.0) % 360.0 - 180.0)
        out = ["[%s]%+08.3f,%+08.3f,%+08.3f" % (self._ts(STAMP0 + t), ahead, left, yaw)]
        if self.drift or self.source:
            off = self.drift * (t - self.own_release)
            a, dx, dy = a0 - math.radians(off), env.asv_x - self.was[0], env.asv_y - self.was[1]
            self.odom = [self.odom[0] + dx * math.sin(a) + dy * math.cos(a), self.odom[1] - dx * math.cos(a) + dy * math.sin(a)]
            self.was = (env.asv_x, env.asv_y)
            text = "%+08.3f,%+08.3f,%+08.3f" % (*self.odom, (yaw - off + 180.0) % 360.0 - 180.0)
            out = ["[%s]%s" % (self._ts(STAMP0 + t), text)] if self.source != "map" else ["[%s]ODOM,%s" % (self._ts(STAMP0 + t), text)] + out
        self.draw_luck(scan)
        if scan or self.scans > 2:
            scene = [q for i, q in enumerate(env.obstacles) if not (self.static and self.lost(i, *np.mean(q, axis=0)))]
            scene += [self.seen_of(q) for q in env.targets]
            scene += [env.wall_polygon] if env.facility_walls else []
            env.lidar.scan((env.asv_x, env.asv_y), env.asv_h, obstacles=scene)
            line = self._telemetry(STAMP0 + t, (0, 0, 0), env.lidar.ranges, decimals=3)[1]
            out.append(line if scan else line.replace("]", "]SCAN", 1))
        return out

    def draw_luck(self, scan):
        """Every 0.1 s, for each pillar: below its share it is in the scan."""
        n = (len(self.env.obstacles) if self.static else 0) + bool(self.pillar)
        if self.losses == "none" or not n:
            return
        self.luck = (self.missing if scan else self.more).random(n)
        if self.in_runs:
            anew = self.more.random((3, n))
            self.slow = anew[0] if self.slow is None else np.where(anew[1] < RENEWED, anew[0], self.slow)
            self.luck = np.where(anew[2] < SLOW_SHARE, self.slow, self.luck)

    def seen_of(self, target):
        """What the LiDAR's plane meets of the target."""
        if not self.pillar:
            return target.hull()
        if self.lost(-1, target.x, target.y):
            return [(-500.0, -500.0), (-500.0, -499.0), (-499.0, -499.0)]
        return self.square(target.x, target.y, target.heading)

    def lost(self, i, x, y):
        """Pillar number i, there, is missing from this scan; -1: the target's."""
        if self.losses == "none":
            return False
        far, table = math.hypot(x - self.env.asv_x, y - self.env.asv_y), JULY_FOUND if self.losses == "july" else NOVEMBER_FOUND
        return self.luck[i] >= next(share for below, share in table if far < below)

    def truly(self, x, y, own):
        """Where a place drawn from the pose `own` lies as seen from the vessel, whose true pose is another."""
        env = self.env
        a, dx, dy = math.radians(env.asv_h - own[2]), x - own[0], y - own[1]
        return env.asv_x + dx * math.cos(a) + dy * math.sin(a), env.asv_y - dx * math.sin(a) + dy * math.cos(a)

    def square_errors(self, report, own):
        """[(state, mark's number, error m, range m, nearer to the target than to its pillar)] of the drawn squares."""
        env, out = self.env, []
        for i, s in enumerate(report.get("squares", ())):
            if s["place"] is not None:
                x, y = self.truly(*s["place"], own)
                px, py = np.mean(env.obstacles[i], axis=0)
                off = math.hypot(x - px, y - py)
                out.append((s["state"], i, off, math.hypot(px - env.asv_x, py - env.asv_y), math.hypot(x - self.target.x, y - self.target.y) < off))
        return out

    def clearances(self):
        """From the own hull to the nearest obstacle, and to the nearest 1 m square in an obstacle's place, m."""
        from paper2_set import polygon_distance
        hull = self.env.hull_polygon()
        return [min((polygon_distance(hull, q if side is None else self.square(*np.mean(q, axis=0), 0.0, side)) for q in self.env.obstacles),
                    default=99.0) for side in (None, 1.0)]

    def truth(self, t):
        """The true poses and shapes, for a picture of the run."""
        env, q = self.env, self.target
        return {"t": t, "own": [env.asv_x, env.asv_y, env.asv_h], "own_hull": env.hull_polygon(),
                "target": [q.x, q.y, q.heading], "target_hull": q.hull(), "target_pillar": self.square(q.x, q.y, q.heading) if self.pillar else None,
                "obstacles": list(env.obstacles)}

    def hull_error(self, report, own):
        """(centre error m, heading error deg, nearer to a static obstacle) of a drawn hull, as seen from the vessel:
        `own` is the pose it was drawn from, and the errors of that pose are not the hull's."""
        x, y = self.truly(*report["pose"][:2], own)
        heading = report["pose"][2] + self.env.asv_h - own[2]
        off = math.hypot(x - self.target.x, y - self.target.y)
        others = [math.hypot(*(np.mean(poly, axis=0) - (x, y))) for poly in self.env.obstacles]
        return off, abs((heading - self.target.heading + 180.0) % 360.0 - 180.0), min(others, default=99.0) < off

    def step(self, t, dt):
        """Both ships over one step from time t; returns what the own ship's hull touches, if anything."""
        env, target = self.env, self.target
        dx, dy, env.asv_h, env.asv_w = env.model.update(self.command[1], self.command[0], dt)
        env.asv_x, env.asv_y = env.asv_x + dx, env.asv_y + dy
        env.u_body, env.v_body = env.model.u, env.model.v
        if target:
            if self.box is not None and math.hypot(target.x - self.mark[0], target.y - self.mark[1]) >= 1.0:
                target.stop_box, self.box = self.box, None
            if t >= self.target_release - 1e-9:
                target.speed = self.v_target * math.tanh((t - self.target_release + dt / 2) * self.v_target / K_TAU)
            target.step(dt, own={"x": env.asv_x, "y": env.asv_y, "velocity": env._own_velocity(), "heading": env.asv_h})
        return env.collision_kind(env.hull_polygon())

    def cross_track(self):
        env = self.env
        return abs(env.path.project(env.asv_x, env.asv_y, env.asv_h).cross_track_error)

    def goal_distance(self):
        end = self.env.path.points[-1]
        return math.hypot(self.env.asv_x - end[0], self.env.asv_y - end[1])


def geometry(name):
    return ["--start", "5,2", "--goal", "5,22"] if name == "leg" else ["--scenario", name]


def run(job):
    name, offset, heading_error, repeat, ego, heading, frame_turn = job[:7]
    target_seen, extra = dict((job[7:] or ({},))[0]), (job[7:] or (0, []))[1]     # how the pillars are seen, more options of the bridge
    keep = target_seen.pop("keep", None)
    gc.collect()                    # the run before: its policy holds 0.5 GB until the cycles are collected
    import torch
    torch.set_num_threads(1)
    import udp_live_p3 as live
    import p3_bridge as pb
    import constants as cfg
    import targets
    from log_parser import BluefinStreamDecoder
    from p3_link import PoseSync
    targets.hull_polygon.__defaults__ = (targets.HULL_OFFSETS,)     # the case before in this process may have changed it
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        args = live.build_parser().parse_args(geometry(name) + [
            "--heading", heading, "--stop-at-goal", "--safety", "off", "--headless", "--run-id", f"{name}-{repeat}" if keep else "r",
            "--out-dir", keep or tempfile.mkdtemp(prefix="p3_closed_loop_")] + extra)
        built, seed, _ = live.scenario_from_args(args)
        bridge, folder, _ = live.setup(args)
        ship = Vessel(built, seed, repeat, offset, heading_error, frame_turn, **target_seen)
    env, target, own_release = ship.env, ship.target, ship.own_release
    sync = PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map="nov2026"))
    rng, gyro, convert = np.random.default_rng(1000 + repeat), [0.0], pb.frame_to_sensor
    rng_between = np.random.default_rng(2000 + repeat)

    def sensor_frame(*a, **k):
        s = convert(*a, **k)
        x, y, h = s.pose
        if "missed_cycles" not in k:            # a scan between two decisions
            s.pose = tuple(np.array(s.pose) + rng_between.normal(0, (0.03, 0.03, 0.2)))
            return s
        s.pose = (x + rng.normal(0, 0.03), y + rng.normal(0, 0.03), h + rng.normal(0, 0.2))
        u, v, r = s.ego
        if ego == "gyro+mid":
            a_mid = math.radians(r) * cfg.UPDATE_RATE / 2
            u, v = u * math.cos(a_mid) - v * math.sin(a_mid), v * math.cos(a_mid) + u * math.sin(a_mid)
        if ego.startswith("gyro"):
            r = gyro[0]
        elif ego == "true":
            u, v, r = (env.u_body + rng.normal(0, 0.05), env.v_body + rng.normal(0, 0.05), env.asv_w + rng.normal(0, 1.0))
        s.ego = (u, v, r)
        return s

    pb.frame_to_sensor = sensor_frame

    def send(message):
        ship.obey(message, pb.RUDDER_SIGN, live.estop_mod.s2_to_rpm)
        return True

    dt = cfg.PHYSICS_DT
    row = {"case": name, "ego": ego, "repeat": repeat, "offset_s": offset, "heading_error_deg": heading_error,
           "heading": heading, "frame_turn_deg": frame_turn, "outcome": "timeout",
           "max_cross_track_m": 0.0, "max_pose_error_m": 0.0, "min_centre_range_m": None}
    stop_at, drawn, squares, truth, clear, turned, wrong = None, [], [], [], [99.0, 99.0], [], collections.Counter()
    for k in range(int(150 / dt)):
        t = k * dt
        if t >= own_release - 1e-9:
            lines = ship.lines(t, round((t - own_release) / dt) % round(cfg.UPDATE_RATE / dt) == 0)
            for line in lines:
                with contextlib.redirect_stdout(out):
                    frame = bridge.take(line, t, sync)
                    if frame is not None:
                        bridge.handle(frame, fresh=sync.last_fresh, pose_age_s=0.0, pose_wait_s=0.0, t_release=t,
                                      send=send)
                        ex, ey, eh = bridge.bridge.env.estimated_pose()
                        turned.append(abs((eh - env.asv_h + 180.0) % 360.0 - 180.0))
                        if bridge.correction is not None:
                            read, yaw = bridge.correction.readings[-1], frame.yaw_deg
                            wrong["no walls" if read is None else "wrong" if abs((read + yaw - env.asv_h + 45.0) % 90.0 - 45.0) > 5.0 else "right"] += 1
                        row["max_pose_error_m"] = max(row["max_pose_error_m"], math.hypot(ex - env.asv_x, ey - env.asv_y))
                        if keep and target:
                            truth.append(dict(ship.truth(t), t_frame=frame.t_sec))
                        own = (ex, ey, eh + (bridge.target_hull.late if bridge.target_hull is not None else 0.0))
                        if bridge.target_hull is not None and stop_at is None:
                            squares += [(round(t - own_release, 1), *s) for s in ship.square_errors(bridge.target_hull.report, own)]
                        if bridge.target_hull is not None and bridge.target_hull.report["pose"] is not None:
                            far = math.hypot(target.x - env.asv_x, target.y - env.asv_y)
                            row.setdefault("hull_first", [round(t - ship.target_release, 1), round(far, 1)])
                            drawn.append((bridge.target_hull.report["state"], *ship.hull_error(bridge.target_hull.report, own)))
            if bridge.stopped is not None and stop_at is None:
                stop_at = t
                row.update(outcome=bridge.stopped["kind"], stop_s=round(t - own_release, 1),
                           speed_at_stop=round(env.u_body, 2),
                           goal_distance_at_stop_m=round(ship.goal_distance(), 2))
        gyro[0] = env.asv_w - GYRO_BIAS + rng.normal(0, GYRO_SD)
        hit = ship.step(t, dt)
        if target and stop_at is None:
            r = math.hypot(target.x - env.asv_x, target.y - env.asv_y)
            row["min_centre_range_m"] = min(r, row["min_centre_range_m"] or r)
            if ship.static:
                clear = [min(pair) for pair in zip(clear, ship.clearances())]
        if hit is not None:
            if stop_at is None:
                row["outcome"] = f"collision:{hit}"
            else:                               # coasting on after the bridge's stop: time left to take over
                row["after_stop"] = f"{hit} after {t - stop_at:.1f} s at {env.u_body:.2f} m/s"
            break
        if stop_at is None:
            row["max_cross_track_m"] = max(row["max_cross_track_m"], ship.cross_track())
        elif env.u_body < 0.05 or t - stop_at > 40.0:
            row["after_stop"] = f"clear, {env.u_body:.2f} m/s"
            break
    row["decisions"], row["bridge_errors"] = bridge.frames, bridge.errors
    if ship.drift or bridge.correction is not None:
        row.update(heading_error_med_deg=float(np.median(turned)), heading_error_max_deg=float(max(turned)))
    if bridge.correction is not None:
        row.update(walls=dict(wrong), correction=dict(bridge.correction.counts), largest_step_deg=bridge.correction.largest_step)
    row.update({k: v for k, v in target_seen.items() if v and v != "none"})
    if bridge.target_hull is not None:
        row.update(hull=dict(bridge.target_hull.counts), hull_on_other=sum(d[3] for d in drawn),
                   hull_centre_errors_m={s: [round(d[1], 3) for d in drawn if d[0] == s] for s in ("found", "kept")},
                   hull_heading_errors_deg={s: [round(d[2], 1) for d in drawn if d[0] == s] for s in ("found", "kept")})
    if ship.static:
        row.update(obstacle_clearance_m=clear[0], square_clearance_m=clear[1])
    if squares:
        row.update(square_errors_m={s: [round(q[3], 3) for q in squares if q[1] == s] for s in ("found", "kept")},
                   squares_found={str(q[2]): [q[0], round(q[4], 1)] for q in reversed(squares)},
                   square_on_target=sum(q[5] for q in squares))
    bridge.close()
    if keep:
        with open(os.path.join(folder, "truth.jsonl"), "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(pb.jsonable(s)) + "\n" for s in truth)
    pb.frame_to_sensor = convert
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}


def run_live(job):
    """`udp_live_p3.py` as its own program, steering the simulated vessel in real time."""
    name, offset, heading_error, link_down, silence, heading, frame_turn = job
    import udp_live_p3 as live
    import p3_bridge as pb
    folder = tempfile.mkdtemp(prefix="p3_closed_loop_live_")
    with contextlib.redirect_stdout(io.StringIO()):
        built, seed, _ = live.scenario_from_args(live.build_parser().parse_args(geometry(name)))
        ship = Vessel(built, seed, 0, offset, heading_error, frame_turn)
    env, cfg = ship.env, ship.cfg
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(240.0)                      # the bridge loads its model first: a minute on a busy laptop
    log = open(os.path.join(folder, "bridge.txt"), "w")
    bridge = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "udp_live_p3.py")] + geometry(name) + [
        "--heading", heading, "--stop-at-goal", "--headless", "--start-now", "--bind-ip", "127.0.0.1", "--local-port", "0",
        "--server-port", str(sock.getsockname()[1]), "--idle-exit-s", "5", "--run-id", "r", "--out-dir", folder],
        cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    row = {"case": name, "live": True, "link_down": link_down, "silence": silence if link_down else None,
           "outcome": "timeout", "max_cross_track_m": 0.0, "min_centre_range_m": None}
    dt, zero, history = cfg.PHYSICS_DT, live.EXIT_ZERO, []
    try:
        _, client = sock.recvfrom(4096)
        sock.settimeout(0.0)
        t0, first, last, stop_at, late = time.perf_counter(), None, None, None, 0.0
        for k in range(int(150 / dt)):
            t = k * dt
            wait = t0 + t - time.perf_counter()
            late = max(late, -wait)
            time.sleep(max(0.0, wait))
            since = None if first is None else t - first
            down = bool(link_down) and since is not None and link_down[0] <= since < link_down[1]
            while True:
                try:
                    message = sock.recvfrom(4096)[0].decode()
                except (BlockingIOError, ConnectionResetError):
                    break
                if message.startswith("$CMD") and not down:
                    first, last = (t if first is None else first), t
                    ship.obey(message, pb.RUDDER_SIGN, live.estop_mod.s2_to_rpm)
                    history.append((t, message.strip()))
            if silence == "neutral" and last is not None and t - last > 1.0:
                ship.command = [0.0, 0.0]
            if t >= ship.own_release - 1e-9 and not down:
                for line in ship.lines(t, round((t - ship.own_release) / dt) % round(cfg.UPDATE_RATE / dt) == 0):
                    sock.sendto((line + "\n").encode(), client)
            # the bridge has stopped once zero commands repeat (the policy never sends exact zeros)
            if stop_at is None and len(history) >= 2 and history[-1][1] == history[-2][1] == zero:
                stop_at = history[-2][0]
                row.update(stopped_s=round(stop_at - first, 1), speed_at_stop=round(env.u_body, 2),
                           goal_distance_at_stop_m=round(ship.goal_distance(), 2))
            hit = ship.step(t, dt)
            if ship.target and stop_at is None:
                r = math.hypot(ship.target.x - env.asv_x, ship.target.y - env.asv_y)
                row["min_centre_range_m"] = min(r, row["min_centre_range_m"] or r)
            if hit is not None:
                where = "" if stop_at is None else f" {t - stop_at:.1f} s after the stop"
                row["touched"] = f"{hit}{where}, at {env.u_body:.2f} m/s"
                break
            if stop_at is None:
                row["max_cross_track_m"] = max(row["max_cross_track_m"], ship.cross_track())
            elif env.u_body < 0.05 or t - stop_at > 20.0:
                break
        row["vessel_late_max_s"] = round(late, 3)
    finally:
        try:
            bridge.wait(timeout=60)             # it ends itself 5 s after the last line
        except subprocess.TimeoutExpired:
            bridge.kill()
            row["bridge"] = "did not end by itself"
        log.close()
        sock.close()
    try:
        with open(os.path.join(folder, "r", "summary.json"), encoding="utf-8") as fh:
            summary = json.load(fh)
        with open(os.path.join(folder, "r", "decisions.jsonl"), encoding="utf-8") as fh:
            took = sorted(q["seconds"]["release_to_sent"] for q in map(json.loads, fh) if "seconds" in q)
    except OSError as exc:
        row.update(outcome="no summary", bridge=str(exc), folder=folder)
        return row
    stop = summary["auto_stop"]
    row["outcome"] = stop["kind"] if stop else f"collision:{row['touched'].split(',')[0]}" if "touched" in row else "timeout"
    row.update(decisions=summary["decisions"], bridge_errors=summary["errors"], stale=summary["pose_sync"]["stale"],
               backlog_frames=summary["backlog_frames"], exit_zero_sent=summary["exit_zero_sent"],
               shadow_decisions=(summary["shadow"] or {}).get("decisions"),
               decision_ms_median=round(1e3 * took[len(took) // 2]), decision_ms_max=round(1e3 * took[-1]))
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}


def main():
    os.environ["PYTHONWARNINGS"] = "ignore"
    os.environ["OMP_NUM_THREADS"] = "1"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="all")
    ap.add_argument("--heading-error", type=float, nargs="+", default=[0.0])
    ap.add_argument("--heading", choices=("received", "walls"), default="received", help="the bridge's option")
    ap.add_argument("--frame-turn", type=float, default=0.0)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--drift", type=float, default=0.0, metavar="DEG", help="of the odometry's heading, in 60 s")
    ap.add_argument("--pose-source", choices=("odom", "map"), default=None, help="the bridge's option")
    ap.add_argument("--correct-heading", action="store_true", help="the bridge's option")
    ap.add_argument("--ego", nargs="+", default=["bridge"], choices=("bridge", "gyro", "gyro+mid", "true"))
    ap.add_argument("--pillar", type=float, default=0.0, help="m; the side of the target's pillar, the only thing seen of it")
    ap.add_argument("--static-pillar", type=float, default=0.0, metavar="M", help="m; the side of the static obstacles' pillars")
    ap.add_argument("--keep", metavar="DIR", help="keep the runs' logs there, with the true poses")
    ap.add_argument("--losses", choices=("none", "july", "november"), default="none")
    ap.add_argument("--losses-in-runs", action="store_true")
    ap.add_argument("--scans", type=int, choices=(2, 10), default=2, help="per second; 10: for the bridge's --target-hull")
    ap.add_argument("--target-hull", action="store_true", help="the bridge's option")
    ap.add_argument("--obstacle-beside", type=float, default=0.0, metavar="M")
    ap.add_argument("--live", action="store_true", help="the whole program over UDP, in real time")
    ap.add_argument("--link-down", type=float, nargs=2, default=None, metavar=("FROM", "TO"))
    ap.add_argument("--silence", choices=("hold", "neutral"), default="hold")
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--tag", default="latest")
    args = ap.parse_args()
    with open(os.path.join(HERE, "..", "..", "static_dynamic_obstacles", "results", "field_suite", "both_from_rest",
                           "summary.json"), encoding="utf-8") as fh:
        chosen = json.load(fh)["chosen"]
    names = ["leg"] + list(chosen) if args.cases == "all" else args.cases.split(",")
    if args.live and (args.pillar or args.target_hull or args.obstacle_beside or args.static_pillar or args.keep or args.scans > 2
                      or args.drift or args.pose_source or args.correct_heading):
        ap.error("--live has no pillars, --target-hull, --obstacle-beside, --scans, --drift, --pose-source, --correct-heading or --keep")
    if args.keep and os.path.isdir(args.keep) and os.listdir(args.keep):
        ap.error("--keep: the folder is not empty")
    target_seen = {"pillar": args.pillar, "losses": args.losses, "beside": args.obstacle_beside, "static": args.static_pillar,
                   "keep": args.keep and os.path.abspath(args.keep)}
    target_seen.update({"scans": 10} if args.scans > 2 else {}, **({"in_runs": True} if args.losses_in_runs else {}),
                       **({"drift": args.drift} if args.drift else {}), **({"source": args.pose_source} if args.pose_source else {}))
    extra = ["--target-hull"] + [s for option, side in (("--pillar-side", args.pillar), ("--static-pillar-side", args.static_pillar))
                                 if side for s in (option, str(side))] if args.target_hull else []
    if args.target_hull and not args.static_pillar:
        extra += ["--square-side", "0"]         # the obstacles have their full size: nothing to draw around them
    always = ["--correct-heading"] * args.correct_heading + (["--pose-source", args.pose_source] if args.pose_source else [])
    jobs = [(n, float(chosen[n]["offset_s"]) if n in chosen else 0.0, e, j, g, args.heading, args.frame_turn, target_seen,
             always + (extra if n in chosen else [])) for n in names for e in args.heading_error for j in range(args.repeats) for g in args.ego]
    work = run
    if args.live:
        work, args.ego = run_live, []
        jobs = [(n, float(chosen[n]["offset_s"]) if n in chosen else 0.0, e, args.link_down, args.silence, args.heading, args.frame_turn)
                for n in names for e in args.heading_error]
    with get_context("spawn").Pool(min(args.processes, len(jobs))) as pool:
        rows = pool.map(work, jobs, chunksize=1)
    if args.live or args.repeats == 1:
        for r in rows:
            print("  ".join(f"{k}={v}" for k, v in r.items() if not k.endswith(("errors_m", "errors_deg"))))
    for g in args.ego:
        mine = [r for r in rows if r["ego"] == g]
        print(f"{g}: {sum(r['outcome'] == 'goal' for r in mine)} of {len(mine)} reached the goal; not:",
              dict(collections.Counter(f"{r['case']} {r['outcome']}" for r in mine if r["outcome"] != "goal")))
        followed = [r for r in mine if "walls" in r]
        if followed:
            print(f"  scans with walls right, wrong, none: {[sum(r['walls'].get(k, 0) for r in followed) for k in ('right', 'wrong', 'no walls')]}; "
                  f"largest step {max(r['largest_step_deg'] for r in followed):.1f} deg")
        hulls = [r for r in mine if "hull" in r]
        for state in ("found", "kept") if hulls else ():
            centre, turned = (np.concatenate([r[key][state] for r in hulls] or [[]]) for key in ("hull_centre_errors_m", "hull_heading_errors_deg"))
            if len(centre):
                print(f"  hull {state} in {len(centre)} decisions: centre error median {np.median(centre):.2f} m, 95 % {np.percentile(centre, 95):.2f} m; "
                      f"heading error median {np.median(turned):.0f} deg, 95 % {np.percentile(turned, 95):.0f} deg")
        if hulls:
            print(f"  hull nearer to a static obstacle than to the target: {sum(r['hull_on_other'] for r in hulls)} decisions")
        square = [r for r in mine if "square_errors_m" in r]
        for state in ("found", "kept") if square else ():
            off = np.concatenate([r["square_errors_m"][state] for r in square])
            if len(off):
                print(f"  squares {state}, {len(off)}: error median {np.median(off):.2f} m, 95 % {np.percentile(off, 95):.2f} m, at most {off.max():.2f} m")
        if square:
            print(f"  square nearer to the target than to its pillar: {sum(r['square_on_target'] for r in square)}")
        if args.static_pillar:
            near = [r["square_clearance_m"] for r in mine]
            print(f"  own hull to the pillars: median {np.median([r['obstacle_clearance_m'] for r in mine]):.2f} m; to 1 m squares in their place: "
                  f"median {np.median(near):.2f} m, touched in {sum(d <= 0 for d in near)} runs")
    os.makedirs(os.path.join(HERE, "p3_bench", "closed_loop"), exist_ok=True)
    with open(os.path.join(HERE, "p3_bench", "closed_loop", args.tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
