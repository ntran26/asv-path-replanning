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
--repeats runs each case with that many noise draws: the pose at each decision carries the noise
the policy was trained with (0.03 m, 0.2 deg), as in the simulator's own runs.
--ego: the own-motion input of the policy.
    bridge     the bridge as it is: pose differences over 0.5 s
    gyro       turn rate from the last 10 Hz GYRO sample instead (0.1 s old; noise and bias as
               measured on 2026-11-26, p3_bench/ego_estimate_check)
    gyro+mid   and the speeds resolved at the heading in the middle of the 0.5 s, not at its end
    true       the simulator's values with its training noise (the reference)
Only this script applies the last three; the bridge has no such option.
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

HERE = os.path.dirname(os.path.abspath(__file__))
GYRO_SD, GYRO_BIAS = 0.27, -0.37   # deg/s; GYRO is counter-clockwise positive
K_TAU = 5.29                    # as field_suite_both_from_rest.py
STAMP0 = 36000.0


class Vessel:
    """The simulated own ship and target of one case, from rest, on the simulator's 0.1 s step."""

    def __init__(self, built, seed, repeat, offset, heading_error, frame_turn=0.0):
        import constants as cfg
        from env import ASVLidarEnv
        from p3_parity_replay import _ts, telemetry_lines
        self.cfg, self._ts, self._telemetry = cfg, _ts, telemetry_lines
        env = self.env = ASVLidarEnv(render_mode=None, emergency_stop=False, low_speed_start_frac=0.0,
                                     vessel_randomisation=None)
        env.reset(seed=int(seed or 0) + 10000 * repeat, options={"generated": copy.deepcopy(built), "initial_speed": 0.0})
        self.x0, self.y0 = env.asv_x, env.asv_y
        if heading_error:
            env.asv_h += heading_error
            env.model._s[3, 0] += math.radians(heading_error)
        self.a0 = math.radians(frame_turn)
        self.target = env.targets[0] if env.targets else None
        self.v_target, self.box = 0.0, None
        if self.target:
            t = self.target
            self.v_target, self.box, self.mark = float(t.speed), t.stop_box, (t.x, t.y)
            t.speed, t.stop_box = 0.0, None
        self.own_release, self.target_release = max(0.0, -offset), max(0.0, offset)
        self.command = [0.0, 0.0]               # simulator rudder %, rpm

    def obey(self, message, rudder_sign, s2_to_rpm):
        _, rudder, s2 = message.split(",")
        self.command = [float(rudder) / rudder_sign, s2_to_rpm(float(s2))]

    def lines(self, t, scan):
        """The pose line, and the LiDAR line when a scan is due."""
        env, a0 = self.env, self.a0
        dx, dy = env.asv_x - self.x0, env.asv_y - self.y0
        ahead, left = dx * math.sin(a0) + dy * math.cos(a0), -dx * math.cos(a0) + dy * math.sin(a0)
        yaw = -((math.degrees(a0) * -1 + env.asv_h + 180.0) % 360.0 - 180.0)
        out = ["[%s]%+08.3f,%+08.3f,%+08.3f" % (self._ts(STAMP0 + t), ahead, left, yaw)]
        if scan:
            scene = list(env.obstacles) + [q.hull() for q in env.targets]
            scene += [env.wall_polygon] if env.facility_walls else []
            env.lidar.scan((env.asv_x, env.asv_y), env.asv_h, obstacles=scene)
            out.append(self._telemetry(STAMP0 + t, (0, 0, 0), env.lidar.ranges, decimals=3)[1])
        return out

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
    name, offset, heading_error, repeat, ego, heading, frame_turn = job
    gc.collect()                    # the run before: its policy holds 0.5 GB until the cycles are collected
    import torch
    torch.set_num_threads(1)
    import udp_live_p3 as live
    import p3_bridge as pb
    import numpy as np
    import constants as cfg
    from log_parser import BluefinStreamDecoder
    from p3_link import PoseSync
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        args = live.build_parser().parse_args(geometry(name) + [
            "--heading", heading, "--stop-at-goal", "--safety", "off", "--headless", "--run-id", "r",
            "--out-dir", tempfile.mkdtemp(prefix="p3_closed_loop_")])
        built, seed, _ = live.scenario_from_args(args)
        bridge, _, _ = live.setup(args)
        ship = Vessel(built, seed, repeat, offset, heading_error, frame_turn)
    env, target, own_release = ship.env, ship.target, ship.own_release
    sync = PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map="nov2026"))
    rng, gyro, convert = np.random.default_rng(1000 + repeat), [0.0], pb.frame_to_sensor

    def sensor_frame(*a, **k):
        s = convert(*a, **k)
        x, y, h = s.pose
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
    stop_at = None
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
                        ex, ey, _ = bridge.bridge.env.estimated_pose()
                        row["max_pose_error_m"] = max(row["max_pose_error_m"], math.hypot(ex - env.asv_x, ey - env.asv_y))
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
    bridge.close()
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
    ap.add_argument("--ego", nargs="+", default=["bridge"], choices=("bridge", "gyro", "gyro+mid", "true"))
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
    jobs = [(n, float(chosen[n]["offset_s"]) if n in chosen else 0.0, e, j, g, args.heading, args.frame_turn)
            for n in names for e in args.heading_error for j in range(args.repeats) for g in args.ego]
    work = run
    if args.live:
        work, args.ego = run_live, []
        jobs = [(n, float(chosen[n]["offset_s"]) if n in chosen else 0.0, e, args.link_down, args.silence, args.heading, args.frame_turn)
                for n in names for e in args.heading_error]
    with get_context("spawn").Pool(min(args.processes, len(jobs))) as pool:
        rows = pool.map(work, jobs, chunksize=1)
    if args.live or args.repeats == 1:
        for r in rows:
            print("  ".join(f"{k}={v}" for k, v in r.items()))
    for g in args.ego:
        mine = [r for r in rows if r["ego"] == g]
        print(f"{g}: {sum(r['outcome'] == 'goal' for r in mine)} of {len(mine)} reached the goal; not:",
              dict(collections.Counter(f"{r['case']} {r['outcome']}" for r in mine if r["outcome"] != "goal")))
    os.makedirs(os.path.join(HERE, "p3_bench", "closed_loop"), exist_ok=True)
    with open(os.path.join(HERE, "p3_bench", "closed_loop", args.tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
