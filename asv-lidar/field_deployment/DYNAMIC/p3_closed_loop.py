"""
Closed-loop rehearsal of the Paper 3 bridge (bench only): the simulator plays the vessel and the
target, the bridge drives it.  Unlike the replays, the vessel answers the bridge's commands.

    python p3_closed_loop.py                     the 20 m pool leg and the 15 field cases
    python p3_closed_loop.py --cases leg,easy_1 --heading-error 3

The vessel starts from rest at the start mark and reports odometry from there (x ahead, y left, 3
decimals, 10 Hz) and a 2 Hz scan in the vessel's line format; the bridge's own `setup`, `take` and
`handle` read the lines and its `$CMD` text drives the identified model.  The target starts from
rest with the release offsets of results/field_suite/both_from_rest.  Time is simulated: decisions
take effect at once and no socket is opened, so lost data and timing are not covered here
(p3_stop_tests.py covers the stops).  --heading-error: the vessel's heading off the path at the
start, deg clockwise, which --anchor-heading then takes as the path's heading.
Output: p3_bench/closed_loop/<tag>.json
"""
import argparse
import contextlib
import copy
import io
import json
import math
import os
import tempfile
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
K_TAU = 5.29                    # as field_suite_both_from_rest.py
STAMP0 = 36000.0


def run(job):
    name, offset, heading_error, seed_shift = job
    import udp_live_p3 as live
    import p3_bridge as pb
    import numpy as np
    import constants as cfg
    from env import ASVLidarEnv
    from log_parser import BluefinStreamDecoder
    from p3_link import PoseSync
    from p3_parity_replay import _ts, telemetry_lines
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        geometry = ["--start", "5,2", "--goal", "5,22"] if name == "leg" else ["--scenario", name]
        args = live.build_parser().parse_args(geometry + [
            "--anchor-heading", "--stop-at-goal", "--safety", "off", "--headless", "--run-id", "r",
            "--out-dir", tempfile.mkdtemp(prefix="p3_closed_loop_")])
        built, seed, _ = live.scenario_from_args(args)
        bridge, _, _ = live.setup(args)
        env = ASVLidarEnv(render_mode=None, emergency_stop=False, low_speed_start_frac=0.0, vessel_randomisation=None)
        env.reset(seed=int(seed or 0) + seed_shift, options={"generated": copy.deepcopy(built), "initial_speed": 0.0})
    sync = PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map="nov2026"))
    x0, y0, h0 = env.asv_x, env.asv_y, env.asv_h
    if heading_error:
        env.asv_h = h0 + heading_error
        env.model._s[3, 0] += math.radians(heading_error)
    a0 = math.radians(env.asv_h)
    target = env.targets[0] if env.targets else None
    v_target = float(target.speed) if target else 0.0
    box = None
    if target:
        target.speed, box, mark = 0.0, target.stop_box, (target.x, target.y)
        target.stop_box = None
    own_release, target_release = max(0.0, -offset), max(0.0, offset)
    command = [0.0, 0.0]                        # simulator rudder %, rpm

    def send(message):
        _, rudder, s2 = message.split(",")
        command[0] = float(rudder) / pb.RUDDER_SIGN
        command[1] = live.estop_mod.s2_to_rpm(float(s2))
        return True

    dt = cfg.PHYSICS_DT
    row = {"case": name, "offset_s": offset, "heading_error_deg": heading_error, "outcome": "timeout",
           "max_cross_track_m": 0.0, "max_pose_error_m": 0.0, "min_centre_range_m": None}
    end, stop_at = np.asarray(env.path.points[-1][:2], float), None
    for k in range(int(150 / dt)):
        t = k * dt
        if t >= own_release - 1e-9:
            dx, dy = env.asv_x - x0, env.asv_y - y0
            ahead, left = dx * math.sin(a0) + dy * math.cos(a0), -dx * math.cos(a0) + dy * math.sin(a0)
            yaw = -((math.degrees(a0) * -1 + env.asv_h + 180.0) % 360.0 - 180.0)
            lines = ["[%s]%+08.3f,%+08.3f,%+08.3f" % (_ts(STAMP0 + t), ahead, left, yaw)]
            if round((t - own_release) / dt) % round(cfg.UPDATE_RATE / dt) == 0:
                scene = list(env.obstacles) + [q.hull() for q in env.targets]
                scene += [env.wall_polygon] if env.facility_walls else []
                env.lidar.scan((env.asv_x, env.asv_y), env.asv_h, obstacles=scene)
                lines.append(telemetry_lines(STAMP0 + t, (0, 0, 0), env.lidar.ranges, decimals=3)[1])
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
                           goal_distance_at_stop_m=round(math.hypot(env.asv_x - end[0], env.asv_y - end[1]), 2))
        dx, dy, env.asv_h, env.asv_w = env.model.update(command[1], command[0], dt)
        env.asv_x, env.asv_y = env.asv_x + dx, env.asv_y + dy
        env.u_body, env.v_body = env.model.u, env.model.v
        if target:
            if box is not None and math.hypot(target.x - mark[0], target.y - mark[1]) >= 1.0:
                target.stop_box, box = box, None
            if t >= target_release - 1e-9:
                target.speed = v_target * math.tanh((t - target_release + dt / 2) * v_target / K_TAU)
            target.step(dt, own={"x": env.asv_x, "y": env.asv_y, "velocity": env._own_velocity(), "heading": env.asv_h})
            if stop_at is None:
                r = math.hypot(target.x - env.asv_x, target.y - env.asv_y)
                row["min_centre_range_m"] = min(r, row["min_centre_range_m"] or r)
        hit = env.collision_kind(env.hull_polygon())
        if hit is not None:
            if stop_at is None:
                row["outcome"] = f"collision:{hit}"
            else:                               # coasting on after the bridge's stop: time left to take over
                row["after_stop"] = f"{hit} after {t - stop_at:.1f} s at {env.u_body:.2f} m/s"
            break
        if stop_at is None:
            path = env.path.project(env.asv_x, env.asv_y, env.asv_h)
            row["max_cross_track_m"] = max(row["max_cross_track_m"], abs(path.cross_track_error))
        elif env.u_body < 0.05 or t - stop_at > 40.0:
            row["after_stop"] = f"clear, {env.u_body:.2f} m/s"
            break
    row["decisions"], row["bridge_errors"] = bridge.frames, bridge.errors
    bridge.close()
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="all")
    ap.add_argument("--heading-error", type=float, nargs="+", default=[0.0])
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--tag", default="latest")
    args = ap.parse_args()
    with open(os.path.join(HERE, "..", "..", "static_dynamic_obstacles", "results", "field_suite", "both_from_rest",
                           "summary.json"), encoding="utf-8") as fh:
        chosen = json.load(fh)["chosen"]
    names = ["leg"] + list(chosen) if args.cases == "all" else args.cases.split(",")
    jobs = [(n, float(chosen[n]["offset_s"]) if n in chosen else 0.0, e, 0) for n in names for e in args.heading_error]
    with get_context("spawn").Pool(min(args.processes, len(jobs))) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    for r in rows:
        print("  ".join(f"{k}={v}" for k, v in r.items()))
    os.makedirs(os.path.join(HERE, "p3_bench", "closed_loop"), exist_ok=True)
    with open(os.path.join(HERE, "p3_bench", "closed_loop", args.tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
