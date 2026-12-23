"""
Live UDP bridge for Paper 3: the deployed SAC policy (baseline-v3) on the Bluefin vessel, with
the E1 safety layer in shadow (FIELD_TRIALS_PLAN.md sections 3 and 5, decision D-4).

Shadow session against the fake vessel (bench):
  python fake_vessel_replay.py --log 2026-07-03/1.log
  python udp_live_p3.py --test-case 1 --run-id bench-0703-1 --no-send

Live (calibration session 2, field trials):
  python udp_live_p3.py --server-ip 10.201.205.110 --layout L1 --run-id T1-A-L1-r1

Geometry (one of): --case <test set v4 ID> (a simulated twin's map and path), --layout L1|L2|L3
(Paper 2's basin layouts), --start x,y --goal x,y (a basin leg), --test-case N (the July
bridge's `test_run.TestCase`, read from ../STATIC/, for replaying the July logs).

Pose layout (--pose-map): a pose line [ts]A,B,C is read as x = -B, y = A, heading = -C, the
vessel's output since November 2026 and the relay's default (`nov2026`, the default here), or as
x = B, y = -A, heading = -C for the July and February 2026 logs (`july`).  The LiDAR order is the
same in both.

Per LiDAR frame (2 Hz):
- the frame is paired with its own pose line (`p3_link.PoseSync`) and mapped into the
  simulator's frame (`p3_bridge.frame_to_sensor`); the first pose is anchored at the path
  start, as the July bridge did, unless --origin map;
- the 70-value observation is built by the simulator's perception (`p3_bridge.LiveEnv`), the
  policy acts, the command is resolved as `ASVLidarEnv.step` resolves it, and `$CMD` goes out;
- the decision then goes to the shadow layer, in a worker process by default, so its run time
  never delays a command (--shadow-inline runs it here, after the command has gone);
- everything is logged on the frame's clock under `<out-dir>/<run-id>/`: `decisions.jsonl`
  (sensor input, observation, action, command, tracks and encounter contexts, timings),
  `shadow.jsonl` (every shadow decision), `telemetry.log` (every received line as received)
  and `summary.json`; and, whenever the window is open, `display.mp4`, the operator panel as
  shown (--no-record-video turns it off; frames are encoded in a writer thread, never on the
  command path).

Operator stop (the only physical stop in shadow mode): E latches full astern (S2 = -100) until
the measured surge reads stopped, then zero propulsion; R hands control back after the minimum
hold.  The latch is `static_dynamic_obstacles/src/emergency_stop.py`, through the July bridge's
`apply_emergency_stop`.  The key acts only while this program runs and has its window.

Automatic stops.  Each sends `$CMD,0.00,0.00` for the rest of the run, with a banner on the panel
and a bell in the terminal; none commands astern, so the vessel coasts and the radio-control
override stops it.  The operator's E takes precedence over all but lost telemetry.
- telemetry lost: no decision for --watchdog-s (1.5 s) after the first one (LiDAR or link lost,
  repeated errors, a clock stepped back);
- pose lost: --max-stale-frames (3) decisions in a row without a fresh pose;
- with --stop-at-goal: the goal reached, or the vessel past the end of the path without it.

Exit: unless --no-send, the program sends `$CMD,0.00,0.00` (rudder centred, zero propulsion)
three times as it stops, however it stops (Ctrl+C, Escape, --max-frames, --idle-exit-s or an
error), so the vessel is not left on the last command.  The count is in summary.json
(`exit_zero_sent`).  A process killed outright (kill -9, power loss) sends nothing.

--safety active puts E1 in the command path (its brake is full astern).  Not for the water
before the ESC reverses (FIELD_CALIBRATION_PLAN.md P-8) and the layer's run time meets T-14.
"""

from __future__ import annotations

import p3_bridge as pb  # first: puts the simulator's modules ahead of this directory's

import argparse
import collections
import dataclasses
import json
import math
import multiprocessing as mp
import os
import queue
import re
import socket
import sys
import time
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

import constants as cfg
import emergency_stop as estop_mod
import log_parser
import scenario as scn
import tracking
from field_common import bind_udp, stop_on_signals, uninterrupted
from log_parser import BluefinStreamDecoder
from p3_link import POSE_MATCH_S, POSE_WAIT_S, PoseSync, apply_emergency_stop


# The July 2026 bridge's test cases (`test_run.TestCase`), read from the July folder when a July
# log is replayed with --test-case.  Nothing else of the July experiment is used.
JULY_DIR = os.path.normpath(os.path.join(pb.HERE, "..", "STATIC"))

LINE_KINDS = (("rc", BluefinStreamDecoder._re_rc), ("hdg", BluefinStreamDecoder._re_hdg),
              ("pose", BluefinStreamDecoder._re_pose), ("lidar", BluefinStreamDecoder._re_lidar))
RECOGNISED = tuple(rx for _, rx in LINE_KINDS)
LIDAR_RAW_BEAMS = 720       # values in a vessel LiDAR line (0.5 deg over 360 deg), as the decoder assumes
OTHER_LINES_MAX = 2000      # unrecognised lines kept per decision record (all are in telemetry.log)
_INTEGER = re.compile(r"[-+]?\d+")


def not_decodable(line: str, raw_beams: int = LIDAR_RAW_BEAMS) -> Optional[str]:
    """Why a line the decoder would read as a LiDAR scan must not reach it, or None.

    `BluefinStreamDecoder` reads every `[time][...]` line as a scan.  A bracketed line of another
    kind (an IMU record, say) would raise inside the decoder (values that are not integers, an
    empty list) or pass as a scan of the wrong size, stretched to 720 beams.  Every LiDAR line
    logged so far (53,058 in the April, May, July and February 2026 logs and the bench runs)
    holds exactly 720 integers, so this rejects none of them.  raw_beams = 0 accepts any count.
    """
    m = BluefinStreamDecoder._re_lidar.match(line.strip())
    if m is None:
        return None
    values = [p for p in (v.strip() for v in m.group("body").split(",")) if p]
    if not values:
        return "an empty bracketed list"
    if not all(_INTEGER.fullmatch(p) for p in values):
        return "bracketed values that are not integers"
    if raw_beams and len(values) != raw_beams:
        return f"{len(values)} bracketed integers, not the {raw_beams} of a LiDAR scan"
    return None


def _xy(text: str) -> Tuple[float, float]:
    x, y = (float(v) for v in text.split(","))
    return x, y


def scenario_from_args(args) -> Tuple[object, Optional[int], str]:
    if getattr(args, "scenario", None):
        import setups                       # the one set-up format, shared with src/test_asv.py
        setup = setups.load(args.scenario)
        if setup["set"] == "field":
            import field_test_cases as ftc
            s = ftc.TestCase().field_sheet(setup["id"])
            print(f"[P3] field case {setup['id']}: {s['encounter']}, {s['layout']}; own ship passes "
                  f"{s['own_at_t0']} at cruise, heading {s['own_heading_deg']} deg, at t = 0; target from "
                  f"{s['target_start']}, heading {s['target_heading_deg']} deg, {s['target_speed_mps']} m/s")
        return setup["built"], setup["seed"], f"{setup['set']} {setup['id']}"
    if args.case:
        built, seed = pb.load_test_case(args.case)
        return built, seed, f"test set v4 {args.case}"
    if args.layout:
        return pb.layout_scenario(args.layout), None, f"layout {args.layout.upper()}"
    if args.test_case is not None:
        return test_case_scenario(args.test_case), None, f"test_run case {args.test_case}"
    if args.start and args.goal:
        return pb.field_scenario(_xy(args.start), _xy(args.goal), case_id="leg"), None, "leg"
    raise SystemExit("give --scenario, --case, --layout, --test-case, or --start and --goal")


def test_case_scenario(number: int):
    """The July bridge's start, goal and panels (`field_deployment/STATIC/test_run.py`)."""
    sys.path.insert(0, JULY_DIR)
    try:
        from test_run import TestCase  # pyright: ignore[reportMissingImports] (../STATIC/, on the path above)
    finally:
        sys.path.pop(0)
    case = TestCase()
    sx, sy, gx, gy = case.position(test_case=number)
    return pb.field_scenario((sx, sy), (gx, gy), panels=case.obstacles(test_case=number),
                             case_id=f"test_run-{number}")


def goal_reached(env) -> bool:
    """`ASVLidarEnv._reached_goal` on the current estimated pose, without changing the environment
    (the bridge never steps it, so its own path errors and goal distance are not kept up)."""
    x, y, heading = env.estimated_pose()
    if math.hypot(x - env.goal_x, y - env.goal_y) <= cfg.GOAL_RADIUS:
        return True
    end = env.path.points[-1]
    delta = np.array([x - end[0], y - end[1]])
    if float(delta @ env.path.tangent(len(env.path) - 1)) > 0.0 and float(np.linalg.norm(delta)) > cfg.GOAL_CTE_RADIUS:
        return False
    state = env.path.project(x, y, heading)
    remaining = env.path.length - float(env.path.s[state.closest_idx])
    return remaining <= cfg.GOAL_ALONG_DIST and abs(state.cross_track_error) <= cfg.GOAL_CTE_RADIUS


def past_path_end(env) -> bool:
    """The vessel is beyond the end of the path, at any cross-track distance.  Tested after
    `goal_reached`, which leaves the case where it passes the end too wide for the goal."""
    x, y, heading = env.estimated_pose()
    if env.path.project(x, y, heading).closest_idx != len(env.path) - 1:
        return False                        # a bent path: the end's tangent says nothing earlier on
    end = env.path.points[-1]
    return float(np.array([x - end[0], y - end[1]]) @ env.path.tangent(len(env.path) - 1)) > 0.0


def path_heading(built) -> float:
    """The path's heading at the own ship's start, deg clockwise from +y (the bridge's convention)."""
    points = built.channel.reference_path_points(start_s=scn.own_start_s(built.encounter_class, built.channel))
    (x0, y0), (x1, y1) = points[0][:2], points[min(1, len(points) - 1)][:2]
    return math.degrees(math.atan2(float(x1) - float(x0), float(y1) - float(y0))) % 360.0


def path_start(built) -> Tuple[float, float]:
    """Where `ASVLidarEnv._load_generated` starts the path (the own ship's start)."""
    points = built.channel.reference_path_points(start_s=scn.own_start_s(built.encounter_class, built.channel))
    return float(points[0][0]), float(points[0][1])


def make_latch(args) -> estop_mod.EmergencyStop:
    return estop_mod.EmergencyStop(
        stop_speed=args.estop_stop_speed, min_hold_s=args.estop_min_hold_s,
        max_hold_s=args.estop_auto_release_s if args.estop_auto_release_s > 0 else float("inf"),
        max_brake_s=args.estop_max_brake_s)


# ---------------------------------------------------------------------------
# Shadow layer sinks
# ---------------------------------------------------------------------------
class InlineShadow:
    """The shadow layer in this process, on the bridge's own environment."""

    def __init__(self, bridge: pb.Bridge, path: str, run_id: str, compact: bool) -> None:
        self.bridge, self.run_id, self.compact = bridge, run_id, compact
        self.layer = pb.SafetyLayer("shadow")
        self.out = open(path, "a", encoding="utf-8", buffering=1)
        self.last: Dict = {}

    def __call__(self, decision: pb.Decision) -> None:
        c = decision.command
        sd = pb.shadow_inline(self.layer, self.bridge.env, decision.action, c.rudder_pct, c.rpm)
        record = {"type": "shadow", "run_id": self.run_id, "k": decision.k, "t_frame": decision.sensor.t,
                  "obs_matches_bridge": True, "seconds": {"layer": sd.seconds},
                  "safety": pb.safety_record(sd, compact=self.compact)}
        self.out.write(json.dumps(pb.jsonable(record), allow_nan=False) + "\n")
        self.last = {"k": decision.k, "why": sd.why, "changed": sd.changed, "committed": sd.committed,
                     "t_star": sd.details.get("estop_t_star"), "seconds": sd.seconds}

    def poll(self) -> None:
        pass

    def close(self) -> Dict:
        self.out.close()
        return {"decisions": self.layer.decisions, "changes": self.layer.changes,
                "first_change": self.layer.first_change, "committed": self.layer.filter.estop_committed_decision}


class WorkerShadow:
    """The shadow layer in a worker process (`p3_bridge.shadow_worker`)."""

    def __init__(self, built, seed, path: str, run_id: str, compact: bool, *, timeout_s: float = 180.0) -> None:
        ctx = mp.get_context("spawn")
        self.inbox, self.outbox = ctx.Queue(), ctx.Queue()
        self.process = ctx.Process(target=pb.shadow_worker, daemon=True,
                                   args=(self.inbox, path, built, seed, {"run_id": run_id, "compact": compact},
                                         self.outbox))
        self.process.start()
        self.last: Dict = {}
        self.done: Optional[Dict] = None
        self.mismatches = 0
        try:
            ready = self.outbox.get(timeout=timeout_s)
        except queue.Empty:
            raise SystemExit("the shadow worker did not start")
        if ready.get("type") != "ready":
            raise SystemExit(f"unexpected message from the shadow worker: {ready}")

    def __call__(self, decision: pb.Decision) -> None:
        self.inbox.put(pb.shadow_item(decision))

    def _take(self, msg: Dict) -> None:
        if msg.get("type") == "shadow":
            self.last = msg
            self.mismatches += int(not msg.get("obs_matches_bridge", True))
        elif msg.get("type") == "done":
            self.done = msg

    def poll(self) -> None:
        while True:
            try:
                self._take(self.outbox.get_nowait())
            except queue.Empty:
                return

    def close(self, drain_s: float = 900.0) -> Dict:
        self.inbox.put(None)
        deadline = time.monotonic() + drain_s
        while self.done is None and self.process.is_alive() and time.monotonic() < deadline:
            try:
                self._take(self.outbox.get(timeout=1.0))
            except queue.Empty:
                pass
        self.process.join(timeout=10.0)
        return dict(self.done or {"error": "the shadow worker did not finish"}, obs_mismatches=self.mismatches)


# ---------------------------------------------------------------------------
# One frame, from pose sync to logged decision
# ---------------------------------------------------------------------------
class EgoWindow:
    """Ego motion (surge, sway, yaw rate) from the pose lines over about one decision interval.

    `BluefinStreamDecoder` differences each pose line against the one before it.  At the July
    rate (2 Hz) that spans the 0.5 s decision interval.  At the vessel's 10 Hz stream (the
    February 2026 logs) it spans 0.1 s, and with the pose quantised to 0.1 m the position is
    unchanged on 26-62 % of consecutive samples, so the speed jumps between zero and up to about
    1.4 times the speed over 1 s.  This keeps the pose lines of the last few seconds and
    differences the newest against the one whose age is nearest `window_s`, with the decoder's
    own time base, pose layout (`pose_map`), conventions and arithmetic; at 2 Hz that is the previous line, so the result
    is the decoder's.  `window_s = 0` gives the decoder's consecutive differences at any rate.
    The yaw rate comes from the pose heading; the separate `HDG` readings are not used (their
    offset from the pose heading drifts within a run).

    A jump of the position estimate (a step between consecutive pose lines that the vessel cannot
    have made: more than `JUMP_M` beyond `JUMP_SPEED`) is counted.  It enters the speed for one
    window: 0.13 m, the median on the bag of 2026-11-26, reads as 0.26 m/s.  With `jump_m` > 0,
    steps above that size are taken out of the speed: the older poses are moved by the step.
    """

    JUMP_M, JUMP_SPEED = 0.15, 1.5          # m (above the 0.1 m pose step) and m/s

    def __init__(self, window_s: float, *, keep_s: float = 5.0, pose_map: str = "nov2026",
                 jump_m: float = 0.0) -> None:
        self.jump_m = float(jump_m)
        self.jumps, self.jump_max_m = 0, 0.0
        self.window_s = max(0.0, float(window_s))
        self._pose_fn = log_parser.POSE_MAPS[pose_map]      # the decoder's layouts, one definition
        self.keep_s = max(float(keep_s), 2.0 * self.window_s)
        self._t0: Optional[float] = None
        self._poses: Deque[Tuple[float, float, float, float]] = collections.deque()
        self._vel: Tuple[float, ...] = (0, 0, 0, 0, 0, 0)       # (vx, vy, speed, u, v_port, yaw rate)
        self.dt_s = float("nan")                                # span of the last estimate
        self.mismatches = 0                                     # frames whose pose is not the newest line's

    def _time(self, ts: str) -> float:
        sec = log_parser._ts_to_seconds(ts)
        if self._t0 is None:
            self._t0 = sec
        return sec - self._t0

    def feed(self, line: str) -> None:
        """Every received line, in arrival order, as the decoder sees them."""
        line = line.strip()
        if not line or BluefinStreamDecoder._re_rc.match(line) or BluefinStreamDecoder._re_hdg.match(line):
            return
        m = BluefinStreamDecoder._re_pose.match(line)
        if m:
            t = self._time(m.group("ts"))
            x, y, yaw_deg = self._pose_fn(float(m.group("y")), float(m.group("x")), float(m.group("yaw")))
            self._jump(t, x, y, yaw_deg)
            self._update(t, x, y, yaw_deg)
            self._poses.append((t, x, y, yaw_deg))
            while len(self._poses) > 2 and t - self._poses[0][0] > self.keep_s:
                self._poses.popleft()
            return
        m = BluefinStreamDecoder._re_lidar.match(line)
        if m:
            self._time(m.group("ts"))

    def _jump(self, t: float, x: float, y: float, yaw_deg: float) -> None:
        if not self._poses:
            return
        t_prev, x_prev, y_prev, yaw_prev = self._poses[-1]
        dt = t - t_prev
        if dt <= 1e-6:
            return
        dx, dy = x - x_prev - self._vel[0] * dt, y - y_prev - self._vel[1] * dt
        step = math.hypot(dx, dy)
        if step <= (self.jump_m or self.JUMP_M) + self.JUMP_SPEED * dt:
            return
        self.jumps += 1
        self.jump_max_m = max(self.jump_max_m, step)
        if self.jump_m > 0.0:
            dyaw = log_parser._wrap_180(yaw_deg - yaw_prev) - self._vel[5] * dt
            self._poses = collections.deque((a, b + dx, c + dy, d + dyaw) for a, b, c, d in self._poses)

    def _update(self, t: float, x: float, y: float, yaw_deg: float) -> None:
        best = None
        for prev in reversed(self._poses):
            dt = t - prev[0]
            if dt <= 1e-6:
                continue
            if best is not None and dt - self.window_s > abs(best[0] - self.window_s):
                break                       # older lines only move further from the window
            if best is None or abs(dt - self.window_s) < abs(best[0] - self.window_s):
                best = (dt, prev)
        if best is None:
            return                          # as the decoder: keep the last velocity
        dt, (_, prev_x, prev_y, prev_yaw) = best
        vx = (x - prev_x) / dt
        vy = (y - prev_y) / dt
        spd = np.hypot(vx, vy)
        yaw_rate = (log_parser._wrap_180(yaw_deg - prev_yaw)) / dt
        yaw_rad = np.deg2rad(yaw_deg)
        u_body = vx * np.sin(yaw_rad) + vy * np.cos(yaw_rad)
        v_body = -vx * np.cos(yaw_rad) + vy * np.sin(yaw_rad)
        self._vel = (vx, vy, spd, u_body, v_body, yaw_rate)
        self.dt_s = float(dt)

    def apply(self, frame):
        """The frame with this window's ego motion, if its pose is the newest pose line's."""
        if not self._poses or tuple(self._poses[-1][1:]) != (frame.x_m, frame.y_m, frame.yaw_deg):
            self.mismatches += 1
            return frame
        vx, vy, spd, u, v, r = self._vel
        return dataclasses.replace(frame, vx_mps=vx, vy_mps=vy, speed_mps=spd, u_body_mps=u,
                                   v_body_mps=v, yaw_rate=r)


class FrameHandler:
    """Per-frame processing shared by the live loop and the bench replay (`p3_shadow_replay.py`)."""

    def __init__(self, *, bridge: pb.Bridge, policy: pb.Policy, run_id: str, run_dir: str, start_xy,
                 transform: Optional[pb.PoseTransform], map_rotation: float, lidar_index0_deg: float,
                 latch: estop_mod.EmergencyStop, safety_mode: str, compact: bool, config: Dict,
                 shadow=None, pose_point: str = "origin", min_interval_s: float = 0.4,
                 ego_window_s: float = cfg.UPDATE_RATE, ego_jump_m: float = 0.0, lidar_raw_beams: int = LIDAR_RAW_BEAMS,
                 pose_map: str = "nov2026", start_heading: Optional[float] = None,
                 stop_at_goal: bool = False, max_stale_frames: int = 0) -> None:
        self.bridge, self.policy, self.run_id = bridge, policy, run_id
        self.start_xy, self.transform, self.map_rotation = start_xy, transform, map_rotation
        self.start_heading = start_heading          # --anchor-heading: the path's heading at its start
        self.anchor_rotation: Optional[float] = None
        self.stop_at_goal = stop_at_goal            # --stop-at-goal: zero commands once the goal is reached
        self.goal_k: Optional[int] = None
        self.max_stale_frames = int(max_stale_frames)   # 0: off
        self.stale_run = 0                          # decisions in a row without a fresh pose
        self.stopped: Optional[Dict] = None         # the first automatic stop: zero commands from then on
        self.lost = False                           # stopped by the watchdog: overrides the operator's latch
        self.last_message: Optional[str] = None
        self.lidar_index0_deg = lidar_index0_deg
        self.latch, self.safety_mode, self.compact, self.config = latch, safety_mode, compact, config
        self.shadow = shadow
        self.pose_point, self.min_interval_s = pose_point, float(min_interval_s)
        self.ego = EgoWindow(ego_window_s, pose_map=pose_map, jump_m=ego_jump_m)
        self.skipped = 0
        self.decisions = open(os.path.join(run_dir, "decisions.jsonl"), "a", encoding="utf-8", buffering=1)
        self.raw = open(os.path.join(run_dir, "telemetry.log"), "a", encoding="utf-8", buffering=1)
        self.raw.write("#P3CONFIG," + json.dumps(pb.jsonable(config)) + "\n")
        self.header_written = False
        self.t_prev: Optional[float] = None
        self.request: Optional[str] = None
        self.release = False
        self.other_lines: List[Dict] = []
        self.trail: List[Tuple[float, float]] = []
        self.frames = 0
        self.errors = 0
        self.last: Optional[pb.Decision] = None
        self.lidar_raw_beams = int(lidar_raw_beams)
        self.line_kinds: collections.Counter = collections.Counter()
        self.not_decoded = 0                # lines kept from the decoder (`not_decodable`)
        self.decode_errors = 0              # lines the decoder raised on
        self.other_dropped = 0
        self._noticed: set = set()

    def stop(self, kind: str, reason: str) -> None:
        """Zero rudder and propulsion for the rest of the run.  The first stop is the one kept."""
        if self.stopped is not None:
            return
        k = None if self.last is None else self.last.k
        self.stopped = {"kind": kind, "reason": reason, "after_decision": k}
        print(f"\a[P3] *** {reason.upper()}: rudder and propulsion zero from now on; "
              "the vessel coasts, stop it by radio control ***")
        self.decisions.write(json.dumps({"type": "stop", "run_id": self.run_id, **self.stopped}) + "\n")

    def _keep_other(self, item: Dict) -> None:
        if len(self.other_lines) < OTHER_LINES_MAX:
            self.other_lines.append(item)
        else:
            self.other_dropped += 1

    def _notice(self, why: str, line: str) -> None:
        if why not in self._noticed and len(self._noticed) < 20:
            self._noticed.add(why)
            print(f"[P3] line not decoded ({why}), kept in telemetry.log; first one: {line[:120]}")

    def note_line(self, line: str, now: float) -> Optional[str]:
        """Log a received line as received.  Returns why it must not be decoded, or None."""
        self.raw.write(line + "\n")
        stripped = line.strip()
        why = not_decodable(stripped, self.lidar_raw_beams)
        if why is not None:
            self.not_decoded += 1
            self.line_kinds["not decoded"] += 1
            self._keep_other({"t_wall": now, "line": stripped, "not_decoded": why})
            self._notice(why, stripped)
            return why
        self.ego.feed(line)
        kind = next((k for k, rx in LINE_KINDS if rx.match(stripped)), "other") if stripped else "empty"
        self.line_kinds[kind] += 1
        if kind == "other":
            self._keep_other({"t_wall": now, "line": stripped})        # IMU, or anything new
        return None

    def take(self, line: str, now: float, pose_sync) -> Optional[object]:
        """One received line (socket or log): logged, then decoded if it can be.

        Returns the frame `pose_sync` releases, or None.  A line the decoder cannot use is logged
        and counted, never raised, so an unexpected line type cannot stop a session.  Such a line
        still gives `pose_sync` an empty line, so a frame held for its pose times out on time.
        """
        if self.note_line(line, now) is not None:
            line = ""
        try:
            frame = pose_sync.push(line, now)
            # Here, not in `handle`: newer pose lines may be read before the frame is handled.
            return None if frame is None else self.ego.apply(frame)
        except Exception as exc:
            self.decode_errors += 1
            why = f"decoder error, {type(exc).__name__}"
            self._keep_other({"t_wall": now, "line": line.strip(), "not_decoded": f"{why}: {exc}"})
            self._notice(why, line.strip())
            return None

    def handle(self, frame, *, fresh: bool, pose_age_s: float, pose_wait_s: float, t_release: float,
               send: Callable[[str], bool]) -> Optional[pb.Decision]:
        try:
            return self._handle(frame, fresh, pose_age_s, pose_wait_s, t_release, send)
        except Exception as exc:            # a frame the bridge cannot use: stop propulsion, carry on
            self.errors += 1
            print(f"[P3 ERROR] {type(exc).__name__}: {exc}")
            self.decisions.write(json.dumps({"type": "error", "run_id": self.run_id, "t_frame": frame.t_sec,
                                             "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            send("$CMD,0.00,0.00")
            return None

    def _handle(self, frame, fresh, pose_age_s, pose_wait_s, t_release, send):
        # One decision per decision interval: a faster telemetry stream (P-1) is decimated.
        if self.t_prev is not None and frame.t_sec - self.t_prev < self.min_interval_s:
            self.skipped += 1
            return None
        if self.transform is None:
            rotation = self.map_rotation
            if self.start_heading is not None:      # the first heading becomes the path's heading
                rotation = (self.start_heading - frame.yaw_deg + 180.0) % 360.0 - 180.0
                self.anchor_rotation = rotation
                print(f"[P3] heading anchored: received {frame.yaw_deg:.1f} deg -> path {self.start_heading:.1f} deg "
                      f"(rotation {rotation:+.1f} deg)")
            self.transform = pb.PoseTransform.anchored((frame.x_m, frame.y_m), self.start_xy, rotation)
        sensor = pb.frame_to_sensor(frame, self.transform, lidar_index0_deg=self.lidar_index0_deg,
                                    pose_stale=not fresh, missed_cycles=pb.missed_cycles(frame.t_sec, self.t_prev),
                                    pose_point=self.pose_point)
        dt_cmd = cfg.UPDATE_RATE if self.t_prev is None else max(1e-3, frame.t_sec - self.t_prev)
        self.t_prev = frame.t_sec
        before = self.latch.state
        s2_latch, state = apply_emergency_stop(self.latch, 0.0, t=frame.t_sec, dt=dt_cmd, u=sensor.ego[0],
                                                  request=self.request, release=self.release)
        self.request = None
        if state != estop_mod.HOLDING:
            self.release = False
        if state != before:
            print(f"[E-STOP] {before} -> {state} at t={frame.t_sec:.2f}s")
        override = s2_latch if self.latch.active else None

        decision = self.bridge.decide(sensor, override_s2=override)
        c = decision.command
        self.stale_run = 0 if fresh else self.stale_run + 1
        if self.stop_at_goal and self.stopped is None:
            if goal_reached(self.bridge.env):       # the simulator's goal test, on this frame's pose
                self.goal_k = decision.k
                self.stop("goal", f"goal reached at decision {decision.k}")
            elif past_path_end(self.bridge.env):
                self.stop("path end", "past the end of the path, goal missed")
        if self.max_stale_frames and self.stale_run >= self.max_stale_frames:
            self.stop("pose lost", f"no fresh pose for {self.stale_run} decisions")
        # The operator's latch comes before an automatic stop (its astern would be lost otherwise).
        message = EXIT_ZERO if self.stopped is not None and (self.lost or not self.latch.active) else c.message()
        self.last_message = message
        sent = send(message)
        t_sent = time.perf_counter()
        if not self.header_written:
            header = pb.run_header(run_id=self.run_id, policy=self.policy, env=self.bridge.env,
                                   safety=self.safety_mode, extra=self.config)
            self.decisions.write(json.dumps(header, allow_nan=False) + "\n")
            self.header_written = True
        if self.shadow is not None:
            self.shadow(decision)
        t_shadow = time.perf_counter()

        record = pb.decision_record(decision, run_id=self.run_id)
        record["perception"] = pb.perception_record(self.bridge.env)
        if decision.safety is not None:
            record["safety"] = pb.safety_record(decision.safety, compact=self.compact)
        record["telemetry"] = {
            "ts": frame.ts_str, "seq": frame.seq, "x": frame.x_m, "y": frame.y_m, "yaw": frame.yaw_deg,
            "u": frame.u_body_mps, "v_port": frame.v_body_mps, "yaw_rate": frame.yaw_rate, "speed": frame.speed_mps,
            "s1": frame.s1, "s2": frame.s2, "hdg_ref": frame.hdg_ref_deg, "pose_fresh": bool(fresh),
            "pose_age_s": pose_age_s, "pose_wait_s": pose_wait_s, "ego_dt_s": self.ego.dt_s, "imu": None}
        record["other_lines"], self.other_lines = self.other_lines, []
        if self.other_dropped:
            record["other_lines_dropped"], self.other_dropped = self.other_dropped, 0
        record["operator_stop"] = {"state": self.latch.state,
                                   "reason": self.latch.events[-1].reason if self.latch.active else ""}
        record["sent"] = bool(sent)
        record["sent_message"] = message
        record["goal_stop"] = self.goal_k is not None
        record["auto_stop"] = None if self.stopped is None else self.stopped["kind"]
        record["clock"] = {"t_wall_released": t_release, "t_wall_sent": t_sent}
        record["seconds"].update(release_to_sent=t_sent - t_release,
                                 lidar_line_to_sent=(t_sent - t_release) + float(pose_wait_s),
                                 shadow_handoff=t_shadow - t_sent)
        self.decisions.write(json.dumps(pb.jsonable(record), allow_nan=False) + "\n")
        self.raw.write(f"#P3,k={decision.k},ts={frame.ts_str},a0={decision.action[0]:+.6f},"
                       f"a1={decision.action[1]:+.6f},cmd='{message}',sent={int(bool(sent))},"
                       f"source={self.stopped['kind'] if message == EXIT_ZERO and self.stopped else c.source},"
                       f"estop={self.latch.state}\n")
        x, y, _ = self.bridge.env.estimated_pose()
        self.trail.append((x, y))
        self.frames += 1
        self.last = decision
        return decision

    def close(self) -> None:
        self.decisions.close()
        self.raw.close()


# ---------------------------------------------------------------------------
# Display recording
# ---------------------------------------------------------------------------
class VideoRecorder:
    """The operator panel to MP4 (OpenCV, mp4v), as the July bridge's --record-video.

    A frame is copied from the window at most once per 1/fps, as raw RGB bytes (about 5 ms for
    1280 x 720, against about 25 ms for `surfarray.array3d`); the colour conversion and the
    encoding run in a writer thread, so recording never delays a command.  When the writer falls
    behind, the newest frame is dropped and counted rather than queued without bound.
    """

    def __init__(self, path: str, fps: float, size) -> None:
        import queue
        import threading
        import cv2
        self.cv2, self.queue_mod = cv2, queue
        self.path, self.fps = path, float(fps)
        self.period = 1.0 / self.fps
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (int(size[0]), int(size[1])))
        if not self.writer.isOpened():
            raise RuntimeError(f"cv2.VideoWriter could not open {path}")
        self.size = (int(size[0]), int(size[1]))
        self.tobytes = None                     # pygame.image.tobytes (tostring before pygame 2.1.3)
        self.frames = self.dropped = 0
        self.next_due: Optional[float] = None
        self.t_first: Optional[float] = None
        self.t_last: Optional[float] = None
        self.queue = queue.Queue(maxsize=max(2, int(2 * self.fps)))
        self.thread = threading.Thread(target=self._write, name="video-writer", daemon=True)
        self.thread.start()

    def offer(self, pg, surface) -> None:
        now = time.perf_counter()
        if self.next_due is not None and now < self.next_due:
            return
        self.next_due = max(now, (self.next_due or now) + self.period)
        self.t_first = now if self.t_first is None else self.t_first
        self.t_last = now
        if self.tobytes is None:
            self.tobytes = getattr(pg.image, "tobytes", None) or pg.image.tostring
        try:
            self.queue.put_nowait(self.tobytes(surface, "RGB"))      # a copy, rows of RGB
        except self.queue_mod.Full:
            self.dropped += 1

    def _write(self) -> None:
        while True:
            frame = self.queue.get()
            if frame is None:
                return
            rgb = np.frombuffer(frame, np.uint8).reshape(self.size[1], self.size[0], 3)
            bgr = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
            self.writer.write(bgr)
            self.frames += 1

    def close(self) -> Dict:
        self.queue.put(None)
        self.thread.join(timeout=60.0)
        self.writer.release()
        wall = 0.0 if self.t_first is None else self.t_last - self.t_first + self.period
        return {"path": os.path.abspath(self.path), "fps": self.fps, "frames": self.frames,
                "dropped": self.dropped, "video_s": round(self.frames / self.fps, 2),
                "wall_s": round(wall, 2)}


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
class Display:
    """A plain operator panel: map, scan, tracks, command, stop and shadow state."""

    def __init__(self, title: str) -> None:
        import pygame
        self.pg = pygame
        pygame.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode((1280, 720))
        self.font = pygame.font.SysFont("consolas", 17) or pygame.font.Font(None, 17)
        self.big = pygame.font.SysFont("consolas", 40, bold=True) or pygame.font.Font(None, 40)
        self.clock = pygame.time.Clock()
        self.recorder: Optional[VideoRecorder] = None

    def events(self) -> List[str]:
        out = []
        for event in self.pg.event.get():
            if event.type == self.pg.QUIT:
                out.append("quit")
            elif event.type == self.pg.KEYDOWN:
                out.append({self.pg.K_ESCAPE: "quit", self.pg.K_e: "stop", self.pg.K_r: "release"}.get(event.key, ""))
        return out

    def draw(self, lines: List[str], env, trail, banner) -> None:
        pg, screen = self.pg, self.screen
        screen.fill((20, 20, 25))
        y = 10
        if banner is not None:
            for text in banner[0].split("\n"):
                screen.blit(self.big.render(text, True, banner[1]), (10, y))
                y += 46
            pg.draw.rect(screen, banner[1], screen.get_rect(), 8)
        for s in lines:
            screen.blit(self.font.render(s, True, (235, 235, 245)), (10, y))
            y += 21
        if not pg.key.get_focused():                # Esc, E and R reach the window in front only
            screen.blit(self.font.render("KEYS OFF: click this window for Esc, E and R", True, (255, 200, 60)), (10, y))
        if env is not None:
            rect = pg.Rect(840, 0, 440, 720)
            scale = min(rect.width / (cfg.MAP_WIDTH + 1.0), rect.height / (cfg.MAP_HEIGHT + 1.0))

            def w2s(p):
                return (int(rect.x + (float(p[0]) + 0.5) * scale), int(rect.bottom - (float(p[1]) + 0.5) * scale))

            pg.draw.polygon(screen, (160, 80, 80), [w2s(p) for p in env.boundary_polygon], 2)
            for poly in env.obstacles:
                pg.draw.polygon(screen, (200, 60, 60), [w2s(p) for p in poly], 0)
            pg.draw.lines(screen, (80, 220, 120), False, [w2s(p) for p in env.path.points], 2)
            if len(trail) > 1:
                pg.draw.lines(screen, (90, 160, 255), False, [w2s(p) for p in trail], 2)
            x, y_, h = env.estimated_pose()
            ranges = np.asarray(env.raw_ranges)
            mask = ranges < cfg.LIDAR_RANGE - 1e-5
            sx, sy = tracking.sensor_origin(x, y_, h)
            ang = np.radians(np.asarray(env.lidar.bearings)[mask] + h)
            for px, py in zip(sx + ranges[mask] * np.sin(ang), sy + ranges[mask] * np.cos(ang)):
                q = w2s((px, py))
                if rect.collidepoint(q):
                    screen.set_at(q, (230, 230, 120))
            for t in env.tracker.tracks:
                colour = (255, 120, 40) if t.is_dynamic else (120, 120, 120)
                pg.draw.circle(screen, colour, w2s(t.position), 6, 2)
                pg.draw.line(screen, colour, w2s(t.position), w2s(t.position + 2.0 * t.velocity), 2)
            a = math.radians(h)
            pg.draw.circle(screen, (255, 255, 255), w2s((x, y_)), 5)
            pg.draw.line(screen, (255, 255, 255), w2s((x, y_)), w2s((x + 0.9 * math.sin(a), y_ + 0.9 * math.cos(a))), 2)
        pg.display.flip()
        if self.recorder is not None:
            self.recorder.offer(pg, screen)
        self.clock.tick(60)

    def close(self) -> None:
        self.pg.quit()


def status_lines(handler: FrameHandler, *, run_id, geometry, safety, send, stats, pose_sync) -> List[str]:
    d = handler.last
    lines = [f"run {run_id}  {geometry}  safety={safety}  send={'yes' if send else 'no'}",
             f"lines={stats['lines']} decisions={handler.frames} backlog={stats['backlog_frames']} "
             f"stale={pose_sync.stale}/{pose_sync.released} errors={handler.errors} "
             f"not_decoded={handler.not_decoded + handler.decode_errors}"]
    if d is None:
        k = handler.line_kinds
        return lines + ["waiting for the first LiDAR frame ...",
                        f"lines so far: pose {k['pose']}, LiDAR {k['lidar']}, other {k['other']}, "
                        f"not decoded {handler.not_decoded + handler.decode_errors}"]
    env, c, s = handler.bridge.env, d.command, d.sensor
    x, y, h = env.estimated_pose()
    lines += [f"t={s.t:.2f}s  pose x={x:+.2f} y={y:+.2f} hdg={h:6.1f}  "
              f"ego u={s.ego[0]:+.2f} v={s.ego[1]:+.2f} r={s.ego[2]:+.1f}",
              f"action a0={d.action[0]:+.3f} a1={d.action[1]:+.3f}",
              f"command rudder={c.rudder_pct:+.1f}% (vessel {c.vessel_rudder:+.1f}) rpm={c.rpm:.2f} "
              f"S2={c.s2:.1f} [{c.source}]" + (" NOT SENT" if handler.last_message != c.message() else ""),
              f"last sent {handler.last_message}" + ("" if send else " (--no-send)")
              + (f"  [{handler.stopped['kind']} stop]" if handler.stopped else ""),
              f"tracks={len(env.tracker.tracks)} dynamic={len(env.tracks)} "
              f"contexts={[(k, v.cls, v.state) for k, v in env.encounter_contexts.items()]}",
              f"timing obs={1e3 * d.seconds['observation']:.0f} ms policy={1e3 * d.seconds['policy']:.1f} ms",
              f"OPERATOR STOP: {handler.latch.state.upper()}   (E stop, R release)"]
    if d.safety is not None:
        lines.append(f"E1 ACTIVE: {d.safety.why} changed={d.safety.changed} brake={d.safety.brake} "
                     f"stop={d.safety.committed} {1e3 * d.safety.seconds:.0f} ms")
    elif handler.shadow is not None and handler.shadow.last:
        last = handler.shadow.last
        lines.append(f"E1 shadow k={last['k']} (lag {d.k - int(last['k'])}): {last['why']} "
                     f"would change={last['changed']} stop={last['committed']} T*={last.get('t_star')} "
                     f"{1e3 * last['seconds']:.0f} ms")
    return lines


# ---------------------------------------------------------------------------
STOP_BANNERS = {"goal": ("GOAL REACHED\nSTOP THE VESSEL", (80, 230, 120)),
                "path end": ("PAST THE PATH END\nSTOP THE VESSEL", (255, 80, 80)),
                "pose lost": ("POSE LOST\nTAKE OVER BY RADIO", (255, 80, 80)),
                "telemetry lost": ("TELEMETRY LOST\nTAKE OVER BY RADIO", (255, 80, 80))}


def panel_banner(handler: FrameHandler, quiet_s: Optional[float]):
    """The banner to show: an automatic stop first (the operator has to act on it), then the latch."""
    if handler.stopped is not None:
        return STOP_BANNERS[handler.stopped["kind"]]
    if handler.latch.active:
        return "OPERATOR STOP ENGAGED", (255, 80, 80)
    if quiet_s is not None and quiet_s > 1.5:
        return "NO TELEMETRY FOR > 1.5 s", (255, 200, 60)
    return None


class Watchdog:
    """The live loop's check between frames, when the frame handler is not running.

    `decided` after each decision, `sent` after each command, `check` once per loop pass.  No
    decision for `limit_s` after the first one stops the run; while a run is stopped the zero
    command is repeated, so one lost datagram or a short network drop does not matter.
    """

    REPEAT_S = 0.75                 # longer than a decision interval: never between two frames' commands

    def __init__(self, handler: FrameHandler, limit_s: float) -> None:
        self.handler, self.limit_s = handler, float(limit_s)
        self.t_decided: Optional[float] = None
        self.t_sent: Optional[float] = None

    def decided(self, now: float) -> None:
        self.t_decided = now
        self.handler.lost = False           # telemetry is back: the run stays stopped, but E works again

    def sent(self, now: float) -> None:
        self.t_sent = now

    def check(self, now: float, send: Callable[[str], bool]) -> None:
        h = self.handler
        if self.limit_s > 0 and not h.lost and self.t_decided is not None and now - self.t_decided > self.limit_s:
            h.lost = True
            h.stop("telemetry lost", f"no decision for {now - self.t_decided:.1f} s")
            self.t_sent = None
        if h.stopped is None or (h.latch.active and not h.lost):
            return
        if self.t_sent is None or now - self.t_sent >= self.REPEAT_S:
            h.last_message = EXIT_ZERO
            send(EXIT_ZERO)
            self.t_sent = now


def build_parser() -> argparse.ArgumentParser:
    # Network options, their defaults and the shared flags keep the July bridge's (../STATIC/udp_live_rl.py)
    # names.  No abbreviations: a July option this bridge lacks must fail, not match a longer one.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--bind-ip", default="0.0.0.0")
    ap.add_argument("--local-port", type=int, default=5000)
    ap.add_argument("--server-ip", default="127.0.0.1")
    ap.add_argument("--server-port", type=int, default=5050)
    ap.add_argument("--run-id", default=None, help="run identifier from the run sheet (default: time stamp)")
    ap.add_argument("--out-dir", default=os.path.join(pb.HERE, "p3_runs"))
    g = ap.add_argument_group("geometry")
    g.add_argument("--scenario", default=None,
                   help="a set-up by name (static_dynamic_obstacles/src/setups.py): a field test case, e.g. "
                        "easy_1, medium_5, hard_3, or a test set v4 ID, e.g. P2-L1-HO-FIX-03")
    g.add_argument("--case", default=None, help="test set v4 ID, e.g. P2-L1-HO-FIX-03")
    g.add_argument("--layout", default=None, help="L1, L2 or L3")
    g.add_argument("--test-case", type=int, default=None, help="the July bridge's test_run case")
    g.add_argument("--start", default=None, help="x,y in the map frame")
    g.add_argument("--goal", default=None, help="x,y in the map frame")
    g.add_argument("--origin", choices=("start", "map"), default="start",
                   help="start: the first pose is placed at the path start (the July rule); "
                        "map: telemetry is in the map frame up to --map-rotation and --map-offset")
    g.add_argument("--map-rotation", type=float, default=0.0, help="deg, clockwise, telemetry -> map")
    g.add_argument("--stop-at-goal", action="store_true",
                   help="once the simulator's goal test passes (within 0.5 m of the goal, or at its end of the path), "
                        "or the vessel passes the end of the path without it, send $CMD,0.00,0.00 for every "
                        "later decision (rudder centred, propulsion off)")
    g.add_argument("--anchor-heading", action="store_true",
                   help="with --origin start: rotate the frame so that the first heading received is the path's "
                        "heading (the vessel placed at the start, pointing along the path); replaces --map-rotation")
    g.add_argument("--map-offset", default="0,0", help="dx,dy, m, applied after the rotation (--origin map)")
    ap.add_argument("--lidar-raw-beams", type=int, default=LIDAR_RAW_BEAMS,
                    help="values in a vessel LiDAR line; a bracketed line of another length or with values "
                         "that are not integers (an IMU record, say) is logged, not decoded; 0: any length")
    ap.add_argument("--pose-map", choices=tuple(sorted(log_parser.POSE_MAPS)), default="nov2026",
                    help="pose layout of the stream: nov2026 (x=-B, y=A, heading=-C), the vessel's and the "
                         "relay's since November 2026; july (x=B, y=-A, heading=-C) for the July and "
                         "February 2026 logs")
    ap.add_argument("--lidar-index0-deg", type=float, default=0.0,
                    help="bearing of the decoder's beam 0, deg clockwise from the bow (July logs: 0)")
    ap.add_argument("--pose-point", choices=("origin", "sensor"), default="origin",
                    help="the point the telemetry pose belongs to: the vessel reference point (the July "
                         "assumption) or the LiDAR, LIDAR_OFFSET_M ahead of it")
    ap.add_argument("--min-decision-interval", type=float, default=0.4,
                    help="s; frames closer than this to the last decision are logged but not acted on")
    ap.add_argument("--ego-window-s", type=float, default=cfg.UPDATE_RATE,
                    help="s; surge, sway and yaw rate from the pose lines this far apart (nearest line), "
                         "the decision interval by default; 0: consecutive lines, as the decoder")
    ap.add_argument("--model-path", default=pb.DEFAULT_MODEL)
    ap.add_argument("--safety", choices=("shadow", "active", "off"), default="shadow")
    ap.add_argument("--shadow-inline", action="store_true",
                    help="run the shadow layer in this process after each command, not in a worker")
    ap.add_argument("--full-filter-trace", action="store_true", help="keep the layer's bulky diagnostics")
    ap.add_argument("--no-send", "--shadow", dest="no_send", action="store_true",
                    help="compute and log, but send no $CMD (--shadow: the July bridge's name)")
    ap.add_argument("--rudder-sign", type=float, default=pb.RUDDER_SIGN)
    ap.add_argument("--ego-jump-m", type=float, default=0.0,
                    help="take position steps above this size (m) out of the speed estimate; 0: only count them "
                         "(pose_jumps in summary.json)")
    ap.add_argument("--watchdog-s", type=float, default=1.5,
                    help="s without a decision, after the first one, before zero commands are sent for the rest "
                         "of the run; 0: off")
    ap.add_argument("--max-stale-frames", type=int, default=3,
                    help="decisions in a row without a fresh pose before zero commands are sent for the rest of "
                         "the run; 0: off")
    ap.add_argument("--no-pose-sync", action="store_true")
    ap.add_argument("--pose-wait-s", type=float, default=POSE_WAIT_S)
    ap.add_argument("--estop-stop-speed", type=float, default=0.05)
    ap.add_argument("--estop-min-hold-s", type=float, default=2.0)
    ap.add_argument("--estop-max-brake-s", type=float, default=8.0)
    ap.add_argument("--estop-auto-release-s", type=float, default=0.0)
    ap.add_argument("--headless", action="store_true", help="no window (bench only: no E key)")
    ap.add_argument("--record-video", dest="record_video", action="store_true", default=None,
                    help="record the operator panel to MP4 (the default whenever the window is open; "
                         "the July bridge's option name)")
    ap.add_argument("--no-record-video", dest="record_video", action="store_false",
                    help="do not record the operator panel")
    ap.add_argument("--out-video", default=None,
                    help="MP4 file for the panel video (default <out-dir>/<run-id>/display.mp4)")
    ap.add_argument("--video-fps", type=float, default=10.0, help="frames per second of the panel video")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many decisions (bench)")
    ap.add_argument("--idle-exit-s", type=float, default=0.0,
                    help="stop when no line has arrived for this long after the first line (bench)")
    return ap


def setup(args, *, make_shadow=None):
    """Everything but the socket and the window.  `make_shadow` replaces the shadow layer's process."""
    pb.RUDDER_SIGN = float(args.rudder_sign)
    table = pb.use_stopping_table()
    if not table["installed"]:
        print(f"[P3] WARNING: stopping-profile table not used ({table['reason']}); each new surge value "
              "costs ~0.5 s once.  Build it: python p3_bridge.py --build-stopping-table")
    run_id = args.run_id or time.strftime("p3-%Y%m%d-%H%M%S")
    run_dir = os.path.join(args.out_dir, run_id)
    os.makedirs(run_dir, exist_ok=False)
    built, seed, geometry = scenario_from_args(args)
    policy = pb.Policy(args.model_path)
    bridge = pb.Bridge(built, policy, seed=seed,
                       layer=pb.SafetyLayer("active") if args.safety == "active" else None)
    compact = not args.full_filter_trace
    shadow_path = os.path.join(run_dir, "shadow.jsonl")
    kind = "runner" if make_shadow else "inline" if args.shadow_inline else "worker"
    shadow = None
    if args.safety == "shadow":
        shadow = (InlineShadow(bridge, shadow_path, run_id, compact) if kind == "inline"
                  else (make_shadow or WorkerShadow)(built, seed, shadow_path, run_id, compact))
    transform = None
    if args.origin == "map":
        dx, dy = _xy(args.map_offset)
        transform = pb.PoseTransform(args.map_rotation, dx, dy)
    config = {"bridge": "udp_live_p3", "geometry_source": geometry, "seed": seed, "args": vars(args),
              "shadow": kind if shadow is not None else None, "start_xy": path_start(built),
              "wall_utc_at_start": time.time(), "perf_counter_at_start": time.perf_counter(),
              "git_head": pb.git_head(), "source_sha256": pb.source_hashes(),
              "pose_match_s": POSE_MATCH_S, "pose_map": args.pose_map, "rudder_sign": pb.RUDDER_SIGN, "compact": compact,
              "stopping_table": table}
    handler = FrameHandler(bridge=bridge, policy=policy, run_id=run_id, run_dir=run_dir,
                           start_xy=path_start(built), transform=transform, map_rotation=args.map_rotation,
                           lidar_index0_deg=args.lidar_index0_deg, latch=make_latch(args),
                           safety_mode=args.safety, compact=compact, config=config, shadow=shadow,
                           pose_point=args.pose_point, min_interval_s=args.min_decision_interval,
                           ego_window_s=args.ego_window_s, ego_jump_m=args.ego_jump_m, lidar_raw_beams=args.lidar_raw_beams,
                           pose_map=args.pose_map,
                           start_heading=path_heading(built) if args.anchor_heading else None,
                           stop_at_goal=args.stop_at_goal, max_stale_frames=args.max_stale_frames)
    return handler, run_dir, geometry


def finish(handler: FrameHandler, run_dir: str, *, args, geometry: str, stats: Dict, pose_sync) -> Dict:
    shadow = handler.shadow.close() if handler.shadow is not None else None
    layer = handler.bridge.layer
    summary = {"run_id": handler.run_id, "geometry": geometry, "safety": args.safety,
               "pose_map": args.pose_map, "anchor_rotation_deg": handler.anchor_rotation,
               "pose_jumps": handler.ego.jumps, "pose_jump_max_m": round(handler.ego.jump_max_m, 3),
               "goal_stop_at_decision": handler.goal_k, "auto_stop": handler.stopped, **stats,
               "decisions": handler.frames, "frames_skipped": handler.skipped, "errors": handler.errors,
               "line_kinds": dict(handler.line_kinds), "lines_not_decoded": handler.not_decoded,
               "decode_errors": handler.decode_errors,
               "pose_sync": {"released": pose_sync.released, "stale": pose_sync.stale,
                             "superseded": pose_sync.superseded},
               "shadow": shadow,
               "active_layer": None if layer is None else {"decisions": layer.decisions, "changes": layer.changes,
                                                           "first_change": layer.first_change,
                                                           "committed": layer.filter.estop_committed_decision},
               "operator_stops": [dataclasses.asdict(e) for e in handler.latch.events]}
    handler.close()
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(pb.jsonable(summary), fh, indent=1)
    return summary


EXIT_ZERO = "$CMD,0.00,0.00"
EXIT_ZERO_REPEATS = 3
EXIT_ZERO_GAP_S = 0.05


def send_zero_on_exit(sock, server, *, enabled: bool) -> int:
    """Rudder centred and zero propulsion, three times; returns how many went out."""
    if not enabled:
        return 0
    sent = 0
    with uninterrupted():                          # a second Ctrl+C does not skip the zeros
        for i in range(EXIT_ZERO_REPEATS):
            try:
                sock.sendto(EXIT_ZERO.encode(), server)
                sent += 1
            except OSError as exc:
                print(f"[UDP] zero command {i + 1} not sent: {exc}")
            if i < EXIT_ZERO_REPEATS - 1:
                time.sleep(EXIT_ZERO_GAP_S)
    print(f"[UDP] exit: {EXIT_ZERO} sent {sent} times to {server[0]}:{server[1]}")
    return sent


def main() -> int:
    stop_on_signals()
    ap = build_parser()
    args = ap.parse_args()
    if args.record_video and args.headless:
        ap.error("--record-video records the window, which --headless turns off")
    if args.anchor_heading and args.origin == "map":
        ap.error("--anchor-heading anchors at the path start: it needs --origin start")
    if args.record_video is None:                # the default: record whenever there is a window
        args.record_video = not args.headless
    if args.record_video and args.video_fps <= 0:
        ap.error("--video-fps must be positive")
    try:
        bind_udp(args.bind_ip, args.local_port).close()     # known before the long start-up, not after it
    except OSError as exc:
        raise SystemExit(f"[UDP] cannot listen on {args.bind_ip}:{args.local_port} ({exc}): "
                         "another program holds the port; close it or give --local-port")
    handler, run_dir, geometry = setup(args)
    print(f"[P3] run {handler.run_id}: {geometry}, safety={args.safety}, send={'no' if args.no_send else 'yes'}")
    if args.safety == "active":
        print("[P3] WARNING: E1 is in the command path; its stop commands full astern.")

    sock = bind_udp(args.bind_ip, args.local_port)
    server = (args.server_ip, args.server_port)
    sock.sendto(b"START\n", server)
    print(f"[UDP] START sent to {server[0]}:{server[1]}; listening on {args.bind_ip}:{args.local_port}")

    def send(message: str) -> bool:
        if args.no_send:
            return False
        try:
            sock.sendto(message.encode(), server)
        except OSError as exc:                      # a network drop must not end the bridge
            stats["send_errors"] += 1
            if stats["send_errors"] == 1:
                print(f"[UDP] a command could not be sent ({exc}); still trying")
            return False
        watchdog.sent(time.perf_counter())
        return True

    decoder = BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map=args.pose_map)
    pose_sync = PoseSync(decoder, enabled=not args.no_pose_sync, wait_s=args.pose_wait_s)
    display = None if args.headless else Display(f"Paper 3 bridge [{handler.run_id}] safety={args.safety}")
    stats = {"lines": 0, "backlog_frames": 0, "backlog_max": 0, "send_errors": 0}
    watchdog = Watchdog(handler, args.watchdog_s)
    if display is not None and args.record_video:
        out_video = args.out_video or os.path.join(run_dir, "display.mp4")
        try:
            display.recorder = VideoRecorder(out_video, args.video_fps, display.screen.get_size())
            print(f"[VIDEO] recording the panel to {os.path.abspath(out_video)} at {args.video_fps:g} fps")
        except Exception as exc:                 # the run goes on without a video
            stats["video"] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[VIDEO] not recording: {type(exc).__name__}: {exc}")
    last_line: Optional[float] = None
    running = True
    try:
        while running:
            if display is not None:
                for ev in display.events():
                    if ev == "quit":
                        running = False
                    elif ev == "stop":
                        handler.request = "manual (E key)"
                        print("[E-STOP] requested: full astern at the next frame")
                    elif ev == "release":
                        handler.release = True
            # Drain every waiting datagram, then act on every frame released, in order: a
            # backlog (the first decision loads the map) is caught up, never dropped, because
            # the tracker and the observation assume each decision interval's scan.
            released_frames = []
            sock.settimeout(0.02)
            while True:
                try:
                    msg, _ = sock.recvfrom(65535)
                except (socket.timeout, BlockingIOError):
                    break
                except ConnectionResetError:          # Windows: an earlier datagram found no listener
                    continue
                now = time.perf_counter()
                line = msg.decode("utf-8", errors="replace").rstrip("\r\n")
                stats["lines"] += 1
                last_line = now
                released = handler.take(line, now, pose_sync)
                if released is not None:
                    released_frames.append((released, now, pose_sync.last_fresh, pose_sync.last_pose_age_s,
                                            pose_sync.last_wait_s))
                sock.settimeout(0.0)
            if len(released_frames) > 1:
                stats["backlog_frames"] += len(released_frames) - 1
                stats["backlog_max"] = max(stats["backlog_max"], len(released_frames))
            for frame, t_release, fresh, age, wait in released_frames:
                if handler.handle(frame, fresh=fresh, pose_age_s=age, pose_wait_s=wait, t_release=t_release,
                                  send=send) is not None:
                    watchdog.decided(time.perf_counter())
            watchdog.check(time.perf_counter(), send)
            if handler.shadow is not None:
                handler.shadow.poll()
            if display is not None:
                banner = panel_banner(handler, None if last_line is None else time.perf_counter() - last_line)
                display.draw(status_lines(handler, run_id=handler.run_id, geometry=geometry, safety=args.safety,
                                          send=not args.no_send, stats=stats, pose_sync=pose_sync),
                             handler.bridge.env if handler.frames else None, handler.trail, banner)
            if args.max_frames and handler.frames >= args.max_frames:
                running = False
            if args.idle_exit_s and last_line is not None and time.perf_counter() - last_line > args.idle_exit_s:
                running = False
    except KeyboardInterrupt:
        pass
    finally:
        # Leave the vessel on rudder 0 and zero propulsion, not on the last command: the vessel
        # holds a command until the next one arrives (as far as known before the lab test C3).
        stats["exit_zero_sent"] = send_zero_on_exit(sock, server, enabled=not args.no_send)
        sock.close()
        if display is not None and display.recorder is not None:
            stats["video"] = display.recorder.close()
            display.recorder = None
            print(f"[VIDEO] saved {stats['video']['path']}: {stats['video']['frames']} frames "
                  f"({stats['video']['video_s']} s at {stats['video']['fps']:g} fps), "
                  f"{stats['video']['dropped']} dropped")
        summary = finish(handler, run_dir, args=args, geometry=geometry, stats=stats, pose_sync=pose_sync)
        if display is not None:
            display.close()
        print(f"[P3] {summary['decisions']} decisions logged to {run_dir}; shadow: {summary['shadow']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
