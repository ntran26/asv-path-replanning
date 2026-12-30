"""
Live UDP bridge for Paper 3: the deployed SAC policy (baseline-v3) on the Bluefin vessel, with
the E1 safety layer in shadow, in control or off, run by run (FIELD_TRIALS_PLAN.md sections 3 and 5).

Shadow session against the fake vessel (bench):
  python fake_vessel_replay.py --log 2026-07-03/1.log --port 15050
  python udp_live_p3.py --server-port 15050 --local-port 15000 --test-case 1 --run-id bench-0703-1 --no-send

Live (field trials): the settings are in CONFIG, below the imports, and only the case is named:
  python udp_live_p3.py hard_3

The run listens to its own relay (or the vessel) only, whatever else still streams to its port; the
relay names its pose topic, and a run whose --pose-source does not match it is refused.

Geometry (one of): a field case by name (easy_1 ... hard_5), --case <test set v4 ID> (a simulated twin's map and path), --layout L1|L2|L3
(Paper 2's basin layouts), --start x,y --goal x,y (a basin leg), --test-case N (the July
bridge's `test_run.TestCase`, read from ../STATIC/, for replaying the July logs).

Pose layout (--pose-map): a pose line [ts]A,B,C is read as x = -B, y = A, heading = -C, the
vessel's output since November 2026 and the relay's default (`nov2026`, the default here), or as
x = B, y = -A, heading = -C for the July and February 2026 logs (`july`).  The LiDAR order is the
same in both.

The start (2026-12-27).  The program connects and warms up, sends zero commands only, and shows its
checks on the panel.  SPACE then starts the policy: the frame is anchored at that moment's pose, and
the first decision is the next LiDAR frame.  SPACE again pauses (zero commands; not a brake, the
vessel coasts) and once more continues; a paused run does not count for the policy's results.  A
bench run without a window or a key: --start-now.

Per LiDAR frame (2 Hz):
- the frame is paired with its own pose line (`p3_link.PoseSync`) and mapped into the
  simulator's frame (`p3_bridge.frame_to_sensor`); the first pose is anchored at the path
  start, as the July bridge did, unless --origin map;
- with --target-hull, the pillars of the target and of the static obstacles are found in the scan, and the target's
  hull and the obstacles' squares drawn around them (`target_hull.py`); the log keeps the measured scan, and the drawn beams beside it.
  The scans between two decisions (a relay with --all-scans) help to find the pillars and do nothing else;
- with --correct-heading, the heading's drift is first taken out by the pool walls in the measured scan (`pool_walls.WallCorrection`);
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

Stops on the water: the radio-control override first, in every session.  The E key is a back-up, used
only once a crash stop has worked: it latches full astern (S2 = -100) until the measured surge reads
stopped, then zero propulsion; R hands control back after the minimum hold.  The latch is `static_dynamic_obstacles/src/emergency_stop.py`, through the July bridge's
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

--safety chooses, run by run, what the safety layer does: shadow (default) only records what it
would do; active lets it change or stop the policy's commands (its stop is full astern, for good);
off leaves it out.  An active decision can take longer than the 0.5 s interval (about 4 % of them
on the Ubuntu laptop, at most 1.2 s): that command goes out late, and the keys and the window wait
for it.  A SPACE or Esc pressed meanwhile is read before the command goes, and zeros go instead.
The layer may brake after the goal stop, but not with the pose or the telemetry lost.  Its braking
ends in zero commands once the vessel has stopped, or after --estop-max-brake-s (8 s).
"""

from __future__ import annotations

import p3_bridge as pb  # first: puts the simulator's modules ahead of this directory's

import argparse
import collections
import contextlib
import dataclasses
import datetime
import io
import json
import math
import multiprocessing as mp
import os
import queue
import re
import shutil
import socket
import sys
import textwrap
import threading
import time
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import pygame

import constants as cfg
import emergency_stop as estop_mod
import field_test_cases as ftc
import log_parser
import pool_walls
import scenario as scn
import setups
import tracking
from field_common import BETWEEN_LINE, RELAY_PORTS, SECOND_POSE_LINE, Server, bind_udp, options_given, stop_on_signals, uninterrupted
from log_parser import BluefinStreamDecoder
from p3_link import POSE_MATCH_S, POSE_WAIT_S, PoseSync, apply_emergency_stop
from target_hull import TargetHull, shapes


# CONFIG: the choices of a run started by hand.  An option in the command replaces them for that run only:
#   python udp_live_p3.py                             the case below
#   python udp_live_p3.py hard_3                      another case
#   python udp_live_p3.py hard_3 --correct-heading    one choice changed; --no-correct-heading: off
# Bench runs (--start-now), the tests and the replays do not read CONFIG.

# What to run
CASE = "easy_1"             # "easy_1" to "easy_5" (open pool), "medium_1" to "medium_5" (layout L1),
                            # "hard_1" to "hard_3" (L3), "hard_4", "hard_5" (L2); in each group the target is
                            # 1 head-on, 2 from starboard, 3 from port, 4 overtaken, 5 overtaking
                            # without a target, in the command: --start 5,2 --goal 5,22, or --layout L1

# Position and heading
POSE_SOURCE = "odom"        # x and y from: "odom" (smooth, drifts slowly), "map" (tied to the pool, jumps)
HEADING = "received"        # "received" (the odometry, reset with the bow up the pool), "walls" (the pool walls at SPACE)
CORRECT_HEADING = False     # True: follow the heading along the pool walls during the run; False

# Commands
SAFETY = "shadow"           # safety layer: "shadow" (records only), "off",
                            # "active" (in control; only after a crash stop has worked on the water)
SEND = True                 # True: the policy drives after SPACE; False: decide and record only
STOP_AT_GOAL = True         # True: zero commands at the goal or past the end of the path; False

# Target and obstacles, drawn into the scan around their pillars (relay with all scans)
TARGET_HULL = True          # True: hull and squares drawn; False: the policy sees the thin pillars only
PILLAR_SIDE = 0.4           # m, the target's pillar as measured
STATIC_PILLAR_SIDE = 0.4    # m, the obstacles' pillars as measured
SQUARE_SIDE = 1.0           # m, the squares drawn around the obstacles' pillars; 0: none

# Output
RECORD_VIDEO = True         # True: display.mp4 of the window; False
OUT_DIR = "p3_runs"         # a folder, counted from the folder of this script, e.g. "trials_2027-01-15/runs"
RUN_PREFIX = ""             # in front of the run's name: "T1-" gives T1-easy_1-r1, T1-easy_1-r2, ...

# Rarely changed.  NOT ON THE WATER WITHOUT A CHECK: RUDDER_SIGN, LOCAL_PORT, POSE_MAP
RUDDER_SIGN = -1            # -1 (confirmed on the vessel), 1
LOCAL_PORT = 5003           # this program's port; the loggers have 5001 and 5002
POSE_MAP = "nov2026"        # pose lines: "nov2026" (vessel and relays since November 2026), "july" (older logs)
WATCHDOG_S = 1.5            # s without a decision before zero commands for the rest of the run; 0: off
MAX_STALE_FRAMES = 3        # decisions without a new pose before the same; 0: off
HULL_HOLD_S = 2.0           # s, the hull is drawn on after its pillar was last seen
ESTOP_MAX_BRAKE_S = 8.0     # s, full astern at most (E key and safety layer)


# The July 2026 bridge's test cases (`test_run.TestCase`), read from the July folder when a July
# log is replayed with --test-case.  Nothing else of the July experiment is used.
JULY_DIR = os.path.normpath(os.path.join(pb.HERE, "..", "STATIC"))

LINE_KINDS = (("rc", BluefinStreamDecoder._re_rc), ("hdg", BluefinStreamDecoder._re_hdg),
              ("pose", BluefinStreamDecoder._re_pose), ("lidar", BluefinStreamDecoder._re_lidar),
              ("second pose", SECOND_POSE_LINE))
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
        setup = setups.load(args.scenario)
        if setup["set"] == "field":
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
        from test_run import TestCase  # inside: ../STATIC/ also has a log_parser and is on the path here only.  pyright: ignore[reportMissingImports]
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
        self.mismatches = self.waiting = 0          # waiting: decisions the layer has not looked at yet
        try:
            ready = self.outbox.get(timeout=timeout_s)
        except queue.Empty:
            raise SystemExit("the shadow worker did not start")
        if ready.get("type") != "ready":
            raise SystemExit(f"unexpected message from the shadow worker: {ready}")

    def __call__(self, decision: pb.Decision) -> None:
        self.inbox.put(pb.shadow_item(decision))
        self.waiting += 1

    def _take(self, msg: Dict) -> None:
        if msg.get("type") == "shadow":
            self.last = msg
            self.waiting -= 1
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
        self.poll()
        if self.waiting:
            print(f"[P3] the run has ended; the shadow layer still has {self.waiting} decisions to look at, then the program closes", flush=True)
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


class MapPosition:
    """--pose-source map: x and y from /map_odom, the heading from /odometry/filtered (2026-12-27).

    The two frames are turned against each other, so each step of the map position is turned by the
    odometry's heading minus the map's; otherwise the vessel would seem to move sideways.  That angle
    follows the two headings until the start, and `fix` keeps it from then on: a map jump moves x and y
    only.  A map pose without an odometry pose stamped within `MATCH_S` is not used, so the pose goes stale.

    A reset of the odometry also sends /map_odom to zero, and SLAM puts it back within 8 s (lab session of
    2026-12-03).  A start in that time would keep a wrong angle, so the two topics have to agree for
    `STEADY_S` before it: long enough that a map at rest on zero cannot pass.
    """

    MATCH_S = 0.05
    STEADY_S = 10.0
    STEADY_DEG, STEADY_M = 2.0, 0.3     # most the headings and the positions may move against each other meanwhile

    def __init__(self) -> None:
        self.odom: Optional[Tuple[float, ...]] = None       # (time, A, B, C) of the last odometry pose
        self.seen: Deque = collections.deque()              # before the start: (time, turn, map minus odometry position)
        self.last: Optional[Tuple[float, float]] = None     # the last map position used
        self.x = self.y = 0.0                               # the same, its steps turned
        self.turn_deg = 0.0                                 # counter-clockwise, as in the pose lines
        self.fixed = False
        self.problem = "no pose from /map_odom yet"

    def fix(self) -> None:
        self.fixed = True

    def line(self, line: str) -> str:
        """The line for the decoder: a pose line rewritten, or empty where it cannot be used."""
        m = SECOND_POSE_LINE.match(line.strip())
        if m:
            if m.group("name") == "ODOM":
                self.odom = (log_parser._ts_to_seconds(m.group("ts")), *(float(v) for v in m.group("a", "b", "c")))
            return ""
        m = BluefinStreamDecoder._re_pose.match(line.strip())
        if m is None:
            return line
        t = log_parser._ts_to_seconds(m.group("ts"))
        lag = None if self.odom is None else abs(t - self.odom[0])
        if lag is None or lag > self.MATCH_S:
            self.problem = ("/map_odom without a heading from /odometry/filtered" if lag is None else
                            f"the heading from /odometry/filtered is {lag:.2f} s away from the /map_odom pose (limit {self.MATCH_S:g} s)")
            return ""
        self.problem = ""
        a, b, c = (float(m.group(q)) for q in ("y", "x", "yaw"))
        if not self.fixed:
            self.turn_deg = pool_walls.wrap(self.odom[3] - c)
        da, db = (0.0, 0.0) if self.last is None else (a - self.last[0], b - self.last[1])
        cos, sin = math.cos(math.radians(self.turn_deg)), math.sin(math.radians(self.turn_deg))
        self.x, self.y, self.last = self.x + cos * da - sin * db, self.y + sin * da + cos * db, (a, b)
        if not self.fixed and (not self.seen or not 0.0 <= t - self.seen[-1][0] < 0.1):
            self.seen.append((t, self.turn_deg, self.x - self.odom[1], self.y - self.odom[2]))
            while not 0.0 <= t - self.seen[0][0] <= self.STEADY_S + 0.5:
                self.seen.popleft()
        return f"[{m.group('ts')}]{self.x:+.6f},{self.y:+.6f},{self.odom[3]:+.6f}"

    def unsteady(self) -> str:
        """Why the angle between the topics cannot be taken yet, in words; empty when it can, and after the start."""
        if self.fixed:
            return ""
        watched = self.seen[-1][0] - self.seen[0][0] if self.seen else 0.0
        turns = [pool_walls.wrap(s[1] - self.seen[-1][1]) for s in self.seen] or [0.0]
        turn = max(turns) - min(turns)
        moved = max((math.hypot(s[2] - self.seen[-1][2], s[3] - self.seen[-1][3]) for s in self.seen), default=0.0)
        if turn > self.STEADY_DEG or moved > self.STEADY_M:
            return (f"/map_odom has not settled: against the odometry it moved {moved:.1f} m and turned {turn:.0f} deg in the last "
                    f"{self.STEADY_S:g} s (limits {self.STEADY_M:g} m, {self.STEADY_DEG:g} deg); after an odometry reset wait about 10 s")
        if watched < self.STEADY_S - 0.5:
            return f"/map_odom and the odometry watched for {watched:.0f} of {self.STEADY_S:g} s, to see that they are steady"
        return ""


class FrameHandler:
    """Per-frame processing shared by the live loop and the bench replay (`p3_shadow_replay.py`)."""

    def __init__(self, *, bridge: pb.Bridge, policy: pb.Policy, run_id: str, run_dir: str, start_xy,
                 transform: Optional[pb.PoseTransform], map_rotation: float, lidar_index0_deg: float,
                 latch: estop_mod.EmergencyStop, safety_mode: str, compact: bool, config: Dict,
                 shadow=None, pose_point: str = "origin", min_interval_s: float = 0.4,
                 ego_window_s: float = cfg.UPDATE_RATE, ego_jump_m: float = 0.0, lidar_raw_beams: int = LIDAR_RAW_BEAMS,
                 pose_map: str = "nov2026", walls: Optional[pool_walls.WallHeading] = None,
                 heading: str = "received", map_position: Optional[MapPosition] = None,
                 stop_at_goal: bool = False, max_stale_frames: int = 0,
                 target_hull: Optional[TargetHull] = None, correct_heading: bool = False) -> None:
        self.bridge, self.policy, self.run_id = bridge, policy, run_id
        self.start_xy, self.transform, self.map_rotation = start_xy, transform, map_rotation
        self.walls, self.heading = walls, heading   # the pool walls in the scans: a check of the received heading, or its source
        self.map_position = map_position            # --pose-source map: joins the two pose topics
        self.target_hull = target_hull              # --target-hull: draws the target's hull into the scan
        self.between: Deque = collections.deque(maxlen=600)     # frames of the scans between two decisions, for the hull only
        self.between_s: List[float] = []            # what they took since the last decision
        self.anchor_rotation: Optional[float] = None
        self.correct_heading = correct_heading      # --correct-heading: the rotation of the start is followed along the walls
        self.correction: Optional[pool_walls.WallCorrection] = None     # from the start on
        self.settings: List[str] = []               # the settings in words, on the panel until the start
        self.warning = ""                           # stays on the panel for the whole run
        self.stop_at_goal = stop_at_goal            # --stop-at-goal: zero commands once the goal is reached
        self.goal_k: Optional[int] = None
        self.max_stale_frames = int(max_stale_frames)   # 0: off
        self.stale_run = 0                          # decisions in a row without a fresh pose
        self.stopped: Optional[Dict] = None         # the first automatic stop: zero commands from then on
        self.layer_stopped = False                  # a safety layer in control has stopped the vessel for good
        self.stamps_are_local = False               # the frames carry this computer's own clock (a relay's arrival time)
        self.poll_keys: Optional[Callable[[], None]] = None     # the window's keys, read again before a command goes
        self.map_env = None                         # the map alone, for the panel before the start
        self.start_press: Optional[Dict] = None     # when and where SPACE started the policy
        self.paused = self.ending = False           # SPACE: zero commands until the next one; Esc: until the end
        self.pauses: List[Dict] = []
        self.brake_since: Optional[float] = None    # the layer's braking: when it began,
        self.brake_over = False                     # and that it has reached its end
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

    def anchor(self, x: float, y: float, yaw_deg: float) -> None:
        """--origin start: this telemetry pose becomes the path's start.  The path is never turned to the vessel:
        the heading is the received one, or the one measured on the pool walls (--heading)."""
        rotation = self.map_rotation
        if self.heading == "walls":
            rotation = self.walls.rotation()
            if rotation is None:
                raise ValueError("--heading walls: no pool wall in the scan")
        off = pool_walls.wrap(yaw_deg + rotation - path_heading(self.bridge.built))
        print(f"[P3] heading {'from the pool walls' if self.heading == 'walls' else 'as received'}: {off:+.1f} deg off the path, {points(off)}; "
              f"received {yaw_deg:.1f} deg, rotation {rotation:+.1f} deg"
              + (f"; {walls_say(self.walls)}" if self.walls else ""))
        if self.map_position is not None:
            self.map_position.fix()
            print(f"[P3] x and y from /map_odom, turned by {-self.map_position.turn_deg:+.1f} deg to the odometry's heading, fixed for the run")
        self.anchor_rotation = rotation
        self.transform = pb.PoseTransform.anchored((x, y), self.start_xy, rotation)
        if self.correct_heading:
            self.correction = pool_walls.WallCorrection(rotation, self.lidar_index0_deg, [s[1] for s in self.walls.scans])

    def _follow_walls(self, frame, fresh: bool) -> None:
        """--correct-heading, once per decision.  The odometry's x and y are steps along its own heading, so they turn with
        it, about the vessel's present place: it does not jump.  The steps of /map_odom do not follow the odometry's
        heading: they keep the rotation of the start, and `_sensor` turns the heading alone."""
        self.correction.add(frame.lidar_m, frame.yaw_deg, fresh)
        if self.map_position is None:
            self.transform = self.transform.turned((frame.x_m, frame.y_m), self.correction.rotation)

    def _sensor(self, frame, **about):
        """The frame on the map."""
        if self.correction is not None and self.correction.rotation != self.transform.rotation_deg:
            turn = self.correction.rotation - self.transform.rotation_deg       # surge and sway anew, along the corrected heading
            cos, sin, u, port = math.cos(math.radians(turn)), math.sin(math.radians(turn)), frame.u_body_mps, frame.v_body_mps
            frame = dataclasses.replace(frame, yaw_deg=frame.yaw_deg + turn, u_body_mps=u * cos - port * sin, v_body_mps=port * cos + u * sin)
        return pb.frame_to_sensor(frame, self.transform, lidar_index0_deg=self.lidar_index0_deg, pose_point=self.pose_point, **about)

    def correction_deg(self) -> float:
        """What --correct-heading adds to the received heading now, deg clockwise (--map-rotation is not part of it)."""
        return pool_walls.wrap(self.correction.rotation - self.map_rotation)

    def note_event(self, kind: str, **details) -> None:
        """A key press that changed the run: in `decisions.jsonl` and in `telemetry.log`."""
        k = None if self.last is None else self.last.k
        text = json.dumps(pb.jsonable({"type": kind, "run_id": self.run_id, "after_decision": k, **details}))
        self.decisions.write(text + "\n")
        self.raw.write(f"#P3{kind.upper()},{text}\n")

    def _issue(self, command: pb.Command) -> pb.Command:
        """The command that goes out: the pause and the end of the layer's braking replace it by zeros."""
        if self.poll_keys is not None:
            self.poll_keys()
        if command.source == "operator":
            return command
        if command.source != "layer brake" or self.paused:      # a pause does not use up its time
            self.brake_since, self.brake_over = None, False
        elif not self.brake_over:
            self.brake_since = self.t_prev if self.brake_since is None else self.brake_since
            surge, braked = self.bridge.env._observed_surge, self.t_prev - self.brake_since
            if surge <= self.latch.stop_speed or braked >= self.latch.max_brake_s:
                self.brake_over = True
                print(f"[P3] the layer's braking ends after {braked:.1f} s at {surge:+.2f} m/s: zero commands")
        if self.paused or self.ending:
            return zero_command("paused" if self.paused else "ending")
        return zero_command("layer brake over") if self.brake_over else command

    def _layer_may_brake(self, command: pb.Command) -> bool:
        """After the goal or the path's end, but never on a pose that is no longer measured."""
        pose_lost = self.max_stale_frames and self.stale_run >= self.max_stale_frames
        return command.source == "layer brake" and self.stopped["kind"] in ("goal", "path end") and not pose_lost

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
        between = BETWEEN_LINE.match(line.strip())
        if between is not None:                     # a scan between two decisions: the lines below never see it
            self.raw.write(line + "\n")
            self.line_kinds["scan between"] += 1
            if self.target_hull is not None:
                self._keep_between(between["stamp"] + between["body"], pose_sync)
            return None
        if self.note_line(line, now) is not None:
            line = ""
        elif self.map_position is not None:
            line = self.map_position.line(line)
        self.ego.feed(line)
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

    def _keep_between(self, line: str, pose_sync) -> None:
        """A scan between two decisions, with the last pose if that is as near as a decision's must be; dropped otherwise."""
        decoder = pose_sync.decoder
        try:
            if decoder._last_pose is None or not_decodable(line, self.lidar_raw_beams):
                return
            frame = decoder.feed(line)              # a LiDAR line changes nothing in the decoder
            if abs(frame.t_sec - decoder._last_pose_t) <= pose_sync.match_s:
                self.between.append(frame)
        except Exception as exc:
            self._notice(f"scan between, {type(exc).__name__}", line)

    def look_between(self, before: float = math.inf) -> None:
        """The scans between two decisions, up to this time, to the hull and the squares.  Those from before the first
        decision are left out, as that decision starts the run."""
        while self.between and self.between[0].t_sec < before:
            frame, start = self.between.popleft(), time.perf_counter()
            if self.t_prev is None or frame.t_sec <= self.t_prev:
                continue
            try:
                self.target_hull.look(self._sensor(frame))
            except Exception as exc:                # one scan less; the decisions go on
                self._notice(f"scan between, {type(exc).__name__}: {exc}", frame.ts_str)
            self.between_s.append(time.perf_counter() - start)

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
        if self.transform is None:                  # no start key: the first pose received
            if self.walls is not None:
                self.walls.add(t_release, frame.lidar_m, frame.yaw_deg)
            self.anchor(frame.x_m, frame.y_m, frame.yaw_deg)
        if self.target_hull is not None:
            self.look_between(frame.t_sec)          # placed with the heading correction of the decision before them
        if self.correction is not None:
            self._follow_walls(frame, fresh)
        sensor = self._sensor(frame, pose_stale=not fresh, missed_cycles=pb.missed_cycles(frame.t_sec, self.t_prev))
        if self.target_hull is not None:
            t_draw = time.perf_counter()
            sensor = self.target_hull.draw(sensor)
            self.target_hull.report["seconds"] = time.perf_counter() - t_draw
            if self.between_s:
                self.target_hull.report["seconds_between"], self.between_s = self.between_s, []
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

        decision = self.bridge.decide(sensor, override_s2=override, adjust=self._issue)
        c = decision.command
        self.stale_run = 0 if fresh else self.stale_run + 1
        if self.stop_at_goal and self.stopped is None:
            if goal_reached(self.bridge.env):       # the simulator's goal test, on this frame's pose
                self.goal_k = decision.k
                self.stop("goal", f"goal reached at decision {decision.k}")
            elif past_path_end(self.bridge.env):
                self.stop("path end", "past the end of the path, goal missed")
        if self.max_stale_frames and self.stale_run >= self.max_stale_frames:
            self.stop("pose lost", f"no fresh pose for {self.stale_run} decisions"
                      + (f" ({self.map_position.problem})" if self.map_position is not None and self.map_position.problem else ""))
        # The operator's latch comes before an automatic stop (its astern would be lost otherwise),
        # and so does the braking of a safety layer in control.
        message = c.message()
        if self.stopped is not None and (self.lost or not (self.latch.active or self._layer_may_brake(c))):
            message = EXIT_ZERO
        self.last_message = message
        sent = send(message)
        t_sent = time.perf_counter()
        since_stamp = seconds_since(frame.ts_str) if self.stamps_are_local else None
        if decision.safety is not None and decision.safety.committed is not None and not self.layer_stopped:
            self.layer_stopped = True
            print(f"\a[P3] *** SAFETY LAYER STOP at decision {decision.k}: the layer holds the vessel for the rest of "
                  "the run; take over by radio control, then Esc ***")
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
        if self.target_hull is not None:
            record["target_hull"] = self.target_hull.report
        if self.correction is not None:
            record["heading_correction"] = {"deg": self.correction_deg(), "since_start_deg": self.correction.rotation - self.correction.start,
                                            "reading_deg": self.correction.readings[-1], "problem": self.correction.problem}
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
        record["paused"] = self.paused
        record["clock"] = {"t_wall_released": t_release, "t_wall_sent": t_sent}
        record["seconds"].update(release_to_sent=t_sent - t_release,
                                 lidar_line_to_sent=(t_sent - t_release) + float(pose_wait_s),
                                 shadow_handoff=t_shadow - t_sent)
        if since_stamp is not None:                 # from the scan's arrival at the relay, waiting time included
            record["seconds"]["stamp_to_sent"] = since_stamp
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
        import cv2                      # inside: optional, only a recorded window needs it
        self.cv2 = cv2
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
        except queue.Full:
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
                out.append({self.pg.K_ESCAPE: "quit", self.pg.K_e: "stop", self.pg.K_r: "release",
                            self.pg.K_SPACE: "space"}.get(event.key, ""))
        return out

    def draw(self, lines: List[str], env, trail, banner, waiting: bool = False, preview=None, drawn=()) -> None:
        """`waiting`: before the start `env` is the map only, and `preview` the vessel and its scan, if known.
        `drawn`: the hull and the squares as drawn into the scan (`target_hull.shapes`)."""
        pg, screen = self.pg, self.screen
        screen.fill((20, 20, 25))
        y = 10
        if banner is not None:
            for text in banner[0].split("\n"):
                screen.blit(self.big.render(text, True, banner[1]), (10, y))
                y += 46
            pg.draw.rect(screen, banner[1], screen.get_rect(), 8)
        for s in (part for line in lines for part in textwrap.wrap(line, 88, subsequent_indent="       ", drop_whitespace=False)):
            screen.blit(self.font.render(s, True, (235, 235, 245)), (10, y))
            y += 21
        if not pg.key.get_focused():                # the keys reach the window in front only
            screen.blit(self.font.render("KEYS OFF: click this window for SPACE, Esc, E and R", True, (255, 200, 60)), (10, y))
        if env is not None:
            rect = pg.Rect(840, 0, 440, 720)
            scale = min(rect.width / (cfg.MAP_WIDTH + 1.0), rect.height / (cfg.MAP_HEIGHT + 1.0))

            left = rect.x + 0.5 * (rect.width - cfg.MAP_WIDTH * scale)      # room for the pool's walls, outside the map

            def w2s(p):
                return (int(left + float(p[0]) * scale), int(rect.bottom - (float(p[1]) + 0.5) * scale))

            pg.draw.polygon(screen, (160, 80, 80), [w2s(p) for p in env.boundary_polygon], 2)
            for poly in env.obstacles:
                pg.draw.polygon(screen, (200, 60, 60), [w2s(p) for p in poly], 0)
            pg.draw.lines(screen, (80, 220, 120), False, [w2s(p) for p in env.path.points], 2)
            if len(trail) > 1:
                pg.draw.lines(screen, (90, 160, 255), False, [w2s(p) for p in trail], 2)
            pose, ranges = (env.estimated_pose(), env.raw_ranges) if not waiting else (preview.pose, preview.ranges) if preview else (None, ())
        if env is not None and pose is not None:
            x, y_, h = pose
            ranges = np.asarray(ranges)
            mask = ranges < cfg.LIDAR_RANGE - 1e-5
            sx, sy = tracking.sensor_origin(x, y_, h)
            ang = np.radians(np.asarray(env.lidar.bearings)[mask] + h)
            for px, py in zip(sx + ranges[mask] * np.sin(ang), sy + ranges[mask] * np.cos(ang)):
                q = w2s((px, py))
                if rect.collidepoint(q):
                    screen.set_at(q, (230, 230, 120))
            for kind, corners in drawn:
                pg.draw.polygon(screen, (90, 220, 230) if kind == "hull" else (200, 120, 230), [w2s(p) for p in corners], 2)
            for t in [] if waiting else env.tracker.tracks:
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
    lines += [f"WARNING: {handler.warning}"] if handler.warning else []
    if d is None:
        k = handler.line_kinds
        return handler.settings + lines + [f"lines so far: pose {k['pose']}, LiDAR {k['lidar']}, other {k['other']}, "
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
    if handler.correction is not None:
        q = handler.correction
        lines.append(f"heading correction by the walls {handler.correction_deg():+.1f} deg, {q.rotation - q.start:+.1f} since the start"
                     + (f"; KEPT, {q.problem.upper()}" if q.problem else ""))
    if handler.target_hull is not None:
        lines += handler.target_hull.say()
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
                "telemetry lost": ("TELEMETRY LOST\nTAKE OVER BY RADIO", (255, 80, 80)),
                "layer": ("SAFETY LAYER STOP\nTAKE OVER BY RADIO, THEN ESC", (255, 80, 80))}


def seconds_since(stamp: str) -> float:
    """Seconds from a line's time stamp (HH:MM:SS.ffffff, this computer's clock) to now."""
    now = datetime.datetime.now()
    h, m, s = stamp.strip("[]").split(":")
    then = 3600 * int(h) + 60 * int(m) + float(s)
    return (3600 * now.hour + 60 * now.minute + now.second + 1e-6 * now.microsecond - then + 43200.0) % 86400.0 - 43200.0


def points(off_deg: float) -> str:
    """The vessel's angle against the path, in words for the operator."""
    if abs(off_deg) < 1.0:
        return "vessel points ALONG the path"
    side = "the OPPOSITE way to" if abs(off_deg) > 179.0 else f"{abs(off_deg):.0f} deg to {'STARBOARD' if off_deg > 0 else 'PORT'} of"
    return f"vessel points {side} the path"


HULL_SCANS = 5.0                    # fewer a second for --target-hull are a warning
WALLS_DEG = 3.0                     # a larger difference between the walls and the received heading is a warning


def distances(walls: pool_walls.WallHeading) -> str:
    return ", ".join(f"{name} {d:.1f} m" for name, d in walls.scans[-1][3].items())


def walls_say(walls: pool_walls.WallHeading) -> str:
    """The pool walls as a check of the received heading, in words for the operator."""
    off = walls.difference()
    if off is None:
        return f"walls not read: {walls.problem(choose=False)}"
    if abs(off) <= WALLS_DEG:
        return f"walls agree within {abs(off):.1f} deg; LiDAR to walls: {distances(walls)}"
    return (f"WARNING: walls and received heading differ by {abs(off):.0f} deg, the path would lie slanted by that angle: "
            "reset the odometry with the bow up the pool")


def zero_command(source: str) -> pb.Command:
    """Rudder centred, propulsion off, as a command the next observation carries."""
    # The rudder's sign keeps "-0.00" out of the message.
    return dataclasses.replace(pb.resolve_command(np.zeros(2), override_s2=0.0), rudder_pct=0.0 * pb.RUDDER_SIGN,
                               source=source)


def panel_banner(handler: FrameHandler, quiet_s: Optional[float]):
    """The banner to show: an automatic stop first (the operator has to act on it), then the latch."""
    if handler.stopped is not None:
        return STOP_BANNERS[handler.stopped["kind"]]
    if handler.latch.active:
        return "OPERATOR STOP ENGAGED", (255, 80, 80)
    if handler.layer_stopped:
        return STOP_BANNERS["layer"]
    if handler.paused:
        return "PAUSED, VESSEL COASTS\nNOT A BRAKE. SPACE CONTINUES", (255, 200, 60)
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


class StartKey:
    """SPACE in the window: start, pause, continue (FR-14, B-7; 2026-12-27).

    Until the start the bridge decides nothing and sends zero commands.  The first SPACE is taken
    only when the checks pass.  It anchors the frame at the pose of that moment, and the bridge, its
    tracker and its observation begin with the next LiDAR frame, as an episode does in simulation.
    A pause sends zeros at once; decisions go on and are logged, with the zero command as the
    executed one.  `waiting=False` (--start-now) starts with the first LiDAR frame.
    """

    GAP_S = 0.5                     # between two presses; a held key keeps renewing it and counts once
    ZERO_EVERY_S = 0.5
    LOOK_S = 3.0                    # the checks look at this much telemetry
    MARK_M = 0.2                    # placement at the start (FR-17)
    HEADING_DEG = 10.0              # how far off the path the policy may start, read before the first SPACE only

    def __init__(self, handler: FrameHandler, link: Server, pose_sync, watchdog: Watchdog, send, *,
                 pose_source: Optional[str] = None, sending: bool = True, waiting: bool = True) -> None:
        self.handler, self.link, self.pose_sync, self.watchdog, self.send = handler, link, pose_sync, watchdog, send
        self.pose_source, self.sending, self.waiting = pose_source, sending, waiting
        self.seen: Deque = collections.deque()      # (arrival, fresh pose, frame) of the last LOOK_S
        self.t_key = self.t_zero = self.t_from = None
        self.ready, self.note = False, ""

    def look(self, frame, fresh: bool, now: float) -> bool:
        """Every released frame, for the checks.  True if the bridge decides on it."""
        self.seen.append((now, bool(fresh), frame))
        while now - self.seen[0][0] > self.LOOK_S:
            self.seen.popleft()
        if self.waiting and self.handler.walls is not None:
            self.handler.walls.add(now, frame.lidar_m, frame.yaw_deg)
        return not self.waiting and (self.t_from is None or frame.t_sec > self.t_from)

    def streams(self, now: float) -> List[Tuple[Optional[bool], str]]:
        """What a start and a continue both need.  True: passed, False: not yet, None: for information."""
        relay, seen = self.link.relay, [s for s in self.seen if now - s[0] <= self.LOOK_S]
        if relay:
            link = (True, f"link: relay on {self.link.address[1]}, pose topic {relay.get('pose_topic')}, commands to "
                          f"{relay.get('vessel') or 'NOBODY'}")
        else:
            link = (self.link.heard and not self.pose_source, f"link: {self.link.address[0]}:{self.link.address[1]} "
                    + ("heard" if self.link.heard else "not heard") + (", no relay" if self.pose_source else ""))
        steady = len(seen) >= 5 and now - seen[-1][0] < 1.0
        rate = (len(seen) - 1) / (seen[-1][0] - seen[0][0]) if len(seen) > 1 and seen[-1][0] > seen[0][0] else 0.0
        beams = int(np.count_nonzero(np.asarray(seen[-1][2].lidar_m) < cfg.LIDAR_RANGE - 1e-5)) if seen else 0
        fresh = sum(s[1] for s in seen)
        joined = self.handler.map_position
        problem = (joined.problem or joined.unsteady()) if joined is not None else ""
        return [link, (steady and beams > 0, f"LiDAR: {rate:.1f} scans/s, {beams} beams with a return"),
                (False, f"pose: {problem}") if problem else
                (steady and seen[-1][1] and seen[-2][1], f"pose: fresh on {fresh} of the last {len(seen)} scans")]

    def limit(self, off_deg: float) -> str:
        return (f" (start limit {self.HEADING_DEG:g} deg)" if abs(off_deg) <= self.HEADING_DEG else
                f": turn the vessel to within {self.HEADING_DEG:g} deg to start")

    def mark(self) -> Tuple[bool, str]:
        """The vessel against its start mark, as far as telemetry can tell."""
        if not self.seen:
            return False, "start mark: no pose yet"
        h, frame = self.handler, self.seen[-1][2]
        path = path_heading(h.bridge.built)
        if h.heading == "walls":
            problem = h.walls.problem()
            if problem:
                return False, problem
            off = h.walls.scans[-1][2]
            return abs(off) <= self.HEADING_DEG, (
                f"{points(off)}, by the walls{self.limit(off)}; LiDAR to walls: {distances(h.walls)}"
                + (". Not so on the water? Then the pose frame is turned: --map-rotation" if abs(off) > 45.0 else ""))
        if h.transform is None:
            off, text = 0.0, f"by eye: {self.MARK_M:g} m"
            heading = frame.yaw_deg + h.map_rotation
        else:
            x, y, heading = h.transform.apply(frame.x_m, frame.y_m, frame.yaw_deg)
            off = math.hypot(x - h.start_xy[0], y - h.start_xy[1])
            text = f"{off:.2f} m off (limit {self.MARK_M:g})"
        turn = (heading - path + 180.0) % 360.0 - 180.0
        return off <= self.MARK_M and abs(turn) <= self.HEADING_DEG, (
            f"start mark: {text}, {points(turn)}, as received{self.limit(turn)}")

    def preview(self):
        """The last scan where the start would put it, for the panel; None without a scan, or a wall in it."""
        h = self.handler
        if not self.waiting or not self.seen:
            return None
        frame, transform = self.seen[-1][2], h.transform
        if transform is None:
            rotation = h.walls.scans[-1][1] if h.heading == "walls" else h.map_rotation
            if rotation is None:
                return None
            transform = pb.PoseTransform.anchored((frame.x_m, frame.y_m), h.start_xy, rotation)
        return pb.frame_to_sensor(frame, transform, lidar_index0_deg=h.lidar_index0_deg, pose_point=h.pose_point)

    def checks(self, now: float) -> List[Tuple[Optional[bool], str]]:
        h = self.handler
        walls = [(None, walls_say(h.walls))] if h.heading != "walls" and h.walls is not None and h.walls.scans else []
        return self.streams(now) + [self.mark(), *walls, *self.hull_say(), (None, f"safety layer: {self.handler.safety_mode}; commands: "
                                                  + ("sent" if self.sending else "NOT SENT (--no-send)"))]

    def hull_scans(self) -> Optional[float]:
        """Scans per second for --target-hull, over the last LOOK_S; None without it, or before the first scans."""
        if self.handler.target_hull is None or len(self.seen) < 2:
            return None
        t0, t1 = self.seen[0][2].t_sec, self.seen[-1][2].t_sec
        return (len(self.seen) - 1 + sum(t0 < f.t_sec < t1 for f in list(self.handler.between)[-60:])) / max(t1 - t0, 1e-3)

    def hull_say(self) -> List[Tuple[None, str]]:
        rate = self.hull_scans()
        if rate is None:
            return []
        return [(None, f"hull and squares from {rate:.0f} scans/s" if rate >= HULL_SCANS else
                 f"WARNING: hull and squares from {rate:.0f} scans/s only: start the relay with --all-scans")]

    def say(self, text: str) -> None:
        self.note = text
        print(f"[P3] {text}")

    def tick(self, now: float) -> None:
        """Once per loop pass: the zero commands before the start, and the word when it is ready."""
        if not self.waiting:
            return
        if self.t_zero is None or now - self.t_zero >= self.ZERO_EVERY_S:
            self.t_zero = now
            self.send(EXIT_ZERO)
        ready = all(ok is None or ok for ok, _ in self.checks(now))
        if ready != self.ready:
            self.ready = ready
            self.say("READY: SPACE starts the policy" if ready else "not ready any more")

    def press(self, now: float) -> None:
        last, self.t_key = self.t_key, now
        if last is not None and now - last < self.GAP_S:
            return
        h = self.handler
        if self.waiting:
            missing = [text for ok, text in self.checks(now) if ok is not None and not ok]
            if missing:
                self.say("SPACE refused, not ready: " + "; ".join(missing))
            else:
                self.start(now)
            return
        held = (f"the run has stopped ({h.stopped['kind']})" if h.stopped is not None else
                "the operator's stop is engaged" if h.latch.active else
                "the safety layer has stopped the vessel" if h.layer_stopped else "")
        if held:
            self.say(f"SPACE ignored: {held}")
        elif not h.paused:
            h.paused = True
            h.last_message = EXIT_ZERO
            self.send(EXIT_ZERO)                    # now, not at the next frame
            h.bridge.executed = zero_command("paused").executed.copy()
            h.pauses.append({"t_unix": time.time(), "t_perf": now, "seconds": None})
            h.note_event("pause", t_unix=h.pauses[-1]["t_unix"], t_perf=now)
            self.say("PAUSED: zero commands. Not a brake: the vessel coasts")
        else:
            missing = [text for ok, text in self.streams(now) if ok is not None and not ok]
            if missing:
                self.say("still paused, SPACE refused: " + "; ".join(missing))
                return
            h.paused = False
            h.pauses[-1]["seconds"] = now - h.pauses[-1]["t_perf"]
            h.note_event("continue", t_unix=time.time(), t_perf=now)
            self.say("CONTINUED: the policy commands again from the next LiDAR frame")

    def start(self, now: float) -> None:
        h, decoder = self.handler, self.pose_sync.decoder
        x, y, yaw = decoder._last_pose
        self.waiting, self.t_from = False, decoder._last_pose_t
        if h.transform is None:
            h.anchor(x, y, yaw)
        h.start_press = {"t_unix": time.time(), "t_perf": now, "t_frame": self.t_from, "telemetry_pose": [x, y, yaw]}
        if h.map_position is not None:
            h.start_press["map_turn_deg"] = -h.map_position.turn_deg
        if h.walls is not None:
            _, _, off, walls = h.walls.scans[-1]
            h.start_press["walls"] = {"heading_off_path_deg": off, "rotation_deg": h.walls.rotation(), "scatter_deg": h.walls.scatter(),
                                      "difference_deg": h.walls.difference(), "lidar_to_walls_m": walls}
        h.config["start_press"] = h.start_press
        h.raw.write("#P3START," + json.dumps(pb.jsonable(h.start_press)) + "\n")
        # The run's own counts begin here; everything received before is in telemetry.log.
        h.other_lines, h.other_dropped, h.ego.jumps, h.ego.jump_max_m = [], 0, 0, 0.0
        self.pose_sync.released = self.pose_sync.stale = self.pose_sync.superseded = 0
        self.watchdog.decided(now)
        self.say("STARTED: the policy decides from the next LiDAR frame")

    def lines(self, now: float) -> List[str]:
        out = []
        if self.waiting:
            out = [{True: "[ok] ", False: "[  ] ", None: "     "}[ok] + text for ok, text in self.checks(now)]
        return out + ([self.note] if self.note else [])

    def banner(self):
        if not self.waiting:
            return None
        off = self.handler.walls.difference() if self.handler.walls is not None else None
        if self.ready and self.handler.heading != "walls" and off is not None and abs(off) > WALLS_DEG:
            return f"READY, BUT PATH SLANTED {abs(off):.0f} deg\nRESET ODOMETRY, BOW UP POOL", (255, 200, 60)
        if self.ready and (self.hull_scans() or HULL_SCANS) < HULL_SCANS:
            return "READY, BUT FEW SCANS FOR THE HULL\nRELAY WITH --all-scans", (255, 200, 60)
        if self.ready:
            return "READY, ZERO COMMANDS\nPRESS SPACE TO START", (80, 230, 120)
        return "NOT READY, ZERO COMMANDS", (255, 200, 60)


def warm_up(handler: FrameHandler) -> None:
    """Three decisions of a bridge of its own on an empty scan, so that the first real one is not slow.
    Its environment then holds the map that the panel draws before the start."""
    layer = pb.SafetyLayer("active") if handler.bridge.layer is not None else None
    spare = pb.Bridge(handler.bridge.built, handler.policy, seed=handler.bridge.seed, layer=layer)
    pose = (*handler.start_xy, path_heading(handler.bridge.built))
    for k in range(3):
        spare.decide(pb.SensorFrame(t=k * cfg.UPDATE_RATE, ranges=np.full(cfg.LIDAR_BEAMS, float(cfg.LIDAR_RANGE)), pose=pose,
                                    ego=(0.0, 0.0, 0.0), pose_stale=False, missed_cycles=0))
    handler.map_env = spare.env


def build_parser() -> argparse.ArgumentParser:
    # Network options, their defaults and the shared flags keep the July bridge's (../STATIC/udp_live_rl.py)
    # names.  No abbreviations: a July option this bridge lacks must fail, not match a longer one.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--bind-ip", default="0.0.0.0")
    ap.add_argument("--local-port", type=int, default=5000)
    ap.add_argument("--server-ip", default=None, help="the vessel, or a relay (default 127.0.0.1)")
    ap.add_argument("--server-port", type=int, default=None, help="default 5050")
    ap.add_argument("--pose-source", choices=tuple(RELAY_PORTS), default=None,
                    help="read the relay of this pose source on this computer (map: port 5051, odom: 5052), in "
                         "place of --server-ip and --server-port; both relays run, so the next run can use the other. "
                         "It is the source of x and y; the heading comes from the odometry in both")
    ap.add_argument("--run-id", default=None, help="run identifier (default: the case and the next free number, e.g. "
                                                   "easy_1-r2, with RUN_PREFIX of CONFIG in front; --start-now: a time stamp)")
    ap.add_argument("--out-dir", default=os.path.join(pb.HERE, "p3_runs"))
    g = ap.add_argument_group("geometry")
    g.add_argument("case_name", nargs="?", default=None, metavar="CASE", help="the test case, e.g. hard_3: the same as --scenario hard_3")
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
                        "map (map pose source only): telemetry is in the map frame up to --map-rotation and --map-offset")
    g.add_argument("--map-rotation", type=float, default=0.0, help="deg, clockwise, telemetry -> map; with --heading walls the rough value, to tell the walls apart")
    g.add_argument("--stop-at-goal", action=argparse.BooleanOptionalAction, default=False,
                   help="once the simulator's goal test passes (within 0.5 m of the goal, or at its end of the path), "
                        "or the vessel passes the end of the path without it, send $CMD,0.00,0.00 for every "
                        "later decision (rudder centred, propulsion off)")
    g.add_argument("--heading", choices=("received", "walls"), default="received",
                   help="the vessel's heading in the pool, with --origin start. received: the pose topic's, as it is (plus "
                        "--map-rotation): its zero sets the path's direction, so the odometry is reset with the bow up the "
                        "pool; the pool walls in the scans check it. walls: measured against the pool walls in "
                        "the last scans before the start, the frame turned by its difference from the received heading; the "
                        "path is straight up the pool whichever way the vessel points, if the pose's zero points up the pool "
                        "within 35 deg, or --map-rotation says how it is turned (the fallback)")
    g.add_argument("--correct-heading", action=argparse.BooleanOptionalAction, default=False,
                   help="follow the heading along the pool walls during the run too, which takes the drift out; starts as "
                        "--heading walls does, whichever --heading is given; needs --origin start")
    g.add_argument("--target-hull", action=argparse.BooleanOptionalAction, default=False,
                   help="draw the target's hull (1.48 x 0.65 m) into the scan around the pillar it carries, and a square "
                        "around each static pillar found near a layout mark, before perception; needs a field case "
                        "(--scenario), whose start mark, heading and speed select the target.  Without it the policy sees "
                        "the pillars only")
    g.add_argument("--pillar-side", type=float, default=0.4, help="m; the side of the target's square pillar")
    g.add_argument("--static-pillar-side", type=float, default=0.4, help="m; the side of the static obstacles' pillars")
    g.add_argument("--square-side", type=float, default=1.0,
                   help="m; the side of the square drawn around a static pillar, whatever the pillar's; 0: no squares")
    g.add_argument("--hull-hold-s", type=float, default=2.0,
                   help="s; the hull is drawn on along the target's track for this long after the pillar was last seen")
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
    ap.add_argument("--send", dest="no_send", action="store_false", default=False, help="send the commands, although CONFIG says SEND = False")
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
    ap.add_argument("--headless", action="store_true", help="no window and no keys (bench only; needs --start-now)")
    ap.add_argument("--start-now", action="store_true",
                    help="bench only: the policy starts at the first LiDAR frame, without the checks and SPACE")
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


YES_NO = (True, False)
AT_LEAST_0, ABOVE_0 = "a number, 0 or more", "a number above 0"
GEOMETRY = ("scenario", "case", "layout", "test_case", "start", "goal")


def config_table() -> Dict[str, Tuple[str, object]]:
    """{name in CONFIG: (option, allowed values)}."""
    return {"CASE": ("scenario", tuple(ftc.TestCase().names())), "POSE_SOURCE": ("pose_source", tuple(RELAY_PORTS)),
            "HEADING": ("heading", ("received", "walls")), "CORRECT_HEADING": ("correct_heading", YES_NO),
            "SAFETY": ("safety", ("shadow", "active", "off")), "SEND": ("no_send", YES_NO), "TARGET_HULL": ("target_hull", YES_NO),
            "PILLAR_SIDE": ("pillar_side", ABOVE_0), "STATIC_PILLAR_SIDE": ("static_pillar_side", ABOVE_0),
            "SQUARE_SIDE": ("square_side", AT_LEAST_0), "STOP_AT_GOAL": ("stop_at_goal", YES_NO), "RECORD_VIDEO": ("record_video", YES_NO),
            "OUT_DIR": ("out_dir", "a folder name"), "RUN_PREFIX": ("", "text without / and \\"), "RUDDER_SIGN": ("rudder_sign", (-1, 1)),
            "LOCAL_PORT": ("local_port", "a whole number from 1 to 65535"), "POSE_MAP": ("pose_map", tuple(sorted(log_parser.POSE_MAPS))),
            "WATCHDOG_S": ("watchdog_s", AT_LEAST_0), "MAX_STALE_FRAMES": ("max_stale_frames", "a whole number, 0 or more"),
            "HULL_HOLD_S": ("hull_hold_s", AT_LEAST_0), "ESTOP_MAX_BRAKE_S": ("estop_max_brake_s", ABOVE_0)}


def read_config() -> Dict[str, object]:
    """CONFIG as {option: value}; a value that is not allowed ends the program in words."""
    def fits(value, allowed) -> bool:
        if isinstance(allowed, tuple):
            return type(value) in {type(v) for v in allowed} | ({float} if allowed == (-1, 1) else set()) and value in allowed
        if allowed == "a folder name" or allowed.startswith("text"):
            return isinstance(value, str) and (bool(value.strip()) if allowed == "a folder name" else not re.search(r"[/\\]", value))
        if type(value) not in ((int,) if "whole" in allowed else (int, float)) or not math.isfinite(value):
            return False
        return value > 0 if allowed == ABOVE_0 else 1 <= value <= 65535 if "65535" in allowed else value >= 0

    table = config_table()
    wrong = [f"  {name} = {globals()[name]!r}; allowed: " + (", ".join(map(str if allowed in (YES_NO, (-1, 1)) else repr, allowed))
                                                              if isinstance(allowed, tuple) else allowed)
             for name, (_, allowed) in table.items() if not fits(globals()[name], allowed)]
    if wrong:
        raise SystemExit("[P3] wrong value in CONFIG, at the top of udp_live_p3.py; nothing was started:\n" + "\n".join(wrong))
    values = {option: globals()[name] for name, (option, _) in table.items() if option}
    return dict(values, no_send=not SEND, record_video=None if RECORD_VIDEO else False, out_dir=os.path.join(pb.HERE, OUT_DIR))


def apply_config(args, given: set) -> None:
    """CONFIG's value for every option that is not on the command line.  What the command line replaces takes the settings
    that belong to it along: another geometry the case, and the hull if that is no field case; an own server the pose source and its port;
    --origin map the heading, and the source that has no fixed frame."""
    values = read_config()
    if given & set(GEOMETRY):
        del values["scenario"]
        if not setups.FIELD_NAME.match((args.scenario or "").strip()):
            values["target_hull"] = False
    if given & {"server_ip", "server_port"}:
        del values["pose_source"], values["local_port"]
    if args.origin == "map":
        del values["heading"], values["correct_heading"]
        if "pose_source" in values:
            values["pose_source"] = "map"
    for option, value in values.items():
        if option not in given:
            setattr(args, option, value)


def geometry_name(args) -> str:
    """The case in the run's name: hard_3, L1, open (a leg by --start and --goal), july-1."""
    return re.sub(r"[^\w.-]", "-", (args.scenario or args.case or "").strip()) or (args.layout or "").upper() or (
        f"july-{args.test_case}" if args.test_case is not None else "open")


def next_run_id(args) -> str:
    """The case and the number after the highest one in the output folder; -L with the safety layer in control, as on the run sheet.
    A run ended before SPACE was renamed, so its number is free again."""
    name = RUN_PREFIX + geometry_name(args)
    runs = [re.fullmatch(re.escape(name) + r"-r(\d+)(-L)?", d) for d in (os.listdir(args.out_dir) if os.path.isdir(args.out_dir) else ())]
    return f"{name}-r{1 + max((int(m[1]) for m in runs if m), default=0)}" + ("-L" if args.safety == "active" else "")


def settings_table(args) -> List[Tuple[str, str, Tuple[str, ...]]]:
    """The settings in use: (what, value, options it depends on)."""
    yes = lambda on: "yes" if on else "no"
    link = f"{args.server_ip}:{args.server_port}"
    return [("case", geometry_name(args) + (f" ({args.start} to {args.goal})" if geometry_name(args) == "open" else ""), GEOMETRY),
            ("x and y from", f"{args.pose_source}, relay {link}" if args.pose_source else f"the server {link}", ("pose_source", "server_ip", "server_port")),
            ("heading", "walls, for the wall correction" if args.correct_heading else args.heading, ("heading",)), ("wall correction", "on" if args.correct_heading else "off", ("correct_heading",)),
            ("safety layer", args.safety, ("safety",)), ("commands", "NOT SENT" if args.no_send else "sent", ("no_send",)),
            ("target hull", f"on, pillar {args.pillar_side:g} m, obstacles' pillars {args.static_pillar_side:g} m, squares {args.square_side:g} m, "
             f"kept {args.hull_hold_s:g} s" if args.target_hull else "off", ("target_hull", "pillar_side", "static_pillar_side", "square_side", "hull_hold_s")),
            ("stop at the goal", yes(args.stop_at_goal), ("stop_at_goal",)), ("video", yes(args.record_video), ("record_video",)),
            ("rudder sign", f"{args.rudder_sign:g}", ("rudder_sign",)), ("own port", str(args.local_port), ("local_port",)),
            ("pose layout", args.pose_map, ("pose_map",)),
            ("stops", f"{args.watchdog_s:g} s without a decision, {args.max_stale_frames} without a pose, astern {args.estop_max_brake_s:g} s at most",
             ("watchdog_s", "max_stale_frames", "estop_max_brake_s")),
            ("run", args.run_id or "a time stamp", ("run_id",)), ("folder", os.path.abspath(args.out_dir), ("out_dir",))]


def say_settings(args, given: set) -> None:
    """All settings in use, before anything starts; * marks what the command line changed."""
    table = settings_table(args)
    print("[P3] SETTINGS OF THIS RUN    (* from the command line)" + ("; --start-now: CONFIG is not used" if args.start_now else ""))
    for what, value, options in table:
        print(f"[P3] {'*' if given & set(options) else ' '} {what:<17s}{value}")
    rest = given - {option for _, _, options in table for option in options} - {"case_name"}
    if rest:
        print("[P3] * also: " + ", ".join(f"--{option.replace('_', '-')} {getattr(args, option)}" for option in sorted(rest)))


def settings_lines(args) -> List[str]:
    """The settings that decide a run, for the panel until the start."""
    said = {what: value for what, value, _ in settings_table(args)}
    return [f"CASE {said['case']} | x, y {(args.pose_source or 'server').upper()} | heading {'WALLS' if args.correct_heading else args.heading.upper()}, wall correction "
            f"{said['wall correction'].upper()}",
            f"safety {args.safety.upper()} | hull {'ON' if args.target_hull else 'OFF'} | commands {said['commands'].upper()}"]


def target_hull_problem(args) -> str:
    """Why --target-hull cannot be used with these arguments; empty when it can."""
    if not args.target_hull:
        return ""
    if not args.scenario or not setups.FIELD_NAME.match(args.scenario.strip()):
        return "--target-hull needs a field case (easy_1 ... hard_5): its sheet says where the target starts"
    return "" if min(args.pillar_side, args.static_pillar_side) > 0 and min(args.hull_hold_s, args.square_side) >= 0 else \
        "--pillar-side and --static-pillar-side must be positive, --hull-hold-s and --square-side not negative"


def setup(args, *, make_shadow=None):
    """Everything but the socket and the window.  `make_shadow` replaces the shadow layer's process."""
    pb.RUDDER_SIGN = float(args.rudder_sign)
    table = pb.use_stopping_table()
    if not table["installed"]:
        print(f"[P3] WARNING: stopping-profile table not used ({table['reason']}); each new surge value "
              "costs ~0.5 s once.  Build it: python p3_bridge.py --build-stopping-table")
    run_id = args.run_id or time.strftime("p3-%Y%m%d-%H%M%S")
    run_dir = os.path.join(args.out_dir, run_id)
    if os.path.exists(run_dir):
        raise SystemExit(f"[P3] run {run_id} exists already ({run_dir}): give another --run-id")
    os.makedirs(run_dir)
    built, seed, geometry = scenario_from_args(args)
    hull, sheet = None, None
    if args.target_hull:
        sheet = ftc.TestCase().target(args.scenario.strip())
        hull = TargetHull(sheet, built.flags.get("fixed_obstacles", ()), pillar_m=args.pillar_side, hold_s=args.hull_hold_s,
                          static_pillar_m=args.static_pillar_side, square_m=args.square_side)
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
    if hull is not None:
        config["target_sheet"] = sheet
    handler = FrameHandler(bridge=bridge, policy=policy, run_id=run_id, run_dir=run_dir, target_hull=hull,
                           start_xy=path_start(built), transform=transform, map_rotation=args.map_rotation,
                           lidar_index0_deg=args.lidar_index0_deg, latch=make_latch(args),
                           safety_mode=args.safety, compact=compact, config=config, shadow=shadow,
                           pose_point=args.pose_point, min_interval_s=args.min_decision_interval,
                           ego_window_s=args.ego_window_s, ego_jump_m=args.ego_jump_m, lidar_raw_beams=args.lidar_raw_beams,
                           pose_map=args.pose_map,
                           walls=pool_walls.WallHeading(path_heading(built), args.lidar_index0_deg, args.map_rotation),
                           heading="walls" if args.correct_heading else args.heading, correct_heading=args.correct_heading,
                           map_position=MapPosition() if args.pose_source == "map" and args.origin == "start" else None,
                           stop_at_goal=args.stop_at_goal, max_stale_frames=args.max_stale_frames)
    return handler, run_dir, geometry


def finish(handler: FrameHandler, run_dir: str, *, args, geometry: str, stats: Dict, pose_sync) -> Dict:
    shadow = handler.shadow.close() if handler.shadow is not None else None
    layer = handler.bridge.layer
    summary = {"run_id": handler.run_id, "geometry": geometry, "safety": args.safety,
               "pose_source": args.pose_source, "pose_map": args.pose_map, "settings": vars(args),
               "from_command_line": handler.config.get("from_command_line"), "anchor_rotation_deg": handler.anchor_rotation,
               "pose_jumps": handler.ego.jumps, "pose_jump_max_m": round(handler.ego.jump_max_m, 3),
               "start_press": handler.start_press, "paused": bool(handler.pauses), "pauses": handler.pauses,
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
    if handler.target_hull is not None:
        summary["target_hull"] = dict(handler.target_hull.counts, scans_between=handler.line_kinds["scan between"])
    if handler.correction is not None:
        q = handler.correction
        summary["heading_correction"] = {"end_deg": handler.correction_deg(), "since_start_deg": q.rotation - q.start,
                                         "largest_step_deg": q.largest_step, "decisions": dict(q.counts)}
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


def note_relay(relay: Dict, handler: FrameHandler, pose_source: Optional[str]) -> None:
    """The relay's own description: logged with the run, and checked against --pose-source."""
    if pose_source and relay.get("pose_source") != pose_source:
        raise SystemExit(f"[UDP] the relay on this port sends {relay.get('pose_topic')}, not the {pose_source} pose "
                         "source: run ended; start that relay with the right --pose-source")
    handler.config["relay"] = relay
    handler.stamps_are_local = relay.get("stamp") == "receive"
    if not pose_source and relay.get("pose_source") == "map" and not handler.warning:
        handler.warning = "heading from /map_odom, not from the odometry: this is the map relay; give --pose-source map"
        print(f"\a[UDP] *** WARNING: {handler.warning} ***")
    print(f"[UDP] relay: pose topic {relay.get('pose_topic')}, commands to {relay.get('vessel') or 'nobody (dropped)'}")


def main(by_hand: bool = False) -> int:
    """`by_hand`: started as a program, so CONFIG fills in what the command line leaves open."""
    stop_on_signals()
    ap = build_parser()
    args, given = ap.parse_args(), options_given(build_parser())
    if args.case_name:
        if given & set(GEOMETRY):
            ap.error(f"the case {args.case_name} and a second one, or another geometry, on the command line: give one")
        args.scenario = args.case_name
        given.add("scenario")
    if args.scenario:
        names, kind = ftc.TestCase().names(), setups.which(args.scenario)
        if kind is None or kind == "field" and args.scenario.strip() not in names:
            ap.error(f"no case {args.scenario!r}: one of {', '.join(names)}, or a test set v4 ID")
    if by_hand and not args.start_now:
        apply_config(args, given)
    if args.pose_source:
        if args.server_ip is not None or args.server_port is not None:
            ap.error("give --pose-source, or --server-ip and --server-port, not both")
        args.server_port = RELAY_PORTS[args.pose_source]
    args.server_ip = args.server_ip or "127.0.0.1"
    args.server_port = 5050 if args.server_port is None else args.server_port
    if args.record_video and args.headless:
        ap.error("--record-video records the window, which --headless turns off")
    if args.headless and not args.start_now:
        ap.error("--headless has no window, so no SPACE to start with: add --start-now (bench only)")
    if args.origin == "map" and (args.heading == "walls" or args.correct_heading):
        ap.error("--origin map takes the frame's rotation from --map-rotation: it needs --heading received, without --correct-heading")
    if args.origin == "map" and args.pose_source == "odom":
        ap.error("--origin map needs the map pose source: the odometry's zero is wherever it was last reset")
    if target_hull_problem(args):
        ap.error(target_hull_problem(args))
    if args.record_video is None:                # the default: record whenever there is a window
        args.record_video = not args.headless
    if args.record_video and args.video_fps <= 0:
        ap.error("--video-fps must be positive")
    if by_hand and not args.start_now and not args.run_id:
        args.run_id = next_run_id(args)
    say_settings(args, given)
    try:
        bind_udp(args.bind_ip, args.local_port).close()     # known before the long start-up, not after it
    except OSError as exc:
        raise SystemExit(f"[UDP] cannot listen on {args.bind_ip}:{args.local_port} ({exc}): "
                         "another program holds the port; close it or give --local-port")
    handler, run_dir, geometry = setup(args)
    handler.settings, handler.config["from_command_line"] = settings_lines(args), sorted(given - {"case_name"})
    print(f"[P3] run {handler.run_id}: {geometry}, safety={args.safety}, send={'no' if args.no_send else 'yes'}")
    if args.safety == "active":
        print("[P3] WARNING: E1 is in the command path; its stop commands full astern.")
    if args.start_now and not args.no_send:
        print("[P3] WARNING: --start-now: the policy drives from the first LiDAR frame. Bench only.")
    with contextlib.redirect_stdout(io.StringIO()):
        warm_up(handler)

    sock = bind_udp(args.bind_ip, args.local_port)
    if handler.target_hull is not None:             # five times the scans may wait while a decision is made
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    server = (args.server_ip, args.server_port)
    link = Server(sock, *server)
    link.greet(time.perf_counter())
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
    display = None if args.headless else Display(f"Paper 3 bridge [{handler.run_id}] safety={args.safety}"
                                                 + (f" pose={args.pose_source}" if args.pose_source else ""))
    stats = {"lines": 0, "backlog_frames": 0, "backlog_max": 0, "send_errors": 0}
    watchdog = Watchdog(handler, args.watchdog_s)
    key = StartKey(handler, link, pose_sync, watchdog, send, pose_source=args.pose_source, sending=not args.no_send,
                   waiting=not args.start_now)
    if display is not None and args.record_video:
        out_video = args.out_video or os.path.join(run_dir, "display.mp4")
        try:
            display.recorder = VideoRecorder(out_video, args.video_fps, display.screen.get_size())
            print(f"[VIDEO] recording the panel to {os.path.abspath(out_video)} at {args.video_fps:g} fps")
        except Exception as exc:                 # the run goes on without a video
            stats["video"] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[VIDEO] not recording: {type(exc).__name__}: {exc}")
    last_line: Optional[float] = None

    def keys() -> None:
        for ev in display.events():
            if ev == "quit":
                handler.ending = True
            elif ev == "space":
                key.press(time.perf_counter())
            elif ev in ("stop", "release") and key.waiting:
                key.say("E and R act once the policy has started; the commands are zero")
            elif ev == "stop":
                handler.request = "manual (E key)"
                print("[E-STOP] requested: full astern at the next frame")
            elif ev == "release":
                handler.release = True

    if display is not None:
        handler.poll_keys = keys
    try:
        while not handler.ending:
            if display is not None:
                keys()
            key.tick(time.perf_counter())
            # Drain every waiting datagram, then act on every frame released, in order: a
            # backlog (the first decision loads the map) is caught up, never dropped, because
            # the tracker and the observation assume each decision interval's scan.
            released_frames = []
            if link.greet(time.perf_counter()) and not link.heard:
                print(f"[UDP] nothing from {server[0]}:{server[1]} yet, START sent again ({link.hellos}): is "
                      + (f"the relay with --pose-source {args.pose_source} running?" if args.pose_source
                         else "the vessel's program running, and the address right?"))
            sock.settimeout(0.02)
            while True:
                try:
                    msg, sender = sock.recvfrom(65535)
                except (socket.timeout, BlockingIOError):
                    break
                except ConnectionResetError:          # Windows: an earlier datagram found no listener
                    continue
                sock.settimeout(0.0)                  # also after an ignored one: the watchdog must get its turn
                known = link.relay
                if not link.accepts(msg, sender):
                    continue
                if link.relay is not known:
                    note_relay(link.relay, handler, args.pose_source)
                now = time.perf_counter()
                line = msg.decode("utf-8", errors="replace").rstrip("\r\n")
                stats["lines"] += 1
                last_line = now
                released = handler.take(line, now, pose_sync)
                if released is not None:
                    released_frames.append((released, now, pose_sync.last_fresh, pose_sync.last_pose_age_s,
                                            pose_sync.last_wait_s))
            if len(released_frames) > 1:
                stats["backlog_frames"] += len(released_frames) - 1
                stats["backlog_max"] = max(stats["backlog_max"], len(released_frames))
            for frame, t_release, fresh, age, wait in released_frames:
                if handler.ending:
                    break
                if not key.look(frame, fresh, t_release):
                    continue
                if handler.handle(frame, fresh=fresh, pose_age_s=age, pose_wait_s=wait, t_release=t_release,
                                  send=send) is not None:
                    watchdog.decided(time.perf_counter())
            watchdog.check(time.perf_counter(), send)
            if handler.target_hull is not None and not key.waiting:     # now, so that the next command need not wait for it
                handler.look_between(math.inf if pose_sync._pending is None else pose_sync._pending.t_sec)
            if handler.shadow is not None:
                handler.shadow.poll()
            if display is not None:
                now = time.perf_counter()
                banner = key.banner() or panel_banner(handler, None if last_line is None else now - last_line)
                display.draw(status_lines(handler, run_id=handler.run_id, geometry=geometry, safety=args.safety,
                                          send=not args.no_send, stats=stats, pose_sync=pose_sync) + key.lines(now),
                             handler.map_env if key.waiting else handler.bridge.env if handler.frames else None,
                             handler.trail, banner, key.waiting, key.preview(),
                             shapes(handler.target_hull.report) if handler.target_hull is not None else ())
            if args.max_frames and handler.frames >= args.max_frames:
                handler.ending = True
            if args.idle_exit_s and last_line is not None and time.perf_counter() - last_line > args.idle_exit_s:
                handler.ending = True
    except KeyboardInterrupt:
        pass
    finally:
        # Leave the vessel on rudder 0 and zero propulsion, not on the last command: the vessel
        # holds a command until the next one arrives (as far as known before the lab test C3).
        stats["exit_zero_sent"] = send_zero_on_exit(sock, server, enabled=not args.no_send)
        sock.close()
        stats["datagrams_ignored"] = link.ignored
        stats["relay"] = link.relay
        if display is not None and display.recorder is not None:
            stats["video"] = display.recorder.close()
            display.recorder = None
            print(f"[VIDEO] saved {stats['video']['path']}: {stats['video']['frames']} frames "
                  f"({stats['video']['video_s']} s at {stats['video']['fps']:g} fps), "
                  f"{stats['video']['dropped']} dropped")
        summary = finish(handler, run_dir, args=args, geometry=geometry, stats=stats, pose_sync=pose_sync)
        if display is not None:
            display.close()
        if key.waiting:                             # ended before SPACE: the run identifier stays free
            try:
                run_dir = shutil.move(run_dir, f"{run_dir}-not-started-{time.strftime('%H%M%S')}")
            except OSError as exc:
                print(f"[P3] the folder of this run could not be renamed ({exc}): give the next one another --run-id")
        print(f"[P3] {summary['decisions']} decisions logged to {run_dir}; shadow: {summary['shadow']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(by_hand=True))
