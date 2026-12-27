"""
Tests of the bridge's automatic stops and of its speed estimate when pose lines queue up
(FIELD_CODE_REVIEW_2026-12-23.md, A1, A2, A4-A7, B1, B3, B5 and B6), and of its choice of relay and the
safety layer's banner and braking, and of the start key (FIELD_REVIEW_2026-12-27.md, FR-01, FR-02, FR-07,
FR-08, FR-10, FR-14, FR-19 to FR-23), with the heading checked against the pool walls,
and the position from /map_odom with the heading from the odometry.

    python p3_stop_tests.py

The real bridge and the deployed policy, on synthetic telemetry: first frame by frame, then the
whole live program (`udp_live_p3.main`, sending; headless, and with its window on SDL's dummy screen) against a stand-in vessel on free
loopback ports.  No field port is used (5000-5003 and 5050-5052 stay untouched).  The relay's
part (A3) is in `python field_script_tests.py relay`.  About a minute and a half.
"""

import contextlib
import io
import json
import math
import os
import signal
import socket
import sys
import tempfile
import threading
import time

os.environ["SDL_VIDEODRIVER"] = "dummy"      # the window of these tests is not shown

import udp_live_p3 as live
import p3_closed_loop as closed_loop
import pool_walls
import position_check
import p3_bridge as pb
import numpy as np
import constants as cfg
from field_common import SECOND_POSE
from log_parser import BluefinStreamDecoder
from p3_link import PoseSync

ZERO = live.EXIT_ZERO
SCAN = "[" + ",".join(["100"] * 720) + "]"


def pool_scan(x, y, heading, panels=(), noise=0.0, seed=0):
    """A scan in a pool 14.3 x 26.7 m (its size in the July scans) from (x, y); panels: (x, y) of 1 m boxes, 45 deg turned."""
    a = np.radians(heading + 0.5 * np.arange(720))
    dx, dy = np.sin(a) + 1e-9, np.cos(a) + 1e-9
    r = np.minimum(np.where(dx > 0, (14.3 - x) / dx, -x / dx), np.where(dy > 0, (26.7 - y) / dy, -y / dy))
    for px, py in panels:                       # a circle of the panel's half diagonal will do
        along, across = (px - x) * dx + (py - y) * dy, (px - x) * dy - (py - y) * dx
        r = np.where((along > 0) & (np.abs(across) < 0.7), np.minimum(r, along - np.sqrt(np.maximum(0.49 - across ** 2, 0))), r)
    r = r + np.random.default_rng(seed).normal(0.0, noise, 720)
    return "[" + ",".join("%d" % (0 if v > 15.9 else round(10 * v)) for v in r[::-1]) + "]"      # the vessel sends its beams counter-clockwise


STEP = 0.38                                 # m per 0.5 s decision, as in the simulated leg
LEG = ["--start", "5,2", "--goal", "5,22", "--heading", "received", "--stop-at-goal", "--safety", "off", "--headless", "--start-now"]
OUT = tempfile.mkdtemp(prefix="p3_stop_tests_")
problems = []


def stamp(t):
    t += 36000.0
    return "[%02d:%02d:%09.6f]" % (t // 3600, (t % 3600) // 60, t % 60)


DECIMALS = [3]                              # of the pose lines, as the relays are run


def pose(t, x, y, heading=0.0):             # nov2026 layout: A = y, B = -x, C = -heading
    return stamp(t) + ",".join("%+0*.*f" % (5 + DECIMALS[0], DECIMALS[0], v) for v in (y, -x, -heading))


def second(name, t, x, y, heading=0.0):     # the other pose topic's line of a relay
    line = pose(t, x, y, heading)
    return line[:line.index("]") + 1] + name + "," + line[line.index("]") + 1:]


def check(name, ok, detail=""):
    print("  %-74s %s" % (name, "ok" if ok else "FAILED  " + str(detail)))
    if not ok:
        problems.append(name)


class Case:
    """One run, frame by frame, through the same calls as the live loop."""

    def __init__(self, name, *extra):
        args = live.build_parser().parse_args(LEG + ["--run-id", name, "--out-dir", OUT] + list(extra))
        with contextlib.redirect_stdout(io.StringIO()):
            self.h, self.run_dir, _ = live.setup(args)
        self.sync = PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map="nov2026"))
        self.dog = live.Watchdog(self.h, args.watchdog_s)
        self.sent = []
        self.key = live.StartKey(self.h, HEARD, self.sync, self.dog, self.send, waiting=False)

    def send(self, message):
        self.sent.append(message)
        return True

    def press(self, t):
        with contextlib.redirect_stdout(io.StringIO()):
            self.key.press(t)
        return self.key.note

    def frame(self, t, x, y, heading=0.0, *, fresh=True, scan=SCAN, before=()):
        n = len(self.sent)
        lines = list(before) + ([pose(t - 0.02, x, y, heading)] if fresh else []) + [stamp(t) + scan]
        if not fresh:
            lines.append("IMU")             # any later line lets the frame's wait for its pose expire
        with contextlib.redirect_stdout(io.StringIO()):
            for line in lines:
                now = t + (0.35 if line == "IMU" else 0.0)
                f = self.h.take(line, now, self.sync)
                if f is not None and self.key.look(f, self.sync.last_fresh, now) and self.h.handle(f, fresh=self.sync.last_fresh, pose_age_s=0.0, pose_wait_s=0.0,
                                                   t_release=now, send=self.send) is not None:
                    self.dog.decided(now)
        return self.sent[n:]


class HEARD:                                # the link of a frame-by-frame case: the vessel, heard, no relay
    relay, heard, address = None, True, ("127.0.0.1", 0)


def waiting_case(name, *extra):
    c = Case(name, *extra)
    c.key.waiting = True
    with contextlib.redirect_stdout(io.StringIO()):
        live.warm_up(c.h)
    return c


def key_tests():
    print("The start key (SPACE), frame by frame")
    c = waiting_case("key")
    early = c.press(0.0)
    for k in range(8):                              # 3.5 s at the mark, bow 2 deg off the path
        c.frame(0.5 * k, 1.0 + 0.05 * k, 3.0, 2.0)
        with contextlib.redirect_stdout(io.StringIO()):
            c.key.tick(0.5 * k)
    check("SPACE before the checks pass is refused in words", "refused" in early and "LiDAR" in early, early)
    check("before the start: zero commands only, no decision", set(c.sent) == {ZERO} and len(c.sent) == 8 and c.h.last is None, c.sent)
    check("READY on the panel", c.key.ready and "PRESS SPACE" in c.key.banner()[0], c.key.lines(3.5))
    c.frame(3.9, 1.5, 3.4, 3.0)                    # moved since: the press anchors here
    c.press(3.95)
    n = len(c.sent)
    c.frame(4.4, 1.5, 3.4, 3.0)
    x, y, h = c.h.bridge.env.estimated_pose()
    check("the frame is anchored at the pose of the press, not at the first one", abs(x - 5) < 1e-6 and abs(y - 2) < 1e-6
          and abs(h - 3.0) < 1e-6 and c.h.last.k == 0 and len(c.sent) == n + 1, (x, y, h, c.sent[n:]))
    check("the press is in the run's configuration", c.h.config["start_press"]["telemetry_pose"][2] == 3.0, c.h.config.get("start_press"))

    # The same run without the wait before it, and without the warm-up: the same commands
    a, b = waiting_case("key-a"), Case("key-b")
    for k in range(8):
        a.frame(0.5 * k, 0.0, 0.0)
    a.press(3.6)
    a.sent.clear()
    b.frame(3.5, 0.0, 0.0)                          # one frame, for the speed estimate only
    b.h.bridge, b.h.t_prev = pb.Bridge(b.h.bridge.built, b.h.policy, seed=b.h.bridge.seed), None
    b.sent.clear()
    for k in range(12):
        for run in (a, b):
            run.frame(4.0 + 0.5 * k, 0.02 * k, STEP * k)
    check("the policy starts as fresh as at the first frame of a run", len(a.sent) == 12 and a.sent == b.sent, (a.sent, b.sent))

    for what, frames in (("turning at 3 deg/s", [(0.5 * k, 1.5 * k, True) for k in range(8)]),
                         ("without fresh poses", [(0.5 * k, 0.0, k < 4) for k in range(8)]),
                         ("with one scan a second", [(1.0 * k, 0.0, True) for k in range(5)])):
        c = waiting_case("key-" + what.split()[-1])
        for t, heading, fresh in frames:
            c.frame(t, 0.0, 0.0, heading, fresh=fresh)
        note = c.press(frames[-1][0] + 0.1)
        check(f"not ready {what}", "refused" in note and c.key.waiting, note)
    c = waiting_case("key-map", "--origin", "map", "--map-offset", "5,2")
    for k in range(8):
        c.frame(0.5 * k, 0.1, 0.0, 11.0)
    note = c.press(3.6)
    for k in range(8, 16):
        c.frame(0.5 * k, 0.1, 0.0, 9.0)
    check("registered frame: 11 deg off the path is refused, 9 deg and 0.1 m is not", "11 deg to STARBOARD" in note
          and "turn the vessel to within 10 deg to start" in note
          and "refused" in note and "STARTED" in c.press(7.6), (note, c.key.note))

    c = Case("pause")
    for k in range(6):
        c.frame(0.5 * k, 0.0, STEP * k)
    n = len(c.sent)
    for i in range(70):                             # held for 2.1 s
        c.press(2.6 + 0.03 * i)
    check("pause: the zero command goes at the press, and a held key counts once", c.sent[n:] == [ZERO] and c.h.paused, c.sent[n:])
    for k in range(6, 14):
        c.frame(0.5 * k, 0.0, STEP * 6)
    last = c.h.last
    check("pause: decisions go on, with the zero command as the executed one", c.sent[n:] == [ZERO] * 9 and last.k == 13
          and list(last.executed_prev) == [0.0, -1.0] and "NOT A BRAKE" in live.panel_banner(c.h, 0.0)[0], (c.sent[n:], last.k, last.executed_prev))
    c.press(6.8)
    r = c.frame(7.0, 0.0, STEP * 6)
    check("continue: the policy commands again", not c.h.paused and r != [ZERO], (c.key.note, r))
    c.press(7.6)
    for k in range(16, 18):
        c.frame(0.5 * k, 0.0, STEP * 6, fresh=False)
    note = c.press(8.9)
    c.h.request = "manual (E key)"
    r = c.frame(9.0, 0.0, STEP * 6 + 1.0)
    check("continue without a fresh pose is refused; E works in a pause", "refused" in note and r[0].endswith(",-100.00"), (note, r))
    note = c.press(9.7)
    c.h.release = True
    for k in range(20, 30):
        r = c.frame(0.5 * k, 0.0, STEP * 6 + 1.0)
    check("SPACE is ignored while E holds; after R the run is still paused", "ignored" in note and r == [ZERO] and c.h.paused, (note, r))
    for k in range(30, 34):
        c.frame(0.5 * k, 0.0, STEP * 6, fresh=False)
    note = c.press(17.0)
    check("the automatic stops work in a pause, and SPACE does not undo them", c.h.stopped["kind"] == "pose lost" and "ignored" in note
          and c.frame(17.5, 0.0, STEP * 6) == [ZERO], (c.h.stopped, note))

    c = Case("late-key", "--safety", "active")
    for k in range(3):
        c.frame(0.5 * k, 0.0, STEP * k)
    c.h.poll_keys = lambda: c.press(1.6)            # pressed while the layer still computes
    r = c.frame(1.5, 0.0, STEP * 3)
    check("FR-09 a key pressed during a slow decision: zeros go, not the late command", r == [ZERO, ZERO], r)


def walls_tests():
    print("The heading from the pool walls")
    ranges = lambda *a, **k: np.array([float(v) / 10.0 or 16.0 for v in pool_scan(*a, **k)[1:-1].split(",")])[::-1]
    worst = max(abs(pool_walls.wrap(pool_walls.scan_walls(ranges(x, y, h, panels=((7.2, 9.0), (9.4, 16.7), (4.2, 17.5)),
                                                                 noise=0.03, seed=h + 44))[0] - h))
                for x, y in ((7.1, 3.7), (4.0, 12.0), (11.0, 22.0)) for h in range(-44, 45, 4))
    check("one scan, with panels and 3 cm of noise: within 0.5 deg", worst < 0.5, worst)
    check("no walls in a round room", pool_walls.scan_walls(np.full(720, 10.0))[0] is None)

    check("the received heading is the default", live.build_parser().parse_args([]).heading == "received")
    walls = ("--heading", "walls")

    def tilted(tilt, turn, *extra, limit=180.0):
        """At the mark, `tilt` deg off the path, the pose frame turned by `turn`: so tilt - turn is received."""
        c = waiting_case("tilt%g-%g-%g-%s" % (tilt, turn, limit, "-".join(extra)), *walls, *extra)
        c.key.HEADING_DEG = limit
        for k in range(8):
            c.frame(0.5 * k, 1.0, 3.0, tilt - turn, scan=pool_scan(7.1, 3.7, tilt))
        return c, c.key.mark()[1], c.key.preview(), c.press(3.6)

    for turn in (10.0, -8.0):
        a, wrong = np.radians(turn), []
        for tilt in (5.0, 10.0, 45.0, 90.0, -90.0, 180.0):
            c, words, drawn, note = tilted(tilt, turn)
            c.frame(4.0, 1.0, 3.0, tilt - turn, scan=pool_scan(7.1, 3.7, tilt))
            with open(os.path.join(c.run_dir, "decisions.jsonl"), encoding="utf-8") as fh:
                error = -180.0 * [q for q in map(json.loads, fh) if q["type"] == "decision"][-1]["observation"]["path"][1]
            # 20 m up the pool, as the turned pose frame reports it, is the goal
            x, y, _ = c.h.transform.apply(1.0 - 20.0 * np.sin(a), 3.0 + 20.0 * np.cos(a), 0.0)
            sides = c.h.start_press["walls"]["lidar_to_walls_m"]
            said = "OPPOSITE" if tilt == 180.0 else f"{abs(tilt):.0f} deg to {'STARBOARD' if tilt > 0 else 'PORT'}"
            if not (abs(c.h.anchor_rotation - turn) < 0.2 and math.hypot(x - 5.0, y - 22.0) < 0.1 and said in words
                    and abs(pool_walls.wrap(error - tilt)) < 0.2 and abs(pool_walls.wrap(drawn.pose[2] - tilt)) < 0.2
                    and abs(sides.get("left", 7.1) - 7.1) < 0.1 and abs(sides.get("astern", 3.7) - 3.7) < 0.1):
                wrong.append((tilt, c.h.anchor_rotation, x, y, error, words, drawn.pose, sides, note))
        check(f"pose frame turned by {turn:g}: path, goal and heading error right for tilts of 5 to 180 deg", not wrong, wrong)
    _, words, _, note = tilted(90.0, 10.0, limit=live.StartKey.HEADING_DEG)
    check("90 deg to starboard is seen as such, and beyond the start limit", "refused" in note and "90 deg to STARBOARD" in note, note)
    _, _, _, note = tilted(0.0, 40.0)
    check("pose frame turned by 40: refused, and --map-rotation is named", "refused" in note and "--map-rotation 40 or -50" in note, note)
    wrong = []                                      # the received heading, the odometry zeroed up the pool
    for tilt in (5.0, 45.0, 90.0, -90.0, 180.0):
        c, words, drawn, note = tilted(tilt, 0.0, "--heading", "received")
        agree = [text for _, text in c.key.checks(3.6) if "walls agree" in text]
        c.frame(4.0, 1.0, 3.0, tilt, scan=pool_scan(7.1, 3.7, tilt))
        with open(os.path.join(c.run_dir, "decisions.jsonl"), encoding="utf-8") as fh:
            error = -180.0 * [q for q in map(json.loads, fh) if q["type"] == "decision"][-1]["observation"]["path"][1]
        x, y, _ = c.h.transform.apply(1.0, 23.0, 0.0)
        if not (abs(x - 5.0) < 1e-6 and abs(y - 22.0) < 1e-6 and abs(pool_walls.wrap(error - tilt)) < 0.01 and agree
                and abs(pool_walls.wrap(drawn.pose[2] - tilt)) < 0.01 and abs(c.h.start_press["walls"]["difference_deg"]) < 0.1):
            wrong.append((tilt, x, y, error, words, agree, note))
    check("received, odometry zeroed up the pool: path straight and heading error right for tilts of 5 to 180 deg", not wrong, wrong)
    runs = []
    for x0, y0 in ((0.0, 0.0), (5.0, 10.0), (15.0, 2.0)):
        c = waiting_case("from-%g-%g" % (x0, y0))
        for k in range(8):
            c.frame(0.5 * k, x0, y0, scan=pool_scan(7.1, 3.7, 0.0))
        c.press(3.6)
        c.sent.clear()
        poses = []
        for k in range(12):
            c.frame(4.0 + 0.5 * k, x0 + 0.05 * k, y0 + STEP * k, 2.0 * k, scan=pool_scan(7.1 + 0.05 * k, 3.7 + STEP * k, 2.0 * k))
            poses.append(c.h.bridge.env.estimated_pose())
        runs.append((poses, list(c.sent)))
    check("first poses (0, 0), (5, 10) and (15, 2): the same start (5, 2), track and commands",
          np.allclose(runs[0][0][0], (5.0, 2.0, 0.0)) and all(np.allclose(r[0], runs[0][0]) and r[1] == runs[0][1] for r in runs), runs)
    c, _, _, note = tilted(0.0, 20.0, "--heading", "received")
    text = " ".join(t for _, t in c.key.checks(3.6))
    said = c.key.banner
    c.key.waiting, c.key.ready = True, True
    check("odometry zeroed 20 deg off: a warning, not a refusal", "STARTED" in note and "WARNING" in text and "differ by 20 deg" in text
          and "SLANTED 20 deg" in said()[0] and abs(c.h.start_press["walls"]["difference_deg"] - 20.0) < 0.1, (note, text, said()))
    said = []
    for turn in (2.0, 4.0):
        c, _, _, note = tilted(0.0, turn, "--heading", "received")
        said.append(("STARTED" in note, "WARNING" in " ".join(t for _, t in c.key.checks(3.6))))
    check("the wall warning begins at 3 deg: 2 deg off agrees, 4 deg off warns, both start", said == [(True, False), (True, True)], said)
    c = waiting_case("turning-in-the-run")          # started 9 deg off the path, then further round than any limit
    for k in range(8):
        c.frame(0.5 * k, 0.0, 0.0, 9.0, scan=pool_scan(7.1, 3.7, 9.0))
    note = c.press(3.6)
    c.sent.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        for k, h in enumerate((12.0, 25.0, 45.0, 70.0, 95.0, 120.0, 150.0, 180.0, 180.0)):
            c.frame(4.0 + 0.5 * k, 0.1 * k, 0.2 * k, h, scan=pool_scan(7.1 + 0.1 * k, 3.7 + 0.2 * k, h))
            c.dog.check(4.0 + 0.5 * k, c.send)
    check("up to 180 deg off the path during the run stops nothing", "STARTED" in note and c.h.stopped is None and not c.h.paused
          and not c.h.latch.active and len(c.sent) == 9 and ZERO not in c.sent, (note, c.h.stopped, c.sent))
    c, _, _, note = tilted(90.0, 40.0, "--map-rotation", "40")
    check("the same with --map-rotation 40: accepted", "STARTED" in note and abs(c.h.anchor_rotation - 40.0) < 0.2, note)

    c = waiting_case("walls", *walls)
    for k in range(8):                              # turning at 0.8 deg/s; the received heading is 31 deg off
        c.frame(0.5 * k, 1.0, 3.0, 31.0 + 0.4 * k, scan=pool_scan(7.1, 3.7, 0.4 * k))
    c.press(3.6)
    c.frame(4.0, 1.0, 3.0, 34.2, scan=pool_scan(7.1, 3.7, 3.2))
    x, y, h = c.h.bridge.env.estimated_pose()
    measured = c.h.config["start_press"]["walls"]
    check("the vessel keeps its true heading, and the path is not turned", abs(h - 3.2) < 0.2 and abs(c.h.anchor_rotation + 31.0) < 0.2
          and abs(x - 5) < 1e-6 and abs(y - 2) < 1e-6, (x, y, h, c.h.anchor_rotation))
    check("the heading and the distances to the walls are logged", abs(measured["heading_off_path_deg"] - 2.8) < 0.3
          and abs(measured["lidar_to_walls_m"]["left"] - 7.1) < 0.1, measured)
    c.frame(4.5, 1.0 + 2.0 * np.sin(np.radians(31.0)), 3.0 + 2.0 * np.cos(np.radians(31.0)), 31.0, scan=pool_scan(7.1, 5.7, 0.0))
    x, y, h = c.h.bridge.env.estimated_pose()
    check("2 m along the pool are 2 m along the map", abs(x - 5) < 0.02 and abs(y - 4) < 0.02, (x, y))
    for what, word, scans, yaw in (
            ("without walls", "walls found in 0", lambda k: SCAN, lambda k: 0.0),
            ("while the received heading and the walls disagree", "scatters", lambda k: pool_scan(7.1, 3.7, 0.0), lambda k: 1.0 * k),
            ("12 deg off the path", "12 deg to STARBOARD", lambda k: pool_scan(7.1, 3.7, 12.0), lambda k: 0.0)):
        c = waiting_case("walls-" + word.split()[-1], *walls)
        for k in range(8):
            c.frame(0.5 * k, 0.0, 0.0, yaw(k), scan=scans(k))
        note = c.press(3.6)
        check(f"not ready {what}", "refused" in note and word in note, note)
    c = waiting_case("received")                    # no walls in the scan
    for k in range(8):
        c.frame(0.5 * k, 0.0, 0.0, 3.0)
    said = [text for ok, text in c.key.checks(3.6) if text.startswith("walls not read") and ok is None]
    c.press(3.6)
    c.frame(4.0, 0.0, 0.0, 3.0)
    check("--heading received starts without walls, with a neutral line", said and abs(c.h.bridge.env.estimated_pose()[2] - 3.0) < 1e-6)

    for tilt, turn in ((5.0, 10.0), (-5.0, 10.0)):  # the whole leg, on the simulated vessel
        row = closed_loop.run(("leg", 0.0, tilt, 0, "bridge", "walls", turn))
        check(f"the leg, tilted by {tilt:g} deg in a frame turned by {turn:g}: ends at the true goal", row["outcome"] == "goal"
              and row["max_pose_error_m"] < 0.15 and row["goal_distance_at_stop_m"] < math.hypot(1.25, 1.6) + 0.1, row)     # the goal test's reach
    row = closed_loop.run(("leg", 0.0, 5.0, 0, "bridge", "received", 10.0))
    check("  with the received heading the bridge is off by metres", row["max_pose_error_m"] > 1.5, row)


def layer_brake_tests():
    print("The braking of a safety layer in control")

    def braking(name, commit_at, speeds, **frames):
        """The layer commits to its stop at decision `commit_at`; `speeds` per decision, m/s."""
        c = Case(name, "--safety", "active")
        layer, decide = c.h.bridge.layer, c.h.bridge.layer.decide

        def commit(env, action):
            if c.h.bridge.k >= commit_at and layer.filter.estop_committed_decision is None:
                layer.filter.estop_committed_decision = commit_at
            return decide(env, action)

        layer.decide = commit
        y = 0.0
        for k, u in enumerate(speeds):
            y += 0.5 * u
            c.frame(0.5 * k, 0.0, y, fresh=k < frames.get("lost_at", 1000))
        return c

    c = braking("brake-stop", 4, [0.0] + [0.7] * 5 + [0.4, 0.2, 0.0, 0.3, 0.3])
    check("FR-07 zero commands once stopped, and no astern again afterwards", c.sent[7].endswith(",-100.00") and c.sent[8:] == [ZERO] * 3, c.sent)
    c = braking("brake-long", 4, [0.0] + [0.5] * 25)
    astern = [k for k, m in enumerate(c.sent) if m.endswith(",-100.00")]
    check("FR-07 zero commands after 8 s of braking", astern == list(range(4, 20)) and set(c.sent[20:]) == {ZERO}
          and list(c.h.last.executed_prev) == [0.0, -1.0], (astern, c.sent[20:]))
    c = Case("brake-pause", "--safety", "active")
    c.frame(0.0, 0.0, 0.0)
    brake, sent = pb.Command(0.0, 0.0, -100.0, np.array([0.0, -1.0], dtype=np.float32), "layer brake"), []
    c.h.bridge.env._observed_surge = 0.5
    for k in range(1, 26):                          # paused for 10 s while the layer asks for its brake
        c.h.t_prev, c.h.paused = 0.5 * k, k <= 20
        sent.append(c.h._issue(brake).message())
    check("a pause does not use up the braking time", sent[:20] == [ZERO] * 20 and all(m.endswith(",-100.00") for m in sent[20:]), sent)
    to_goal = [0.0] + [0.76] * 50                   # the goal test passes near decision 50
    for name, lost_at, want in (("brake-goal", 1000, True), ("brake-goal-lost", 53, False)):
        c = braking(name, 52, to_goal + [0.76] * 6, lost_at=lost_at)
        late = [m.endswith(",-100.00") for m in c.sent[56:]]
        check("FR-02 the layer brakes after the goal stop" if want else "FR-02 but not once the pose is lost",
              c.h.goal_k is not None and c.h.goal_k < 52 and c.sent[51] == ZERO and c.sent[52].endswith(",-100.00") and set(late) == {want},
              (c.h.goal_k, c.sent[48:]))


def frame_tests():
    print("Frame by frame")
    c = Case("pose-lost")
    for k in range(10):
        c.frame(0.5 * k, 0.0, STEP * k)
    got = [c.frame(0.5 * k, 0.0, 0.0, fresh=False)[0] for k in range(10, 16)]
    check("A2 pose lost: two more commands, then zeros", ZERO not in got[:2] and set(got[2:]) == {ZERO}, got)
    check("A2 a returned pose does not restart the run", c.frame(8.0, 0.0, 16 * STEP) == [ZERO])

    c = Case("single-stale")
    for k in range(20):
        c.frame(0.5 * k, 0.0, STEP * k, fresh=k % 3 != 2)
    check("A2 single stale frames do not stop the run", c.h.stopped is None and ZERO not in c.sent, c.h.stopped)

    c = Case("goal")
    k = 0
    while c.h.stopped is None and k < 80:
        c.frame(0.5 * k, 0.0, STEP * k)
        k += 1
    y_goal = 2.0 + STEP * (k - 1)
    check("goal stop where it was before the change (y = 20.7-21.1)", c.h.goal_k == k - 1 and 20.7 < y_goal < 21.1, y_goal)
    text = "\n".join(live.status_lines(c.h, run_id="r", geometry="leg", safety="off", send=True,
                                       stats={"lines": 0, "backlog_frames": 0}, pose_sync=c.sync))
    check("A5 panel: goal banner, and the zero command as the one sent",
          "GOAL REACHED" in live.panel_banner(c.h, 0.0)[0] and "last sent " + ZERO in text and "NOT SENT" in text, text)
    c.h.request = "manual (E key)"
    r = c.frame(0.5 * k, 0.0, STEP * k)
    check("B1 E after the goal commands full astern", r and r[0].endswith(",-100.00"), r)
    r = c.frame(0.5 * (k + 1), 0.0, STEP * k)       # no way on: the latch holds
    r = c.frame(0.5 * (k + 2), 0.0, STEP * k)
    check("B1 stopped: zero propulsion", r and r[0].endswith(",0.00"), r)
    c.h.release = True
    for j in range(3, 12):
        r = c.frame(0.5 * (k + j), 0.0, STEP * k)
    check("B1 R after the goal returns to zeros, not to the policy", c.h.latch.state == "idle" and r == [ZERO], r)

    c = Case("wide")
    ys = []
    for k in range(65):
        if c.frame(0.5 * k, -1.9 * min(1.0, k / 20.0), STEP * k) == [ZERO]:
            ys.append(2.0 + STEP * k)
    check("A6 past the end 1.9 m wide: stopped at y = 22.0-22.4", ys and 22.0 < ys[0] < 22.4
          and c.h.stopped["kind"] == "path end" and c.h.goal_k is None, (ys[:1], c.h.stopped))

    c = Case("clock")
    for k in range(6):
        c.frame(0.5 * k, 0.0, STEP * k)
    n = len(c.sent)
    c.frame(3.0 - 30.0, 0.0, STEP * 6)              # the clock steps back 30 s: the frame is skipped
    with contextlib.redirect_stdout(io.StringIO()):
        c.dog.check(2.5 + 1.4, c.send)
        early = len(c.sent) - n
        for t in (4.1, 4.5, 4.9, 5.7):
            c.dog.check(t, c.send)
    check("A1 no decision for 1.5 s: zeros, repeated every 0.75 s", early == 0 and c.sent[n:] == [ZERO] * 3, c.sent[n:])

    c = Case("layer-stop", "--safety", "active")
    layer, decide = c.h.bridge.layer, c.h.bridge.layer.decide

    def commit(env, action):                        # the layer stops the vessel for good at decision 5
        if c.h.bridge.k >= 5 and layer.filter.estop_committed_decision is None:
            layer.filter.estop_committed_decision = 5
        return decide(env, action)

    layer.decide = commit
    said = []
    for k in range(9):
        c.frame(0.5 * k, 0.0, STEP * k)
        said.append((live.panel_banner(c.h, 0.0) or [""])[0])
    check("FR-08 a stop by the layer has its banner, from its own decision on",
          not any(said[:5]) and all("SAFETY LAYER STOP" in s for s in said[5:]) and c.sent[6].endswith(",-100.00"), (said, c.sent))
    try:
        Case("layer-stop")
        again = "accepted"
    except SystemExit as exc:
        again = str(exc)
    check("FR-23 a run identifier used before is refused in words", "give another --run-id" in again, again)

    c = Case("off", "--watchdog-s", "0", "--max-stale-frames", "0")
    for k in range(12):
        c.frame(0.5 * k, 0.0, STEP * k, fresh=k < 4)
    c.dog.check(1e6, c.send)
    check("both checks can be turned off", c.h.stopped is None and ZERO not in c.sent, c.h.stopped)


def speed_test():
    """A7: 50 Hz poses with a 1 cm error that changes sign every line, read up to 12 lines ahead."""
    print("Speed estimate with pose lines waiting")
    c = Case("queued", "--watchdog-s", "0")
    released, got = [], []
    lines = 0
    for i in range(500):                            # 10 s at 0.7 m/s
        t = 0.02 * i
        batch = [pose(t, 0.0, 0.7 * t + (0.01 if i % 2 else 0.0))]
        if i % 25 == 24:
            batch.append(stamp(t + 0.001) + SCAN)
        for line in batch:
            f = c.h.take(line, t, c.sync)
            if f is not None:
                released.append(f)
        lines += 1
        if lines % 12 == 0:                         # the loop handles frames only after reading every waiting line
            with contextlib.redirect_stdout(io.StringIO()):
                for f in released:
                    d = c.h.handle(f, fresh=True, pose_age_s=0.0, pose_wait_s=0.0, t_release=t, send=c.send)
                    if d is not None:
                        got.append(d.sensor.ego[0])
            released = []
    worst = max(abs(u - 0.7) for u in got[1:])
    check("A7 surge within 0.05 m/s of the true 0.7 m/s on every decision", len(got) >= 15 and worst < 0.05
          and c.h.ego.mismatches == 0, (len(got), worst, c.h.ego.mismatches))

    # B3: at 5 s the position estimate jumps 0.9 m sideways and the heading 2 deg
    for extra in ([], ["--ego-jump-m", "0.05"]):
        c = Case("jump%d" % len(extra), "--watchdog-s", "0", *extra)
        ego = []
        for i in range(500):
            t, after = 0.02 * i, i >= 245
            for line in [pose(t, 0.9 * after, 0.7 * t, 2.0 * after)] + ([stamp(t + 0.001) + SCAN] if i % 25 == 24 else []):
                f = c.h.take(line, t, c.sync)
                if f is not None:
                    ego.append((f.u_body_mps, f.v_body_mps, f.yaw_rate))
        u, v, r = np.abs(np.array(ego[1:]) - (0.7, 0.0, 0.0)).max(axis=0)
        if extra:
            check("B3 --ego-jump-m: speed and yaw rate unaffected by the jump", c.h.ego.jumps == 1 and u < 0.05
                  and v < 0.05 and r < 0.5, (c.h.ego.jumps, u, v, r))
        else:
            check("B3 the jump is counted; the default leaves it in the speed", c.h.ego.jumps == 1 and v > 1.0,
                  (c.h.ego.jumps, u, v, r))


class Vessel(threading.Thread):
    """Streams pose and LiDAR at 2 Hz and IMU at 10 Hz; `mute` holds the kinds left out, by time."""

    def __init__(self, mute, relay=None, other=False, source=None):
        super().__init__(daemon=True)
        self.second = SECOND_POSE.get(source)       # the other pose topic, beside the pose lines of a relay
        self.relay = relay              # its #RELAY description, as a relay sends it
        self.other = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if other else None   # a second relay on the same tool
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.mute, self.got, self.over = mute, [], threading.Event()
        self.t0 = None

    def run(self):
        self.sock.settimeout(60.0)
        _, client = self.sock.recvfrom(4096)
        self.sock.settimeout(0.0)
        if self.relay is not None:
            self.sock.sendto(("#RELAY," + json.dumps(self.relay) + "\n").encode(), client)
        if self.other is not None:
            threading.Thread(target=self.stream_other, args=(client,), daemon=True).start()
        k = 0
        first = None
        while not self.over.is_set():
            try:
                while True:
                    data = self.sock.recvfrom(4096)[0].decode()
                    if data.startswith("$CMD"):
                        first = self.t0 = first or time.monotonic()       # times count from the first command
                        self.got.append((time.monotonic() - first, data))
            except OSError:
                pass
            t = 0.0 if first is None else time.monotonic() - first
            silent = self.mute(t)
            wall = 0.1 * k
            lines = [("imu", stamp(wall) + "000000001,GYRO,+000.0,+000.0,+000.0")]
            if k % 5 == 0:
                if self.second:
                    lines.append(("pose", second(self.second, wall, 0.0, 0.5 * t)))
                lines += [("pose", pose(wall, 0.0, 0.5 * t)), ("lidar", stamp(wall + 0.01) + SCAN)]
            for kind, line in lines:
                if kind not in silent:
                    try:
                        self.sock.sendto((line + "\n").encode(), client)
                    except OSError:
                        pass
            k += 1
            time.sleep(0.1)

    def stream_other(self, client):
        """The other relay's frame, turned 60 deg and 3 m away, without a pause longer than the bridge waits."""
        k = 0
        while not self.over.is_set():
            time.sleep(0.004)
            for line in (pose(0.01 * k, 3.0 + 0.004 * k, 0.002 * k, 60.0), stamp(0.01 * k + 0.005) + SCAN):
                self.other.sendto((line + "\n").encode(), client)
            k += 1


def live_run(name, mute, frames, down=None, kill_at=None, source=None, extra=(), relay=None, other=False,
             keys=()):
    """`udp_live_p3.main` against the stand-in vessel; `down(t)`: the network is unreachable then;
    `kill_at`: SIGTERM arrives this many seconds after the first command; `source`: the link is
    chosen with --pose-source, its relay port moved to the stand-in's; `relay`: the stand-in's #RELAY
    description; `other`: a second relay streams to the same port; `keys`: with the window, and these
    keys pressed so many seconds after the first command."""
    vessel = Vessel(mute, relay, other, source)
    vessel.start()
    if kill_at is not None:
        def kill():
            while not vessel.got or vessel.got[-1][0] < kill_at:
                time.sleep(0.05)
            signal.raise_signal(signal.SIGTERM)
        threading.Thread(target=kill, daemon=True).start()
    if keys:
        def press_keys():
            import pygame
            for at, key in keys:
                while not vessel.got or time.monotonic() - vessel.t0 < at:
                    time.sleep(0.01)
                for kind in (pygame.KEYDOWN, pygame.KEYUP):
                    pygame.event.post(pygame.event.Event(kind, key=getattr(pygame, key)))
        threading.Thread(target=press_keys, daemon=True).start()
    real, t_first = socket.socket, []

    class Flaky(real):
        def sendto(self, data, *rest):
            if down is not None and data.startswith(b"$CMD"):
                t_first.append(time.monotonic())
                if down(time.monotonic() - t_first[0]):
                    raise OSError(101, "Network is unreachable")
            return super().sendto(data, *rest)

    link = ["--pose-source", source] if source else ["--server-port", str(vessel.port)]
    relays = dict(live.RELAY_PORTS)
    if source:
        live.RELAY_PORTS[source] = vessel.port
    argv, sys.argv = sys.argv, ["udp_live_p3.py", *link, "--local-port", "0",
                                "--bind-ip", "127.0.0.1", "--run-id", name, "--out-dir", OUT,
                                "--max-frames", str(frames)] + [q for q in LEG if not keys or q not in ("--headless", "--start-now")] + list(extra)
    out = io.StringIO()
    live.socket.socket = Flaky
    try:
        with contextlib.redirect_stdout(out):
            live.main()
        failed = ""
    except BaseException as exc:
        failed = repr(exc)
    finally:
        live.socket.socket, sys.argv = real, argv
        live.RELAY_PORTS.update(relays)
    time.sleep(0.3)
    vessel.over.set()
    vessel.join(2.0)
    path = os.path.join(OUT, name, "summary.json")
    summary = json.load(open(path)) if os.path.exists(path) else {}
    return vessel.got, summary, failed


def map_position_tests():
    print("--pose-source map: x and y from /map_odom, the heading from /odometry/filtered")
    turned = pb.PoseTransform(60.0, 3.0, -2.0)      # the odometry's frame, zeroed up the pool -> the map's

    def leg(source, tilt, *, jump_at=None, turn=turned, rest=5):
        """A straight leg 1 deg off the pool with the bow `tilt` off it, flown on `source`; both topics in the log."""
        c = waiting_case(f"position-{source}-{tilt:g}-{jump_at}-{turn.rotation_deg:g}", "--pose-source", source)
        poses, ends, wait = [], 20 + rest, 22       # 10.5 s at rest, for the map to count as steady
        for k in range(wait + ends):
            n = max(0, k - wait + 1)
            along = STEP * min(n, 20)
            x, y, h = 0.02 * along, along, tilt + (0.0 if n == 0 else 3.0 * math.sin(n))
            mx, my, mh = turn.apply(x, y, h)
            if jump_at is not None and n >= jump_at:
                mx, my, mh = mx + 0.6, my - 0.8, mh + 7.0        # the SLAM corrects itself by 1 m and 7 deg
            t = 0.5 * k
            scan = pool_scan(7.1 + x + 0.63 * math.sin(math.radians(h)), 3.7 + y + 0.63 * math.cos(math.radians(h)), h)
            if source == "map":
                c.frame(t, mx, my, mh, scan=scan, before=[second("ODOM", t - 0.03, x, y, h)])
            else:
                c.frame(t, x, y, h, scan=scan, before=[second("MAP", t - 0.03, mx, my, mh)])
            if k == wait - 1:
                c.key.HEADING_DEG = 180.0
                note = c.press(t + 0.1)
            if n:
                poses.append(c.h.bridge.env.estimated_pose())
        with open(os.path.join(c.run_dir, "decisions.jsonl"), encoding="utf-8") as fh:
            rows = [q for q in map(json.loads, fh) if q["type"] == "decision"]
        return c, note, np.array(poses), [q["observation"]["path"][1] for q in rows], np.array([[q["telemetry"][v] for v in ("u", "v_port", "yaw_rate")] for q in rows])

    DECIMALS[0] = 6                                 # rounding to 1 mm alone changes single rudder commands by up to 9 %
    numbers = lambda sent: np.array([[float(v) for v in m.split(",")[1:]] for m in sent])
    for tilt in (5.0, 90.0):
        a, b = leg("odom", tilt), leg("map", tilt)
        check(f"map frame turned by 60 deg and shifted, bow {tilt:g} deg off: start (5, 2), track, speeds and heading error as with odom",
              "STARTED" in b[1] and np.allclose(b[2], a[2], atol=0.005) and np.allclose(b[3], a[3], atol=1e-5) and np.allclose(b[4], a[4], atol=0.02)
              and np.allclose(a[2][0][:2], (5.0 + 0.02 * STEP, 2.0 + STEP), atol=0.005) and len(a[0].sent) == len(b[0].sent)
              and np.allclose(numbers(a[0].sent), numbers(b[0].sent), atol=0.2), (b[1], a[2][:3], b[2][:3], np.abs(numbers(a[0].sent) - numbers(b[0].sent)).max(axis=0)))
    DECIMALS[0] = 3
    check("the angle between the frames is in the start's record", abs(b[0].h.start_press["map_turn_deg"] + 60.0) < 0.01, b[0].h.start_press)
    c = leg("map", 5.0, jump_at=8)
    a = leg("odom", 5.0, jump_at=8)
    moved = c[2] - a[2]
    want = pb.PoseTransform(-60.0).apply(0.6, -0.8, 0.0)[:2]        # the jump as seen in the pool
    check("a map jump of 1 m and 7 deg moves x and y by 1 m, once, and never the heading",
          np.allclose(moved[:7, :2], 0.0, atol=0.005) and np.allclose(moved[7:, :2], want, atol=0.005)
          and np.allclose(moved[:, 2], 0.0, atol=0.005), moved)
    out = position_check.check(c[0].run_dir)
    check("position_check: walls and odometry agree, the map is 1 m off with a jump of 1 m, from one run",
          out["odom"]["error_m"] < 0.1 and abs(out["map"]["error_m"] - 1.0) < 0.1 and out["odom"]["jump_m"] == 0.0
          and abs(out["map"]["jump_m"] - 1.0) < 0.1 and abs(out["walls"]["to_goal_m"] - out["odom"]["to_goal_m"]) < 0.1, out)
    other = position_check.check(a[0].run_dir)
    check("position_check: the same from the run flown on the odometry", all(abs(other[q]["error_m"] - out[q]["error_m"]) < 0.02 for q in ("odom", "map")), (other, out))

    c = waiting_case("map-alone", "--pose-source", "map")
    for k in range(8):
        c.frame(0.5 * k, 0.0, 0.0, 60.0, scan=pool_scan(7.1, 3.7, 0.0))
    note = c.press(3.6)
    check("no odometry heading at all: SPACE refused in words", "refused" in note and "without a heading from /odometry/filtered" in note, note)
    for k in range(8, 16):
        c.frame(0.5 * k, 0.0, 0.0, 60.0, scan=pool_scan(7.1, 3.7, 0.0), before=[second("ODOM", 0.5 * k - 0.32, 0.0, 0.0, 0.0)])
    note = c.press(7.6)
    check("odometry heading 0.3 s old: SPACE refused in words", "refused" in note and "0.30 s away" in note, note)
    for k in range(16, 38):
        c.frame(0.5 * k, 0.0, 0.0, 60.0, scan=pool_scan(7.1, 3.7, 0.0), before=[second("ODOM", 0.5 * k - 0.03, 0.0, 0.0, 0.0)])
    note = c.press(18.6)
    for k in range(38, 40):
        c.frame(0.5 * k, 0.0, 0.0, 60.0, before=[second("ODOM", 0.5 * k - 0.03, 0.0, 0.0, 0.0)])
    for k in range(40, 45):                         # the odometry stops during the run
        c.frame(0.5 * k, 0.0, 0.0, 60.0)
        c.frame(0.5 * k + 0.36, 0.0, 0.0, 60.0, fresh=False)
    check("with it: started; when it stops during the run: pose lost, zero commands", "STARTED" in note and c.h.stopped is not None
          and c.h.stopped["kind"] == "pose lost" and "/odometry/filtered" in c.h.stopped["reason"] and c.sent[-1] == ZERO, (note, c.h.stopped))

    # An odometry reset at 12 s: both topics at zero, the map there for 6 s, then back over 2 s (12 deg between the frames)
    c = waiting_case("reset", "--pose-source", "map")
    said = {}
    for k in range(66):
        t = 0.5 * k
        back = 1.0 if t < 12.0 else min(1.0, max(0.0, (t - 18.0) / 2.0))
        odom = (0.4, -0.3, 5.0) if t < 12.0 else (0.0, 0.0, 0.0)
        c.frame(t, -2.0 * back, -1.0 * back, 12.0 * back + (5.0 if t < 12.0 else 0.0), scan=pool_scan(7.1, 3.7, 0.0),
                before=[second("ODOM", t - 0.03, *odom)])
        said[t] = [text for ok, text in c.key.checks(t + 0.1) if ok is False]
    check("the first 10 s of the two topics: not ready, in words", "watched for 5 of 10 s" in " ".join(said[5.0]) and not said[11.5], (said[5.0], said[11.5]))
    check("a reset: not ready while /map_odom rests on zero, comes back, and until 10 s after", all(said[0.5 * k] for k in range(24, 60))
          and "has not settled" in " ".join(said[17.5]) and "wait about 10 s" in " ".join(said[25.0]) and not said[31.5], {t: v for t, v in said.items() if t > 11})
    note = c.press(32.6)
    check("then it starts, with the right angle between the frames", "STARTED" in note and abs(c.h.start_press["map_turn_deg"] + 12.0) < 0.01, note)
    c = waiting_case("drifting", "--pose-source", "map")
    for k in range(24):                             # let go: 0.1 m/s and 1 deg/s, the same in both topics
        x, y, h = 0.05 * k, 0.02 * k, 0.4 * k - 5.0
        c.frame(0.5 * k, *turned.apply(x, y, h), scan=pool_scan(7.1 + x, 3.7 + y, h), before=[second("ODOM", 0.5 * k - 0.03, x, y, h)])
    note = c.press(11.6)
    check("a vessel that drifts and turns while it waits is not refused for it", "STARTED" in note, note)


def live_tests():
    print("The live program against a stand-in vessel")
    # LiDAR lost from 2 to 6 s while pose and IMU lines go on, then back
    got, summary, failed = live_run("lidar-lost", lambda t: {"lidar"} if 2.0 < t < 6.0 else set(), 9)
    zeros = [t for t, m in got if m == ZERO]
    later = [m for t, m in got if t > 4.2]
    check("A1 LiDAR lost at 2 s: first zero command by 3.8 s", not failed and zeros and 2.0 < zeros[0] < 3.8, (failed, got))
    check("A1 zeros go on during the gap, and after the LiDAR returns", len(later) > 5 and set(later) == {ZERO}, later)
    check("A1 recorded in summary.json", (summary.get("auto_stop") or {}).get("kind") == "telemetry lost", summary)
    # The network to the vessel is down from 1.5 to 3 s
    got, summary, failed = live_run("network-drop", lambda t: set(), 10, down=lambda t: 1.5 < t < 3.0)
    check("A4 a network drop does not end the bridge; commands resume", not failed and summary.get("send_errors", 0) >= 2
          and any(t > 3.0 and m != ZERO for t, m in got) and summary.get("exit_zero_sent") == 3, (failed, summary.get("send_errors")))
    got, summary, failed = live_run("closed", lambda t: set(), 60, kill_at=2.0)
    check("B6 ended by a signal: three zero commands, and the summary is written", not failed and len(got) < 20
          and [m for _, m in got[-3:]] == [ZERO] * 3 and summary.get("exit_zero_sent") == 3, (failed, got[-4:]))
    for source in ("map", "odom"):
        got, summary, failed = live_run("source-" + source, lambda t: set(), 3, source=source)
        check(f"--pose-source {source} reads that relay, and the summary names it", not failed and len(got) >= 3
              and summary.get("pose_source") == source, (failed, len(got), summary.get("pose_source")))
    header = {"pose_source": "map", "pose_topic": "/map_odom", "stamp": "receive"}
    got, summary, failed = live_run("two-relays", lambda t: set(), 8, source="map", relay=header, other=True)
    check("FR-01 a second relay on the same port changes nothing", not failed and summary.get("datagrams_ignored", 0) > 10
          and summary.get("pose_jumps") == 0 and summary["line_kinds"]["lidar"] <= 10, (failed, summary))
    with open(os.path.join(OUT, "two-relays", "decisions.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    check("FR-20 the relay's description is in the header and the summary", summary.get("relay") == header == rows[0].get("relay"),
          (summary.get("relay"), rows[0].get("relay")))
    check("FR-10 the time since the scan's stamp is logged", all("stamp_to_sent" in r["seconds"] for r in rows if r["type"] == "decision"))
    got, summary, failed = live_run("own-relay-silent", lambda t: {"pose", "lidar", "imu"} if t > 2.0 else set(), 9,
                                    relay=header, other=True, extra=("--idle-exit-s", "5"))
    zeros = [t for t, m in got if m == ZERO]
    check("FR-01 own relay silent while the other streams: first zero command by 3.8 s",
          not failed and zeros and 2.0 < zeros[0] < 3.8, (failed, got))
    got, summary, failed = live_run("wrong-relay", lambda t: set(), 8, source="odom", relay=header)
    check("FR-20 a relay with the other pose source ends the run", "not the odom pose source" in failed
          and all(m == ZERO for _, m in got), (failed, got))
    got, summary, failed = live_run("key-live", lambda t: set(), 0, keys=(
        (0.5, "K_SPACE"), (4.5, "K_SPACE"), (6.5, "K_SPACE"), (8.5, "K_SPACE"), (10.6, "K_ESCAPE")))
    phases = [[m for t, m in got if a < t < b] for a, b in ((0, 4.45), (5.1, 6.45), (6.55, 8.45), (9.1, 10.55))]
    check("SPACE in the window: zeros, policy, zeros, policy, and Esc ends it", not failed and all(len(p) >= 2 for p in phases)
          and set(phases[0]) == set(phases[2]) == {ZERO} and ZERO not in phases[1] + phases[3]
          and [m for _, m in got[-3:]] == [ZERO] * 3, (failed, got))
    check("the start, the pause and its length are in the summary", summary.get("paused") is True and summary.get("start_press")
          and abs(summary["pauses"][0]["seconds"] - 2.0) < 0.3, {k: summary.get(k) for k in ("paused", "pauses", "start_press")})
    pause = [t for t, m in got if m == ZERO and 6.4 < t][:1]
    check("the zero command follows the pause key within 0.2 s", pause and pause[0] < 6.7, pause)
    got, summary, failed = live_run("key-esc", lambda t: set(), 0, keys=((1.0, "K_ESCAPE"),))
    check("Esc before the start: zeros only, and the run identifier stays free", not failed and {m for _, m in got} == {ZERO}
          and not os.path.exists(os.path.join(OUT, "key-esc")) and any(d.startswith("key-esc-not-started") for d in os.listdir(OUT)),
          (failed, got, os.listdir(OUT)))
    got, summary, failed = live_run("layer-active", lambda t: set(), 4, extra=("--safety", "active"))
    layer = summary.get("active_layer") or {}
    check("--safety active: the layer decides on every command", not failed and len(got) >= 4
          and layer.get("decisions") == summary.get("decisions") and summary.get("shadow") is None, (failed, len(got), layer))
    for what, options in (("--server-port", ["--pose-source", "map", "--server-port", "5050"]),
                          ("--server-ip", ["--pose-source", "map", "--server-ip", "192.168.8.198"]),
                          ("--headless without --start-now", None),
                          ("--origin map with the heading from the walls", ["--heading", "walls", "--origin", "map"]),
                          ("odom with --origin map", ["--pose-source", "odom", "--origin", "map", "--heading", "received"])):
        rest = [q for q in LEG if options or q != "--start-now"]
        argv, sys.argv = sys.argv, ["udp_live_p3.py", *rest, *(options or [])]
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                live.main()
            code = None
        except SystemExit as exc:
            code = exc.code
        sys.argv = argv
        check(f"refused: {what}" + (" with --pose-source" if what.startswith("--server") else ""), code == 2, code)

    class Again:                            # every zero is followed by another Ctrl+C and `kill`
        sent = 0

        def sendto(self, data, server):
            self.sent += 1
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGTERM)

    again = Again()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            n = live.send_zero_on_exit(again, ("127.0.0.1", 9), enabled=True)
    except KeyboardInterrupt:
        n = "interrupted"
    check("B6 further signals during the zero commands: all three go out", n == 3 and again.sent == 3, (n, again.sent))
    holder = live.bind_udp("127.0.0.1", 0)
    t0, argv, sys.argv = time.monotonic(), sys.argv, ["udp_live_p3.py", "--bind-ip", "127.0.0.1", "--no-send",
                                                      "--local-port", str(holder.getsockname()[1])] + LEG
    try:
        live.main()
        refused = "no error"
    except SystemExit as exc:
        refused = str(exc)
    sys.argv = argv
    holder.close()
    check("B5 a port in use is refused before the start-up", "another program" in refused and time.monotonic() - t0 < 2.0,
          refused)


if __name__ == "__main__":
    pb.source_hashes = lambda: {}           # logging only; slow on a synced folder
    policy = pb.Policy()
    pb.Policy = lambda *a, **k: policy      # one load of the checked model for every case
    frame_tests()
    key_tests()
    walls_tests()
    map_position_tests()
    layer_brake_tests()
    speed_test()
    live_tests()
    print("[TESTS] %s" % ("PASSED" if not problems else "FAILED: " + "; ".join(problems)))
    raise SystemExit(1 if problems else 0)
