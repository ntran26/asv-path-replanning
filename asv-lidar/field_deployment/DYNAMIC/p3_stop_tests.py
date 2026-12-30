"""
Tests of the bridge's automatic stops and of its speed estimate when pose lines queue up
(FIELD_CODE_REVIEW_2026-12-23.md, A1, A2, A4-A7, B1, B3, B5 and B6), and of its choice of relay and the
safety layer's banner and braking, and of the start key (FIELD_REVIEW_2026-12-27.md, FR-01, FR-02, FR-07,
FR-08, FR-10, FR-14, FR-19 to FR-23), with the heading checked against the pool walls and corrected by them,
the position from /map_odom with the heading from the odometry, the target's hull and
the static obstacles' squares drawn from their pillars, and the scans between two decisions, which only
those two read: the stops and the start key are tested again while they stream.

    python p3_stop_tests.py

The real bridge and the deployed policy, on synthetic telemetry: first frame by frame, then the
whole live program (`udp_live_p3.main`, sending; headless, and with its window on SDL's dummy screen) against a stand-in vessel on free
loopback ports.  No field port is used (5000-5003 and 5050-5052 stay untouched).  The relay's
part (A3) is in `python field_script_tests.py relay`.  About five minutes.
"""

import contextlib
import io
import json
import math
import os
import queue
import signal
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

os.environ["SDL_VIDEODRIVER"] = "dummy"      # the window of these tests is not shown

import pygame
import udp_live_p3 as live
import p3_closed_loop as closed_loop
import p3_shadow_replay
import pool_walls
import position_check
import target_hull
import p3_bridge as pb
import numpy as np
import constants as cfg
from field_common import SECOND_POSE
from log_parser import BluefinStreamDecoder
from p3_link import PoseSync

ZERO = live.EXIT_ZERO
SCAN = "[" + ",".join(["100"] * 720) + "]"


STREAMING = [False]             # the scans between two decisions stream along, and the bridge draws a target's hull
SETUP = live.setup


LOOKS = [0]                     # how many of those scans the hull has looked at


def setup_streaming(*args, **options):
    out = SETUP(*args, **options)
    if STREAMING[0] and out[0].target_hull is None:
        out[0].target_hull = target_hull.TargetHull({"start": (5.0, 14.0), "heading_deg": 180.0, "speed_mps": 0.5}, [[(2, 9), (3, 9), (3, 10), (2, 10)]])
        look = out[0].target_hull.look

        def counted(sensor, deciding=False):
            LOOKS[0] += not deciding
            return look(sensor, deciding)

        out[0].target_hull.look = counted
    return out


live.setup = setup_streaming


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
        between = [stamp(t - 0.5 + 0.015 * i) + "SCAN" + scan for i in (1, 2, 3, 4)] if STREAMING[0] and t >= 0.5 else []    # near the last pose, so that they count
        lines = between + list(before) + ([pose(t - 0.02, x, y, heading)] if fresh else []) + [stamp(t) + scan]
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


def hull_tests():
    print("The target's hull and the static squares, drawn from their pillars")
    caster, pool = live.pb.sim_lidar.Lidar(), [(-4.6, -1.8), (9.7, -1.8), (9.7, 24.9), (-4.6, 24.9)]
    own, sheet = (5.0, 4.0), {"start": (5.0, 14.0), "heading_deg": 150.0, "speed_mps": 0.5}

    def square(x, y, turn=20.0, side=0.4):
        return target_hull.hull_polygon(x, y, turn, [(a * side / 2, b * side / 2) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])

    def follow(where, seconds, others=(), panels=(), heading_error=lambda t: 0.0, course=150.0, **options):
        """[(t, report, target's place, its scan, the frame)] per decision; `where(t)`: metres run, or None when the pillar is not seen."""
        hull, out, a = target_hull.TargetHull(sheet, panels, **options), [], math.radians(course)
        for k in range(0, int(10 * seconds), 1 if STREAMING[0] else 5):
            t = k / 10
            run = where(t)
            place = None if run is None else (5.0 + run * math.sin(a), 14.0 + run * math.cos(a))
            scene = [square(*o) for o in others] + ([square(*place)] if place else [])
            ranges = np.round(caster.scan(own, 0.0, obstacles=scene + [pool]), 1)
            frame = pb.SensorFrame(t=t, ranges=ranges, pose=(*own, heading_error(t)), ego=(0.0, 0.0, 0.0))
            if k % 5:
                hull.look(frame)
                continue
            kept = ranges.copy()
            drawn = hull.draw(frame)
            out.append((t, dict(hull.report), place, np.array_equal(kept, drawn.ranges), drawn))
        return out

    def off(row):
        return math.hypot(row[1]["pose"][0] - row[2][0], row[1]["pose"][1] - row[2][1])

    rows = follow(lambda t: 0.5 * t, 12)
    found = [r for r in rows if r[1]["state"] == "found"]
    check("a moving target gets its hull within 3 s and keeps it", len(found) >= 18 and rows[6][1]["state"] == "found" and
          all(r[1]["state"] == "found" for r in rows[6:]), [r[1]["state"] for r in rows])
    check("  its middle within 0.15 m, its heading within 12 deg", max(map(off, found)) < 0.15
          and max(abs(r[1]["pose"][2] - 150.0) for r in found) < 12.0, (max(map(off, found)), [r[1]["pose"][2] for r in found]))
    check("  the measured scan stays as it came, the drawn one is never further", all(r[3] and np.all(r[4].drawn <= r[4].ranges)
          and r[1]["beams"] == int(np.sum(r[4].drawn < r[4].ranges)) > 0 for r in found))

    states = [r[1]["state"] for r in follow(lambda t: 0.0 if t < 4 else 0.5 * (t - 4), 12)]
    check("at rest on its mark: waiting, no hull; found once it moves", set(states[:9]) <= {"waiting", "not found"} and "waiting" in states[:9]
          and states[-1] == "found", states)
    rows = follow(lambda t: 0.5 * min(t, 6.0), 14)
    turned = np.abs(np.diff([r[1]["pose"][2] for r in rows if r[1]["pose"]]))
    check("stopped: still found, on the sheet's heading, without a jump", rows[-1][1]["state"] == "found"
          and abs(rows[-1][1]["pose"][2] - 150.0) < 1.0 and turned.max() <= 0.5 * target_hull.TURN_DPS + 1e-6, (rows[-1][1], turned.max()))
    rows = follow(lambda t: 0.5 * t, 9, course=165.0)
    check("on another course than the sheet's: the hull takes the course", abs(rows[-1][1]["pose"][2] - 165.0) < 8.0, rows[-1][1]["pose"])

    rows = follow(lambda t: None if 5 < t < 9 else 0.5 * t, 13)
    states = {r[0]: r[1]["state"] for r in rows}
    check("lost: kept for 2 s, then no hull, then found again", [states[t] for t in (5, 5.5, 7, 7.5, 8.5)] ==
          ["found", "kept", "kept", "lost", "lost"] and states[10] == "found", states)
    check("  a lost target has no drawn scan", all(r[4].drawn is None for r in rows if r[1]["state"] == "lost"))
    states = {r[0]: r[1]["state"] for r in follow(lambda t: None if t > 5 else 0.5 * t, 9, hold_s=1.0)}
    check("  --hull-hold-s 1: kept for 1 s", states[6] == "kept" and states[6.5] == "lost", states)

    beside = [(5.0 + 3 * math.sin(math.radians(150)) + 0.8, 14.0 + 3 * math.cos(math.radians(150)) + 0.3)]
    rows = follow(lambda t: 0.5 * t, 14, others=beside)
    check("passing a pillar 0.85 m off its line: the hull stays with the target", max(off(r) for r in rows if r[1]["pose"]) < 0.3
          and sum(r[1]["pose"] is not None for r in rows) > 20, [round(off(r), 2) for r in rows if r[1]["pose"]])
    for name, error in (("a true heading", lambda t: 0.0), ("a heading late by up to 10 deg", lambda t: -10.0 * math.exp(-(t - 8) ** 2 / 4)),
                        ("a heading drifting 1 deg/s", lambda t: 1.0 * t - 6.0), ("a frame that turns by 13 deg in 3 s", lambda t: 4.3 * min(max(t - 6.0, 0.0), 3.0)),
                        ("and by 20 deg in 2 s", lambda t: 10.0 * min(max(t - 6.0, 0.0), 2.0))):
        states = {r[1]["state"] for r in follow(lambda t: None, 14, others=[(5.6, 13.0), (6.0, 11.0), (5.0, 14.0)], heading_error=error)}
        check(f"pillars at rest on the mark and the line never get a hull, with {name}", not states & {"found", "kept", "lost"}, states)

    hull = target_hull.TargetHull(sheet)
    ranges = np.round(caster.scan(own, 0.0, obstacles=[square(5.0, 13.0), pool]), 1)
    paths = []
    for k, error in enumerate([0.0] * 21 + [1.5] * 4 + [0.0] + [3.0] * 4 + [0.0]):       # the received heading's, in the scans between
        frame = pb.SensorFrame(t=0.1 * k, ranges=ranges, pose=(*own, error if k % 5 else 0.0), ego=(0.0, 0.0, 0.0))
        (hull.look if k % 5 else hull.draw)(frame)
        paths.append(len(hull.others[0].path))
    check("a scan between two decisions counts while the heading is right to 2 deg, and is left out otherwise",
          paths[25] - paths[20] == 5 and paths[30] - paths[25] == 1, paths[15:])

    # The static obstacles: marks as squares of 1 m, their pillars up to 0.5 m off.
    def mark(x, y):
        return square(x, y, 0.0, 1.0)

    def squares(rows):
        return [r[1]["squares"] for r in rows]

    def places(rows, i):
        return [s[i]["place"] for s in squares(rows) if s[i]["place"] is not None]

    marks, stands = [mark(2.0, 9.0), mark(7.5, 12.0)], [(2.3, 9.4), (7.2, 11.8)]
    for side in (0.25, 0.4, 0.5):
        rows = follow(lambda t: 0.5 * t, 10, others=[(*p, 20.0, side) for p in stands], panels=marks, static_pillar_m=side)
        worst = max(math.dist(p, stands[i]) for i in (0, 1) for p in places(rows, i))
        drawn = target_hull.shapes(rows[-1][1])
        widths = [np.ptp(np.array(c), axis=0).round(6).tolist() for kind, c in drawn if kind == "square"]
        check(f"static pillars of {side:g} m: 1 m squares within 1.5 s, 0.1 m from the pillars, not at the marks",
              all(s["state"] == "found" for s in squares(rows)[3]) and worst < 0.11 and widths == [[1.0, 1.0]] * 2, (worst, widths))
        check("  the target keeps its hull", rows[-1][1]["state"] == "found" and drawn[0][0] == "hull" and off(rows[-1]) < 0.15, rows[-1][1]["pose"])
    worst = max(math.dist(p, stands[i]) for side in (0.25, 0.5) for i in (0, 1) for p in places(
        follow(lambda t: None, 6, others=[(*p, 20.0, side) for p in stands], panels=marks), i))
    check("  set to 0.4 m with pillars of 0.25 or 0.5 m: within 0.15 m", worst < 0.15, worst)
    rows = follow(lambda t: None, 6, others=[(*stands[0], 20.0, 0.4)], panels=marks)
    check("a mark without a pillar gets no square, nor do marks that are not given", not places(rows, 1) and rows[-1][4].drawn is not None
          and "squares" not in follow(lambda t: None, 2, others=[stands[0]])[-1][1])
    check("  the log's shapes are the drawn ones", [k for k, _ in target_hull.shapes(json.loads(json.dumps(rows[-1][1])))] == ["square"])
    hull, frames, seen_until = target_hull.TargetHull(sheet, marks[:1]), [], 3.0
    for k in range(40):                             # unseen from 3 s to 15 s, then seen 0.3 m away
        scene = [square(*stands[0])] if 0.5 * k < seen_until else [square(stands[0][0] + 0.3, stands[0][1])] if k >= 30 else []
        ranges = np.round(caster.scan(own, 0.0, obstacles=scene + [pool]), 1)
        hull.draw(pb.SensorFrame(t=0.5 * k, ranges=ranges, pose=(*own, 0.0), ego=(0.0, 0.0, 0.0)))
        frames.append(hull.report["squares"][0])
    path = np.array([f["place"] for f in frames if f["place"]])
    check("unseen: the square stays where it was; seen elsewhere: it goes there in steps of 0.2 m at most", frames[29]["state"] == "kept"
          and frames[29]["place"] == frames[6]["place"] and np.hypot(*np.diff(path, axis=0).T).max() <= 0.2 + 1e-9
          and abs(path[-1][0] - stands[0][0] - 0.3) < 0.1, (frames[29], path[-1]))
    for where, run, spot in (("passes a mark without a pillar, 0.4 m off", lambda t: 0.5 * t, 3.0), ("slowly", lambda t: 0.25 * t, 1.5)):
        near = (5.0 + spot * math.sin(math.radians(150)) + 0.35, 14.0 + spot * math.cos(math.radians(150)) + 0.2)
        rows = follow(run, 14, panels=[mark(*near)])
        check(f"the target {where}: no square", not places(rows, 0), places(rows, 0)[:3])
    near = (5.0 + 2 * math.sin(math.radians(150)) + 0.85, 14.0 + 2 * math.cos(math.radians(150)) + 0.5)
    rows = follow(lambda t: 0.5 * t, 14, others=[near], panels=[mark(near[0] - 0.4, near[1] - 0.2)])
    check("the target passes a pillar 1 m off its line: square and hull keep to their own", max(math.dist(p, near) for p in places(rows, 0)) < 0.2
          and max(off(r) for r in rows if r[1]["pose"]) < 0.3 and sum(r[1]["pose"] is not None for r in rows) > 15,
          (max(math.dist(p, near) for p in places(rows, 0)), [round(off(r), 2) for r in rows if r[1]["pose"]]))
    rows = follow(lambda t: 0.0 if t < 6 else 0.5 * (t - 6), 14, panels=[mark(5.9, 14.4)])
    check("a target waiting 1 m from a mark without a pillar: no square left once it is found", rows[-1][1]["state"] == "found"
          and squares(rows)[-1][0]["place"] is None, squares(rows)[-1])

    # The whole bridge on one field case, the target and the static obstacles seen as pillars.
    seen, handlers, draw, setup = [], [], target_hull.TargetHull.draw, live.setup

    if STREAMING[0]:
        return

    def spy(self, sensor):
        out = draw(self, sensor)
        seen.append((sensor.ranges.copy(), out.drawn))
        return out

    def keep(*args, **options):
        handlers.append(setup(*args, **options))
        return handlers[-1]

    target_hull.TargetHull.draw, live.setup = spy, keep
    try:
        rows = [closed_loop.run(("hard_4", 0.0, 0.0, 0, "bridge", "received", 0.0, {"pillar": 0.4, "losses": "none", "beside": 0.0, "static": 0.4}, extra))
                for extra in (["--target-hull"], [])]
    finally:
        target_hull.TargetHull.draw, live.setup = draw, setup
    logs = [[json.loads(line) for line in open(os.path.join(h[1], "decisions.jsonl"), encoding="utf-8")] for h in handlers]
    on, plain = [[r for r in log if r.get("type") == "decision"] for log in logs]
    check("hard_4 through the bridge: hull and squares drawn, none exchanged", rows[0]["hull"].get("found", 0) > 20
          and len(rows[0]["squares_found"]) == 3 and rows[0]["hull_on_other"] == rows[0]["square_on_target"] == 0 and rows[0]["bridge_errors"] == 0, rows[0])
    check("  the log has the measured scan and the hull beside it", len(on) == len(seen) and all(
        np.allclose(r["sensor"]["ranges"], s[0], atol=1e-3) and r["target_hull"]["state"] for r, s in zip(on, seen)), (len(on), len(seen)))
    again = [pb.logged_sensor(r).drawn for r in on]
    check("  the log gives the drawn scan back", all((a is None) == (s[1] is None) and (a is None or np.allclose(a, s[1], atol=1e-3))
                                                      for a, s in zip(again, seen)))
    check("  without the option there is no hull in the log or its header", plain and not any("target_hull" in r for r in plain)
          and "target_sheet" not in json.dumps(logs[1][0]))
    panel = ["\n".join(live.status_lines(h[0], run_id="r", geometry="g", safety="off", send=True, stats={"lines": 0, "backlog_frames": 0},
                                         pose_sync=PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS)))) for h in handlers]
    check("  the panel names the hull's state and the squares, only with the option", "target hull" in panel[0].lower() and "static squares" in panel[0]
          and "target hull" not in panel[1].lower() and "static squares" not in panel[1], panel)
    parse = live.build_parser().parse_args
    check("--target-hull without a field case is refused", "field case" in live.target_hull_problem(parse(LEG + ["--target-hull"]))
          and not live.target_hull_problem(parse(["--scenario", "easy_1", "--target-hull"])) and not live.target_hull_problem(parse(LEG)))


def between_tests():
    """The scans between two decisions: they find the pillars, and nothing else in the bridge changes."""
    print("Ten scans a second for the hull, two for the policy")
    folder = tempfile.mkdtemp(prefix="p3_between_")
    with contextlib.redirect_stdout(io.StringIO()):
        closed_loop.run(("hard_4", 0.0, 0.0, 0, "bridge", "received", 0.0,
                         {"pillar": 0.4, "losses": "july", "beside": 0.0, "static": 0.4, "scans": 10, "keep": folder}, ["--target-hull"]))
    with open(os.path.join(folder, "hard_4-0", "telemetry.log"), encoding="utf-8") as fh:
        ten = [line.rstrip("\n") for line in fh if line.startswith("[")]
    two = [line for line in ten if "]SCAN[" not in line]
    check("a run's telemetry.log holds every scan", len(ten) - len(two) > 3.9 * sum("][" in line for line in two) > 200, (len(ten), len(two)))

    def replay(name, lines, *extra, waiting=0, idle=False):
        """The decisions on these lines.  `waiting`: so many lines are received before their frames are handled;
        `idle`: the scans between are looked at as soon as the live loop has time."""
        args = live.build_parser().parse_args(["--scenario", "hard_4", "--safety", "off", "--headless", "--run-id", name, "--out-dir", folder, *extra])
        sent, held = [], []
        with contextlib.redirect_stdout(io.StringIO()):
            handler, run_dir, _ = live.setup(args)
            sync = PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS))
            for i, line in enumerate(lines + [""]):
                frame = handler.take(line, 0.0, sync)
                if frame is not None:
                    held.append(frame)
                if i % (waiting + 1) and i < len(lines):
                    continue
                for frame in held:
                    handler.handle(frame, fresh=True, pose_age_s=0.0, pose_wait_s=0.0, t_release=0.0, send=lambda m: sent.append(m) or True)
                held = []
                if idle and handler.target_hull is not None:
                    handler.look_between()
            handler.close()
        with open(os.path.join(run_dir, "decisions.jsonl"), encoding="utf-8") as fh:
            rows = [r for r in map(json.loads, fh) if r["type"] == "decision"]
        return rows, sent, handler

    def equal(a, b, *keys):
        return len(a[0]) == len(b[0]) > 40 and all(p[k] == q[k] for p, q in zip(a[0], b[0]) for k in keys)

    whole = ("k", "sensor", "observation", "action", "command", "sent_message", "telemetry", "other_lines")
    plain = [replay(f"plain-{n}", lines) for n, lines in ((2, two), (10, ten))]
    check("without --target-hull the lines between change nothing", equal(*plain, *whole) and plain[0][1] == plain[1][1]
          and not plain[1][2].between and plain[1][2].line_kinds["scan between"] == len(ten) - len(two))
    a, b = (replay(f"hull-{n}", lines, "--target-hull") for n, lines in ((2, two), (10, ten)))
    check("with it: the same decisions on the same measured scans", equal(a, b, "k", "sensor", "telemetry", "other_lines"))
    drawn = [[r["target_hull"].get("beam_index") for r in run[0]] for run in (a, b)]
    check("  four more scans per decision, and other beams drawn", all(len(r["target_hull"]["seconds_between"]) == 4 for r in b[0][1:])
          and "seconds_between" not in str(a[0][-1]["target_hull"]) and drawn[0] != drawn[1], [len(r["target_hull"].get("seconds_between", ())) for r in b[0]])
    first = [next(r["k"] for r in run[0] if r["target_hull"]["pose"]) for run in (a, b)]
    check("  the hull is there no later than with two scans a second", first[1] <= first[0], first)
    pure = [[{k: v for k, v in r["target_hull"].items() if not k.startswith("seconds")} for r in run[0]] for run in
            (b, replay("backlog", ten, "--target-hull", waiting=60), replay("idle", ten, "--target-hull", idle=True))]
    check("a backlog of 3 s, or looking at them at once: the same shapes in the same decisions", pure[0] == pure[1] == pure[2])
    again = replay("again", [q for q in open(os.path.join(folder, "hull-10", "telemetry.log"), encoding="utf-8").read().split("\n") if q.startswith("[")],
                   "--target-hull")
    check("telemetry.log gives the same decisions again", equal(b, again, *whole) and pure[0] == [
        {k: v for k, v in r["target_hull"].items() if not k.startswith("seconds")} for r in again[0]] and b[1] == again[1])

    broken = []
    for i, line in enumerate(ten):
        broken.append(line)
        if i % 40 == 7:
            broken += [line[:17] + "SCAN[1,2,3]", line[:17] + "SCAN[]", line[:17] + "SCAN[a,b]", "[99:99:99.999999]SCAN" + SCAN]
    c = replay("broken", broken, "--target-hull")
    check("unreadable SCAN lines are left out", equal(b, c, "k", "sensor") and c[2].errors == 0 and c[1] == b[1], c[2].errors)
    look, args = target_hull.TargetHull.look, []

    def failing(self, sensor, deciding=False):
        if not deciding:
            raise ValueError("a test")
        return look(self, sensor, deciding)

    target_hull.TargetHull.look = failing
    try:
        c = replay("failing", ten, "--target-hull")
    finally:
        target_hull.TargetHull.look = look
    check("an error in such a scan sends no command and ends nothing: as with two scans a second", equal(a, c, *whole) and c[1] == a[1] and c[2].errors == 0)

    for name, lines, rate, text in (("start-2", two, 2, "WARNING: hull and squares from 2 scans/s only"), ("start-10", ten, 10, "hull and squares from 10 scans/s")):
        args = live.build_parser().parse_args(["--scenario", "hard_4", "--safety", "off", "--headless", "--run-id", name, "--out-dir", folder, "--target-hull"])
        with contextlib.redirect_stdout(io.StringIO()):
            handler, _, _ = live.setup(args)
            sync = PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS))
            key = live.StartKey(handler, HEARD, sync, live.Watchdog(handler, 1.5), lambda m: True)
            key.ready = True
            for i, line in enumerate(lines[:80 if rate == 10 else 48]):
                frame = handler.take(line, 0.05 * i, sync)
                if frame is not None:
                    key.look(frame, True, 0.05 * i)
        said = [t for ok, t in key.checks(4.0) if ok is None]
        check(f"before SPACE the panel tells {rate} scans a second" + ("" if rate == 10 else ", with a warning that does not block the start"),
              any(text in t for t in said) and ("--all-scans" in key.banner()[0]) == (rate == 2), (said, key.banner()))
    check("  and during the run", "[10 scans/s]" in b[2].target_hull.say()[0] and "[2 scans/s]" in a[2].target_hull.say()[0], b[2].target_hull.say()[0])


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
            elif STREAMING[0] and "imu" not in silent:      # it goes on when the LiDAR lines are lost
                lines.append(("between", stamp(0.1 * (k - k % 5) + 0.015 * (1 + k % 5)) + "SCAN" + SCAN))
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
             keys=(), by_hand=False):
    """`udp_live_p3.main` against the stand-in vessel; `down(t)`: the network is unreachable then;
    `kill_at`: SIGTERM arrives this many seconds after the first command; `source`: the link is
    chosen with --pose-source, its relay port moved to the stand-in's; `relay`: the stand-in's #RELAY
    description; `other`: a second relay streams to the same port; `keys`: with the window, and these
    keys pressed so many seconds after the first command; `by_hand`: a leg started as on the water, with CONFIG."""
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
    leg = [*LEG[:4], "--safety", "off"] if by_hand else [q for q in LEG if not keys or q not in ("--headless", "--start-now")]
    argv, sys.argv = sys.argv, ["udp_live_p3.py", *link, "--local-port", "0",
                                "--bind-ip", "127.0.0.1", "--run-id", name, "--out-dir", OUT,
                                "--max-frames", str(frames)] + leg + list(extra)
    out = io.StringIO()
    live.socket.socket = Flaky
    vars(live).update(PLAN)
    try:
        with contextlib.redirect_stdout(out):
            live.main(by_hand)
        failed = ""
    except BaseException as exc:
        failed = repr(exc)
    finally:
        live.socket.socket, sys.argv = real, argv
        live.RELAY_PORTS.update(relays)
        vars(live).update(CONFIG_AS_WRITTEN)
    time.sleep(0.3)
    vessel.over.set()
    vessel.join(2.0)
    path = os.path.join(OUT, name, "summary.json")
    summary = json.load(open(path)) if os.path.exists(path) else {}
    return vessel.got, summary, failed


def queue_tests():
    """After Esc: the shadow layer finishes what it has not looked at, and the terminal says how much that is."""
    print("The shadow layer's queue at the end of a run")
    for left in (3, 0):
        sink = live.WorkerShadow.__new__(live.WorkerShadow)
        sink.inbox, sink.outbox, sink.last, sink.done, sink.mismatches, sink.waiting = queue.Queue(), queue.Queue(), {}, None, 0, 0
        late = [{"type": "shadow"}] * left + [{"type": "done", "decisions": 5}]

        def alive():
            while late:
                sink.outbox.put(late.pop(0))
            return True

        sink.process = SimpleNamespace(is_alive=alive, join=lambda timeout: None)
        item, pb.shadow_item, said = pb.shadow_item, lambda decision: decision, io.StringIO()
        try:
            for k in range(5):
                sink(k)
        finally:
            pb.shadow_item = item
        for _ in range(5 - left):
            sink.outbox.put({"type": "shadow"})
        with contextlib.redirect_stdout(said):
            totals = sink.close()
        check(f"{left} of 5 decisions left: " + ("said once, then waited for" if left else "nothing is said"),
              said.getvalue().count("still has 3 decisions") == int(left > 0) and bool(said.getvalue()) == bool(left) and sink.waiting == 0
              and totals["decisions"] == 5, (said.getvalue(), sink.waiting, totals))


def config_tests():
    print("CONFIG: a run started by hand needs the case only")

    class Known(Exception):
        """The options are settled; nothing is opened yet."""

    def port(*_):
        raise Known

    def started(*argv, by_hand=True, **config):
        """(options, terminal) of a start with these words and values in CONFIG; options None: refused."""
        old, real, say, line, seen = {k: getattr(live, k) for k in config}, live.bind_udp, live.say_settings, sys.argv, []
        vars(live).update(config)
        live.bind_udp, live.say_settings = port, lambda args, given: (seen.append(args), say(args, given))
        sys.argv, out = ["udp_live_p3.py", *argv], io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                live.main(by_hand)
        except Known:
            return seen[0], out.getvalue()
        except SystemExit as exc:
            return None, f"{out.getvalue()}{exc}"
        finally:
            vars(live).update(old, bind_udp=real, say_settings=say)
            sys.argv = line

    plan = dict(PLAN, OUT_DIR=tempfile.mkdtemp(prefix="p3_config_"))
    other = dict(plan, CASE="hard_4", POSE_SOURCE="map", HEADING="walls", CORRECT_HEADING=True, SAFETY="active", SEND=False, TARGET_HULL=False,
                 PILLAR_SIDE=0.3, STATIC_PILLAR_SIDE=0.5, SQUARE_SIDE=0, STOP_AT_GOAL=False, RECORD_VIDEO=False, RUDDER_SIGN=1, LOCAL_PORT=5004,
                 POSE_MAP="july", WATCHDOG_S=3, MAX_STALE_FRAMES=5, HULL_HOLD_S=1, ESTOP_MAX_BRAKE_S=4)
    table = live.config_table()
    check("the tests know every name of CONFIG", set(plan) == set(table), set(plan) ^ set(table))

    def runs(want, *argv, config=plan, **changed):
        args, said = started(*argv, **dict(config, **changed))
        got = {k: getattr(args, k) for k in want} if args else said
        return got == want, got

    first = dict(scenario="easy_1", pose_source="odom", server_ip="127.0.0.1", server_port=5052, heading="received", correct_heading=False,
                 safety="shadow", no_send=False, target_hull=True, pillar_side=0.4, static_pillar_side=0.4, square_side=1.0, stop_at_goal=True,
                 record_video=True, rudder_sign=-1, local_port=5003, pose_map="nov2026", run_id="easy_1-r1", start_now=False)
    check("no word: the case and every setting of CONFIG", *runs(first))
    check("one word: another case", *runs(dict(first, scenario="hard_3", run_id="hard_3-r1"), "hard_3"))
    check("  the same by --scenario", *runs(dict(first, scenario="hard_3", run_id="hard_3-r1"), "--scenario", "hard_3"))
    check("  and one setting changed", *runs(dict(first, scenario="hard_3", run_id="hard_3-r1", correct_heading=True), "hard_3", "--correct-heading"))
    changed = {option: (not other[k]) if k == "SEND" else other[k] for k, (option, _) in table.items() if k not in ("OUT_DIR", "RUN_PREFIX")}
    check("every other value of CONFIG arrives", *runs(dict(changed, scenario="hard_4", server_port=5051), config=other))
    words = ["easy_1", "--pose-source", "odom", "--heading", "received", "--no-correct-heading", "--safety", "shadow", "--send", "--target-hull",
             "--pillar-side", "0.4", "--static-pillar-side", "0.4", "--square-side", "1", "--stop-at-goal", "--record-video", "--rudder-sign", "-1",
             "--local-port", "5003", "--pose-map", "nov2026", "--watchdog-s", "1.5", "--max-stale-frames", "3", "--hull-hold-s", "2",
             "--estop-max-brake-s", "8"]
    check("the command line wins over every one of them", *runs(dict(first, watchdog_s=1.5, max_stale_frames=3, hull_hold_s=2.0, estop_max_brake_s=8.0),
                                                                *words, config=other))
    check("the off switches", *runs(dict(first, target_hull=False, stop_at_goal=False, record_video=False, no_send=True), "--no-target-hull",
                                    "--no-stop-at-goal", "--no-record-video", "--no-send"))
    check("  --shadow is --no-send still", *runs(dict(first, no_send=True), "--shadow"))
    check("  and --no-correct-heading", *runs(dict(first, correct_heading=False), "--no-correct-heading", CORRECT_HEADING=True))

    for what, argv, want in (("--start and --goal", ["--start", "5,2", "--goal", "5,22"], dict(start="5,2", run_id="open-r1")),
                             ("--layout", ["--layout", "L1"], dict(layout="L1", run_id="L1-r1")),
                             ("--case", ["--case", "P2-L1-HO-FIX-03"], dict(case="P2-L1-HO-FIX-03", run_id="P2-L1-HO-FIX-03-r1")),
                             ("--test-case", ["--test-case", "1"], dict(test_case=1, run_id="july-1-r1"))):
        check(f"{what} in place of the case, without the hull", *runs(dict(first, scenario=None, target_hull=False, **want), *argv))
    check("a test set case by name: without the hull", *runs(dict(first, scenario="P2-L1-HO-FIX-03", target_hull=False, run_id="P2-L1-HO-FIX-03-r1"),
                                                            "P2-L1-HO-FIX-03"))
    args, said = started("--layout", "L1", "--target-hull", **plan)
    check("  the hull asked for without a field case: refused as before", args is None and "needs a field case" in said, said)
    check("an own server in place of the pose source, and the port of before", *runs(
        dict(first, pose_source=None, server_ip="192.168.8.198", server_port=5050, local_port=5000), "--server-ip", "192.168.8.198"))
    check("  the same by --server-port", *runs(dict(first, pose_source=None, server_port=5051, local_port=5002), "--server-port", "5051", "--local-port", "5002"))
    check("--origin map: the map source and the received heading", *runs(dict(first, pose_source="map", server_port=5051, origin="map"), "--origin", "map",
                                                                       HEADING="walls", CORRECT_HEADING=True))

    bench = dict(pose_source=None, local_port=5000, server_port=5050, target_hull=False, stop_at_goal=False, run_id=None, scenario="hard_3", rudder_sign=-1)
    check("--start-now: without CONFIG", *runs(bench, "hard_3", "--start-now", config=other))
    before = vars(live.build_parser().parse_args([]))
    args, _ = started("hard_3", by_hand=False, **other)
    vars(live).update(other), (after := vars(live.build_parser().parse_args([]))), vars(live).update(CONFIG_AS_WRITTEN)
    check("the tests and replays do not see it: main() and build_parser()", before == after and {k: getattr(args, k) for k in bench} == bench, (before, after, args))

    names = list(live.config_table()["CASE"][1])
    check("the 15 field cases", names == [f"{level}_{n}" for level in ("easy", "medium", "hard") for n in range(1, 6)], names)
    for name, value, says in (("CASE", "easy1", "'hard_5'"), ("CASE", "easy_6", "'easy_5'"), ("POSE_SOURCE", "odometry", "'map', 'odom'"),
                              ("HEADING", "wall", "'received', 'walls'"), ("CORRECT_HEADING", "yes", "True, False"), ("SAFETY", "on", "'shadow', 'active', 'off'"),
                              ("SEND", 0, "True, False"), ("PILLAR_SIDE", 0, "above 0"), ("SQUARE_SIDE", -1, "0 or more"), ("WATCHDOG_S", "1.5", "0 or more"),
                              ("OUT_DIR", "", "folder"), ("RUN_PREFIX", "T1/", "without /"), ("RUDDER_SIGN", 0, "-1, 1"), ("LOCAL_PORT", 5003.0, "whole number"),
                              ("POSE_MAP", "nov", "'july', 'nov2026'"), ("MAX_STALE_FRAMES", 2.5, "whole number"), ("ESTOP_MAX_BRAKE_S", float("nan"), "above 0")):
        args, said = started(**dict(plan, **{name: value}))
        check(f"wrong in CONFIG: {name} = {value!r}", args is None and "CONFIG" in said and f"{name} = {value!r}" in said and says in said, said)
    for argv in (["easy1"], ["hard_6"], ["--scenario", "hard_6"], ["hard_3", "--scenario", "easy_1"], ["hard_3", "--layout", "L1"]):
        args, said = started(*argv, **plan)
        check(f"wrong on the command line: {' '.join(argv)}", args is None and ("hard_5" in said or "give one" in said), said)

    for name in ("easy_1-r1", "easy_1-r3", "easy_1-r7-not-started-101500", "T1-easy_1-r4", "easy_11-r9", "easy_1-r2-L"):
        os.makedirs(os.path.join(plan["OUT_DIR"], name))
    check("the run's number follows the highest in the folder", *runs(dict(run_id="easy_1-r4")))
    check("  with a prefix", *runs(dict(run_id="T1-easy_1-r5"), RUN_PREFIX="T1-"))
    check("  with the safety layer in control: -L", *runs(dict(run_id="easy_1-r4-L"), "--safety", "active"))
    check("  and --run-id as given", *runs(dict(run_id="my-run"), "--run-id", "my-run", RUN_PREFIX="T1-"))

    _, said = started("hard_3", "--safety", "active", "--ego-jump-m", "0.5", **plan)
    marked = [line.split("]", 1)[1][3:20].strip() for line in said.splitlines() if line.startswith("[P3] * ") and "also" not in line]
    check("all settings in the terminal, those of the command line marked", marked == ["case", "safety layer"] and "--ego-jump-m 0.5" in said
          and all(q in said for q in ("odom, relay 127.0.0.1:5052", "wall correction  off", "commands         sent", "hard_3-r1-L")), said)
    c = waiting_case("config-panel")
    args, _ = started("hard_3", "--no-send", "--correct-heading", **plan)
    c.h.settings, c.h.last = live.settings_lines(args), None
    panel = live.status_lines(c.h, run_id="r", geometry="g", safety="shadow", send=False, stats={"lines": 0, "backlog_frames": 0}, pose_sync=c.sync)
    check("  and on the panel until the start", panel[:2] == ["CASE hard_3 | x, y ODOM | heading WALLS, wall correction ON",
                                                                "safety SHADOW | hull ON | commands NOT SENT"], panel)


# The tests' own CONFIG, whatever the file says
PLAN = dict(CASE="easy_1", POSE_SOURCE="odom", HEADING="received", CORRECT_HEADING=False, SAFETY="shadow", SEND=True, TARGET_HULL=True,
            PILLAR_SIDE=0.4, STATIC_PILLAR_SIDE=0.4, SQUARE_SIDE=1.0, STOP_AT_GOAL=True, RECORD_VIDEO=True, OUT_DIR="p3_runs", RUN_PREFIX="",
            RUDDER_SIGN=-1, LOCAL_PORT=5003, POSE_MAP="nov2026", WATCHDOG_S=1.5, MAX_STALE_FRAMES=3, HULL_HOLD_S=2.0, ESTOP_MAX_BRAKE_S=8.0)
CONFIG_AS_WRITTEN = {name: getattr(live, name) for name in live.config_table()}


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


def correction_tests():
    print("--correct-heading: the heading follows the pool walls during the run")
    turned = pb.PoseTransform(60.0, 3.0, -2.0)      # the odometry's frame -> the map's, as above

    def run(name, *extra, source="odom", drift=0.0, jump=None, at_rest=False, scans=lambda n, scan: scan, fresh=lambda n: True, steps=40):
        """A leg up the pool; the odometry's heading is `drift` deg/s ahead of the true one and `jump` = (step, deg) further, its x and y
        are steps along that heading.  [(true x, y, heading, pose used, ego, correction record)] per decision from SPACE on."""
        c = waiting_case(f"correct-{name}", "--pose-source", source, *extra)
        rows, ox, oy, was, wait = [], 0.0, 0.0, (0.0, 0.0), 22
        for k in range(wait + steps):
            n, t = max(0, k - wait + 1), 0.5 * k
            y, h = (0.0, 0.0) if at_rest else (STEP * 0.95 * n, 6.0 * math.sin(0.3 * n))
            x = 0.0 if at_rest else 0.3 * math.sin(0.2 * n)
            off = drift * 0.5 * n + (jump[1] if jump and n >= jump[0] else 0.0)
            a, dx, dy = math.radians(off), x - was[0], y - was[1]
            ox, oy, was = ox + dx * math.cos(a) + dy * math.sin(a), oy - dx * math.sin(a) + dy * math.cos(a), (x, y)
            scan = scans(n, pool_scan(5.0 + x + 0.63 * math.sin(math.radians(h)), 2.0 + y + 0.63 * math.cos(math.radians(h)), h))
            if source == "map":
                c.frame(t, *turned.apply(x, y, h), scan=scan, before=[second("ODOM", t - 0.03, ox, oy, h + off)])
            else:
                c.frame(t, ox, oy, h + off, scan=scan, fresh=fresh(n), before=[second("MAP", t - 0.03, *turned.apply(x, y, h))])
            if k == wait - 1:
                note = c.press(t + 0.1)
                assert "STARTED" in note, note
            if n:
                rows.append((5.0 + x, 2.0 + y, h, c.h.bridge.env.estimated_pose()))
        with open(os.path.join(c.run_dir, "decisions.jsonl"), encoding="utf-8") as fh:
            logged = [q for q in map(json.loads, fh) if q["type"] == "decision"]
        return c, rows, logged

    on, wrap = "--correct-heading", pool_walls.wrap
    place = lambda rows: max(math.hypot(p[0] - x, p[1] - y) for x, y, _, p in rows)
    heading = lambda rows, first=0: max(abs(wrap(p[2] - h)) for _, _, h, p in rows[first:])
    ego = lambda logged: np.array([q["sensor"]["ego"] for q in logged])

    check("off by default, and then not in the log", not live.build_parser().parse_args([]).correct_heading)
    argv, sys.argv = sys.argv, ["udp_live_p3.py", "--origin", "map", "--pose-source", "map", on] + LEG
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            live.main()
        refused = False
    except SystemExit as exc:
        refused = exc.code == 2
    sys.argv = argv
    check("not with --origin map", refused)

    kept = {}
    for source in ("odom", "map"):
        plain, off, off_log = run(f"{source}-off", source=source, drift=0.35)
        kept[source], rows, logged = run(f"{source}-on", on, source=source, drift=0.35)
        # The median is 1.25 s old: 0.44 deg behind this drift, which is 0.15 m over the leg.
        check(f"{source}, 21 deg of drift in 60 s: heading within 1 deg and position within 0.2 m (without: beyond 5 deg)",
              heading(rows) < 1.0 and place(rows) < 0.2 and heading(off) > 5.0 and "heading_correction" not in off_log[0], (heading(rows), place(rows), heading(off)))
        same = np.abs(ego(logged) - ego(off_log)).max(axis=0)
        if source == "odom":
            check("  without it the position is off by more than 0.8 m; surge, sway and yaw rate are the same to the last digit", place(off) > 0.8 and not same.any(), (place(off), same))
            straight = ego(logged)
        else:
            check("  yaw rate the same to the last digit; surge and sway within 0.02 m/s of the odometry's", same[2] == 0.0
                  and np.abs(ego(logged) - straight)[1:, :2].max() < 0.02 < np.abs(ego(off_log) - straight)[1:, :2].max(), (same, np.abs(ego(logged) - straight).max(axis=0)))
        said = " ".join(live.status_lines(kept[source].h, run_id="", geometry="", safety="", send=False, stats={"lines": 0, "backlog_frames": 0}, pose_sync=kept[source].sync))
        last = logged[-1]["heading_correction"]
        check("  the correction is in the log of each decision and on the panel", all("heading_correction" in q for q in logged) and abs(last["deg"] + 7.0) < 1.0
              and f"heading correction by the walls {last['deg']:+.1f} deg" in said and "KEPT" not in said, (last, said))

    for source in ("odom", "map"):
        c, rows, logged = run(f"jump-{source}", on, source=source, jump=(10, 6.0), at_rest=True, steps=20)
        moved = max(math.hypot(a[3][0] - b[3][0], a[3][1] - b[3][1]) for a, b in zip(rows, rows[1:]))
        check(f"{source}: the heading jumps by 6 deg at rest: it comes back within 6 decisions, x and y do not move", moved < 1e-6 and heading(rows[:9]) < 0.3
              and heading(rows, 15) < 0.3 and heading(rows) > 5.0, (moved, [round(r[3][2], 2) for r in rows]))

    other = lambda turn: pool_scan(5.0, 6.0, turn)
    for what, bad, limit in (("one wrong wall, 6 deg off", {12: 6.0}, 0.3), ("one wrong wall, 30 deg off", {12: 30.0}, 0.3), ("two wrong walls, 6 deg off", {12: 6.0, 14: 6.0}, 0.3),
                             ("five wrong walls in a row, 15 deg off", {n: 15.0 for n in range(12, 17)}, 0.3), ("no walls in four scans", {n: None for n in range(12, 16)}, 0.3)):
        c, rows, logged = run(what.replace(" ", "-"), on, at_rest=True, steps=24, scans=lambda n, scan: scan if n not in bad else SCAN if bad[n] is None else other(bad[n]))
        check(f"{what}: the heading stays within {limit:g} deg", heading(rows) < limit, heading(rows))
    problems_said = [q["heading_correction"]["problem"] for q in logged]
    check("  kept without walls and until four of six scans show them again, counted, and said", problems_said[11:15] == ["no pool walls in the scan"] * 4
          and problems_said[15:18] == [f"walls in {n} of the last 6 scans" for n in (2, 2, 3)] and not any(problems_said[:11] + problems_said[18:])
          and c.h.correction.counts["no walls"] == 4 and c.h.correction.counts["few scans"] == 3, (problems_said, c.h.correction.counts))
    c, rows, logged = run("stale", on, at_rest=True, steps=16, fresh=lambda n: n not in (8, 9))
    check("a scan without a fresh heading is not used", c.h.correction.counts["pose stale"] == 2 and heading(rows) < 0.3, c.h.correction.counts)

    # The same run from its telemetry.log, as after a calibration session
    plain, off, off_log = run("recorded", drift=0.35, steps=44)
    plain.h.close()
    log = os.path.join(plain.run_dir, "telemetry.log")
    with open(log, encoding="utf-8") as fh:
        text = fh.read()
    with open(log, "w", encoding="utf-8") as fh:            # started with SPACE, as on the water
        fh.write(text.replace('"start_now": true', '"start_now": false', 1))
    results = []
    for more in ([], [on]):
        p3_shadow_replay.MORE = more
        with contextlib.redirect_stdout(io.StringIO()):
            row = p3_shadow_replay.replay_inproc(log, tempfile.mkdtemp(dir=OUT))
        with open(os.path.join(row["run_dir"], "decisions.jsonl"), encoding="utf-8") as fh:
            results.append((row, [q for q in map(json.loads, fh) if q["type"] == "decision"]))
    p3_shadow_replay.MORE = []
    check("p3_shadow_replay on the run's own telemetry.log gives its decisions again", results[0][0]["passed"] and len(results[0][1]) == len(off_log)
          and all(a[key] == b[key] for a, b in zip(results[0][1], off_log) for key in ("sensor", "observation", "action")), results[0][0]["problems"])
    pose_at_end = results[1][1][-1]["sensor"]["pose"]
    check("  and with --correct-heading the corrected ones", results[1][0]["passed"] and math.hypot(pose_at_end[0] - off[-1][0], pose_at_end[1] - off[-1][1]) < 0.2
          and results[1][0]["heading_correction"]["decisions"]["followed"] == len(off_log), (results[1][0], pose_at_end, off[-1]))

    # Hull, squares and the scans between, seen from the bridge's own pose: hard_4 in closed loop, 20 deg of drift in 60 s
    for source in ("odom", "map"):
        row = closed_loop.run(("hard_4", 0.0, 0.0, 0, "bridge", "received", 0.0, {"pillar": 0.4, "losses": "none", "beside": 0.0, "static": 0.4,
                               "scans": 10, "drift": 20.0, "source": source}, ["--target-hull", "--pose-source", source, on]))
        errors = np.concatenate([np.concatenate(list(row[key].values())) for key in ("hull_centre_errors_m", "square_errors_m")])
        check(f"  {source}: hull and squares are drawn with the heading the policy gets: within 0.3 m of the target and the pillars",
              len(errors) > 100 and errors.max() < 0.3 and row["heading_error_max_deg"] < 1.5 and row["bridge_errors"] == 0, (len(errors), errors.max(), row["heading_error_max_deg"]))

    print("  The map relay without --pose-source")
    said = []
    for source, given in (("map", None), ("map", "map"), ("odom", None)):
        c = waiting_case(f"relay-{source}-{given}")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            live.note_relay({"pose_source": source, "pose_topic": source}, c.h, given)
        panel = " ".join(live.status_lines(c.h, run_id="", geometry="", safety="", send=False, stats={"lines": 0, "backlog_frames": 0}, pose_sync=c.sync))
        said.append(("WARNING" in out.getvalue(), "WARNING: heading from /map_odom" in panel))
    check("  a warning in the terminal and on the panel, and only then", said == [(True, True), (False, False), (False, False)], said)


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
    phases = [[m for t, m in got if a < t < b] for a, b in ((0, 4.45), (5.1, 6.45), (6.7, 8.45), (9.1, 10.55))]        # a key acts within 0.15 s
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
    if not STREAMING[0]:
        got, summary, failed = live_run("by-hand", lambda t: set(), 0, source="odom", relay=dict(header, pose_source="odom"), keys=((4.5, "K_SPACE"), (8.0, "K_ESCAPE")), by_hand=True)
        said = summary.get("settings") or {}
        check("started by hand: zeros, SPACE, the policy, and the settings in the summary", not failed and {m for _, m in got[:2]} == {ZERO}
              and any(m != ZERO for _, m in got) and said.get("stop_at_goal") is True and said.get("target_hull") is False
              and {"start", "goal", "safety", "pose_source"} <= set(summary["from_command_line"]) and "stop_at_goal" not in summary["from_command_line"],
              (failed, got, summary))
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
    correction_tests()
    config_tests()
    queue_tests()
    layer_brake_tests()
    hull_tests()
    between_tests()
    speed_test()
    live_tests()
    print("AGAIN, with the scans between two decisions streaming and a hull to look for")
    STREAMING[0], OUT = True, tempfile.mkdtemp(prefix="p3_stop_tests_")
    for test in (frame_tests, key_tests, layer_brake_tests, hull_tests, live_tests):
        LOOKS[0] = 0
        test()
        check(f"  the scans between were looked at ({LOOKS[0]})", LOOKS[0] > 20 or test is hull_tests)
    print("[TESTS] %s" % ("PASSED" if not problems else "FAILED: " + "; ".join(problems)))
    raise SystemExit(1 if problems else 0)
