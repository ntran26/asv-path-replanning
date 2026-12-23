"""
Tests of the bridge's automatic stops and of its speed estimate when pose lines queue up
(FIELD_CODE_REVIEW_2026-12-23.md, A1, A2, A4-A7, B1, B3, B5 and B6).

    python p3_stop_tests.py

The real bridge and the deployed policy, on synthetic telemetry: first frame by frame, then the
whole live program (`udp_live_p3.main`, headless, sending) against a stand-in vessel on free
loopback ports.  No field port is used (5000-5003 and 5050-5052 stay untouched).  The relay's
part (A3) is in `python field_script_tests.py relay`.  About a minute and a half.
"""

import contextlib
import io
import json
import os
import signal
import socket
import sys
import tempfile
import threading
import time

import udp_live_p3 as live
import p3_bridge as pb
import numpy as np
import constants as cfg
from log_parser import BluefinStreamDecoder
from p3_link import PoseSync

ZERO = live.EXIT_ZERO
SCAN = "[" + ",".join(["100"] * 720) + "]"
STEP = 0.38                                 # m per 0.5 s decision, as in the simulated leg
LEG = ["--start", "5,2", "--goal", "5,22", "--anchor-heading", "--stop-at-goal", "--safety", "off", "--headless"]
OUT = tempfile.mkdtemp(prefix="p3_stop_tests_")
problems = []


def stamp(t):
    t += 36000.0
    return "[%02d:%02d:%09.6f]" % (t // 3600, (t % 3600) // 60, t % 60)


def pose(t, x, y, heading=0.0):             # nov2026 layout: A = y, B = -x, C = -heading
    return stamp(t) + "%+08.3f,%+08.3f,%+08.3f" % (y, -x, -heading)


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

    def send(self, message):
        self.sent.append(message)
        return True

    def frame(self, t, x, y, *, fresh=True):
        n = len(self.sent)
        lines = ([pose(t - 0.02, x, y)] if fresh else []) + [stamp(t) + SCAN]
        if not fresh:
            lines.append("IMU")             # any later line lets the frame's wait for its pose expire
        with contextlib.redirect_stdout(io.StringIO()):
            for line in lines:
                now = t + (0.35 if line == "IMU" else 0.0)
                f = self.h.take(line, now, self.sync)
                if f is not None and self.h.handle(f, fresh=self.sync.last_fresh, pose_age_s=0.0, pose_wait_s=0.0,
                                                   t_release=now, send=self.send) is not None:
                    self.dog.decided(now)
        return self.sent[n:]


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

    def __init__(self, mute):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.mute, self.got, self.over = mute, [], threading.Event()
        self.t0 = None

    def run(self):
        self.sock.settimeout(60.0)
        _, client = self.sock.recvfrom(4096)
        self.sock.settimeout(0.0)
        k = 0
        first = None
        while not self.over.is_set():
            try:
                while True:
                    data = self.sock.recvfrom(4096)[0].decode()
                    if data.startswith("$CMD"):
                        first = first or time.monotonic()       # times count from the first command
                        self.got.append((time.monotonic() - first, data))
            except OSError:
                pass
            t = 0.0 if first is None else time.monotonic() - first
            silent = self.mute(t)
            wall = 0.1 * k
            lines = [("imu", stamp(wall) + "000000001,GYRO,+000.0,+000.0,+000.0")]
            if k % 5 == 0:
                lines += [("pose", pose(wall, 0.0, 0.5 * t)), ("lidar", stamp(wall + 0.01) + SCAN)]
            for kind, line in lines:
                if kind not in silent:
                    try:
                        self.sock.sendto((line + "\n").encode(), client)
                    except OSError:
                        pass
            k += 1
            time.sleep(0.1)


def live_run(name, mute, frames, down=None, kill_at=None):
    """`udp_live_p3.main` against the stand-in vessel; `down(t)`: the network is unreachable then;
    `kill_at`: SIGTERM arrives this many seconds after the first command."""
    vessel = Vessel(mute)
    vessel.start()
    if kill_at is not None:
        def kill():
            while not vessel.got or vessel.got[-1][0] < kill_at:
                time.sleep(0.05)
            signal.raise_signal(signal.SIGTERM)
        threading.Thread(target=kill, daemon=True).start()
    real, t_first = socket.socket, []

    class Flaky(real):
        def sendto(self, data, *rest):
            if down is not None and data.startswith(b"$CMD"):
                t_first.append(time.monotonic())
                if down(time.monotonic() - t_first[0]):
                    raise OSError(101, "Network is unreachable")
            return super().sendto(data, *rest)

    argv, sys.argv = sys.argv, ["udp_live_p3.py", "--server-port", str(vessel.port), "--local-port", "0",
                                "--bind-ip", "127.0.0.1", "--run-id", name, "--out-dir", OUT,
                                "--max-frames", str(frames)] + LEG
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
    time.sleep(0.3)
    vessel.over.set()
    vessel.join(2.0)
    path = os.path.join(OUT, name, "summary.json")
    summary = json.load(open(path)) if os.path.exists(path) else {}
    return vessel.got, summary, failed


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
    speed_test()
    live_tests()
    print("[TESTS] %s" % ("PASSED" if not problems else "FAILED: " + "; ".join(problems)))
    raise SystemExit(1 if problems else 0)
