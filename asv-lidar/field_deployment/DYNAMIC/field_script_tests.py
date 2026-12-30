"""
Tests of the field scripts, kept apart from them: the relay, the switch between two relays, the
manoeuvre sender and the raw logger, and the reading of their CONFIG.

    python field_script_tests.py                      (all, about a minute)
    python field_script_tests.py relay                (or: switch, manoeuvre, logger, config)

On this machine only: stand-in vessels on free loopback ports, no ROS, no vessel, no field port.
The bridge has its own tests: p3_stop_tests.py (stops), p3_parity_replay.py and
p3_shadow_replay.py (decisions).
"""

import argparse
import contextlib
import csv
import datetime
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
from types import SimpleNamespace as NS

import numpy as np

import field_common
import log_parser
import ros2_relay as relay
import udp_manoeuvre as man
import udp_raw_logger as logger


class Quiet:
    """The output of a tool under test, dropped."""

    def write(self, _):
        pass

    def flush(self):
        pass


class Interrupted:
    """A socket on which every send is followed by another Ctrl+C, `kill` and closed terminal."""

    def __init__(self, sock):
        self.sock, self.sent = sock, []

    def sendto(self, data, addr):
        self.sent.append(data)
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            if hasattr(signal, name):
                signal.raise_signal(getattr(signal, name))
        return self.sock.sendto(data, addr)

    def close(self):
        self.sock.close()


def second_signal() -> list:
    """A closed terminal sends SIGHUP twice: only the first may end the program (2026-12-23)."""
    names = [n for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n)]
    before, problems = {n: signal.getsignal(getattr(signal, n)) for n in names}, []
    try:
        for name in names[1:]:
            field_common.stop_on_signals()
            ends = 0
            for _ in range(2):
                try:
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        signal.raise_signal(getattr(signal, name))
                        time.sleep(0.01)
                except KeyboardInterrupt:
                    ends += 1
            if ends != 1:
                problems.append("%s twice ended the program %d times" % (name, ends))
        field_common.stop_on_signals()
        link = relay.UdpLink("127.0.0.1", 0, ("127.0.0.1", 9), hey_hz=0, say=lambda s: None)
        link.cmd_sock, link.last_cmd = Interrupted(link.cmd_sock), "$CMD,0.00,25.00"
        try:
            link.close()
        except KeyboardInterrupt:
            problems.append("the relay's zero commands were interrupted")
        if link.cmd_sock.sent != [b"$CMD,0.00,0.00"] * 3:
            problems.append("signals during the relay's exit: %r" % link.cmd_sock.sent)
    finally:
        for name, handler in before.items():
            signal.signal(getattr(signal, name), handler)
    return problems


# ---------------------------------------------------------------------------
# The relay
# ---------------------------------------------------------------------------
def test_relay() -> int:
    """ros2_relay.py: line formats, the parser, the LiDAR gate, the UDP link, zero commands on exit."""
    problems = []
    t = datetime.datetime(2026, 11, 26, 11, 8, 36, 543843).timestamp()
    # Formats, against lines of the vessel's own log
    if relay.pose_line(t, -0.04, 0.0, -5.6) != "[11:08:36.543843]-000.0,+000.0,-005.6":
        problems.append("pose line: %s" % relay.pose_line(t, -0.04, 0.0, -5.6))
    if relay.pose_line(t, 8.94, -3.81, 21.94, "july") != "[11:08:36.543843]-008.9,+003.8,+021.9":
        problems.append("pose line, July layout")
    v = relay.lidar_values([float("inf"), 0.99, 1.0, 1.0005, 9.57, 15.29, float("nan"), 0.3])
    if v.tolist() != [0, 0, 0, 10, 95, 152, 0, 0]:
        problems.append("LiDAR values %s" % v.tolist())
    if not relay.lidar_line(t, [9.5, 0.2, 10.0]).endswith("[ 95,  0,100]"):
        problems.append("LiDAR line %s" % relay.lidar_line(t, [9.5, 0.2, 10.0]))
    g = relay.imu_lines(t, 6685.016, (0.0, 0.0, math.radians(-0.0625)), (0.03, 0.03, -0.01), (-0.037537, -0.017395, 0.737122, 0.674438))
    want = ["[11:08:36.543843]006685016,GYRO,+000.000000,+000.000000,-000.062500",
            "[11:08:36.543843]006685016,ACCEL,+000.030000,+000.030000,-000.010000",
            "[11:08:36.543843]006685016,QUAT,-000.037537,-000.017395,+000.737122,+000.674438"]
    if g != want:
        problems.append("IMU lines %s" % g)
    gate = relay.RateGate(2.0)
    passed = [round(k * 0.0977, 4) for k in range(60) if gate(k * 0.0977)]
    if len(passed) != 12 or max(np.diff(passed)) > 0.6 or min(np.diff(passed)) < 0.425:
        problems.append("LiDAR gate %s" % passed)
    # The other pose topic goes along as a named line, which no reader takes for the pose
    message = NS(pose=NS(pose=NS(position=NS(x=1.0, y=2.0), orientation=NS(x=0.0, y=0.0, z=math.sin(math.radians(15.0)), w=math.cos(math.radians(15.0))))))
    for source, name in (("map", "ODOM"), ("odom", "MAP")):
        fmt = relay.Formatter(NS(lidar_hz=2.0, all_scans=False, imu_hz=10.0, stamp="receive", pose_layout="vessel", pose_decimals=3, pose_source=source))
        (kind, line), = fmt.second(message, t)
        if (kind, line) != ("second pose", "[11:08:36.543843]%s,+001.000,+002.000,+030.000" % name):
            problems.append("second pose line %s" % line)
        m = field_common.SECOND_POSE_LINE.match(line)
        if m is None or m.group("name") != name or log_parser.BluefinStreamDecoder._re_pose.match(line):
            problems.append("second pose line read as %s" % m)
    # --all-scans: the LiDAR lines stay as they are, the scans between them go along under a name no other reader takes
    out = {}
    for every in (False, True):
        fmt = relay.Formatter(NS(lidar_hz=2.0, all_scans=every, imu_hz=10.0, stamp="receive"))
        out[every] = [q for k in range(60) for q in fmt.scan(NS(header=NS(stamp=NS(sec=100, nanosec=int(k * 97.7e6))), ranges=[5.0 + 0.1 * k] * 720), t + 0.0977 * k)]
    between = [line for kind, line in out[True] if kind == "scan between"]
    if [q for q in out[True] if q[0] == "LiDAR"] != out[False] or len(out[False]) != 12 or len(between) != 48:
        problems.append("--all-scans: %d LiDAR lines, %d between" % (len(out[False]), len(between)))
    dec = log_parser.BluefinStreamDecoder()
    dec.feed(relay.pose_line(t, 1.0, 2.0, 30.0))
    for line in between:
        m = field_common.BETWEEN_LINE.match(line)
        if m is None or dec.feed(line) is not None or dec.feed(m["stamp"] + m["body"]) is None or logger.classify(line) != ("stamped SCAN", "ignored"):
            problems.append("SCAN line read as %s: %s" % (m, line[:40]))
            break
    # The parser reads every kind
    dec = log_parser.BluefinStreamDecoder.raw_format()
    lines = [relay.pose_line(t, 1.0, 2.0, 30.0)] + g + [relay.lidar_line(t + 0.05, [5.0] * 720)]
    frames = []
    with contextlib.redirect_stdout(io.StringIO()):
        for line in lines:
            fr = dec.feed(line)
            if fr is not None:
                frames.append(fr)
    if len(frames) != 1 or frames[0].gyro_dps is None or abs(frames[0].gyro_dps[2] + 0.0625) > 1e-9:
        problems.append("log_parser did not read the relay's lines as expected")
    else:
        x, y, h = frames[0].x_m, frames[0].y_m, frames[0].yaw_deg
        if (round(x, 3), round(y, 3), round(h % 360, 3)) != (-2.0, 1.0, 330.0):
            problems.append("log_parser nov2026 reading of the pose: %s" % ((x, y, h),))
    # UDP: two tools, handshake, streaming, command forwarding
    vessel = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    vessel.bind(("127.0.0.1", 0))
    vessel.settimeout(1.0)
    link = relay.UdpLink("127.0.0.1", 0, vessel.getsockname(), hey_hz=0, say=lambda s: None)
    tools = []
    for _ in range(2):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", 0))
        s.settimeout(1.0)
        s.sendto(b"START\n", ("127.0.0.1", link.port))
        tools.append(s)
    time.sleep(0.05)
    link.poll()
    for line in lines:
        link.emit("pose", line)
    for k, s in enumerate(tools):
        got = []
        try:
            while len(got) < 1 + len(lines):
                got.append(s.recvfrom(65535)[0].decode().rstrip("\n"))
        except socket.timeout:
            pass
        if got != ["hey"] + lines:
            problems.append("tool %d received %d of %d lines" % (k, len(got), 1 + len(lines)))
    tools[0].sendto(b"$CMD,-0.10,50", ("127.0.0.1", link.port))
    time.sleep(0.05)
    link.poll()
    try:
        fwd = vessel.recvfrom(65535)[0]
    except socket.timeout:
        fwd = b""
    if fwd != b"$CMD,-0.10,50":
        problems.append("command forwarded as %r" % fwd)
    # The network to the vessel drops, then returns: the relay carries on and forwards again
    real_sock = link.cmd_sock

    class Down:
        def sendto(self, *_):
            raise OSError(101, "Network is unreachable")

    try:
        link.cmd_sock = Down()
        tools[0].sendto(b"$CMD,0.00,25.00", ("127.0.0.1", link.port))
        time.sleep(0.05)
        link.poll()
        link.cmd_sock = real_sock
        tools[0].sendto(b"$CMD,0.00,0.00", ("127.0.0.1", link.port))
        time.sleep(0.05)
        link.poll()
        after = vessel.recvfrom(65535)[0]
    except OSError as exc:                  # socket.timeout included
        after = repr(exc).encode()
        link.cmd_sock = real_sock
    if after != b"$CMD,0.00,0.00" or link.counts["cmd_errors"] != 1:
        problems.append("after a network drop: %r, %d errors counted" % (after, link.counts["cmd_errors"]))
    # The relay ends while a tool commands propulsion: the vessel is left on zero
    tools[0].sendto(b"$CMD,0.00,25.00", ("127.0.0.1", link.port))
    time.sleep(0.05)
    link.poll()
    link.close()
    left = []
    try:
        while len(left) < 4:
            left.append(vessel.recvfrom(65535)[0])
    except OSError:
        pass
    if left != [b"$CMD,0.00,25.00"] + [b"$CMD,0.00,0.00"] * 3:
        problems.append("on exit the vessel got %r" % left)
    # Where commands go when --vessel is not given: to the vessel, but nowhere on a bench port
    live, given = relay.run_live, []
    relay.run_live = lambda args: given.append(args.vessel)
    argv = sys.argv
    try:
        for extra in ([], ["--listen-port", "15051"], ["--listen-port", "15051", "--vessel", "127.0.0.1:9"], ["--vessel", ""]):
            sys.argv = ["ros2_relay.py"] + extra
            relay.main()
    finally:
        relay.run_live, sys.argv = live, argv
    if given != [relay.VESSEL, "", "127.0.0.1:9", ""]:
        problems.append("commands forwarded to %s" % given)
    problems += second_signal()
    vessel.close()
    for s in tools:
        s.close()
    if problems:
        print("[TEST] FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("[TEST] PASSED: pose, LiDAR and IMU lines as the vessel's log writes them (and the July "
          "layout), log_parser reads them, LiDAR rate gate, handshake and streaming to two tools, "
          "command forwarding, also after a network drop, and none from a bench port by default; zero commands on exit, also "
          "with further signals during them")
    return 0


# ---------------------------------------------------------------------------
# From one relay to the other, on one local port (FIELD_REVIEW_2026-12-27.md, FR-01)
# ---------------------------------------------------------------------------
class Streaming(threading.Thread):
    """A relay whose pose lines all carry the same x, so that a log shows where each came from."""

    def __init__(self, source, x):
        super().__init__(daemon=True)
        self.said, self.over = [], threading.Event()
        self.header = relay.RELAY_HEADER + json.dumps({"pose_source": source, "stamp": "receive"})
        self.link = relay.UdpLink("127.0.0.1", 0, hey_hz=0, say=self.said.append, header=self.header)
        self.x = x
        self.start()

    def run(self):
        while not self.over.wait(0.02):
            self.link.poll()
            self.link.emit("pose", relay.pose_line(time.time(), self.x, 0.0, 0.0))


def test_switch() -> int:
    """Two relays and one local port: each run reads its own relay only, and a relay forgets a tool that has gone."""
    problems = []
    folder = tempfile.mkdtemp(prefix="relay_switch_test_")
    free = field_common.bind_udp("127.0.0.1", 0)
    port = free.getsockname()[1]
    free.close()
    before = field_common.START_EVERY_S, relay.CLIENT_SILENT_S
    field_common.START_EVERY_S, relay.CLIENT_SILENT_S = 0.2, 1.0
    relays = {"odom": Streaming("odom", 1.0), "map": Streaming("map", 2.0)}
    try:
        for k, name in enumerate(("odom", "map", "odom", "map")):
            args = logger.build_parser().parse_args(["--bind-ip", "127.0.0.1", "--local-port", str(port), "--server-ip", "127.0.0.1",
                                                     "--server-port", str(relays[name].link.port), "--no-render",
                                                     "--duration-s", "0.6" if k < 3 else "2.0",
                                                     "--out", os.path.join(folder, "%d_%s.log" % (k, name))])
            meta = logger.record(args, out=Quiet())
            with open(meta["log"], encoding="utf-8") as fh:
                got = [line.split("]")[1].split(",")[0] for line in fh if line.startswith("[")]
            want = "%+06.1f" % relays[name].x
            if len(got) < 10 or set(got) != {want}:
                problems.append("run %d on %s: %d lines, x %s, expected %s only" % (k, name, len(got), sorted(set(got)), want))
            if k and not meta["datagrams_ignored"]:
                problems.append("run %d: the other relay was not streaming, nothing tested" % k)
            if (meta["relay"] or {}).get("pose_source") != name:
                problems.append("run %d: relay named as %s" % (k, meta["relay"]))
        # The last run took twice the silence limit: its own relay kept it, the other forgot it
        if relays["odom"].link.clients or not relays["map"].link.clients:
            problems.append("after 2 s on the map relay: odom %s, map %s" % (relays["odom"].link.clients, relays["map"].link.clients))
        if any("silent" in s for s in relays["map"].said[-1:]):
            problems.append("the map relay dropped a tool that was listening")
    finally:
        field_common.START_EVERY_S, relay.CLIENT_SILENT_S = before
        for r in relays.values():
            r.over.set()
            r.join(2.0)
            r.link.close()
    if problems:
        print("[TEST] FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("[TEST] PASSED: four runs in turn on two relays from one local port, each with its own relay's "
          "lines only; a relay keeps the tool that listens and forgets the one that has gone")
    return 0


# ---------------------------------------------------------------------------
# The manoeuvre sender
# ---------------------------------------------------------------------------
class ToyVessel(threading.Thread):
    """Answers START, streams pose (10 Hz) and LiDAR (2 Hz) lines in the vessel's format, obeys $CMD.

    Fast kinematics, so a whole manoeuvre takes seconds: speed tends to 0.2 m/s per rpm unit
    (time constant 0.5 s), yaw rate to 3 deg/s per rudder percent at 1 m/s, astern brakes."""

    def __init__(self, silent_after_s=None, pose_silent_after_s=None):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.received = []
        self.stop_flag = threading.Event()
        self.silent_after_s = silent_after_s
        self.pose_silent_after_s = pose_silent_after_s

    def run(self):
        self.sock.settimeout(10.0)
        data, client = self.sock.recvfrom(4096)
        self.sock.settimeout(0.0)
        x = y = hdg = u = 0.0
        rud_vessel, s2 = 0.0, 0.0
        t0 = time.monotonic()
        last, k = t0, 0
        while not self.stop_flag.is_set():
            try:
                while True:
                    d, _ = self.sock.recvfrom(4096)
                    text = d.decode()
                    self.received.append((time.monotonic() - t0, text))
                    if text.startswith("$CMD,"):
                        _, r, s = text.strip().split(",")
                        rud_vessel, s2 = float(r), float(s)
                        self.sock.sendto(b"hey\n", client)
            except (BlockingIOError, socket.timeout):
                pass
            except OSError:
                pass
            now = time.monotonic()
            dt = now - last
            last = now
            target = 0.2 * (s2 / 100.0 * 24.0) if s2 >= 0 else 0.0
            if s2 < 0:
                u = max(0.0, u - 2.0 * dt)
            else:
                u += (target - u) * min(1.0, dt / 0.5)
            hdg += 3.0 * (-rud_vessel) * u * dt          # vessel rudder = -simulator rudder
            x += u * math.sin(math.radians(hdg)) * dt
            y += u * math.cos(math.radians(hdg)) * dt
            if self.silent_after_s is None or now - t0 < self.silent_after_s:
                ts = time.strftime("%H:%M:%S", time.localtime()) + ".%06d" % int((time.time() % 1) * 1e6)
                yaw_field = man.wrap180(-hdg)
                if self.pose_silent_after_s is None or now - t0 < self.pose_silent_after_s:
                    self.sock.sendto(("[%s]%+06.1f,%+06.1f,%+06.1f\n" % (ts, -y, x, yaw_field)).encode(), client)
                if k % 5 == 0:
                    self.sock.sendto(("[%s][%s]\n" % (ts, ",".join(["100"] * 720))).encode(), client)
            k += 1
            time.sleep(0.1)


def test_manoeuvre() -> int:
    """udp_manoeuvre.py: each manoeuvre and each automatic stop, against `ToyVessel`."""
    problems = []
    folder = tempfile.mkdtemp(prefix="udp_manoeuvre_test_")

    def run_case(argv, silent_after_s=None, name=None, pose_silent_after_s=None):
        vessel = ToyVessel(silent_after_s, pose_silent_after_s)
        vessel.start()
        args = man.build_parser().parse_args(["--server-ip", "127.0.0.1", "--server-port", str(vessel.port), "--no-render",
                                          "--local-port", "0", "--out", os.path.join(folder, (name or argv[0]) + ".log")] + argv)
        man.finalise(args)
        go = threading.Event()
        go.set()
        meta = man.Runner(args, out=Quiet()).run(start_event=go)
        vessel.stop_flag.set()
        vessel.join(2.0)
        return meta, vessel

    # steps: every command reaches the vessel and is logged
    meta, vessel = run_case(["steps", "--rpm", "0", "--rudder", "25", "50", "--repeats", "1", "--hold-s", "0.3"])
    sent = [t for _, t in vessel.received if t.startswith("$CMD")]
    with open(meta["log"] + ".commands.csv", encoding="utf-8") as fh:
        logged = [row["message"] for row in csv.DictReader(fh)]
    if meta["ended"] != "complete" or sent != logged:
        problems.append("steps: ended %s, %d sent, %d logged" % (meta["ended"], len(sent), len(logged)))
    if "$CMD,-25.00,0.00" not in sent or "$CMD,25.00,0.00" not in sent:
        problems.append("steps: rudder sign or format wrong: %s" % sent[:4])

    # zigzag: switches alternate and overshoots are reported
    meta, _ = run_case(["zigzag", "--rpm", "5", "--delta", "20", "--psi", "20", "--switches", "4",
                        "--runup-s", "1.0", "--after-s", "1.5"])
    sw = [e for e in meta["events"] if e["kind"] == "switch"]
    over = [e for e in meta["events"] if e["kind"] == "overshoots"]
    if meta["ended"] != "complete" or len(sw) != 4 or [e["rudder"] for e in sw] != [-50.0, 50.0, -50.0, 50.0] or not over:
        problems.append("zigzag: ended %s, switches %s" % (meta["ended"], [(e["rudder"], e["heading_change"]) for e in sw]))

    # stop without --allow-astern is refused; with it, astern until stopped
    try:
        args = man.build_parser().parse_args(["--server-ip", "127.0.0.1", "--no-render", "stop", "--rpm", "6"])
        man.finalise(args)
        problems.append("stop: accepted without --allow-astern")
    except SystemExit:
        pass
    meta, vessel = run_case(["stop", "--rpm", "5", "--runup-s", "1.5", "--allow-astern", "--after-s", "0.5",
                             "--min-astern-s", "0.3"])
    kinds = [e["kind"] for e in meta["events"]]
    sent = [t for _, t in vessel.received if t.startswith("$CMD")]
    if meta["ended"] != "complete" or "stopped" not in kinds or "$CMD,0.00,-100.00" not in sent:
        problems.append("stop: ended %s, events %s" % (meta["ended"], kinds))

    # watchdog: telemetry stops, zero commands go out
    meta, vessel = run_case(["hold", "--rpm", "6", "--duration-s", "10", "--watchdog-s", "0.8"], silent_after_s=3.0)
    sent = [t for _, t in vessel.received if t.startswith("$CMD")]
    if not str(meta["ended"]).startswith("abort: telemetry lost") or sent[-1] != "$CMD,0.00,0.00":
        problems.append("watchdog: ended %s, last command %s" % (meta["ended"], sent[-1:]))

    # fence: the vessel runs north out of a 3 m box (1 m margin), zero commands go out
    meta, vessel = run_case(["--fence=-5,5,-5,3", "--fence-margin-m", "1", "hold", "--rpm", "6",
                             "--duration-s", "20"], name="fence")
    sent = [t for _, t in vessel.received if t.startswith("$CMD")]
    if not str(meta["ended"]).startswith("abort: fence") or sent[-1] != "$CMD,0.00,0.00":
        problems.append("fence: ended %s, last command %s" % (meta["ended"], sent[-1:]))

    # fence without a pose: LiDAR lines go on, the poses stop; then no pose at all
    fence = ["--fence=-50,50,-50,50", "--watchdog-s", "0.8", "hold", "--rpm", "6", "--duration-s", "6"]
    meta, vessel = run_case(fence, name="fence_pose_lost", pose_silent_after_s=3.0)
    sent = [t for _, t in vessel.received if t.startswith("$CMD")]
    if not str(meta["ended"]).startswith("abort: no pose line") or sent[-1] != "$CMD,0.00,0.00":
        problems.append("fence, pose lost: ended %s, last command %s" % (meta["ended"], sent[-1:]))
    meta, vessel = run_case(fence, name="fence_no_pose", pose_silent_after_s=0.0)
    if meta["ended"] != "no pose" or any(t.startswith("$CMD") for _, t in vessel.received):
        problems.append("fence, never a pose: ended %s" % meta["ended"])

    # sequence from a file
    seq = os.path.join(folder, "seq.csv")
    with open(seq, "w", encoding="utf-8") as fh:
        fh.write("t_s,rudder_pct,rpm\n0,0,6\n0.5,30,6\n1.0,-30,6\n1.5,0,0\n")
    meta, vessel = run_case(["sequence", "--file", seq, "--after-s", "0.3"])
    sent = [t for _, t in vessel.received if t.startswith("$CMD") and not t.startswith("$CMD,0.00,0.00")]
    if meta["ended"] != "complete" or "$CMD,-30.00,25.00" not in sent or "$CMD,30.00,25.00" not in sent:
        problems.append("sequence: ended %s, sent %s" % (meta["ended"], sent[:6]))

    print("[TEST] files in %s" % folder)
    if problems:
        print("[TEST] FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("[TEST] PASSED: steps (sign and format), zig-zag switching on the heading, stop with astern "
          "and its refusal without --allow-astern, telemetry watchdog, basin fence (also with the pose lost), sequence file")
    return 0


# ---------------------------------------------------------------------------
# The raw logger
# ---------------------------------------------------------------------------
SAMPLE_LINES = [
    "hey",
    "[10:00:00.000000]-000.0,+000.1,-007.6",
    "[10:00:00.010000][" + ",".join(["%3d" % (100 + i % 50) for i in range(logger.LIDAR_RAW_BEAMS)]) + "]",
    "[10:00:00.020000][00123] IMU:0.012,-0.034,9.810,0.10,-0.20,0.30",
    "[10:00:00.030000][0.012,-0.034,9.810,0.10,-0.20,0.30]",
    "[10:00:00.040000][12,-3,981,1,2,3]",
    "[10:00:00.050000][00124] IMU:[0.012,-0.034]",
    "[10:00:00.060000]-000.0,+000.1,-007.6,+0.012,-0.034",
    "[10:00:00.070000][]",
    "IMU,0.012,-0.034,9.810",
    "[10:00:00.080000][01935] HDG:350.75",
    "[10:00:00.090000][01936] S1:1500 S2:1500 RC",
    "[10:00:00.095000]006685016,GYRO,+000.250000,+000.062500,-000.062500",
]
SAMPLE_VERDICTS = ["ignored", "read", "read", "ignored", "decoder error", "taken as a scan", "decoder error",
                   "ignored", "decoder error", "ignored", "read", "read", "read"]


def test_logger() -> int:
    """udp_raw_logger.py: line formats, line kinds, and every datagram logged byte for byte."""
    problems = []

    # 1. The copied formats against log_parser's.
    for name in ("_re_hdg", "_re_pose", "_re_rc", "_re_lidar", "_re_vessel"):
        if getattr(log_parser.BluefinStreamDecoder, name).pattern != getattr(logger, name[1:].upper()).pattern:
            problems.append("format %s differs from log_parser's" % name)

    # 2. The verdicts on the sample lines.
    for line, want in zip(SAMPLE_LINES, SAMPLE_VERDICTS):
        kind, got = logger.classify(line)
        if got != want:
            problems.append("classify(%r) -> %s, expected %s" % (line[:40], got, want))

    # 3. Loopback: a stand-in vessel answers the handshake and streams the samples, a binary
    #    datagram and a two-line datagram; the log must hold every byte sent.
    vessel = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    vessel.bind(("127.0.0.1", 0))
    vessel.settimeout(10.0)
    sent = []
    stop = threading.Event()

    def run_vessel():
        try:
            data, client = vessel.recvfrom(4096)
            if data.strip() != logger.HELLO.encode():
                problems.append("vessel got %r, not the handshake" % data)
            payloads = [(line + "\n").encode() for line in SAMPLE_LINES]
            payloads += [b"\x00\xff\xfe binary \x81\n", b"[10:00:00.100000][00125] IMU:1,2,3\n[10:00:00.100100]-000.0,+000.1,-007.6\n"]
            for p in payloads:
                vessel.sendto(p, client)
                sent.append(p)
                time.sleep(0.01)
            time.sleep(0.3)
        except Exception as exc:
            problems.append("vessel: %r" % (exc,))
        finally:
            stop.set()

    folder = tempfile.mkdtemp(prefix="udp_raw_logger_test_")
    args = argparse.Namespace(bind_ip="127.0.0.1", local_port=0, server_ip="127.0.0.1",
                              server_port=vessel.getsockname()[1], hello=logger.HELLO,
                              out=os.path.join(folder, "test.log"), hello_every_s=1.0, duration_s=15.0,
                              no_summary=False, status_s=60.0, table_s=0.0)
    thread = threading.Thread(target=run_vessel, daemon=True)
    thread.start()

    meta = logger.record(args, stop_event=stop, out=Quiet())
    thread.join(5.0)
    vessel.close()
    if meta is None:
        problems.append("the logger could not listen on a loopback port")
    else:
        with open(meta["log"], "rb") as fh:
            got = fh.read()
        if got != b"".join(sent):
            problems.append("the log differs from the bytes sent")
        if meta["datagrams"] != len(sent):
            problems.append("%d datagrams logged, %d sent" % (meta["datagrams"], len(sent)))
        if not meta["vessel_answered_hey"]:
            problems.append("the 'hey' answer was not noticed")
        with open(meta["log"] + ".arrivals.csv", encoding="utf-8") as fh:
            if len(fh.read().splitlines()) != len(sent) + 1:
                problems.append("arrivals.csv has the wrong number of rows")

    # 4. A port held by another program: refused with a message, no log.
    held = field_common.bind_udp("127.0.0.1", 0)
    args.local_port, args.out = held.getsockname()[1], os.path.join(folder, "port_held.log")
    if logger.record(args, out=Quiet()) is not None or os.path.exists(args.out):
        problems.append("a port held by another program was not refused")
    held.close()
    print("[TEST] files in %s" % folder)
    if problems:
        print("[TEST] FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("[TEST] PASSED: handshake, %d datagrams logged byte for byte (LiDAR, pose, IMU variants, "
          "binary, two lines in one datagram), line kinds as expected" % len(sent))
    return 0


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# CONFIG of the relay, the logger and the manoeuvre sender
# ---------------------------------------------------------------------------
def test_config() -> int:
    """What a command means with CONFIG, and that a command with a server of its own means what it did before."""
    seen, problems, argv = [], [], sys.argv

    class Kept:
        def __init__(self, args):
            seen.append(args)

        def run(self):
            return None

    kept = [(relay, "run_live", seen.append), (relay, "run_bag", seen.append), (logger, "record", seen.append), (man, "Runner", Kept),
            (relay, "POSE_DECIMALS", 3), (relay, "ALL_SCANS", True), (logger, "POSE_SOURCE", "odom"), (logger, "LOCAL_PORT", 5001),
            (man, "POSE_SOURCE", "odom"), (man, "LOCAL_PORT", 5003), (man, "RUDDER_SIGN", -1)]
    before = [(module, name, getattr(module, name)) for module, name, _ in kept]

    def started(tool, words, **config):
        for module, name, value in kept:
            setattr(module, name, value)
        for name, value in config.items():
            setattr(tool, name, value)
        sys.argv, out = [tool.__name__ + ".py", *words.split()], io.StringIO()
        seen.clear()
        try:
            with contextlib.redirect_stderr(out):
                tool.main()
        except SystemExit:
            return out.getvalue().strip().split("\n")[-1]
        return seen[0]

    link, hold = ("server_ip", "server_port", "local_port"), " hold --rpm 0 --duration-s 1"
    lines = ("listen_port", "pose_decimals", "all_scans")
    try:
        for tool, words, config, names, want in (
                (logger, "", {}, link, ("127.0.0.1", 5052, 5001)),
                (logger, "--pose-source map", {}, link, ("127.0.0.1", 5051, 5001)),
                (logger, "--local-port 5002", {"POSE_SOURCE": "map"}, link, ("127.0.0.1", 5051, 5002)),
                (logger, "--server-ip 192.168.8.198", {}, link, ("192.168.8.198", 5050, 5000)),
                (logger, "--server-ip 127.0.0.1 --server-port 5051", {}, link, ("127.0.0.1", 5051, 5000)),
                (man, hold, {}, link + ("rudder_sign",), ("127.0.0.1", 5052, 5003, -1.0)),
                (man, "--local-port 5004 --rudder-sign -1" + hold, {"RUDDER_SIGN": 1}, link + ("rudder_sign",), ("127.0.0.1", 5052, 5004, -1.0)),
                (man, hold + " --pose-source map --rudder-sign 1", {}, link + ("rudder_sign",), ("127.0.0.1", 5051, 5003, 1.0)),
                (man, "--server-ip 192.168.8.198" + hold, {}, link + ("rudder_sign",), ("192.168.8.198", 5050, 5000, -1.0)),
                (relay, "--pose-source odom", {}, lines, (5052, 3, True)),
                (relay, "--no-all-scans --pose-decimals 2", {}, lines, (5051, 2, False)),
                (relay, "", {"POSE_DECIMALS": 1, "ALL_SCANS": False}, lines, (5051, 1, False)),
                (relay, "--listen-port 15051", {}, lines, (15051, 1, False)),
                (relay, "--bag b --log l", {}, lines, (5051, 1, False)),
                (relay, "--bag b --log l --pose-decimals 3 --all-scans", {}, lines, (5051, 3, True))):
            args = started(tool, words, **config)
            got = args if isinstance(args, str) else tuple(getattr(args, name) for name in names)
            if got != want:
                problems.append("%s %s with %s: %s, not %s" % (tool.__name__, words, config, got, want))
        for tool, words, config, says in ((logger, "", {"POSE_SOURCE": "odometry"}, "CONFIG: POSE_SOURCE = 'odometry'; allowed: 'map', 'odom'"),
                                          (man, hold, {"RUDDER_SIGN": 0}, "CONFIG: RUDDER_SIGN = 0; allowed: -1, 1"),
                                          (man, "--pose-source map --server-port 5052" + hold, {}, "not both"),
                                          (relay, "", {"POSE_DECIMALS": 0}, "in CONFIG"), (relay, "", {"ALL_SCANS": "no"}, "in CONFIG")):
            got = started(tool, words, **config)
            if not isinstance(got, str) or says not in got:
                problems.append("%s %s with %s: %s" % (tool.__name__, words, config, got))
    finally:
        sys.argv = argv
        for module, name, value in before:
            setattr(module, name, value)
    print("[TEST] FAILED:\n  " + "\n  ".join(problems) if problems else "[TEST] PASSED: CONFIG of the relay, the logger and the manoeuvre "
          "sender, the command over it, and the former link with --server-ip")
    return int(bool(problems))


TESTS = {"relay": test_relay, "switch": test_switch, "manoeuvre": test_manoeuvre, "logger": test_logger, "config": test_config}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="*", metavar="{relay,switch,manoeuvre,logger,config}", help="default: all")
    which = ap.parse_args().which or list(TESTS)
    if set(which) - set(TESTS):
        ap.error("choose from relay, switch, manoeuvre, logger, config")
    failed = 0
    for name in which:
        print("== %s" % name, flush=True)
        failed += TESTS[name]()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
