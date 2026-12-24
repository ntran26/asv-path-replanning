"""
Tests of the field scripts, kept apart from them: the relay, the manoeuvre sender and the raw logger.

    python field_script_tests.py                      (all three, about a minute)
    python field_script_tests.py relay                (or: manoeuvre, logger)

On this machine only: stand-in vessels on free loopback ports, no ROS, no vessel, no field port.
The bridge has its own tests: p3_stop_tests.py (stops), p3_parity_replay.py and
p3_shadow_replay.py (decisions).
"""

import argparse
import contextlib
import csv
import datetime
import io
import math
import os
import signal
import socket
import tempfile
import threading
import time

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
    problems += second_signal()
    vessel.close()
    for s in tools:
        s.close()
    if problems:
        print("[TEST] FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("[TEST] PASSED: pose, LiDAR and IMU lines as the vessel's log writes them (and the July "
          "layout), log_parser reads them, LiDAR rate gate, handshake and streaming to two tools, "
          "command forwarding, also after a network drop; zero commands on exit, also "
          "with further signals during them")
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
TESTS = {"relay": test_relay, "manoeuvre": test_manoeuvre, "logger": test_logger}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="*", metavar="{relay,manoeuvre,logger}", help="default: all three")
    which = ap.parse_args().which or list(TESTS)
    if set(which) - set(TESTS):
        ap.error("choose from relay, manoeuvre, logger")
    failed = 0
    for name in which:
        print("== %s" % name, flush=True)
        failed += TESTS[name]()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
