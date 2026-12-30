"""
Relay the vessel's ROS 2 topics to the field tools as lines of the vessel's raw log, over UDP.

Runs on the shore laptop with ROS 2 Jazzy (Python 3.12, after `source /opt/ros/jazzy/setup.bash`),
on the vessel's network and with the vessel's ROS_DOMAIN_ID.  It subscribes to the vessel's topics
and, towards the field tools, behaves as the vessel's own UDP link does: a tool sends START to the
relay's port (on 127.0.0.1, by default 5051 for the map pose and 5052 for the odometry), the relay
answers "hey" and streams lines to it, one line per datagram.  Several tools can listen at once (a logger and the bridge), each on its own port.

    [HH:MM:SS.ffffff]A,B,C                   the pose topic (--pose-source): x, y (m) and yaw (deg,
                                              counter-clockwise) of base_link, 0.1 steps (--pose-decimals)
    [HH:MM:SS.ffffff]ODOM,A,B,C               the same from the other pose topic (MAP on the odom relay), so
                                              that every log holds both; the bridge's --pose-source map
                                              takes its heading from it, the other tools ignore it
    [HH:MM:SS.ffffff][ r0, r1, ..., r719]     /scan: range x 10, truncated (0.1 m steps); no return
                                              and returns of 1.0 m or less are 0
    [HH:MM:SS.ffffff]SCAN[ r0, ..., r719]     with --all-scans: the scans between those lines, named, so
                                              that only the bridge's --target-hull reads them
    [HH:MM:SS.ffffff]<ms>,GYRO,x,y,z          /imu/data_raw: angular rate, deg/s
    [HH:MM:SS.ffffff]<ms>,ACCEL,x,y,z         /imu/data_raw: linear acceleration, m/s^2
    [HH:MM:SS.ffffff]<ms>,QUAT,x,y,z,w        /imu/data_raw: orientation

Pose and LiDAR lines are the vessel's own: on the recording of 2026-11-26 (rosbag2_2026_11_26-
11_08_31 against RAW_LOG.log) every pose line and 99.9 % of the LiDAR lines are reproduced
character for character (ros2_relay_check.py).  The IMU lines carry /imu/data_raw, which is not the
source of the vessel's GYRO/ACCEL/QUAT lines: those come from an on-board IMU with no ROS topic in
the recording (nor do the SRVO lines, which the relay cannot give).  The two agree on yaw rate
(correlation 0.97), not on acceleration or the quaternion's heading.  log_parser reads every line.

Pose source (--pose-source).  map (default): /map_odom, base_link in the SLAM map of the pool,
tied to its walls, with the SLAM corrections (jumps of up to 2.5 m on 2026-11-26).  odom:
/odometry/filtered, base_link in the odom frame (the vessel's EKF on the LiDAR odometry): smooth, no
jumps; its zero, heading included, is wherever the odometry was last reset.  After 60 s of driving
the two differed by 0.9 m and 3 deg (median, 2026-11-26); which of them was off is not known.  The vessel
publishes no /odom topic (2026-11-26 and 2026-12-03 recordings); --pose-topic takes any other
nav_msgs/Odometry topic (for example /laser_odom, 10 Hz).  The choice, with the other options, is
written as a `#RELAY,{...}` line at the head of --log, so a log says which source it carries.

Rates.  Poses: every message of the pose topic (86 Hz on 2026-11-26, 50 Hz on 2026-12-03).  LiDAR: --lidar-hz 2 (default), one scan per
0.5 s, the bridge's decision interval (the bridge decides on every LiDAR line); 0 gives every scan
(10 Hz) for logging, never for a run of the bridge: its decisions would come unevenly, and a lost pose
would not stop it.  --all-scans is the way to give the bridge every scan.  IMU: --imu-hz 10 (default, as the vessel's log); 0 gives every message (100 Hz).
Line stamps are this laptop's clock when the message arrives (--stamp receive, as the vessel's log
stamps its own arrival times) or the message's own stamp (--stamp header).

Pose layout.  --pose-layout vessel (default) writes A, B, C as the vessel does since November 2026
(read with --pose-map nov2026, the Paper 3 bridge's default).  --pose-layout july writes -A, -B, C,
which a reader in the July layout (the July bridge, or udp_live_p3.py --pose-map july) decodes to the
same position and heading.

Commands.  A `$CMD` datagram from a tool goes on to the vessel's command port, --vessel IP:PORT
(192.168.8.198:5050 by default).  With --vessel "", and by default on a bench port (--listen-port
15000 and up), it is counted and dropped.  The relay itself sends only the zero commands of its exit.

Tools.  A tool sends START and gets `hey`, the relay's #RELAY line, then the stream.  It then says HERE
every 2 s: one that has been silent for 10 s (ended, or moved to the other relay) is forgotten.

    source /opt/ros/jazzy/setup.bash
    export ROS_DOMAIN_ID=<the vessel's>
    python ros2_relay.py --log 2026-12-03/relay-01.log
    python ros2_relay.py --pose-source odom --log 2026-12-10/relay-odom-01.log
    python ros2_relay.py --listen-port 15051                     (bench: commands dropped)
    python udp_raw_logger.py --server-ip 127.0.0.1 --server-port 5051 --out 2026-12-01/S1a-01.log

A recorded bag becomes a raw log, with the bag's arrival times as stamps (no network, no ROS graph):

    python ros2_relay.py --bag ~/rosbag2_2026_11_26-11_08_31 --log relay_from_bag.log --lidar-hz 0

Tests, without ROS: field_script_tests.py.
"""

import argparse
import datetime
import json
import math
import os
import socket
import sys
import time

import numpy as np

from field_common import CLIENT_SILENT_S, RELAY_HEADER, RELAY_PORTS, SECOND_POSE, STILL_HERE, stop_on_signals, uninterrupted

# CONFIG: the lines of a relay during a session.  An option in the command replaces them for that run only.
# Not used with --bag and on a bench port (15000 and up): there 1 decimal and no scans between.
POSE_DECIMALS = 3       # decimals of the pose lines: 1 (as the vessel), 2, 3, ...
ALL_SCANS = True        # True: also the scans between, which the bridge's target hull needs; False: two scans a second

SESSION = "lab_2026-12-03"
POSE_SOURCES = {"map": "/map_odom", "odom": "/odometry/filtered"}
VESSEL = "192.168.8.198:5050"
BENCH_PORT = 15000             # from here up, a relay forwards commands only when --vessel is given
LIDAR_MIN_M = 1.0              # the vessel writes 0 for returns of this or less (RAW_LOG, 2026-11-26)
IMU_COUNTER_MOD = 1_000_000_000


# ----------------------------------------------------------------------------- line formats
def stamp_text(t: float) -> str:
    """[HH:MM:SS.ffffff] in this computer's local time, as the vessel stamps its lines."""
    return datetime.datetime.fromtimestamp(t).strftime("[%H:%M:%S.%f]")


def yaw_deg(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.degrees(math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))


def pose_line(t: float, x: float, y: float, yaw: float, layout: str = "vessel", decimals: int = 1) -> str:
    """A pose line from the map-frame position (m) and yaw (deg, counter-clockwise)."""
    if layout == "july":
        x, y = -x, -y
    f = "%+0{}.{}f".format(5 + decimals, decimals)
    return stamp_text(t) + ",".join(f % v for v in (x, y, yaw))


def lidar_values(ranges) -> np.ndarray:
    """The vessel's LiDAR values: range x 10 truncated; no return (inf, nan) and <= 1.0 m give 0."""
    r = np.asarray(ranges, dtype=np.float32)
    r = np.where(np.isfinite(r) & (r > np.float32(LIDAR_MIN_M)), r, np.float32(0.0))
    return np.floor(r * np.float32(10.0)).astype(np.int64)


def lidar_line(t: float, ranges) -> str:
    return stamp_text(t) + "[" + ",".join("%3d" % v for v in lidar_values(ranges)) + "]"


def imu_lines(t: float, stamp_s: float, gyro_rad_s, accel_m_s2, quat_xyzw):
    """GYRO (deg/s), ACCEL (m/s^2) and QUAT lines with a millisecond counter from the message stamp."""
    counter = "%09d" % (int(round(stamp_s * 1000.0)) % IMU_COUNTER_MOD)
    v = lambda vals: ",".join("%+011.6f" % float(x) for x in vals)
    ts = stamp_text(t)
    return [ts + counter + ",GYRO," + v(math.degrees(g) for g in gyro_rad_s),
            ts + counter + ",ACCEL," + v(accel_m_s2),
            ts + counter + ",QUAT," + v(quat_xyzw)]


class RateGate:
    """Passes one message per 1/hz s on average, by the messages' own stamps (0: every message),
    never two closer than 0.85/hz: at 2 Hz from scans 0.098 s apart, intervals of 0.49 or 0.59 s
    (the bridge skips a LiDAR line less than 0.4 s after the last decision's)."""

    MIN_SPACING = 0.85

    def __init__(self, hz: float) -> None:
        self.period = 1.0 / hz if hz > 0 else 0.0
        self.due = None
        self.last = None

    def __call__(self, t: float) -> bool:
        if self.period <= 0:
            return True
        if self.due is None or t - self.due > 2 * self.period or t < self.due - 2 * self.period:
            self.due, self.last = t, None        # start, a gap, or the clock jumped back
        if t + 1e-6 < self.due:
            return False
        if self.last is not None and t - self.last < self.MIN_SPACING * self.period:
            return False
        self.due += self.period
        self.last = t
        return True


# ----------------------------------------------------------------------------- UDP link
class UdpLink:
    """The vessel's side of the UDP link, towards the field tools."""

    def __init__(self, listen_ip: str, listen_port: int, vessel=None, hey_hz: float = 2.0, log_path=None,
                 say=print, header=None) -> None:
        self.header = header                # the #RELAY line, the answer to START
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((listen_ip, listen_port))
        self.sock.setblocking(False)
        self.port = self.sock.getsockname()[1]
        self.vessel = vessel
        self.last_cmd = None                # the last command passed on: not left standing on exit
        self.cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if vessel else None
        self.clients = {}                   # address of each tool: when it was last heard
        self.hey_period = 1.0 / hey_hz if hey_hz > 0 else 0.0
        self.t_hey = 0.0
        self.say = say
        self.log = open(log_path, "a", buffering=1) if log_path else None
        self.counts = {"pose": 0, "second pose": 0, "LiDAR": 0, "scan between": 0, "IMU": 0, "sent": 0, "cmd_forwarded": 0, "cmd_dropped": 0,
                       "cmd_errors": 0, "send_errors": 0}

    def poll(self) -> None:
        """Handshakes and commands from the tools; the periodic "hey"."""
        while True:
            try:
                data, addr = self.sock.recvfrom(65535)
            except (BlockingIOError, InterruptedError):
                break
            except ConnectionResetError:
                continue
            text = data.decode("utf-8", errors="replace").strip()
            if text.startswith("$"):
                if addr in self.clients:
                    self.clients[addr] = time.monotonic()
                if self.cmd_sock is not None:
                    try:                    # a network drop must not end the relay (this runs in a ROS timer)
                        self.cmd_sock.sendto(data, self.vessel)
                        self.counts["cmd_forwarded"] += 1
                        if text.startswith("$CMD"):
                            self.last_cmd = text
                    except OSError as exc:
                        self.counts["cmd_errors"] += 1
                        if self.counts["cmd_errors"] == 1:
                            self.say("[RELAY] a command could not be sent to the vessel (%s); still trying" % exc)
                else:
                    self.counts["cmd_dropped"] += 1
                    if self.counts["cmd_dropped"] == 1:
                        self.say("[RELAY] a command arrived and was dropped (no --vessel): %s" % text[:60])
                continue
            new = addr not in self.clients
            self.clients[addr] = time.monotonic()
            if new:
                self.say("[RELAY] %s from %s:%d; streaming to it (%d listening)" % (text[:20] or "datagram",
                                                                                   addr[0], addr[1], len(self.clients)))
            if new or text != STILL_HERE:
                self._send("hey", addr)
                if self.header:
                    self._send(self.header, addr)
        now = time.monotonic()
        for addr in [a for a, heard in self.clients.items() if now - heard > CLIENT_SILENT_S]:
            del self.clients[addr]
            self.say("[RELAY] %s:%d has been silent for %.0f s: no longer streaming to it" % (addr[0], addr[1], CLIENT_SILENT_S))
        if self.hey_period and now - self.t_hey >= self.hey_period:
            self.t_hey = now
            for addr in list(self.clients):
                self._send("hey", addr)

    def _send(self, line: str, addr) -> None:
        try:
            self.sock.sendto((line + "\n").encode(), addr)
            self.counts["sent"] += 1
        except OSError:
            self.counts["send_errors"] += 1

    def emit(self, kind: str, line: str) -> None:
        self.counts[kind] += 1
        if self.log is not None:
            self.log.write(line + "\n")
        for addr in list(self.clients):
            self._send(line, addr)

    def close(self) -> None:
        if self.last_cmd not in (None, "$CMD,0.00,0.00"):
            with uninterrupted():
                for _ in range(3):          # the tools' own zero commands can no longer pass
                    try:
                        self.cmd_sock.sendto(b"$CMD,0.00,0.00", self.vessel)
                    except OSError:
                        pass
                    time.sleep(0.02)
            self.last_cmd = None
        if self.log is not None:
            self.log.close()
        self.sock.close()
        if self.cmd_sock is not None:
            self.cmd_sock.close()


# ----------------------------------------------------------------------------- formatting a message
class Formatter:
    def __init__(self, args) -> None:
        self.args = args
        self.lidar_gate = RateGate(args.lidar_hz)
        self.imu_gate = RateGate(args.imu_hz)

    @staticmethod
    def msg_stamp(msg) -> float:
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def line_time(self, msg, t_arrival: float) -> float:
        return self.msg_stamp(msg) if self.args.stamp == "header" else t_arrival

    def pose(self, msg, t_arrival):
        p = msg.pose.pose
        q = p.orientation
        return [("pose", pose_line(self.line_time(msg, t_arrival), p.position.x, p.position.y,
                                   yaw_deg(q.x, q.y, q.z, q.w), self.args.pose_layout, self.args.pose_decimals))]

    def second(self, msg, t_arrival):
        """The other source's pose, named, so that no reader takes it for the pose."""
        line = self.pose(msg, t_arrival)[0][1]
        cut = line.index("]") + 1
        return [("second pose", line[:cut] + SECOND_POSE[self.args.pose_source] + "," + line[cut:])]

    def scan(self, msg, t_arrival):
        due = self.lidar_gate(self.msg_stamp(msg))
        if not due and not self.args.all_scans:
            return []
        line = lidar_line(self.line_time(msg, t_arrival), msg.ranges)
        return [("LiDAR", line) if due else ("scan between", line.replace("]", "]SCAN", 1))]

    def imu(self, msg, t_arrival):
        if self.args.imu_hz < 0 or not self.imu_gate(self.msg_stamp(msg)):
            return []
        g, a, q = msg.angular_velocity, msg.linear_acceleration, msg.orientation
        return [("IMU", s) for s in imu_lines(self.line_time(msg, t_arrival), self.msg_stamp(msg),
                                              (g.x, g.y, g.z), (a.x, a.y, a.z), (q.x, q.y, q.z, q.w))]


# ----------------------------------------------------------------------------- live: ROS 2 subscriptions
def header_line(args, *, mode: str) -> str:
    """The `#RELAY,{...}` line at the head of --log: which pose topic and options the lines carry."""
    info = {"program": "ros2_relay.py", "mode": mode, "started": datetime.datetime.now().isoformat(timespec="seconds"),
            "pose_source": args.pose_source if args.pose_topic == POSE_SOURCES.get(args.pose_source) else "topic",
            "pose_topic": args.pose_topic, "second_pose_topic": args.second_topic, "pose_decimals": args.pose_decimals, "pose_layout": args.pose_layout,
            "scan_topic": args.scan_topic, "lidar_hz": args.lidar_hz, "all_scans": args.all_scans, "imu_topic": args.imu_topic, "imu_hz": args.imu_hz,
            "stamp": args.stamp}
    if mode == "live":
        info.update(listen="%s:%d" % (args.listen_ip, args.listen_port), vessel=args.vessel,
                    ros_domain_id=os.environ.get("ROS_DOMAIN_ID", "0 (not set)"))
    else:
        info.update(bag=os.path.abspath(os.path.expanduser(args.bag)))
    return RELAY_HEADER + json.dumps(info, separators=(",", ":"))


def run_live(args) -> None:
    try:                                # inside: ROS 2 is on the Ubuntu laptop only; the tests load this file without it
        import rclpy
        from rclpy.node import Node
        from rclpy.executors import ExternalShutdownException
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu, LaserScan
    except ImportError as exc:
        sys.exit("[RELAY] ROS 2 is not loaded (%s): run `source /opt/ros/jazzy/setup.bash` first" % exc)
    vessel = parse_addr(args.vessel) if args.vessel else None
    header = header_line(args, mode="live")
    link = UdpLink(args.listen_ip, args.listen_port, vessel, args.hey_hz, args.log, header=header)
    if link.log is not None:
        link.log.write(header + "\n")
    fmt = Formatter(args)
    rclpy.init()
    node = Node("asv_shore_relay")
    if args.reliable:
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    else:
        qos = qos_profile_sensor_data

    def cb(kind_fn):
        def f(msg):
            for kind, line in kind_fn(msg, time.time()):
                link.emit(kind, line)
        return f

    node.create_subscription(Odometry, args.pose_topic, cb(fmt.pose), qos)
    if args.second_topic:
        node.create_subscription(Odometry, args.second_topic, cb(fmt.second), qos)
    node.create_subscription(LaserScan, args.scan_topic, cb(fmt.scan), qos)
    if args.imu_hz >= 0:
        node.create_subscription(Imu, args.imu_topic, cb(fmt.imu), qos)
    node.create_timer(0.01, link.poll)
    last = {"t": time.monotonic(), "c": dict(link.counts)}

    def report():
        now, c = time.monotonic(), dict(link.counts)
        dt = now - last["t"]
        rates = ", ".join("%s %.1f/s" % (k, (c[k] - last["c"][k]) / dt) for k in ("pose", "second pose", "LiDAR", "scan between", "IMU"))
        print("[RELAY] %s; %d listening; commands forwarded %d, dropped %d, FAILED %d" % (
            rates, len(link.clients), c["cmd_forwarded"], c["cmd_dropped"], c["cmd_errors"]))
        for kind, topic in (("pose", args.pose_topic), ("second pose", args.second_topic)):
            if topic and c[kind] == last["c"][kind]:
                print("[RELAY] no %s message in the last %.0f s: check ROS_DOMAIN_ID (%s), the network and "
                      "`ros2 topic list`" % (topic, dt, os.environ.get("ROS_DOMAIN_ID", "0, not set")))
        last["t"], last["c"] = now, c

    node.create_timer(args.report_s, report)
    print("[RELAY] pose source %s: %s, %d decimal(s)%s" % (
        args.pose_source if args.pose_topic == POSE_SOURCES.get(args.pose_source) else "topic", args.pose_topic,
        args.pose_decimals, "; heading 0 = the odometry's last reset" if args.pose_topic == POSE_SOURCES["odom"] else ""))
    print("[RELAY] listening for START on %s:%d; topics %s, %s, %s; LiDAR %s, IMU %s; pose layout %s; "
          "ROS_DOMAIN_ID %s; commands %s" % (args.listen_ip, link.port, args.pose_topic, args.scan_topic,
                                             args.imu_topic, rate_text(args.lidar_hz) + (" and the scans between" if args.all_scans else ""), rate_text(args.imu_hz),
                                             args.pose_layout, os.environ.get("ROS_DOMAIN_ID", "0 (not set)"),
                                             "GO TO THE VESSEL at %s:%d" % vessel if vessel else "dropped (no --vessel)"))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        link.close()                        # the zero commands first
        print("[RELAY] stopped: %s" % ", ".join("%s %d" % kv for kv in link.counts.items()))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


# ----------------------------------------------------------------------------- offline: a bag to a raw log
def run_bag(args) -> None:
    try:                                # inside: as in run_live
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as exc:
        sys.exit("[RELAY] ROS 2 is not loaded (%s): run `source /opt/ros/jazzy/setup.bash` first" % exc)
    if not args.log:
        sys.exit("[RELAY] --bag needs --log")
    meta = os.path.join(os.path.expanduser(args.bag), "metadata.yaml")
    storage = "mcap" if os.path.exists(meta) and "mcap" in open(meta).read() else "sqlite3"
    if args.bag.endswith(".mcap"):             # a bare .mcap file (no folder or metadata.yaml)
        storage = "mcap"
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=os.path.expanduser(args.bag), storage_id=storage),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    fmt = Formatter(args)
    handlers = {args.pose_topic: fmt.pose, args.scan_topic: fmt.scan}
    if args.imu_hz >= 0:
        handlers[args.imu_topic] = fmt.imu
    missing = [t for t in handlers if t not in types]
    if missing:
        sys.exit("[RELAY] not in the bag: %s" % ", ".join(missing))
    if args.second_topic in types:
        handlers[args.second_topic] = fmt.second
    classes = {t: get_message(types[t]) for t in handlers}
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(handlers)))
    counts = {"pose": 0, "second pose": 0, "LiDAR": 0, "scan between": 0, "IMU": 0}
    with open(args.log, "w") as out:
        out.write(header_line(args, mode="bag") + "\n")
        while reader.has_next():
            topic, data, t_ns = reader.read_next()
            for kind, line in handlers[topic](deserialize_message(data, classes[topic]), t_ns * 1e-9):
                out.write(line + "\n")
                counts[kind] += 1
    print("[RELAY] %s -> %s: %s" % (args.bag, args.log, ", ".join("%s %d" % kv for kv in counts.items())))


# ----------------------------------------------------------------------------- arguments
def parse_addr(text: str):
    host, _, port = text.rpartition(":")
    if not host or not port.isdigit():
        raise SystemExit("[RELAY] give the vessel as IP:PORT, e.g. %s" % VESSEL)
    return host, int(port)


def rate_text(hz: float) -> str:
    return "off" if hz < 0 else ("every message" if hz == 0 else "%g Hz" % hz)


def main() -> None:
    stop_on_signals()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.set_defaults(second_topic=None)
    ap.add_argument("--listen-ip", default="127.0.0.1", help="where the tools send START (0.0.0.0: other computers too)")
    ap.add_argument("--listen-port", type=int, default=None, help="default: 5051 with --pose-source map, 5052 with odom")
    ap.add_argument("--vessel", default=None, metavar="IP:PORT",
                    help="forward the tools' $CMD datagrams here (default %s, and nowhere on a bench port, %d "
                         "and up); \"\": drop them" % (VESSEL, BENCH_PORT))
    ap.add_argument("--log", default=None, help="also write every line to this file (appended; with --bag: written)")
    ap.add_argument("--lidar-hz", type=float, default=2.0, help="LiDAR lines per second (0: every scan)")
    ap.add_argument("--all-scans", action=argparse.BooleanOptionalAction, default=None,
                    help="also send the scans between the LiDAR lines, as SCAN lines: for a run with the bridge's --target-hull")
    ap.add_argument("--imu-hz", type=float, default=10.0, help="IMU samples per second (0: every message, -1: none)")
    ap.add_argument("--pose-layout", choices=("vessel", "july"), default="vessel")
    ap.add_argument("--pose-decimals", type=int, default=None, help="1: as the vessel; more for finer positions (default: CONFIG; 1 for a bag or a bench port)")
    ap.add_argument("--stamp", choices=("receive", "header"), default="receive")
    ap.add_argument("--hey-hz", type=float, default=2.0, help="'hey' lines per second to each tool (0: only in reply)")
    ap.add_argument("--reliable", action="store_true", help="reliable QoS (default: best effort, as sensor data)")
    ap.add_argument("--pose-source", choices=tuple(POSE_SOURCES), default="map",
                    help="map: /map_odom (SLAM map, tied to the pool, with jumps); odom: /odometry/filtered "
                         "(smooth; zero at the odometry's last reset); the other one goes along as a second line")
    ap.add_argument("--pose-topic", default=None, help="any other nav_msgs/Odometry topic; overrides --pose-source")
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--imu-topic", default="/imu/data_raw")
    ap.add_argument("--report-s", type=float, default=10.0, help="seconds between rate reports")
    ap.add_argument("--bag", default=None, help="write this recorded bag as a raw log (--log) and exit")
    args = ap.parse_args()
    if args.listen_port is None:
        args.listen_port = RELAY_PORTS[args.pose_source]
    if args.listen_port in (5000, 5050):
        ap.error("--listen-port %d is a field tool's or the vessel's port; use another (default %d)"
                 % (args.listen_port, RELAY_PORTS[args.pose_source]))
    if args.vessel is None:
        args.vessel = "" if args.listen_port >= BENCH_PORT else VESSEL
    session = not args.bag and args.listen_port < BENCH_PORT
    if args.pose_decimals is None:
        args.pose_decimals = POSE_DECIMALS if session else 1
    if args.all_scans is None:
        args.all_scans = session and ALL_SCANS
    if not isinstance(args.pose_decimals, int) or args.pose_decimals < 1 or not isinstance(args.all_scans, bool):
        ap.error("--pose-decimals, or POSE_DECIMALS in CONFIG, must be a whole number from 1; ALL_SCANS in CONFIG True or False")
    if args.pose_topic in (None, POSE_SOURCES[args.pose_source]):
        args.second_topic = next(t for name, t in POSE_SOURCES.items() if name != args.pose_source)
    args.pose_topic = args.pose_topic or POSE_SOURCES[args.pose_source]
    if args.bag:
        run_bag(args)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
