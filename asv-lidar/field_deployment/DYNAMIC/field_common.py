"""What the field programs share: how they end, how they read CONFIG, how they take their UDP port, and whom they listen to.
Standard library only."""

import argparse
import contextlib
import json
import os
import re
import signal
import socket
import sys
import threading

# The relays of the shore computer: one per pose source, both running for a whole session.
RELAY_PORTS = {"map": 5051, "odom": 5052}
# Beside its pose lines each relay sends the other source's pose, as [time]MAP,A,B,C or [time]ODOM,A,B,C.
SECOND_POSE = {"map": "ODOM", "odom": "MAP"}
SECOND_POSE_LINE = re.compile(r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\](?P<name>MAP|ODOM),"
                              r"(?P<a>[-+]\d+\.\d+),(?P<b>[-+]\d+\.\d+),(?P<c>[-+]\d+\.\d+)\s*$")
# With --all-scans a relay sends the scans between its LiDAR lines as [time]SCAN[r0,...]: for the bridge's --target-hull only.
BETWEEN_LINE = re.compile(r"^(?P<stamp>\[\d{2}:\d{2}:\d{2}\.\d{6}\])SCAN(?P<body>\[.*\])\s*$")
RELAY_HEADER = "#RELAY,"            # a relay's first line to a tool, and the first line of its log
STILL_HERE = "HERE"                 # a tool says so to its relay ...
START_EVERY_S = 2.0                 # ... this often (START, until the first answer) ...
CLIENT_SILENT_S = 10.0              # ... and the relay forgets a tool that has been silent for this long


def stop_on_signals() -> None:
    """End on a closed terminal (SIGHUP) or `kill` (SIGTERM) as on Ctrl+C.

    Each program's KeyboardInterrupt path sends its zero commands and closes its logs; without
    this, closing the terminal tab ends the process at once and the vessel keeps the last command.
    Main thread only.  Windows gives no such signal for a closed console: stop with Esc or Ctrl+C.
    A closed terminal sends SIGHUP twice, about 1.5 ms apart (measured on Ubuntu, 2026-12-23): only
    the first one counts, or the second would cut the exit path short.
    """
    def end(signum, _frame):
        for name in ("SIGHUP", "SIGTERM"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), signal.SIG_IGN)
        if signum == getattr(signal, "SIGHUP", None):       # the terminal is gone: printing would fail
            sys.stdout = sys.stderr = open(os.devnull, "w")
        raise KeyboardInterrupt

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), end)


@contextlib.contextmanager
def uninterrupted():
    """Ctrl+C, a closed terminal and `kill` are ignored inside: for the zero commands of an exit."""
    held = {}
    if threading.current_thread() is threading.main_thread():       # only there can handlers change
        for name in ("SIGINT", "SIGHUP", "SIGTERM"):
            if hasattr(signal, name):
                held[name] = signal.signal(getattr(signal, name), signal.SIG_IGN)
    try:
        yield
    finally:
        for name, handler in held.items():
            if handler is not None:                                 # None: not set from Python
                signal.signal(getattr(signal, name), handler)


def options_given(parser, argv=None) -> set:
    """The names of the options that stand in the command.  The parser is spent afterwards: it has no defaults left."""
    for action in parser._actions:
        action.default = argparse.SUPPRESS
    return set(vars(parser.parse_args(argv)))


def relay_link(parser, args, pose_source: str, local_port: int) -> None:
    """The relay of --pose-source, or of CONFIG, and CONFIG's own port.  A command with --server-ip or --server-port
    keeps the defaults of the parser: the link to the vessel itself."""
    given = options_given(parser)
    if given & {"server_ip", "server_port"}:
        if args.pose_source:
            parser.error("give --pose-source, or --server-ip and --server-port, not both")
        return
    args.pose_source = args.pose_source or pose_source
    if args.pose_source not in RELAY_PORTS:
        parser.error("CONFIG: POSE_SOURCE = %r; allowed: %s" % (args.pose_source, ", ".join(map(repr, RELAY_PORTS))))
    args.server_ip, args.server_port = "127.0.0.1", RELAY_PORTS[args.pose_source]
    if "local_port" not in given:
        args.local_port = local_port


def bind_udp(ip: str, port: int) -> socket.socket:
    """A UDP socket that owns its port: a second program on it gets an OSError.

    SO_REUSEADDR is left out on purpose: with it two programs can hold one port, and only one of
    them receives.  UDP needs no such option to restart quickly.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):          # Windows: also against a program that sets it
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((ip, port))
    except OSError:
        sock.close()
        raise
    return sock


class Server:
    """What a tool listens to: the vessel, or one relay on this computer.

    A relay goes on streaming to a port for some seconds after its tool has moved to the other
    relay, so datagrams of any other sender are ignored (2026-12-27, FR-01).  On this computer the
    port has to match as well; the vessel may answer from any port of its own.
    """

    def __init__(self, sock, ip: str, port: int, hello: str = "START", every_s: float = START_EVERY_S, say=print) -> None:
        self.sock, self.hello, self.every_s, self.say = sock, hello, every_s, say
        self.address = (ip, port)
        try:
            self.host = socket.gethostbyname(ip)
        except OSError as exc:
            raise SystemExit("[UDP] --server-ip %s is not an address (%s)" % (ip, exc))
        self.heard = False                  # a datagram of this server has arrived
        self.relay = None                   # the relay's own description (its #RELAY line)
        self.ignored = 0                    # datagrams of other senders
        self.hellos = 0
        self.t_hello = None

    def accepts(self, data: bytes, sender) -> bool:
        if sender[0] != self.host or (self.host.startswith("127.") and sender[1] != self.address[1]):
            self.ignored += 1
            if self.ignored == 1:
                self.say("[UDP] datagrams from %s:%d are ignored: this run listens to %s:%d only" % (sender[:2] + self.address))
            return False
        self.heard = True
        if data.startswith(RELAY_HEADER.encode()):
            try:
                self.relay = json.loads(data.decode()[len(RELAY_HEADER):])
            except ValueError:
                pass
        return True

    def greet(self, now: float) -> bool:
        """START until the first answer; then, to a relay only, a sign of life.  True when sent."""
        every_s = START_EVERY_S if self.relay else 0.0 if self.heard else self.every_s
        if self.t_hello is not None and (every_s <= 0 or now - self.t_hello < every_s):
            return False
        self.t_hello = now
        try:
            self.sock.sendto(((STILL_HERE if self.relay else self.hello) + "\n").encode(), self.address)
        except OSError as exc:
            self.say("[UDP] handshake not sent (%s): check --server-ip and the network" % exc)
            return False
        self.hellos += self.relay is None
        return True
