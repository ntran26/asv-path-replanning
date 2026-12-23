"""What the field programs share: how they end, and how they take their UDP port.  Standard library only."""

import os
import signal
import socket
import sys


def stop_on_signals() -> None:
    """End on a closed terminal (SIGHUP) or `kill` (SIGTERM) as on Ctrl+C.

    Each program's KeyboardInterrupt path sends its zero commands and closes its logs; without
    this, closing the terminal tab ends the process at once and the vessel keeps the last command.
    Main thread only.  Windows gives no such signal for a closed console: stop with Esc or Ctrl+C.
    """
    def end(signum, _frame):
        if signum == getattr(signal, "SIGHUP", None):       # the terminal is gone: printing would fail
            sys.stdout = sys.stderr = open(os.devnull, "w")
        raise KeyboardInterrupt

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), end)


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
