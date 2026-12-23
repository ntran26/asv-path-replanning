"""What the field programs share: how they end, and how they take their UDP port.  Standard library only."""

import contextlib
import os
import signal
import socket
import sys
import threading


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
