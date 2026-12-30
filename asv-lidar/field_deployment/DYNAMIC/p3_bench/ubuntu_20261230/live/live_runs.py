"""Live relay on a played bag, and the bridge on it with its real window in a nested display (Xephyr), keys by XTEST.
Bench ports only; ROS domain 77, this computer only; the bridge runs with --no-send.   live_runs.py <case> ..."""
import ctypes, json, os, re, signal, subprocess, sys, time
F = "/home/nam/asv-path-replanning/asv-lidar/field_deployment/DYNAMIC"; H = os.path.expanduser("~/bag_check/live"); OUT = F + "/p3_bench/ubuntu_20261230/live"
ROS = "source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; "
CASES = {   # pose source, relay port, --all-scans, script of (what to wait for or seconds, key)
    "odom_all": ("odom", 15052, True, [("READY: SPACE", None), (1, "space"), (25, "space"), (6, "space"), (30, "Escape")]),
    "map_all": ("map", 15051, True, [("READY: SPACE", None), (1, "space"), (25, "space"), (6, "space"), (30, "Escape")]),
    "odom_two": ("odom", 15052, False, [("READY: SPACE", None), (1, "space"), (20, "Escape")]),
}
X, T = ctypes.CDLL("libX11.so.6"), ctypes.CDLL("libXtst.so.6")
X.XOpenDisplay.restype = ctypes.c_void_p; X.XDefaultRootWindow.restype = ctypes.c_ulong; X.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
X.XQueryTree.argtypes = [ctypes.c_void_p, ctypes.c_ulong, *[ctypes.POINTER(ctypes.c_ulong)] * 2, ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)), ctypes.POINTER(ctypes.c_uint)]
X.XSetInputFocus.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]; X.XFlush.argtypes = [ctypes.c_void_p]
X.XStringToKeysym.restype = ctypes.c_ulong; X.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]; T.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
def windows(d):
    r, p, c, n = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.POINTER(ctypes.c_ulong)(), ctypes.c_uint()
    X.XQueryTree(d, X.XDefaultRootWindow(d), r, p, c, n); return [c[i] for i in range(n.value)]
def key(d, name):
    for w in windows(d): X.XSetInputFocus(d, w, 1, 0)
    X.XFlush(d); time.sleep(0.2); k = X.XKeysymToKeycode(d, X.XStringToKeysym(name.encode()))
    T.XTestFakeKeyEvent(d, k, 1, 0); T.XTestFakeKeyEvent(d, k, 0, 0); X.XFlush(d)
def start(cmd, log, **env): return subprocess.Popen(["bash", "-c", cmd], stdout=open(log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1", **env})
def stop(p, sig=signal.SIGINT, wait=12):
    if p.poll() is None:
        os.killpg(p.pid, sig)
        try: p.wait(wait)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGTERM); p.wait(5)
busy = subprocess.run("ss -lun | grep -E ':(15001|15051|15052) '", shell=True, capture_output=True, text=True).stdout
assert not busy, busy
xe = start("exec Xephyr :77 -screen 1300x760 -title 'bridge bench test'", H + "/xephyr.log"); time.sleep(2)
d = X.XOpenDisplay(b":77"); assert d
try:
    for case in sys.argv[1:]:
        source, port, allscans, script = CASES[case]; offset, rotation = (1567, 38) if source == 'map' else (1260, 36); log = f"{H}/{case}"; procs = []
        try:
            procs.append(start(f"{ROS} cd {F}; exec python ros2_relay.py --pose-source {source} --pose-decimals 3 --listen-port {port} {'--all-scans' if allscans else ''} --log {log}_relay_lines.log", log + "_relay.txt")); time.sleep(4)
            b = start(f"cd {F}; exec python {H}/bridge_on_bench_ports.py --bind-ip 127.0.0.1 --pose-source {source} --local-port 15001 --heading received --map-rotation {rotation} --scenario medium_1 --target-hull --pillar-side 0.4 --static-pillar-side 0.4 --stop-at-goal --rudder-sign -1 --no-send --out-dir {OUT} --run-id {case}", log + "_bridge.txt", DISPLAY=":77", SDL_VIDEODRIVER="x11")
            procs.append(b); t0 = time.time()
            while 'START sent' not in open(log + '_bridge.txt').read() and b.poll() is None and time.time() - t0 < 90: time.sleep(0.2)
            procs.append(start(f"{ROS} exec ros2 bag play ~/rosbag2_2026_11_26-11_08_31 --topics /map_odom /odometry/filtered /scan /imu/data_raw --start-offset {offset}", log + "_bag.txt"))
            for wait, k in script:
                if isinstance(wait, str):
                    while wait not in open(log + "_bridge.txt").read() and b.poll() is None and time.time() - t0 < 60: time.sleep(0.2)
                else: time.sleep(wait)
                if k: key(d, k); print(f"{case} {time.time() - t0:6.1f} s: {k}", flush=True)
            try: b.wait(20); print(case, "bridge ended by itself after Esc, exit", b.returncode, flush=True)
            except subprocess.TimeoutExpired: print(case, "bridge STILL RUNNING after Esc", flush=True)
        finally:
            for p in reversed(procs): stop(p)
finally:
    stop(xe, signal.SIGTERM)
