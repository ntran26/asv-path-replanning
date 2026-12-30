"""Bridge started by hand, so that CONFIG is used: live relay on a played bag, and the bridge on it with its real window in a nested display (Xephyr), keys by XTEST.
Bench ports only; ROS domain 77, this computer only; the bridge runs with --no-send.   live_runs.py <case> ..."""
import ctypes, json, os, re, signal, subprocess, sys, time
F = "/home/nam/asv-path-replanning/asv-lidar/field_deployment/DYNAMIC"; H = os.path.expanduser("~/bag_check/config_check"); OUT = H + "/runs"
ROS = "source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; "
LONG = [("READY: SPACE", None), (1, "space"), (25, "space"), (6, "space"), (30, "Escape")]
SHORT = [("READY: SPACE", None), (1, "space"), (25, "Escape")]
FULL, TURN = "--pose-decimals 3 --all-scans", " --map-rotation=-81"
BY_SERVER, BY_SOURCE = "udp_live_p3.py {case} --server-ip 127.0.0.1 --server-port {port}", H + "/bridge_on_bench_ports.py {case} --pose-source %s"
CASES = {   # relay, port, relay options, bag offset, bridge program and options (CONFIG gives the rest), script
    # A: --server-ip and --server-port, as a relay on another port is reached; without the map rotation the bag's heading is off
    "A_no_rotation": ("odom", 15052, FULL, 1026, BY_SERVER, "hard_3", [(25, "space"), (3, "Escape")]),
    "A_hard_3": ("odom", 15052, FULL, 1026, BY_SERVER + TURN, "hard_3", LONG),
    # B: --pose-source, the relay ports moved to the bench by bridge_on_bench_ports.py
    "B_hard_3": ("odom", 15052, FULL, 1026, BY_SOURCE % "odom" + TURN, "hard_3", LONG),
    "B_medium_1": ("odom", 15052, FULL, 1026, BY_SOURCE % "odom" + TURN, "medium_1", LONG),
    # C: the relay on a bench port without its two options
    "C_map_plain": ("map", 15051, "", 1023, BY_SOURCE % "map" + TURN, "hard_3", SHORT),
    "C_odom_plain": ("odom", 15052, "", 1026, BY_SOURCE % "odom" + TURN, "hard_3", SHORT),
    "D_map_full": ("map", 15051, FULL, 1023, BY_SOURCE % "map" + TURN, "hard_3", SHORT),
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
        relay, port, relay_options, offset, bridge, name, script = CASES[case]; log = f"{H}/{case}"; procs = []
        try:
            procs.append(start(f"{ROS} cd {F}; exec python ros2_relay.py --pose-source {relay} --listen-port {port} {relay_options} --log {log}_relay_lines.log", log + "_relay.txt")); time.sleep(4)
            cmd = f"python {bridge.format(case=name, port=port)} --local-port 15001 --no-send --out-dir {OUT}/{case}"; print(case, cmd, flush=True)
            b = start(f"cd {F}; exec {cmd}", log + "_bridge.txt", DISPLAY=":77", SDL_VIDEODRIVER="x11")
            procs.append(b); t0 = time.time()
            while 'START sent' not in open(log + '_bridge.txt').read() and b.poll() is None and time.time() - t0 < 90: time.sleep(0.2)
            procs.append(start(f"{ROS} exec ros2 bag play ~/rosbag2_2026_11_26-11_08_31 --topics /map_odom /odometry/filtered /scan /imu/data_raw --start-offset {offset}", log + "_bag.txt"))
            for wait, k in script:
                if isinstance(wait, str):
                    while wait not in open(log + "_bridge.txt").read() and b.poll() is None and time.time() - t0 < 60: time.sleep(0.2)
                else: time.sleep(wait)
                if k: key(d, k); print(f"{case} {time.time() - t0:6.1f} s: {k}", flush=True)
            t1 = time.time()
            try: b.wait(300); print(case, f"bridge ended by itself {time.time() - t1:.0f} s after Esc, exit", b.returncode, flush=True)
            except subprocess.TimeoutExpired: print(case, "bridge STILL RUNNING after Esc", flush=True)
        finally:
            for p in reversed(procs): stop(p)
finally:
    stop(xe, signal.SIGTERM)
