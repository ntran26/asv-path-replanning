"""What each heading source would have given a run on the 26 November pool bag, using only what was known at the time.

    python compare_headings.py <folder with pool.npz, pool_res.npz (../heading_check_20261126) and scans/odom.log>

Reference: the wall direction of ../heading_check_20261126 (own fit, 10 scans/s).  Sources, raw ROS yaw:
  odom         /odometry/filtered as received
  map          /map_odom
  odom+walls   odometry turned by the running median of the last 6 scans (3 s) of pool_walls.scan_walls at 2 scans/s
  gyro, still  gyro z integrated, bias = its mean in the 30 s before the start (takes the vessel for still)
  gyro, walls  the same, bias = slope of (gyro minus scan_walls heading) in those 30 s
Error: source minus reference, counted from the start of the run (the frame is anchored there).
"""
import calendar, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import udp_live_p3                                  # sets the module paths of the bridge
import log_parser, pool_walls
folder = sys.argv[1]; deg = np.degrees
z, res = np.load(folder + "/pool.npz"), np.load(folder + "/pool_res.npz")
odom, mapo, imu = z["/odometry/filtered"], z["/map_odom"], z["/imu/data_raw"]
day = calendar.timegm((2026, 11, 26, 0, 0, 0)) - 11 * 3600        # local midnight (AEDT)
at = lambda text: day + sum(int(v) * m for v, m in zip(text.split(":"), (3600, 60, 1)))

# The LiDAR lines as the bridge reads them, and the walls in each.
cache = folder + "/scan_walls.npz"
if not os.path.exists(cache):
    ts, walls = [], []
    for line in open(folder + "/scans/odom.log"):
        i = line.find("]")
        if line[0] != "[" or line[i + 1] != "[": continue
        v = np.array([int(x) for x in line[i + 2: line.rindex("]")].split(",")], float)
        ts.append(day + log_parser._ts_to_seconds(line[1:i])); walls.append(v)
    raw = np.array(walls); np.savez(cache, ts=ts, raw=raw)
c = np.load(cache); t, raw = c["ts"], c["raw"]
# as BluefinStreamDecoder: value 0 is no return, decimetres, reversed to run clockwise
heading = np.array([np.nan if h is None else h for h in (pool_walls.scan_walls(np.where(r > 0, r / 10.0, 99.0)[::-1])[0] for r in raw)])

on = lambda rows, y: np.interp(t, rows[:, 0], y)
O = on(odom, deg(np.unwrap(odom[:, 4]))); near = np.interp(mapo[:, 0], odom[:, 0], deg(np.unwrap(odom[:, 4])))
M = (near + deg(np.unwrap(mapo[:, 4] - np.radians(near))))[np.clip(np.searchsorted(mapo[:, 0], t) - 1, 0, len(mapo) - 1)]
G = on(imu, np.concatenate([[0], np.cumsum(deg(imu[:-1, 2]) * np.clip(np.diff(imu[:, 0]), 0, 0.05))]))
T = np.interp(t, res["ts"], res["O"] - res["r"])                                  # the reference
free = G - np.polyval(np.polyfit(t[t > at("11:18:55")], (G - T)[t > at("11:18:55")], 1), t)     # gyro without its bias (fitted afterwards)

# Odometry corrected by the walls: the rotation is followed through 90 deg steps, the median of the last 6 scans that had walls.
W, last, turn = np.full(len(t), np.nan), [], None
seen = np.full(len(t), np.nan)                                                    # scan_walls as a continuous raw yaw
for k in range(len(t)):
    if np.isfinite(heading[k]):
        r = -heading[k] - O[k]; r = r if turn is None else turn + pool_walls.wrap(r - turn, 90.0)
        last = (last + [r])[-6:]; turn = float(np.median(last)); seen[k] = O[k] + r
    if turn is not None: W[k] = O[k] + turn

def bias_from(k0, how):
    k = np.where((t >= t[k0] - 30) & (t <= t[k0]))[0]
    if how == "still": return (G[k[-1]] - G[k[0]]) / (t[k[-1]] - t[k[0]])
    k = k[np.isfinite(seen[k])]; return np.polyfit(t[k] - t[k0], G[k] - seen[k], 1)[0] if len(k) > 20 else np.nan

speed = np.hypot(on(odom, odom[:, 5]), on(odom, odom[:, 6])); rate = np.gradient(T, t)
still = np.array([(speed[max(k - 60, 0):k + 1] < 0.1).all() for k in range(len(t))])       # not driving for 30 s; it may turn on the water
NAMES = ("odom", "map", "odom+walls", "gyro, still", "gyro, walls")
def error(name, k0, k):
    if name.startswith("gyro"): y = G - bias_from(k0, name.split()[1]) * (t - t[k0])
    else: y = {"odom": O, "map": M, "odom+walls": W}[name]
    return (y[k] - y[k0]) - (T[k] - T[k0])
rows = []
def table(title, starts):
    print(f"\n{title}: {len(starts)} starts"); 
    print("%-12s" % "" + "".join("| %2d s: end med/95/max, largest on the way med/95/max " % H for H in (30, 60, 90)) + "| 15 m sideways, m med/95/max")
    for name in NAMES:
        text = "%-12s" % name
        for H in (30, 60, 90):
            E = [error(name, a, np.arange(a, np.searchsorted(t, t[a] + H))) for a in starts if t[a] + H < t[-1]]
            end, big = np.abs([e[-1] for e in E]), np.array([np.abs(e).max() for e in E])
            row = [*np.percentile(end, [50, 95]), end.max(), *np.percentile(big, [50, 95]), big.max()]; rows.append(dict(part=title, source=name, seconds=H, starts=len(E), values=[round(float(v), 2) for v in row]))
            text += "| %5.1f %5.1f %5.1f  %5.1f %5.1f %5.1f %s" % (*row, " " * 9)
        side = []
        for a in starts:                                                         # 15 m at 0.75 m/s: 20 s
            k = np.arange(a, np.searchsorted(t, t[a] + 20.0)); s = np.cumsum(0.75 * np.sin(np.radians(error(name, a, k)))[1:] * np.diff(t[k])); side.append(abs(s[-1]))
        row = [*np.percentile(side, [50, 95]), max(side)]; rows.append(dict(part=title, source=name, metres=15, starts=len(side), values=[round(float(v), 2) for v in row])); print(text + "| %.2f %.2f %.2f" % tuple(row))

if __name__ == "__main__":
    d = np.array([pool_walls.wrap(q, 90.0) for q in (-heading - T)]); d = np.array([pool_walls.wrap(q - np.nanmedian(d), 90.0) for q in d]); from4 = t >= at("11:18:55")
    print("scans %d; without walls: %.1f %% of all, %.1f %% from D0-4 on, longest run without %d scans" % (len(t), 100 * np.isnan(heading).mean(), 100 * np.isnan(heading[from4]).mean(), max(len(x) for x in "".join("x" if v else " " for v in np.isnan(heading)).split(" "))))
    print("scan_walls against the reference, per scan: median |.| %.2f, 95 %% %.2f, largest %.1f deg; beyond 5 deg %.1f %%; from D0-4 on 95 %% %.2f, largest %.1f" % (*np.nanpercentile(np.abs(d), [50, 95]), np.nanmax(np.abs(d)), 100 * np.nanmean(np.abs(d) > 5), np.nanpercentile(np.abs(d[from4]), 95), np.nanmax(np.abs(d[from4]))))
    for what, ref in (("the reference", T), ("the bias-free gyro", free)):
        e = (W - ref)[from4]; e = e - np.median(e); print("odom+walls against %s from D0-4 on, absolute: sd %.2f, 95 %% %.2f, largest %.1f deg" % (what, e.std(), np.percentile(np.abs(e), 95), np.abs(e).max()))
        for H in (30, 60, 90):
            k = np.where(from4 & (t < t[-1] - H))[0]; j = np.searchsorted(t, t[k] + H); q = np.abs((W - ref)[j] - (W - ref)[k]); print("    change in %d s: %.1f / %.1f / %.1f" % (H, *np.percentile(q, [50, 95]), q.max()))
    every = np.arange(len(t))[::4]; end = t[-1] - 20.5; ok = lambda k, a, b: t[k] >= at(a) and t[k] <= min(at(b), end) and t[k] > t[0] + 30
    table("A. not driving for 30 s before the start, whole bag", [k for k in every if still[k] and ok(k, "11:09:01", "11:36:30")])
    table("B. any start, D0-4 on", [k for k in every if ok(k, "11:18:55", "11:36:30")])
    table("A2. the same, D0-4 on", [k for k in every if still[k] and ok(k, "11:18:55", "11:36:30")])
    table("C. D0-1 and D0-2, lying at S, turning slowly", [k for k in every if ok(k, "11:13:11", "11:15:11") or ok(k, "11:16:41", "11:17:15")])
    print("\nbias measured in the 30 s before a start, deg/s (fitted over the bag from D0-4 on: %.3f)" % np.polyfit(t[from4], (G - T)[from4], 1)[0])
    for title, sel in (("A", lambda k: still[k] and ok(k, "11:09:01", "11:36:30")), ("C", lambda k: ok(k, "11:13:11", "11:15:11") or ok(k, "11:16:41", "11:17:15"))):
        ks = [k for k in every if sel(k)]
        for how in ("still", "walls"): b = np.array([bias_from(k, how) for k in ks]); print("  %s, %-5s: median %.3f, 5-95 %% %.3f to %.3f; real turn in those 30 s: median %.1f, largest %.1f deg" % (title, how, np.nanmedian(b), *np.nanpercentile(b, [5, 95]), np.median([abs(T[k] - np.interp(t[k] - 30, t, T)) for k in ks]), max(abs(T[k] - np.interp(t[k] - 30, t, T)) for k in ks)))
    json.dump(rows, open(HERE + "/results.json", "w"), indent=1)
