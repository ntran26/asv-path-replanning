"""The bridge on recorded logs with and without --correct-heading: heading against the walls and against the gyro, own motion, position.

    python check_logs.py                                    the logs of 26 November kept in the repository
    python check_logs.py --odom odom.log --map map.log      two relay logs of a whole bag (ros2_relay.py --bag, 3 pose decimals)

The bridge's own path (`udp_live_p3.FrameHandler`) decides on two scans a second; nothing is sent.  References, both made
afterwards from the whole log: the walls in every scan smoothed over 3 s along the gyro, and the gyro alone (/imu/data_raw),
its bias fitted to the walls.  Errors are counted as the change over 60 s, as in ../heading_check_20261126, and as they are.  The vessel's own
logs hold another gyro, whose scale is off by tens of degrees in their turns: it is left out there.  Position: the distances to the pool walls
where both walls of a pair are seen, as far apart as the pool is wide or long.  On a whole bag these lines hold the frame's whole turn since
its start, not that of a one-minute run: ../ubuntu_heading_correction_20261230/position_single_walls.py starts each window afresh.
"""
import argparse, contextlib, io, json, math, os, re, sys, tempfile
import numpy as np
from scipy.ndimage import median_filter
HERE = os.path.dirname(os.path.abspath(__file__)); BRIDGE = os.path.join(HERE, "..", ".."); sys.path.insert(0, BRIDGE)
import udp_live_p3 as live, position_check
import p3_bridge as pb, pool_walls, constants as cfg
from field_common import BETWEEN_LINE
from log_parser import BluefinStreamDecoder, _ts_to_seconds
from p3_link import PoseSync
from ros2_relay import RateGate
wrap, GYRO, LIDAR = pool_walls.wrap, re.compile(r"^\[(.{15})\]\d+,GYRO,[-+\d.]+,[-+\d.]+,([-+\d.]+)"), BluefinStreamDecoder._re_lidar
UBUNTU, NOV = "p3_bench/ubuntu_20261230/live/", "2026-11-26/"
START_D04 = 11 * 3600 + 18 * 60 + 55


def lines_of(path, as_odom=False):
    """The log's lines with two LiDAR lines a second, and [(t, ranges)] of all scans; as_odom: a map relay's log read as the odometry relay's."""
    gate, out, scans, decoder = RateGate(2.0), [], [], BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map="nov2026")
    decoder.feed("[00:00:00.000000]+000.000,+000.000,+000.000")
    for line in open(path, errors="ignore"):
        line = line.strip()
        between = BETWEEN_LINE.match(line)
        if between or LIDAR.match(line):
            plain = between["stamp"] + between["body"] if between else line
            if live.not_decodable(plain):
                continue
            t = _ts_to_seconds(line[1:16]); scans.append((t, decoder.feed(plain).lidar_m))
            if between or not gate(t):
                continue
        elif as_odom and "]ODOM," in line:
            line = line.replace("]ODOM,", "]")
        elif as_odom and BluefinStreamDecoder._re_pose.match(line):
            line = line.replace("]", "]MAP,")
        if line.startswith("["):
            out.append(line)
    return out, scans


def reference(lines, scans, after):
    """t, the heading by the walls (continuous, up to a multiple of 90 deg), the same by the gyro alone."""
    g = np.array(sorted((_ts_to_seconds(m[1]), -float(m[2])) for m in map(GYRO.match, lines) if m))
    t = np.array([s[0] for s in scans]); walls = [pool_walls.scan_walls(s[1])[0] for s in scans]
    G = np.interp(t, g[:, 0], np.r_[0, np.cumsum(0.5 * (g[1:, 1] + g[:-1, 1]) * np.clip(np.diff(g[:, 0]), 0, 0.5))])
    x, last = np.full(len(t), np.nan), []
    for i, h in enumerate(walls):
        if h is not None:
            x[i] = h - G[i] if not last else np.median(last) + wrap(h - G[i] - np.median(last), 90.0); last = (last + [x[i]])[-21:]
    ok = np.isfinite(x); T = G + np.interp(t, t[ok], median_filter(x[ok], 31)); q = t >= after
    A = np.column_stack([np.ones(len(t)), t - t[0]]); fit = np.linalg.lstsq(A[q], (T - G)[q], rcond=None)[0]
    return t, T, A @ fit + G, int((~ok).sum())


def walls_position(scans, t, T, at):
    """The LiDAR's place in the pool (across, along) at the decisions `at`: each only where both walls of the pair are seen and lie
    as far apart as the pool is wide or long; NaN elsewhere.  Which end of the pool is which stays open."""
    seen = []
    for k in np.searchsorted(t, at - 1e-3).clip(0, len(t) - 1):
        heading, d = pool_walls.scan_walls(scans[k][1])
        turns = 0 if heading is None else int(round((T[k] - heading) / 90.0))
        d = pool_walls.renamed(d, turns)
        seen.append([d.get(name, np.nan) for name in ("left", "right", "astern", "ahead")])
    seen, best = np.array(seen) + position_check.HALF_STEP_M, None
    for pairs in ((0, 1, 2, 3), (2, 3, 0, 1)):
        near = [np.abs(seen[:, pairs[i]] + seen[:, pairs[i + 1]] - position_check.POOL_M[i // 2]) < 0.4 for i in (0, 2)]
        place = np.full((len(at), 2), np.nan)                  # in the axes of T: x to the right of heading 0, y ahead
        for i, q in zip((0, 2), near):
            low, high, axis = pairs[i], pairs[i + 1], 0 if pairs[i] == 0 else 1
            place[q, axis] = 0.5 * (seen[q, low] - seen[q, high])
        if best is None or sum(q.sum() for q in near) > best[0]: best = (sum(q.sum() for q in near), place)
    return best[1]


def bridge(lines, source, on, rotation):
    args = live.build_parser().parse_args(["--start", "5,2", "--goal", "5,22", "--safety", "off", "--headless", "--pose-source", source, "--run-id", "r",
        "--map-rotation", str(rotation), "--out-dir", tempfile.mkdtemp(prefix="p3_check_")] + ["--correct-heading"] * on)
    with contextlib.redirect_stdout(io.StringIO()):
        h, folder, _ = live.setup(args); sync = PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map="nov2026"))
        for line in lines:
            f = h.take(line, _ts_to_seconds(line[1:16]), sync)
            if f is not None: h.handle(f, fresh=sync.last_fresh, pose_age_s=0.0, pose_wait_s=0.0, t_release=0.0, send=lambda m: False)
        h.close()
    rows = [r for r in map(json.loads, open(os.path.join(folder, "decisions.jsonl"), encoding="utf-8")) if r["type"] == "decision"]
    return h, np.array([[_ts_to_seconds(r["telemetry"]["ts"]), *r["sensor"]["pose"], *r["sensor"]["ego"]] for r in rows]), rows


three = lambda e: "%.2f / %.2f / %.2f" % (np.percentile(np.abs(e), 50), np.percentile(np.abs(e), 95), np.abs(e).max())


def study(name, path, source, as_odom=False, after=0.0, own_gyro=False):
    lines, scans = lines_of(path, as_odom); t, T, gyro, none = reference(lines, scans, after)
    first = next(l for l in lines if BluefinStreamDecoder._re_pose.match(l)); t0 = min(_ts_to_seconds(first[1:16]), t[0])
    yaw = {m["name"]: -float(m["c"]) for m in map(live.SECOND_POSE_LINE.match, lines[:4000]) if m}.get("ODOM") if source == "map" and any("]ODOM," in l for l in lines[:4000]) else None
    if yaw is None: yaw = -float(BluefinStreamDecoder._re_pose.match(first)["yaw"])
    rotation = round(wrap(pool_walls.scan_walls(scans[0][1])[0] - yaw, 90.0), 1)
    print(f"\n{name}: {path}, {t[-1] - t[0]:.0f} s, {len(scans)} scans, {none} without walls")
    runs = {}
    for on in (0, 1):
        h, R, rows = bridge(lines, source, on, rotation); runs[on] = R; k = R[:, 0]           # each decision at the stamp of its own scan
        heading = np.degrees(np.unwrap(np.radians(R[:, 3]))); q = k >= after
        for what, ref in (("the walls", T), ("the gyro", gyro))[:2 - own_gyro]:
            e = heading - np.interp(k, t, ref); e = np.array([wrap(v, 90.0) if on else v for v in e]); e = e[q]; tq = k[q]
            j = np.searchsorted(tq, tq + 60.0); a = np.flatnonzero(j < len(tq)); change = e[j[a]] - e[a]
            print("  %-9s heading against %-9s change over 60 s %s (n %d); about its median %s" % (
                "option on" if on else "off", what, three(change) if len(a) else "-", len(a), three(e - np.median(e))))
        if on:
            c = h.correction; print("  correction: %s, largest change per decision %.2f deg" % (dict(c.counts), c.largest_step))
            read = np.array([np.nan if r["heading_correction"]["reading_deg"] is None else r["heading_correction"]["reading_deg"] - r["heading_correction"]["since_start_deg"] - c.start for r in rows])
            print("  readings more than 5 deg off the correction: %d of %d" % (np.nansum(np.abs(read) > 5), len(read)))
    a, b = runs[0], runs[1]; m = min(len(a), len(b)); steps = [np.hypot(*np.diff(r[:m, 1:3], axis=0).T) for r in (a, b)]
    print("  largest difference on - off: length of a position step %.4f m, surge %.4f, sway %.4f m/s, yaw rate %.4f deg/s; largest step of position %.2f m off, %.2f m on" % (
        np.abs(steps[0] - steps[1]).max(), *np.abs(a[:m, 4:] - b[:m, 4:]).max(axis=0), steps[0].max(), steps[1].max()))
    k = a[:m, 0]; place = walls_position(scans, t, T, k); found = []
    turn = math.radians(wrap(b[0, 3] - np.interp(k[0], t, T)))         # the bridge's axes against those of T
    for R in (a, b):
        x, y = R[:m, 1] * math.cos(turn) - R[:m, 2] * math.sin(turn), R[:m, 1] * math.sin(turn) + R[:m, 2] * math.cos(turn)
        for axis, own in enumerate((x, y)):
            h_ = np.radians(np.interp(k, t, T)); d = place[:, axis] - own - position_check.LIDAR_AHEAD_M * (np.sin(h_), np.cos(h_))[axis]
            ok = np.flatnonzero(np.isfinite(d) & (k >= after)); j = np.searchsorted(k[ok], k[ok] + 60.0); q = j < len(ok); found.append(np.abs(d[ok[j[q]]] - d[ok[q]]))
    for name_, e in (("off", np.r_[found[0], found[1]]), ("option on", np.r_[found[2], found[3]])):
        print("  %-9s position against the wall distances, one axis, change over 60 s: %s" % (name_, three(e) + " m (n %d)" % len(e) if len(e) > 20 else "too few scans with both walls"))
    moving = np.hypot(b[:m, 4], b[:m, 5]) > 0.3
    if moving.sum() > 20:                       # a vessel under way moves along its bow: sway is small if heading and steps fit together
        print("  under way (%d decisions), sway against surge, median of the angle: off %.1f deg, on %.1f deg" % (
            moving.sum(), *[np.median(np.abs([wrap(v, 180.0) for v in np.degrees(np.arctan2(r[:m, 5], r[:m, 4]))[moving]])) for r in (a, b)]))
    return runs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--odom", type=os.path.abspath); ap.add_argument("--map", type=os.path.abspath); args = ap.parse_args(); os.chdir(BRIDGE)
    pb.source_hashes = lambda: {}; policy = pb.Policy(); pb.Policy = lambda *a, **k: policy
    if args.odom or args.map:
        for name, path, source in (("odometry", args.odom, "odom"), ("map with the odometry's heading", args.map, "map")):
            if path: study(name, path, source, after=START_D04)
    else:
        study("odometry, first part", UBUNTU + "odom_all/telemetry.log", "odom")
        study("odometry, second part", UBUNTU + "map_all/telemetry.log", "odom", as_odom=True)
        study("map with the odometry's heading", UBUNTU + "map_all/telemetry.log", "map")
        for n in (4, 5, 6): study(f"D0-{n}, the vessel's own log: heading and position of /map_odom", NOV + f"D0-{n}-RAW.log", "odom", own_gyro=True)
