"""D0-6 of 26 November 2026: how often the LiDAR returned from the target's white cylinder, by range.
Run from field_deployment."""
import re
import numpy as np

LOG = "DYNAMIC/2026-11-26/D0-6-RAW.log"
BEAM = np.pi / 360
# (seed time, seed range, first, last) of the stretches in which the target can be followed, in s and m
STRETCHES = ((0, 4.3, 0, 212), (222, 6.6, 217.8, 232), (240, 5.9, 235.8, 251.4), (258, 6.2, 257.3, 264))
MISSED = ((212.6, 217.6), (251.6, 256.8))       # nothing in the open water; read from plots of the scans


def read_log():
    poses, scans, tilts = [], [], []
    for line in open(LOG, errors="ignore"):
        m = re.match(r"\[(\d+):(\d+):([\d.]+)\](.*)", line)
        if not m:
            continue
        t, body = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]), m[4].strip()
        if body.startswith("["):
            scans.append((t, [int(v) for v in body.strip("[] ").rstrip(",").split(",") if v.strip()]))
        elif ",QUAT," in body:
            tilts.append((t, *map(float, body.split(",")[2:])))
        elif re.fullmatch(r"([+-]\d+\.\d,){2}[+-]\d+\.\d", body):
            poses.append((t, *map(float, body.split(","))))
    scans = [s for s in scans if len(s[1]) == 720]
    poses, tilts, ts = np.array(poses), np.array(tilts), np.array([s[0] for s in scans])
    heading = np.interp(ts, poses[:, 0], np.unwrap(np.radians(poses[:, 3])))
    x, y, z, w = tilts[:, 1:].T / np.linalg.norm(tilts[:, 1:], axis=1)
    up = [np.degrees(np.arcsin(v)) for v in (2 * (x * z - w * y), 2 * (y * z + w * x))]
    return ts - ts[0], np.array([s[1] for s in scans]) / 10, heading, [np.interp(ts, tilts[:, 0], u) for u in up]


t, R, heading, tilt = read_log()
angle = heading[:, None] + np.arange(720) * BEAM
ux, uy = R * np.cos(angle), R * np.sin(angle)       # relative to the vessel, so jumps of the pose cancel


def clusters(i):
    ok, out = np.where(R[i] > .5)[0], []
    cut = np.where((np.diff(ok) > 5) | (np.hypot(np.diff(ux[i, ok]), np.diff(uy[i, ok])) > .6))[0] + 1
    for g in np.split(ok, cut):
        width = np.hypot(ux[i, g[-1]] - ux[i, g[0]], uy[i, g[-1]] - uy[i, g[0]])
        if width < 1.9:
            out.append((ux[i, g].mean(), uy[i, g].mean(), len(g), width))
    return np.array(out).reshape(-1, 4)


place, beams, width = np.full((len(t), 2), np.nan), np.full(len(t), -1.), np.zeros(len(t))
for start, r0, first, last_t in STRETCHES:
    i0 = int(np.searchsorted(t, start))
    c = clusters(i0)
    c = c[c[:, 2] >= 2]
    seed = c[abs(np.hypot(c[:, 0], c[:, 1]) - r0).argmin(), :2]
    for step in (1, -1):
        q, v, last, i = seed.copy(), np.zeros(2), i0, i0
        while 0 <= i < len(t) and first <= t[i] <= last_t:
            k = abs(i - last)
            guess, c = q + v * k, clusters(i)
            e = np.hypot(c[:, 0] - guess[0], c[:, 1] - guess[1])
            j = e.argmin()
            if e[j] < min(.6 + .03 * k, 1.2):
                if k:
                    v = .9 * v + .1 * np.clip((c[j, :2] - q) / k, -.12, .12)
                q, last = c[j, :2], i
                place[i], beams[i], width[i] = q, c[j, 2], c[j, 3]
            else:
                place[i], beams[i] = guess, 0
            i += step

known, scan = ~np.isnan(place[:, 0]), np.arange(len(t))
place = np.c_[[np.interp(scan, scan[known], place[known, k]) for k in (0, 1)]].T    # straight line over the gaps
reach = np.hypot(*place.T)
bearing = np.arctan2(place[:, 1], place[:, 0]) - heading
missed = np.any([(t > a) & (t < b) for a, b in MISSED], axis=0)
beams[missed] = 0
followed = (beams >= 0)

print("range   scans  2+ beams  4+ beams | cylinder alone: scans, median beams, beams a 0.25 m / 0.40 m object spans")
for lo, hi in ((1, 2), (2, 4), (4, 6), (6, 8), (8, 10)):
    k = followed & (reach >= lo) & (reach < hi)
    c = k & (width < .45) & (beams > 0)
    span = 1 / BEAM / reach[c].mean()
    print(f"{lo}-{hi} {k.sum():7d}    {(beams[k] >= 2).mean():.2f}     {(beams[k] >= 4).mean():.2f}   | "
          f"{c.sum()} {np.median(beams[c]):.0f} {.25 * span:.1f} {.4 * span:.1f}")

rows = []
for i in np.where(missed)[0]:
    r = R[i, (int(round(bearing[i] / BEAM)) + np.arange(-4, 5)) % 720]
    rows.append(((r <= .5).mean(), (r > reach[i] + 1).mean()))
print("missed scans: %d; beams towards the target: %.2f empty, %.2f from the wall behind it" % (missed.sum(), *np.mean(rows, 0)))
for name, k in (("missed", missed), ("deck in the scan", (width > .8) & (reach > 4))):
    print(f"{name}: bearing of the target, median and range (deg):",
          np.percentile(np.degrees(np.angle(np.exp(1j * bearing[k]))), [50, 0, 100]).round())
print("IMU tilt about the two axes, mean (deg):", np.round([u.mean() for u in tilt], 1))
