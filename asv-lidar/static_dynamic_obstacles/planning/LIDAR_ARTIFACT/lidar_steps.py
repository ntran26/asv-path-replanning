"""LiDAR scan -> observation, every step in one file (numpy only).

A teaching copy of the Paper 3 perception chain, plus Paper 2's published pooling for comparison.
Angles are compass-style: 0 deg is +y (ahead when the heading is 0), growing clockwise (starboard).
The code that trains and runs the policy is in `src/`; `check_against_src.py` compares the two.
"""
import re
import numpy as np

# ---- the numbers -----------------------------------------------------------------------------
N_BEAMS, RES = 720, 0.5                 # beams per turn, degrees between beams
R_MIN, R_MAX = 1.0, 16.0                # m: dead zone, longest range (also "nothing seen")
SENSOR_AHEAD = 0.8625                   # m: the LiDAR sits at the bow, half a hull length ahead
GATE_MARGIN = 0.30                      # m outside the map that a return may still lie
W_SAFE = 0.50 + 2 * 0.15                # m: beam of the hull plus a margin on each side
EDGES = np.concatenate([np.arange(-135, -90, 22.5), np.arange(-90, -45, 11.25),
                        np.arange(-45, 45, 6.0), np.arange(45, 90, 11.25),
                        np.arange(90, 135.1, 22.5)])          # 28 edges, 27 sectors
EPS, MIN_POINTS = 0.35, 4               # clustering: m, returns
DT, GATE_TRACK, MAX_MISSES = 0.5, 0.6977386892736415, 3      # s, m, updates
SIG_A, SIG_Z, VAR_V0 = 0.10, 0.05, 0.50                      # m/s^2, m, (m/s)^2
WINDOW, TOL, EXPLAIN = 4, 0.25, 0.30    # scans, m, m
U_SCALE = 1.1163819028378263            # m/s: twice the cruise speed
MARGIN = 0.15 * U_SCALE / 2             # m/s: how much faster an overtaking vessel must be

wrap = lambda a: (np.asarray(a) + 180.0) % 360.0 - 180.0
BEARINGS = wrap(np.arange(N_BEAMS) * RES)

# ---- step 1: a text line to 720 ranges -------------------------------------------------------
def decode(line):
    """'[10:16:10.453101][0,48,...]' -> metres. Units are decimetres; 0 means nothing came back."""
    body = re.match(r"^\[[\d:.]+\]\[(.*)\]\s*$", line).group(1)
    r = 0.1 * np.array([int(p) for p in body.split(",") if p.strip()], float)
    return np.where(r == 0, R_MAX, r)

def dead_zone(r):
    return np.where(r < R_MIN, R_MAX, r)

# ---- step 1, simulated: cast 720 rays against polygons ---------------------------------------
def raycast(pose, polygons):
    x, y, h = pose
    ox, oy = sensor_position(pose)
    a = np.radians(h + BEARINGS)
    bx, by = R_MAX * np.sin(a), R_MAX * np.cos(a)
    r = np.full(N_BEAMS, R_MAX)
    for poly in polygons:
        for (x0, y0), (x1, y1) in zip(poly, list(poly[1:]) + [poly[0]]):
            ex, ey, wx, wy = x1 - x0, y1 - y0, x0 - ox, y0 - oy
            den = bx * ey - by * ex
            with np.errstate(divide="ignore", invalid="ignore"):
                t, s = (wx * ey - wy * ex) / den, (wx * by - wy * bx) / den
            hit = (den != 0) & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)
            r = np.where(hit, np.minimum(r, np.where(hit, t, 0) * R_MAX), r)
    return dead_zone(r)

# ---- step 2: ranges to points on the map -----------------------------------------------------
def sensor_position(pose):
    x, y, h = pose
    return x + SENSOR_AHEAD * np.sin(np.radians(h)), y + SENSOR_AHEAD * np.cos(np.radians(h))

def to_world(r, pose):
    ox, oy = sensor_position(pose)
    a = np.radians(pose[2] + BEARINGS)
    return np.column_stack([ox + r * np.sin(a), oy + r * np.cos(a)])

# ---- step 3: the map gate --------------------------------------------------------------------
def inside(p, poly):
    out = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(poly, list(poly[1:]) + [poly[0]]):
        if y0 != y1:
            crosses = (y0 > p[:, 1]) != (y1 > p[:, 1])
            out ^= crosses & (p[:, 0] < (x1 - x0) * (p[:, 1] - y0) / (y1 - y0) + x0)
    return out

def distance_to_outline(p, poly):
    d = np.full(len(p), np.inf)
    for a, b in zip(poly, list(poly[1:]) + [poly[0]]):
        a, b = np.array(a, float), np.array(b, float)
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        d = np.minimum(d, np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1))
    return d

def gate(r, pose, nav_map):
    p = to_world(r, pose)
    keep = inside(p, nav_map) | (distance_to_outline(p, nav_map) <= GATE_MARGIN)
    return np.where((r < R_MAX - 1e-6) & ~keep, R_MAX, r)

# ---- step 4: feasibility pooling (Algorithm 1 of Paper 2) ------------------------------------
def feasible_range(beams, width, spacing_rad):
    for level in np.sort(beams):
        arc = spacing_rad * level
        opening, fits = 0.5 * arc, False
        for r in beams:                              # in angular order
            if r > level:
                opening += arc                       # an open beam widens the gap
            else:
                opening += 0.5 * arc                 # a blocked beam closes it half an arc on
            if opening > width:
                fits = True
                break
            if r <= level:
                opening = 0.0
        if not fits:
            return level                             # the hull gets no farther than this
    return beams.max()

def pool(r):
    """Paper 3: 27 sectors of unequal width. Returns pooled ranges and closeness."""
    sector = np.searchsorted(EDGES, BEARINGS, side="right") - 1
    pooled = np.array([feasible_range(r[sector == k], W_SAFE, np.radians(RES)) for k in range(27)])
    return pooled, np.clip(1 - pooled / R_MAX, 0, 1)

def pool_paper2(r225):
    """Paper 2 as published: 225 beams over 270 deg, 25 equal sectors, W_s = 0.50 m."""
    pooled = np.array([feasible_range(b, 0.50, np.radians(270 / 224)) for b in r225.reshape(25, 9)])
    return pooled, np.clip(1 - pooled / R_MAX, 0, 1)

# ---- step 5: clusters ------------------------------------------------------------------------
def segment(r, pose):
    p, hit = to_world(r, pose), np.flatnonzero(r < R_MAX - 1e-6)
    if hit.size == 0:
        return []
    close = lambda i, j: np.linalg.norm(p[j] - p[i]) <= EPS + np.radians(RES) * r[j]
    groups = [[hit[0]]]
    for i, j in zip(hit[:-1], hit[1:]):
        if j == i + 1 and close(i, j):
            groups[-1].append(j)
        else:
            groups.append([j])
    if len(groups) > 1 and hit[0] == 0 and hit[-1] == N_BEAMS - 1 \
            and np.linalg.norm(p[0] - p[-1]) <= EPS + np.radians(RES) * r[-1]:
        groups[0] = groups.pop() + groups[0]         # an object straight ahead spans beams 719 and 0
    return [p[g] for g in groups if len(g) >= MIN_POINTS]

# ---- step 7: has the space changed? ----------------------------------------------------------
class Scan:
    """One turn of the LiDAR, before the gate: a ray that ends on a wall proves the space before it."""
    count = 0
    def __init__(self, r, pose):
        Scan.count += 1
        self.n = Scan.count
        self.r, self.h, self.o = r, pose[2], np.array(sensor_position(pose))
        self.p = to_world(r, pose)[r < R_MAX - 1e-6]

    def saw_through(self, pts):
        d = pts - self.o
        rho = np.hypot(d[:, 0], d[:, 1])
        k = np.rint((np.degrees(np.arctan2(d[:, 0], d[:, 1])) - self.h) % 360 / RES).astype(int) % N_BEAMS
        ok = (rho >= R_MIN) & (self.r[k] < R_MAX - 1e-6) & (self.r[k] > rho + TOL)
        half = np.clip(np.ceil(np.degrees(np.arctan2(TOL, rho)) / RES), 1, 30)
        for j in range(1, int(half.max()) + 1):      # the neighbouring beams must clear it too
            clear = (self.r[(k + j) % N_BEAMS] > rho + TOL) & (self.r[(k - j) % N_BEAMS] > rho + TOL)
            ok &= (j > half) | clear
        return ok

    def had_return_near(self, pts):
        if len(self.p) == 0:
            return np.zeros(len(pts), bool)
        return np.linalg.norm(pts[:, None] - self.p[None], axis=2).min(axis=1) <= EXPLAIN

def evidence(now_pts, now_scan, old_pts, old_scan):
    appear = np.sum(old_scan.saw_through(now_pts) & ~old_scan.had_return_near(now_pts))
    vacate = np.sum(now_scan.saw_through(old_pts) & ~now_scan.had_return_near(old_pts))
    return int(appear), int(vacate), len(now_pts) + len(old_pts)

# ---- step 6: tracks --------------------------------------------------------------------------
F = np.array([[1, 0, DT, 0], [0, 1, 0, DT], [0, 0, 1, 0], [0, 0, 0, 1]], float)
H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
Q = SIG_A ** 2 * np.array([[DT**4 / 4, 0, DT**3 / 2, 0], [0, DT**4 / 4, 0, DT**3 / 2],
                           [DT**3 / 2, 0, DT**2, 0], [0, DT**3 / 2, 0, DT**2]])
R = SIG_Z ** 2 * np.eye(2)

class Track:
    count = 0
    def __init__(self, z):
        Track.count += 1
        self.id = Track.count
        self.s = np.array([z[0], z[1], 0, 0], float)
        self.P = np.diag([SIG_Z**2, SIG_Z**2, VAR_V0, VAR_V0])
        self.hits, self.misses, self.history = 1, 0, []
        self.moving, self.run, self.quiet, self.last = False, 0, 0, None

class Tracker:
    def __init__(self):
        self.tracks = []

    def update(self, clusters, scan):
        for t in self.tracks:                                    # predict
            t.s, t.P = F @ t.s, F @ t.P @ F.T + Q
        centres = [c.mean(axis=0) for c in clusters]
        pairs = sorted((np.linalg.norm(t.s[:2] - c), i, j)       # associate, nearest pair first
                       for i, t in enumerate(self.tracks) for j, c in enumerate(centres))
        match = {}
        for d, i, j in pairs:
            if d <= GATE_TRACK and i not in match and j not in match.values():
                match[i] = j
        for i, t in enumerate(self.tracks):
            if i not in match:
                t.misses += 1
                continue
            z, pts = centres[match[i]], clusters[match[i]]
            K = t.P @ H.T @ np.linalg.inv(H @ t.P @ H.T + R)     # update
            t.s, t.P = t.s + K @ (z - H @ t.s), (np.eye(4) - K @ H) @ t.P
            t.hits, t.misses = t.hits + 1, 0
            old_pts, old_scan = t.history[0]                     # static or moving?
            t.last = None
            if scan.n - old_scan.n <= WINDOW + 1:                # not after a long loss
                t.last = a, v, n = evidence(pts, scan, old_pts, old_scan)
                if a + v >= 3 and a + v >= 0.10 * n:
                    t.run, t.quiet = t.run + 1, 0
                else:
                    t.run, t.quiet = 0, t.quiet + 1
                t.moving = t.run >= 2 or (t.moving and t.quiet < 4)
            t.history = (t.history + [(pts, scan)])[-WINDOW:]
        for j, c in enumerate(clusters):
            if j not in match.values():
                t = Track(centres[j])
                t.history = [(c, scan)]
                self.tracks.append(t)
        self.tracks = [t for t in self.tracks if t.misses <= MAX_MISSES]
        return [t for t in self.tracks if t.moving and t.hits >= 2]

# ---- step 8: a moving track to 16 numbers ----------------------------------------------------
def domain_radius(alpha_deg):
    c, s = np.cos(np.radians(alpha_deg)), np.sin(np.radians(alpha_deg))
    return 1 / np.hypot(c / (3.14 if c >= 0 else 1.57), s / 1.25)

def encounter_class(alpha, beta, ct, u_own, u_target):
    """0 none, 1 head-on, 2 crossing, 3 overtaking, 4 being overtaken: one instant, no memory."""
    if abs(wrap(ct)) <= 67.5:
        if 112.5 <= beta <= 247.5 and u_own > u_target + MARGIN: return 3
        if 112.5 <= alpha <= 247.5 and u_target > u_own + MARGIN: return 4
    if abs(wrap(alpha)) <= 10 and abs(ct - 180) <= 10: return 1
    if 10 <= alpha <= 112.5 and 190 <= ct <= 292.5: return 2
    if 247.5 <= alpha <= 350 and 67.5 <= ct <= 170: return 2
    return 0

def target_features(track, pose, v_own):
    p, v = track.s[:2] - np.array(pose[:2]), track.s[2:] - np.asarray(v_own)
    course = np.degrees(np.arctan2(track.s[2], track.s[3])) % 360
    dist, U = np.hypot(*p), np.hypot(*track.s[2:])
    alpha = (np.degrees(np.arctan2(p[0], p[1])) - pose[2]) % 360
    beta = (np.degrees(np.arctan2(-p[0], -p[1])) - course) % 360
    ct = (course - pose[2]) % 360
    tcpa = -(p @ v) / (v @ v)
    dcpa = np.linalg.norm(p + v * tcpa)
    dom = domain_radius(alpha)
    d_dom, dcpa_dom = max(0, dist - dom), max(0, dcpa - dom)
    off_bow = abs(wrap(beta))
    risk = np.exp(-dcpa_dom / 4) * np.exp(-abs(tcpa) / (20 if tcpa >= 0 else 6))
    risk *= 1 + 0.3 * (1 - off_bow / 45) if off_bow < 45 else 1
    risk = 1.0 if d_dom <= 0 else min(1.0, max(risk, np.exp(-d_dom / 5)))
    one_hot = np.eye(5)[encounter_class(alpha, beta, ct, np.hypot(*v_own), U)]
    a, c = np.radians(alpha), np.radians(ct)
    return np.concatenate([[min(d_dom / 16, 1), np.sin(a), np.cos(a), np.sin(c), np.cos(c),
                            min(U / U_SCALE, 1), min(np.hypot(*v) / U_SCALE, 1),
                            min(dcpa_dom / 1.25, 12.8) / 12.8, np.clip(tcpa, -40, 40) / 40, risk],
                           one_hot, [1.0]]), dict(dist=dist, alpha=alpha, ct=ct, dcpa=dcpa, tcpa=tcpa,
                           domain=dom, speed=U, course=course, cri=risk)

# ---- the whole chain, once per decision ------------------------------------------------------
class Perception:
    def __init__(self, nav_map):
        self.map, self.tracker = nav_map, Tracker()

    def step(self, r_raw, pose, v_own):
        r_gated = gate(r_raw, pose, self.map)                    # 720 -> 720
        pooled, lidar = pool(r_gated)                            # 720 -> 27, the "lidar" branch
        clusters = segment(r_gated, pose)
        moving = self.tracker.update(clusters, Scan(r_raw, pose))
        target = target_features(moving[0], pose, v_own)[0] if moving else np.zeros(16)
        return dict(lidar=lidar, target=target, pooled=pooled, gated=r_gated, clusters=clusters, moving=moving)


if __name__ == "__main__":
    box = lambda x, y, s: [(x - s/2, y - s/2), (x + s/2, y - s/2), (x + s/2, y + s/2), (x - s/2, y + s/2)]
    nav = [(0.4, 0.4), (9.6, 0.4), (9.6, 24.6), (0.4, 24.6)]
    walls = [(-1.5, -1.5), (11.5, -1.5), (11.5, 26.5), (-1.5, 26.5)]
    eyes = Perception(nav)
    for k in range(10):
        pose = (5.0, 5.0 + 0.558 * DT * k, 0.0)
        x = 8.8 - 0.45 * DT * k                                  # a vessel crossing from starboard
        ship = [(x - .86, 12.75), (x + .86, 12.75), (x + .86, 13.25), (x - .86, 13.25)]
        out = eyes.step(raycast(pose, [box(3.2, 11.0, 1.0), ship, walls]), pose, (0.0, 0.558))
        print(f"t={k*DT:3.1f} s  clusters={len(out['clusters'])}  nearest sector={out['pooled'].min():5.2f} m  "
              f"moving tracks={len(out['moving'])}")
    print("lidar :", np.round(out["lidar"], 2))
    print("target:", np.round(out["target"], 2))
