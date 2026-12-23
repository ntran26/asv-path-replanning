"""Compares every step of `lidar_steps.py` with the simulator's own modules in `src/`, on random scenes.

    python check_against_src.py            (about a minute)
"""
import sys, pathlib
import numpy as np
SRC = pathlib.Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))
import constants as cfg, asv_lidar, lidar_pooling as lp, boundary_raycast as br, tracking as trk   # noqa: E402
import cpa_cri as cc, encounter as enc                                                            # noqa: E402
import lidar_steps as my                                                                          # noqa: E402

NAV = [(0.4, 0.4), (9.6, 0.4), (9.6, 24.6), (0.4, 24.6)]
WALLS = [(-1.5, -1.5), (11.5, -1.5), (11.5, 26.5), (-1.5, 26.5)]
box = lambda x, y, s: [(x - s/2, y - s/2), (x + s/2, y - s/2), (x + s/2, y + s/2), (x - s/2, y + s/2)]

def hull(x, y, h, L=1.725, B=0.5):
    a = np.radians(h); f = np.array([np.sin(a), np.cos(a)]); s = np.array([np.cos(a), -np.sin(a)])
    return [tuple(np.array([x, y]) + i * L/2 * f + j * B/2 * s) for i, j in ((1, -1), (1, 1), (-1, 1), (-1, -1))]

worst = dict.fromkeys(["raycast", "gate", "pooled", "closeness", "points", "state", "covariance", "features"], 0.0)
flags = scans = moving = 0
for seed in range(60):
    g = np.random.default_rng(seed)
    x, y, h, u, turn = g.uniform(3, 7), g.uniform(3, 8), g.uniform(-25, 25), g.uniform(.3, .8), g.uniform(-6, 6)
    boxes = [box(g.uniform(1.5, 8.5), g.uniform(8, 20), g.uniform(.85, 1.05)) for _ in range(g.integers(0, 4))]
    tx, ty, th, tu = g.uniform(2, 8), g.uniform(9, 17), g.uniform(0, 360), g.uniform(.2, .9)
    lidar, tracker, eyes = asv_lidar.Lidar(), trk.Tracker(), my.Perception(NAV)
    for k in range(16):
        scene = boxes + [hull(tx, ty, th), WALLS]
        raw = lidar.scan((x, y), h, obstacles=scene).copy()
        worst["raycast"] = max(worst["raycast"], np.abs(raw - my.raycast((x, y, h), scene)).max())
        pose = (x + g.normal(0, .03), y + g.normal(0, .03), h + g.normal(0, .2))
        v_own = u * np.array([np.sin(np.radians(pose[2])), np.cos(np.radians(pose[2]))])
        so = trk.sensor_origin(*pose)
        gated = br.gate_beams(raw, lidar.bearings, *so, pose[2], NAV)
        pooled, close = lp.pool_to_sectors(gated, lidar.bearings, safe_width_m=asv_lidar.FEASIBILITY_SAFE_WIDTH)
        det = trk.segment_scan(gated, lidar.bearings, *so, pose[2])
        tracker.update(det, scan=trk.ScanFrame.from_scan(raw, lidar.bearings, so, pose[2]))
        out = eyes.step(raw, pose, v_own)
        worst["gate"] = max(worst["gate"], np.abs(gated - out["gated"]).max())
        worst["pooled"] = max(worst["pooled"], np.abs(pooled - out["pooled"]).max())
        worst["closeness"] = max(worst["closeness"], np.abs(close - out["lidar"]).max())
        assert [len(c.points) for c in det] == [len(c) for c in out["clusters"]]
        for a, b in zip(det, out["clusters"]):
            worst["points"] = max(worst["points"], np.abs(a.points - b).max())
        assert len(tracker.tracks) == len(eyes.tracker.tracks)
        for a, b in zip(tracker.tracks, eyes.tracker.tracks):
            worst["state"] = max(worst["state"], np.abs(a.state - b.s).max())
            worst["covariance"] = max(worst["covariance"], np.abs(a.cov - b.P).max())
            flags += (a.is_dynamic != b.moving) or (a.hits, a.misses) != (b.hits, b.misses)
        dyn = tracker.dynamic_tracks()
        assert len(dyn) == len(out["moving"])
        for a, b in zip(dyn, out["moving"]):
            moving += 1
            f, _ = my.target_features(b, pose, v_own)
            p_os, p_ts, v_ts, ct = np.array(pose[:2]), a.position, a.velocity, a.course_deg
            dcpa, tcpa = cc.cpa(p_os, v_own, p_ts, v_ts)
            al = cc.relative_bearing_deg(p_os, pose[2], p_ts); c = cc.heading_intersection_deg(pose[2], ct)
            ref = [cc.distance_to_domain(p_os, pose[2], p_ts) / 16, np.sin(np.radians(al)), np.cos(np.radians(al)),
                   np.sin(np.radians(c)), np.cos(np.radians(c)), min(a.speed / cfg.SPEED_SCALE, 1),
                   min(np.linalg.norm(v_ts - v_own) / cfg.SPEED_SCALE, 1),
                   min(max(0, dcpa - cc.domain_scale(al)) / 1.25, 12.8) / 12.8, np.clip(tcpa, -40, 40) / 40,
                   cc.cri(p_os, v_own, pose[2], p_ts, v_ts, ct),
                   *enc.one_hot(enc.classify(p_os, pose[2], np.linalg.norm(v_own), p_ts, ct, a.speed)), 1.0]
            worst["features"] = max(worst["features"], np.abs(np.array(ref) - f).max())
        scans += 1
        h += turn * .5; x += u * .5 * np.sin(np.radians(h)); y += u * .5 * np.cos(np.radians(h))
        tx += tu * .5 * np.sin(np.radians(th)); ty += tu * .5 * np.cos(np.radians(th))
print(f"{scans} scans in 60 scenes, {moving} with a moving track; tracks with a different status: {flags}")
for k, v in worst.items():
    print(f"  largest difference, {k:10s} {v:.1e}")
ok = flags == 0 and max(worst.values()) < 1e-5
print("SAME AS src/" if ok else "DIFFERENT"); sys.exit(not ok)
