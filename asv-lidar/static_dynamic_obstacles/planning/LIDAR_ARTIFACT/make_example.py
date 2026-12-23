"""Numbers for the lecture page: the example scene, a real pool scan, and the pooling thresholds -> example.json"""
import json, sys, pathlib, re
import numpy as np
import lidar_steps as my
HERE = pathlib.Path(__file__).resolve().parent
NAV = [(0.4, 0.4), (9.6, 0.4), (9.6, 24.6), (0.4, 24.6)]
WALLS = [(-1.5, -1.5), (11.5, -1.5), (11.5, 26.5), (-1.5, 26.5)]
box = lambda x, y, s: [(x - s/2, y - s/2), (x + s/2, y - s/2), (x + s/2, y + s/2), (x - s/2, y + s/2)]
def hull(x, y, h, L=1.725, B=0.5):
    a = np.radians(h); f = np.array([np.sin(a), np.cos(a)]); s = np.array([np.cos(a), -np.sin(a)])
    return [tuple(np.array([x, y]) + i * L/2 * f + j * B/2 * s) for i, j in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
PANEL, PERSON = box(3.3, 11.0, 1.0), box(10.7, 9.2, 0.45)
rng = np.random.default_rng(3)
my.Track.count = 0
eyes, frames = my.Perception(NAV), []
for k in range(12):
    true = (5.2 + 0.558 * .5 * k * np.sin(np.radians(3)), 4.5 + 0.558 * .5 * k * np.cos(np.radians(3)), 3.0)
    tgt = (8.6 - 0.45 * .5 * k, 12.6, 270.0)
    est = (true[0] + rng.normal(0, .03), true[1] + rng.normal(0, .03), true[2] + rng.normal(0, .2))
    raw = my.raycast(true, [PANEL, PERSON, hull(*tgt), WALLS])
    v = 0.558 * np.array([np.sin(np.radians(est[2])), np.cos(np.radians(est[2]))])
    out = eyes.step(raw, est, v)
    f = dict(t=k * .5, true=true, est=est, target=tgt, v_own=v.tolist(), raw=np.round(raw, 4).tolist(),
             gated=int((out["gated"] < 16).sum()), returned=int((raw < 16).sum()),
             pooled=out["pooled"].tolist(), lidar=out["lidar"].tolist(), feat=out["target"].tolist(),
             clusters=[dict(n=len(c), c=c.mean(axis=0).tolist()) for c in out["clusters"]],
             tracks=[dict(id=t.id, s=t.s.tolist(), P=t.P.tolist(), last=t.last, moving=t.moving, hits=t.hits, misses=t.misses)
                     for t in eyes.tracker.tracks])
    if out["moving"]:
        f["info"] = {a: float(b) for a, b in my.target_features(out["moving"][0], est, v)[1].items()}
    frames.append(f)
def threshold(n, spacing, width, where):
    """Nearest range at which one blocked beam no longer blocks its whole sector."""
    for d in np.arange(1, 16, .01):
        b = np.full(n, 16.0); b[where(n)] = d
        if my.feasible_range(b, width, spacing) > d + 1e-9: return round(float(d), 2)
    return None
edge, mid = (lambda n: n - 1), (lambda n: n // 2)
th = {name: [threshold(n, np.radians(s), w, edge), threshold(n, np.radians(s), w, mid)]
      for name, n, s, w in [("p2", 9, 270/224, .5), ("bow", 12, .5, .8), ("mid", 22, .5, .8), ("outer", 45, .5, .8)]}
log = (HERE.parents[2] / "field_deployment/DYNAMIC/2026-07-03/3.log").read_text(errors="ignore").splitlines()
lines = [l for l in log if re.match(r"^\[[\d:.]+\]\[ *\d+,", l)]
real = lines[int(sys.argv[1]) if len(sys.argv) > 1 else 40]
r = my.decode(real)
counts = [int((my.decode(l) < 16).sum()) for l in lines]
json.dump(dict(frames=frames, panel=PANEL, person=PERSON, nav=NAV, walls=WALLS, thresholds=th, real=dict(line=real, returned=int((r < 16).sum()),
          nearest=float(r.min()), scans=len(lines), mean_returned=float(np.mean(counts)))), open(HERE / "example.json", "w"))
if __name__ == "__main__":
    print(th, len(lines), real[:18], int((r < 16).sum()), r.min(), r[r < 16].max())
    for f in frames:
        print(f["t"], f["returned"], f["gated"], [c["n"] for c in f["clusters"]],
              [(t["id"], np.round(t["s"], 2).tolist(), t["last"], t["moving"]) for t in f["tracks"]])
    print(np.round(frames[8]["lidar"], 3)); print(np.round(frames[8]["feat"], 3)); print(frames[8].get("info"))
