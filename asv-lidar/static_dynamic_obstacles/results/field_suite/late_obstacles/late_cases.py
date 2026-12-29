"""The 15 field cases with obstacles that enter the scan only within a given range of the LiDAR.
A static obstacle stays in the scan once it has been in range (as the drawn 1 m square does); the target is in the scan only while in range.
Both ships from rest with the offsets of `both_from_rest/`; deployed policy, safety layer off; 1 m obstacles, full target hull.
Usage (from static_dynamic_obstacles/): python results/field_suite/late_obstacles/late_cases.py OUT.csv PROCESSES SEEDS STATIC_RANGE TARGET_RANGE   (99 = always)"""
import csv, json, math, sys
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools" / "diagnostics")]
import field_suite_both_from_rest as rest


def job(a):
    import asv_lidar
    from ship import LIDAR_OFFSET_M
    name, seed, offset, n_static, static_range, target_range = a
    original = asv_lidar.Lidar.scan; seen = set(); first = {}
    def scan(self, pos, heading, obstacles=None):
        h = math.radians(heading); x, y = pos[0] + LIDAR_OFFSET_M * math.sin(h), pos[1] + LIDAR_OFFSET_M * math.cos(h); kept = []
        for i, q in enumerate(obstacles):
            d = math.hypot(sum(p[0] for p in q) / len(q) - x, sum(p[1] for p in q) / len(q) - y)
            if i < n_static:
                if d <= static_range: seen.add(i); first.setdefault(i, d)
                if i in seen: kept.append(q)
            elif i > n_static or d <= target_range: kept.append(q)      # after the target: the basin walls
        return original(self, pos, heading, obstacles=kept)
    asv_lidar.Lidar.scan = scan
    try: row = rest.episode((name, seed, "rest", offset, False))
    finally: asv_lidar.Lidar.scan = original
    return {"static_range_m": static_range, "target_range_m": target_range, "n_static": n_static, "static_seen": len(seen), **row}


if __name__ == "__main__":
    import field_test_cases as ftc
    out, processes, seeds, ranges = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [float(v) for v in sys.argv[4:6]]
    chosen = json.loads((rest.OUT / "summary.json").read_text())["chosen"]; case = ftc.TestCase()
    jobs = [(n, case.scenario(n)[1] + 10_000 * j, chosen[n]["offset_s"], len(case.obstacles(n)), *ranges) for n in case.names() for j in range(seeds)]
    with get_context("spawn").Pool(processes, initializer=rest._init) as pool: rows = pool.map(job, jobs, chunksize=2)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
