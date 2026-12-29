"""The ten field cases with static obstacles, with obstacles of another side length on the same marks.
Both ships start from rest with the release offsets of `both_from_rest/`; deployed policy, safety layer off.
Usage (from static_dynamic_obstacles/): python results/field_suite/static_pillars/pillar_cases.py OUT.csv PROCESSES SEEDS SIDE [SIDE ...]"""
import csv, json, math, sys
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools" / "diagnostics")]
import field_suite_both_from_rest as rest


def resized(polygon, side):
    cx, cy = (sum(p[k] for p in polygon) / len(polygon) for k in (0, 1)); h = side / 2
    return [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]


def clearance(trajectory, polygons):
    """Smallest distance from the own ship's reference point to an obstacle's edge."""
    return min(math.hypot(max(min(x for x, _ in q) - s[1], 0, s[1] - max(x for x, _ in q)),
                          max(min(y for _, y in q) - s[2], 0, s[2] - max(y for _, y in q))) for s in trajectory for q in polygons)


def job(a):
    import field_test_cases as ftc
    side, name, seed, offset = a
    original = ftc.TestCase.scenario; placed = []
    def scenario(self, n):
        built, s = original(self, n); placed[:] = built.flags["fixed_obstacles"] = [resized(q, side) for q in built.flags["fixed_obstacles"]]
        return built, s
    ftc.TestCase.scenario = scenario
    try: row = rest.episode((name, seed, "rest", offset, True))
    finally: ftc.TestCase.scenario = original
    return {"side_m": side, "n_obstacles": len(placed), "obstacle_clearance_m": round(clearance(row.pop("trajectory"), placed), 3), **row}


if __name__ == "__main__":
    import field_test_cases as ftc
    out, processes, seeds, sides = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [float(s) for s in sys.argv[4:]]
    chosen = json.loads((rest.OUT / "summary.json").read_text())["chosen"]; case = ftc.TestCase()
    names = [n for n in case.names() if not n.startswith("easy")]
    jobs = [(s, n, case.scenario(n)[1] + 10_000 * j, chosen[n]["offset_s"]) for s in sides for n in names for j in range(seeds)]
    with get_context("spawn").Pool(processes, initializer=rest._init) as pool: rows = pool.map(job, jobs, chunksize=2)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    for s in sides:
        for n in names:
            r = [q for q in rows if q["side_m"] == s and q["case"] == n]; mid = lambda k: sorted(q[k] for q in r)[len(r) // 2]
            print(f"{s:.2f} {n:9s} goal {sum(q['outcome'] == 'goal' for q in r)}/{len(r)}  target {mid('min_range_m'):.2f} m  obstacle {mid('obstacle_clearance_m'):.2f} m  "
                  + ";".join(sorted(q["outcome"] for q in r if q["outcome"] != "goal")), flush=True)
