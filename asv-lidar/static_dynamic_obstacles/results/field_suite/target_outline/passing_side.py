"""
On which side the target passes, and how close, in runs kept by `p3_closed_loop.py --keep` (field_deployment/DYNAMIC):

    python p3_closed_loop.py --cases easy_1,hard_1 --pillar 0.4 --static-pillar 0.4 --target-hull [--losses july] --repeats 10 --tag T --keep DIR
    python p3_closed_loop.py --cases easy_2,easy_3,easy_4,easy_5 --pillar 0.4 --target-hull [--losses july] --repeats 10 --tag T --keep DIR

    python passing_side.py  none=DIR,T.json  july=DIR,T.json ...     writes passing_side.csv
"""
import csv
import json
import math
import os
import sys

rows = []
for item in sys.argv[1:]:
    losses, rest = item.split("=")
    folder, result = rest.split(",")
    for r in json.load(open(result, encoding="utf-8")):
        with open(os.path.join(folder, f"{r['case']}-{r['repeat']}", "truth.jsonl"), encoding="utf-8") as fh:
            q = min(map(json.loads, fh), key=lambda q: math.dist(q["own"][:2], q["target"][:2]))
        dx, dy, a = q["target"][0] - q["own"][0], q["target"][1] - q["own"][1], math.radians(q["own"][2])
        rows.append({"losses": losses, "case": r["case"], "repeat": r["repeat"], "outcome": r["outcome"],
                     "target_side": "starboard" if dx * math.cos(a) - dy * math.sin(a) > 0 else "port",
                     "closest_centres_m": round(math.hypot(dx, dy), 2), "hull_first_drawn_at_m": r.get("hull_first", [None, None])[1]})
rows.sort(key=lambda r: (r["case"], r["losses"], r["repeat"]))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "passing_side.csv"), "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, rows[0])
    writer.writeheader()
    writer.writerows(rows)
for case in sorted({r["case"] for r in rows}):
    for losses in ("none", "july"):
        m = [r for r in rows if (r["case"], r["losses"]) == (case, losses)]
        far = sorted(r["hull_first_drawn_at_m"] or 0 for r in m)
        print(case, losses, "goal", sum(r["outcome"] == "goal" for r in m), "of", len(m), "| target to port", sum(r["target_side"] == "port" for r in m),
              "| closest, median", sorted(r["closest_centres_m"] for r in m)[len(m) // 2], "| hull first drawn at, median", far[len(far) // 2], "m")
