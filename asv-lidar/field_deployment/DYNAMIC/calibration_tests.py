"""
Test of calibration_report.py on a vessel whose parameters are known.

    python calibration_tests.py [measures | fit]        (both without a name)

The simulator's plant with changed parameters runs the pool session's manoeuvres; its telemetry is
written as udp_manoeuvre.py writes it (pose noise 1 cm and 0.1 deg, gyro noise and bias, random
arrival delays, another clock).  The report must return the vessel's behaviour, not the present
model's.  Then a real log of the stand (lab_2026-12-03/C2.log) must be read without a fit.
"""
import json
import math
import os
import sys
import tempfile
from multiprocessing import get_context

import numpy as np

import calibration_report as cal
import ship

TRUE = dict(ship.IDENTIFIED)
for key, value in (("T12", 1.15), ("X_uu", 0.9), ("k_R", 1.6), ("N_r", 0.8)):
    TRUE[key] *= value
TRUE.update(rud_delay=0.40, rud_tau=0.50)
JOBS = [("turn", 12, 100), ("turn", 12, -100), ("turn", 6, 100), ("turn", 6, -100), ("coast", 12, 0),
        ("hold", 6, 0), ("hold", 9, 0), ("hold", 12, 0), ("zigzag", 12, 20)]


def write(folder, k, kind, rpm, rudder):
    rng = np.random.default_rng(k)
    plant, t, x, y, psi, r = ship.ShipModel(TRUE), 0.0, 0.0, 0.0, 0.0, 0.0
    path = os.path.join(folder, f"{k:02d}-{kind}-{rpm}-{rudder:+d}.log")
    lines, arrivals, truth, last, turned_at, switches, side, end = [], [], [], None, None, 0, 0, None
    while end is None or t < end:
        run_up = t > 2.0
        rud, n = 0.0, float(rpm) if run_up else 0.0
        if kind == "turn" and t > 12.0:
            rud = float(rudder)
            if end is None and abs(psi) > 540:
                end = t + 0.1
        elif kind == "coast" and t > 12.0:
            n, end = 0.0, 45.0
        elif kind == "hold":
            end = 22.0
        elif kind == "zigzag" and t > 12.0:
            side = side or 1
            if side * psi >= 20.0 and switches < 3:
                side, switches = -side, switches + 1
                end = t + 12.0 if switches == 3 else None
            rud = side * float(rudder)
        if last is None or (rud, n) != last[1] or t - last[0] >= 0.5:
            last = (t, (rud, n))
            lines.append("#CMD,t_mono=%.6f,t_unix=0,phase=%s,reason=x,rudder_pct=%.2f,rpm=%.3f,s2=%.2f,cmd=$CMD,%.2f,%.2f,sent=1"
                         % (t, kind, rud, n, n / 24 * 100, -rud, n / 24 * 100))
        stamp = 36000.0 + 7.3 + t
        ts = "[%02d:%02d:%09.6f]" % (stamp // 3600, stamp % 3600 // 60, stamp % 60)
        px, py, ph = x + rng.normal(0, 0.01), y + rng.normal(0, 0.01), psi + rng.normal(0, 0.1)
        for text in ("%+08.3f,%+08.3f,%+08.3f" % (py, -px, -ph),
                     "000000001,GYRO,+000.0,+000.0,%+011.6f" % (-r - 0.37 + rng.normal(0, 0.27))):
            lines.append(ts + text)
            arrivals.append(t + 0.004 + rng.exponential(0.008))
        truth.append((t, math.hypot(plant.u, plant.v), r, psi))
        dx, dy, _, r = plant.update(n, rud, 0.05)
        x, y, psi, t = x + dx, y + dy, math.degrees(plant._s[3, 0]), t + 0.05
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(path + ".arrivals.csv", "w", encoding="utf-8") as fh:
        fh.write("n,t_unix_s,t_since_start_s,bytes\n" + "".join("%d,0,%.6f,40\n" % (i + 1, a) for i, a in enumerate(arrivals)))
    with open(path + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump({"ended": "complete", "options": {"manoeuvre": kind, "rudder_sign": -1.0, "rpm_max": 24.0,
                                                    "pose_map": "nov2026", "delta": 20.0, "psi": 20.0}}, fh)
    return path, np.array(truth)


def main():
    problems, parts = [], sys.argv[1:] or ["measures", "fit"]

    def check(name, got, want, tol):
        ok = got is not None and abs(got - want) <= tol
        print("  %-52s %9.3f, true %9.3f   %s" % (name, float("nan") if got is None else got, want, "ok" if ok else "FAILED"))
        if not ok:
            problems.append(name)

    folder = tempfile.mkdtemp(prefix="calibration_tests_")
    with get_context("spawn").Pool(4) as pool:
        made = pool.starmap(write, [(folder, k, *job) for k, job in enumerate(JOBS)], chunksize=1)
    res = cal.analyse([p for p, _ in made], os.path.join(folder, "report"), do_fit="fit" in parts)
    assert len(res["rows"]) == len(JOBS), res["skipped"]
    for (kind, rpm, rudder), (_, truth), row in zip(JOBS, made, res["rows"]):
        m = row["measured"]
        if kind == "turn":
            late = truth[(truth[:, 0] > 12.0) & (np.abs(truth[:, 3]) > 90.0)]
            rate = late[:, 2].mean()
            check(f"turn {rudder:+d} % RPM {rpm}: rate (deg/s)", m.get("turn_rate_degps"), rate, 0.02 * abs(rate))
            radius = late[:, 1].mean() / math.radians(abs(rate))
            check(f"turn {rudder:+d} % RPM {rpm}: radius (m)", m.get("radius_m"), radius, 0.03 * radius)
        elif kind == "coast":
            k = TRUE["X_uu"] / ship.M11
            check("coast: drag over mass (1/m)", m.get("drag_over_mass_per_m"), k, 0.05 * k)
        elif kind == "hold":
            check(f"hold RPM {rpm}: speed (m/s)", m.get("speed_mps"), truth[-60:, 1].mean(), 0.01)
        else:
            check("zig-zag: gyro bias (deg/s)", row["gyro_bias_degps"], -0.37, 0.1)
            over = np.abs(truth[truth[:, 0] > 12.0, 3]).max() - 20.0
            check("zig-zag: largest overshoot (deg)", max(m.get("overshoot_1_deg", -99), m.get("overshoot_2_deg", -99)), over, 0.5)
    if "fit" in parts:
        f = res["fit"]
        check("fit: transport delay (s)", f["params"]["rud_delay"], TRUE["rud_delay"], 0.05)
        check("fit: rudder lag (s)", f["params"]["rud_tau"], TRUE["rud_tau"], 0.05)
        check("fit: rudder force scale k_R", f["params"]["k_R"], TRUE["k_R"], 0.05 * TRUE["k_R"])
        check("fit: spread of the four starts' costs", max(f["start_costs"]) - min(f["start_costs"]), 0.0, 0.01)
        check("fit: steady speed at RPM 12 (m/s)", ship.steady_speed(12.0, f["params"]), ship.steady_speed(12.0, TRUE), 0.03)
        # A window's noisy start alone costs this much with the true parameters
        own = cal.Windows([cal.read_log(q) for q, _ in made]).errors(TRUE)
        check("fit: heading error over 10 s (deg)", f["errors_10s"]["fitted"]["heading_rms_deg"], own["heading_rms_deg"], 0.2)
        check("fit: position error over 10 s (m)", f["errors_10s"]["fitted"]["position_rms_m"], own["position_rms_m"], 0.02)
        print("  present model on the same windows:", {k: round(v, 2) for k, v in f["errors_10s"]["present"].items()})
        print("  parameters:", {k: (round(f["params"][k], 2), round(TRUE[k], 2)) for k in f["free"]})
        print("  thresholds:", {a: c for a, _, c, _ in res["thresholds"]})
    real = os.path.join(cal.HERE, "lab_2026-12-03", "C2.log")
    got = cal.analyse([real], os.path.join(folder, "real"), do_fit=False)
    ok = len(got["rows"]) == 1 and got["rows"][0]["manoeuvre"] == "steps"
    print("  a real log of the stand is read:", got["rows"][0]["latency_ms"] if ok else got["skipped"], "ok" if ok else "FAILED")
    problems += [] if ok else ["real log"]
    print("report:", os.path.join(folder, "report", "report.md"))
    print("PASSED" if not problems else "FAILED: " + "; ".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
