"""The next pool session's path runs in simulation: the deployed policy on a straight leg from (5, 2).

`field_deployment/DYNAMIC/POOL_SESSION_S1.md` block D runs the bridge with `--start 5,2 --goal 5,22
--anchor-heading --stop-at-goal` (the leg first planned ended at (5, 14); `--goal-y` picks the end): no obstacle, no target, the vessel from rest at S, bow along the
leg. This runs the same leg in the simulator, built as the bridge builds it
(`p3_bridge.field_scenario`, copied below), with the bridge's environment settings (emergency stop
off, no beam or track dropout), deterministic actions, from rest. After the goal test passes, the
plant continues with the bridge's goal-stop command (`$CMD,0.00,0.00`: rudder 0 %, propulsion 0)
until the vessel is still, which gives the coast distance to the far wall (y = 25 m).

Conditions:
  nominal     identified plant, start on the mark, sensor-noise seeds only
  randomised  domain-randomised plant (scale 1.0, as in training)
  lateral     identified plant, start 0.3 m to either side of the leg
  heading     identified plant, start heading 10 deg to either side of the leg

Usage (from static_dynamic_obstacles/):
    python tools/diagnostics/pool_leg_sim.py --seeds 10 --random-seeds 30 --processes 4
    python tools/diagnostics/pool_leg_sim.py --goal-y 22     # the 20 m leg every training basin uses
Output: results/field_suite/pool_leg/goal_y<Y>/ (episodes.csv, summary.csv, summary.json, tracks.json,
pool_leg.png).
"""

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

# CONFIG: the usual choices.  An option in the command replaces them for that run only.
SEEDS = 10         # runs per nominal condition
RANDOM_SEEDS = 30  # randomised vessel models
OFFSET_SEEDS = 3   # runs per start offset
PROCESSES = 4      # worker processes

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
OUT = ROOT / "results" / "field_suite" / "pool_leg"
START, GOAL = (5.0, 2.0), (5.0, 14.0)
FAR_WALL_Y = 25.0
COAST_MAX_S = 60.0
STILL_MPS = 0.02


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(SRC))
    import torch                    # here and in the functions below: after the thread limit
    torch.set_num_threads(1)


def leg_scenario(start, goal):
    """`field_deployment/DYNAMIC/p3_bridge.field_scenario` without panels: the bridge's leg."""
    import corridor as corr
    import scenario as scn
    channel = corr.build_basin(tuple(map(float, start)), tuple(map(float, goal)))
    dx, dy = float(goal[0]) - float(start[0]), float(goal[1]) - float(start[1])
    built = scn.Scenario(case_id="leg", encounter_class="no_target", seed=0, n_obstacles=0, flags={},
                         geometry_mode="basin", own_heading=math.degrees(math.atan2(dx, dy)) % 360.0)
    built.channel = channel
    return built


_MODEL = None


def run_one(job):
    global _MODEL
    condition, seed, lateral, heading_err, goal = job
    import numpy as np
    import constants as cfg
    import curriculum
    import field_test_cases as ftc
    import train_formulation as tf
    from env import ASVLidarEnv
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    if _MODEL is None:
        cfg_json = json.loads((ftc.DEFAULT_MODEL.parent / "config.json").read_text())
        _MODEL = tf.ALGORITHMS[cfg_json.get("algo", "sac")].load(str(ftc.DEFAULT_MODEL), device="cpu")
    env = ASVLidarEnv(render_mode=None, emergency_stop=False, low_speed_start_frac=0.0,
                      vessel_randomisation=cfg.VESSEL_RANDOMISATION_SCALE if condition == "randomised" else None,
                      lidar_dropout_p=0.0, detection_dropout_p=0.0, track_velocity_noise=0.0)
    actor = tf.EpisodeActor(_MODEL) if hasattr(tf, "EpisodeActor") else None
    options = {"generated": copy.deepcopy(leg_scenario(START, goal)), "initial_speed": 0.0}
    if lateral:
        options["initial_lateral_offset_m"] = lateral
    if heading_err:
        options["initial_heading_error_deg"] = heading_err
    obs, _ = env.reset(seed=int(seed), options=options)
    x0, y0, h0 = float(env.asv_x), float(env.asv_y), float(env.asv_h)
    track = [(0.0, x0, y0, h0, 0.0, 0.0, 0.0)]
    outcome, steps = "timeout", 0
    while True:
        action = actor(obs) if actor is not None else _MODEL.predict(obs, deterministic=True)[0]
        obs, _, term, trunc, info = env.step(np.asarray(action, dtype=np.float32).reshape(2))
        steps += 1
        track.append((steps * cfg.UPDATE_RATE, float(env.asv_x), float(env.asv_y), float(env.asv_h),
                      float(env.u_body), float(env.rudder), float(env.rpm)))
        if term or trunc:
            if info.get("collided"):
                outcome = f"collision:{info.get('collision_kind')}"
            elif info.get("reached_goal"):
                outcome = "goal"
            break
    t_goal = steps * cfg.UPDATE_RATE
    u_goal = float(env.u_body)
    # The goal stop: rudder 0 %, propulsion 0, until still (or a wall).
    coast_x, coast_y, coast_t, coast_hit, coast_u = float(env.asv_x), float(env.asv_y), 0.0, None, float(env.model.u)
    if outcome == "goal":
        h = cfg.PHYSICS_DT
        while coast_t < COAST_MAX_S and env.model.u > STILL_MPS:
            dx, dy, heading, _ = env.model.update(0.0, 0.0, h)
            env.asv_x += dx
            env.asv_y += dy
            env.asv_h = heading
            coast_t += h
            if env.collision_kind(env.hull_polygon()) is not None:
                coast_hit = env.collision_kind(env.hull_polygon())
                break
        coast_x, coast_y, coast_u = float(env.asv_x), float(env.asv_y), float(env.model.u)
    env.close()

    ts = [r[0] for r in track]
    xs = [r[1] for r in track]
    us = [r[4] for r in track]
    rud = [r[5] for r in track]
    rpm = [r[6] for r in track[1:]]
    cte = [x - START[0] for x in xs]              # the leg is x = 5: cross-track error is x - 5
    late = [abs(c) for t, c in zip(ts, cte) if t >= 5.0]
    t90 = next((t for t, u in zip(ts, us) if u >= 0.9 * cfg.U_NOM), None)
    row = {
        "condition": condition, "seed": int(seed), "lateral_m": lateral, "heading_err_deg": heading_err,
        "outcome": outcome, "time_to_goal_s": round(t_goal, 1),
        "max_abs_cte_m": round(max(abs(c) for c in cte), 3),
        "rms_cte_after_5s_m": round(math.sqrt(sum(c * c for c in late) / len(late)), 3) if late else None,
        "cte_at_goal_m": round(cte[-1], 3),
        "u_max_mps": round(max(us), 3), "u_at_goal_mps": round(u_goal, 3),
        "t_to_90pct_cruise_s": t90,
        "rpm_mean": round(sum(rpm) / len(rpm), 2), "rpm_min": round(min(rpm), 2), "rpm_max": round(max(rpm), 2),
        "rudder_abs_mean_pct": round(sum(abs(r) for r in rud[1:]) / max(1, len(rud) - 1), 1),
        "rudder_abs_max_pct": round(max(abs(r) for r in rud), 1),
        "coast_s": round(coast_t, 1), "coast_dist_m": round(math.hypot(coast_x - track[-1][1], coast_y - track[-1][2]), 2),
        "stop_y_m": round(coast_y, 2), "far_wall_margin_m": round(FAR_WALL_Y - coast_y, 2),
        "coast_hit": coast_hit or "", "u_at_coast_end_mps": round(coast_u, 3),
    }
    return row, {"condition": condition, "seed": int(seed), "lateral_m": lateral, "heading_err_deg": heading_err,
                 "track": [[round(v, 3) for v in r] for r in track], "coast_end": [round(coast_x, 3), round(coast_y, 3)]}


def _median(values):
    v = sorted(values)
    n = len(v)
    return None if n == 0 else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))


def plot(tracks, path, goal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"nominal": "#2a6fdb", "randomised": "#9aa5b1", "lateral": "#e07b00", "heading": "#7a3fb8"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), gridspec_kw={"width_ratios": [1.0, 1.4, 1.4]})
    ax = axes[0]
    ax.add_patch(plt.Rectangle((0, 0), 10, 25, fill=False, lw=1.2, ec="#333333"))
    ax.plot([START[0], goal[0]], [START[1], goal[1]], color="#2e9e44", lw=1.5, ls="--", label="leg")
    ax.plot(*goal, marker="*", ms=12, color="#2e9e44")
    for cond in ("randomised", "heading", "lateral", "nominal"):
        first = True
        for tr in (t for t in tracks if t["condition"] == cond):
            x = [r[1] for r in tr["track"]]
            y = [r[2] for r in tr["track"]]
            ax.plot(x, y, color=colors[cond], lw=0.9 if cond == "randomised" else 1.3,
                    alpha=0.6 if cond == "randomised" else 0.95, label=cond if first else None)
            ax.plot([x[-1], tr["coast_end"][0]], [y[-1], tr["coast_end"][1]], color=colors[cond], lw=0.8, ls=":")
            first = False
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 25.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Tracks (dotted: coast after the goal stop)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    for k, (col, label) in enumerate(((4, "surge speed (m/s)"), (5, "rudder command (%)"))):
        ax = axes[1 + k]
        for cond in ("randomised", "heading", "lateral", "nominal"):
            for tr in (t for t in tracks if t["condition"] == cond):
                ax.plot([r[0] for r in tr["track"]], [r[col] for r in tr["track"]], color=colors[cond],
                        lw=0.8 if cond == "randomised" else 1.2, alpha=0.5 if cond == "randomised" else 0.95)
        ax.set_xlabel("time from start (s)")
        ax.set_title(label)
        ax.grid(alpha=0.25)
    fig.suptitle(f"Deployed policy (SAC seed 0) on the leg (5, 2) to ({goal[0]:g}, {goal[1]:g}), from rest")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=SEEDS, help="per nominal condition")
    ap.add_argument("--random-seeds", type=int, default=RANDOM_SEEDS, help="randomised plants")
    ap.add_argument("--offset-seeds", type=int, default=OFFSET_SEEDS, help="per start offset")
    ap.add_argument("--processes", type=int, default=PROCESSES)
    ap.add_argument("--goal-y", type=float, default=GOAL[1], help="goal y on x = 5 (training legs end at 22)")
    args = ap.parse_args()
    goal = (START[0], float(args.goal_y))
    out = OUT / f"goal_y{args.goal_y:g}"
    jobs = [("nominal", 1000 + j, 0.0, 0.0, goal) for j in range(args.seeds)]
    jobs += [("randomised", 2000 + j, 0.0, 0.0, goal) for j in range(args.random_seeds)]
    for lat in (-0.3, 0.3):
        jobs += [("lateral", 3000 + j, lat, 0.0, goal) for j in range(args.offset_seeds)]
    for hd in (-10.0, 10.0):
        jobs += [("heading", 4000 + j, 0.0, hd, goal) for j in range(args.offset_seeds)]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with get_context("spawn").Pool(args.processes, initializer=_init) as pool:
        results = list(pool.imap(run_one, jobs))
    rows = [r for r, _ in results]
    tracks = [t for _, t in results]
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for cond in ("nominal", "randomised", "lateral", "heading"):
        rs = [r for r in rows if r["condition"] == cond]
        g = [r for r in rs if r["outcome"] == "goal"]
        def rng(key, src=g):
            v = [r[key] for r in src if r[key] is not None]
            return f"{_median(v)} ({min(v)}-{max(v)})" if v else ""
        summary.append({"condition": cond, "goal": f"{len(g)}/{len(rs)}",
                        "failures": ";".join(sorted({r["outcome"] for r in rs if r["outcome"] != "goal"})),
                        "time_to_goal_s": rng("time_to_goal_s"), "max_abs_cte_m": rng("max_abs_cte_m", rs),
                        "rms_cte_after_5s_m": rng("rms_cte_after_5s_m"), "u_max_mps": rng("u_max_mps"),
                        "u_at_goal_mps": rng("u_at_goal_mps"), "t_to_90pct_cruise_s": rng("t_to_90pct_cruise_s"),
                        "rpm_mean": rng("rpm_mean"), "rudder_abs_mean_pct": rng("rudder_abs_mean_pct"),
                        "rudder_abs_max_pct": rng("rudder_abs_max_pct"),
                        "coast_dist_m": rng("coast_dist_m"), "stop_y_m": rng("stop_y_m"),
                        "far_wall_margin_m": rng("far_wall_margin_m"),
                        "coast_hits": sum(1 for r in g if r["coast_hit"]),
                        "u_at_wall_mps": rng("u_at_coast_end_mps", [r for r in g if r["coast_hit"]])})
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    json.dump({"start": START, "goal": goal, "far_wall_y": FAR_WALL_Y, "elapsed_s": round(time.time() - t0),
               "summary": summary}, open(out / "summary.json", "w", encoding="utf-8"), indent=1)
    json.dump(tracks, open(out / "tracks.json", "w", encoding="utf-8"))
    plot(tracks, out / "pool_leg.png", goal)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
