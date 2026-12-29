"""
Video of the drawn hull and squares (bridge item B-4): the true scene beside what the policy is given.

The runs come from the closed-loop rehearsal, from `field_deployment/DYNAMIC` (RUNS: any folder):

    python p3_closed_loop.py --cases hard_1 --pillar 0.4 --static-pillar 0.4 --target-hull --tag video_full --keep RUNS/full
    python p3_closed_loop.py --cases hard_1 --pillar 0.4 --static-pillar 0.4 --target-hull --losses july --tag video_july --keep RUNS/july

then, from here:  python make_video.py RUNS [--still SECONDS]
Output: hull_and_squares_hard_1.mp4 (needs ffmpeg), or still_<part>.png of one moment.
The true scene is interpolated between the decisions; the policy's side changes with each scan (2 Hz).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
FIELD = os.path.abspath(os.path.join(HERE, *[".."] * 5, "field_deployment", "DYNAMIC"))
sys.path.insert(0, FIELD)
import p3_bridge as pb  # noqa: E402  (the simulator's modules come with it)
import constants as cfg  # noqa: E402
import tracking  # noqa: E402
from target_hull import shapes  # noqa: E402

FPS, CARD_S, END_S = 10, 7, 2
VIEW_X, VIEW_Y = (-2.6, 12.6), (-3.0, 28.0)
OWN, TARGET, HULL, SQUARE, PILLAR, RETURN, INK, SOFT = "#2a62b8", "#d9631e", "#0f8f8a", "#8a4fb5", "#3a3d42", "#f5b800", "#22262b", "#8b9198"
PARTS = (("full", "Part 1: every pillar in the line of sight is in the scan"),
         ("july", "Part 2: pillars drop out of the scan as often as in the July 2026 logs"))
STATES = {"waiting": ("not drawn yet", "a pillar stands at the start mark; it has to move first"),
          "not found": ("not drawn yet", "the target's pillar has not been found so far"),
          "found": ("DRAWN", "the pillar is in this scan"),
          "kept": ("DRAWN, pillar unseen", "carried along the target's track, for 2 s at most"),
          "lost": ("dropped", "the pillar has been unseen for more than 2 s")}
BEARINGS = np.arange(cfg.LIDAR_BEAMS) * cfg.LIDAR_BEAM_RES_DEG


def load(folder):
    folder = os.path.join(folder, "hard_1-0")
    truth = [json.loads(s) for s in open(os.path.join(folder, "truth.jsonl"), encoding="utf-8")]
    rows = [r for r in map(json.loads, open(os.path.join(folder, "decisions.jsonl"), encoding="utf-8")) if r["type"] == "decision"]
    end = next((i for i, r in enumerate(rows) if r.get("auto_stop")), len(rows) - 1)
    assert all(abs(a["t_frame"] - b["t_frame"]) < 1e-6 for a, b in zip(truth, rows))
    return truth[:end + 1], rows[:end + 1]


def poly(ax, corners, **style):
    ax.add_patch(Polygon(np.array(corners), closed=True, **style))


def scene(ax, truth, i, share, trails):
    """What is really there, `share` of the way from decision i to the next."""
    a, b = truth[i], truth[min(i + 1, len(truth) - 1)]
    mix = lambda key: (1 - share) * np.array(a[key]) + share * np.array(b[key])
    if trails:
        for key, colour in (("own", OWN), ("target", TARGET)):
            way = np.array([q[key][:2] for q in truth[:i + 1]] + [mix(key)[:2]])
            ax.plot(*way.T, color=colour, lw=1.5, alpha=0.5)
    for q in a["obstacles"]:
        poly(ax, q, fc=PILLAR, ec=PILLAR, zorder=4)
    poly(ax, mix("target_hull"), fc=TARGET, ec=TARGET, alpha=0.35, zorder=3)
    poly(ax, mix("target_hull"), fc="none", ec=TARGET, lw=1.5, zorder=3)
    poly(ax, mix("target_pillar"), fc=PILLAR, ec=PILLAR, zorder=4)
    poly(ax, mix("own_hull"), fc=OWN, ec=OWN, alpha=0.8, zorder=5)
    return mix("target")


def seen(ax, row, truth, own, size):
    """What the policy is given: the measured returns, and those of the drawn shapes in front of them."""
    s, hull = row["sensor"], row["target_hull"]
    x, y, h = s["pose"]
    origin = tracking.sensor_origin(x, y, h)
    measured = np.array(s["ranges"])
    drawn = pb.logged_sensor(row).drawn
    drawn = measured if drawn is None else drawn
    keep = measured >= cfg.LIDAR_MIN_RANGE
    points = lambda r: tracking.scan_to_points(r, BEARINGS, *origin, h)
    hidden = keep & (drawn < measured)
    ax.scatter(*points(np.where(keep & ~hidden, measured, 99.0)).T, s=size, color=SOFT, zorder=3, lw=0)
    hits = points(np.where(keep, measured, 99.0))       # wall returns behind a drawn shape are left out: the policy does not get them
    pillars = [np.mean(q, axis=0) for q in truth["obstacles"] + [truth["target_pillar"]]]
    hits = hits[np.min([np.hypot(*(hits - p).T) for p in pillars], axis=0) < 0.6]
    ax.scatter(*hits.T, s=1.8 * size, color=RETURN, edgecolors=INK, zorder=6, lw=0.4)
    new = points(np.where(drawn < measured, drawn, 99.0))
    hull_shape = [np.array(c) for k, c in shapes(hull) if k == "hull"]
    near = np.zeros(len(new), bool) if not hull_shape else np.hypot(*(new - hull_shape[0].mean(axis=0)).T) < 0.95
    ax.scatter(*new[near].T, s=2 * size, color=HULL, zorder=6, lw=0)
    ax.scatter(*new[~near].T, s=2 * size, color=SQUARE, zorder=6, lw=0)
    states = iter([q["state"] for q in hull.get("squares", ()) if q["place"] is not None])
    for kind, corners in shapes(hull):
        state = hull["state"] if kind == "hull" else next(states)
        colour = HULL if kind == "hull" else SQUARE
        poly(ax, corners, fc=colour, ec="none", alpha=0.14, zorder=2)
        poly(ax, corners, fc="none", ec=colour, lw=1.8, ls="-" if state == "found" else (0, (3, 2)), zorder=4)
    if own:
        poly(ax, truth["own_hull"], fc=OWN, ec=OWN, alpha=0.8, zorder=5)


def axes(fig, box, xlim, ylim, title):
    ax = fig.add_axes(box)
    ax.set(xlim=xlim, ylim=ylim, aspect="equal", xticks=[], yticks=[])
    ax.set_title(title, fontsize=13, color=INK, loc="left", pad=7)
    for side in ax.spines.values():
        side.set(color="#c4c8cc", lw=1)
    return ax


def frame(job):
    heading, truth, rows, i, share, path, walls, way = job
    fig = plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor="white")
    row, hull = rows[i], rows[i]["target_hull"]
    fig.text(0.03, 0.955, heading, fontsize=17, weight="bold", color=INK, va="center")
    fig.text(0.97, 0.955, f"{0.5 * (i + share):4.1f} s", fontsize=17, color=INK, va="center", ha="right")
    left = axes(fig, [0.03, 0.05, 0.27, 0.83], VIEW_X, VIEW_Y, "What is really there")
    right = axes(fig, [0.335, 0.05, 0.27, 0.83], VIEW_X, VIEW_Y, "What the policy is given")
    for ax in (left, right):
        poly(ax, [(0, 0), (10, 0), (10, 25), (0, 25)], fc="#f4f7f9", ec="#cfd6dc", lw=1, zorder=0)
        ax.plot(*way.T, color=SOFT, lw=1.2, ls=(0, (5, 3)), zorder=1)
        ax.plot(*way[-1], marker="*", ms=12, color=INK, zorder=2)
    poly(left, walls, fc="none", ec=INK, lw=2, zorder=1)
    scene(left, truth, i, share, True)
    seen(right, row, truth[i], True, 4)

    # close up on the target, both together
    close = axes(fig, [0.655, 0.46, 0.315, 0.42], (0, 1), (0, 1), "Close-up of the target")
    middle = truth[i]["target"]
    close.set(xlim=(middle[0] - 1.75, middle[0] + 1.75), ylim=(middle[1] - 1.31, middle[1] + 1.31))
    scene(close, truth, i, 0.0, False)
    seen(close, row, truth[i], False, 22)
    close.plot([middle[0] - 1.55, middle[0] - 0.55], [middle[1] - 1.12] * 2, color=INK, lw=2.5, solid_capstyle="butt", zorder=9)
    close.text(middle[0] - 1.05, middle[1] - 1.05, "1 m", ha="center", va="bottom", fontsize=10, color=INK, zorder=9)

    word, why = STATES[hull["state"]]
    fig.text(0.655, 0.405, f"Virtual hull: {word}", fontsize=14, weight="bold", color=HULL if hull["pose"] else SOFT, va="center")
    fig.text(0.655, 0.372, why, fontsize=11.5, color=INK, va="center")
    placed = [q["state"] for q in hull.get("squares", ())]
    n = sum(q != "not found" for q in placed)
    fig.text(0.655, 0.322, f"Virtual 1 m squares: {n} of {len(placed)} drawn", fontsize=14, weight="bold", color=SQUARE if n else SOFT, va="center")
    fig.text(0.655, 0.289, "once drawn, a square stays for the whole run", fontsize=11.5, color=INK, va="center")
    dot = lambda colour, label, size: Line2D([], [], marker="o", ls="", color=colour, ms=size, label=label)
    fig.legend(handles=[Patch(fc=OWN, alpha=0.8, label="own vessel"),
                        Patch(fc=TARGET, alpha=0.4, ec=TARGET, label="target's true hull (below the scan)"),
                        Patch(fc=PILLAR, label="pillars, 0.4 m a side"),
                        Line2D([], [], marker="o", ls="", color=RETURN, mec=INK, mew=0.5, ms=6, label="measured returns on a pillar"), dot(SOFT, "other measured returns (walls)", 4),
                        Patch(fc="none", ec=HULL, lw=1.8, label="virtual hull, 1.48 x 0.65 m (dashed: pillar unseen)"),
                        Patch(fc="none", ec=SQUARE, lw=1.8, label="virtual 1 m square (dashed: pillar unseen)"),
                        Line2D([], [], marker="o", ls="", color=HULL, ms=5, label="drawn returns, which the policy gets instead")],
               loc="lower left", bbox_to_anchor=(0.648, 0.02), frameon=False, fontsize=10.5, labelcolor=INK, handlelength=1.6, labelspacing=0.45)
    fig.savefig(path)
    plt.close(fig)


def card(path, title, lines):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor="white")
    fig.text(0.08, 0.72, title, fontsize=26, weight="bold", color=INK)
    fig.text(0.08, 0.62, "\n\n".join(lines), fontsize=16, color=INK, va="top", linespacing=1.4)
    fig.savefig(path)
    plt.close(fig)


def pool_and_path():
    """The pool walls and the planned path of the case."""
    from env import ASVLidarEnv
    import udp_live_p3 as live
    built, seed, _ = live.scenario_from_args(live.build_parser().parse_args(["--scenario", "hard_1"]))
    env = ASVLidarEnv(render_mode=None)
    env.reset(seed=int(seed or 0), options={"generated": built})
    return np.array(env.wall_polygon), np.array(env.path.points)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs")
    ap.add_argument("--still", type=float, default=None)
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    work, jobs, order = tempfile.mkdtemp(prefix="hull_video_"), [], []
    walls, way = pool_and_path()
    if args.still is None:
        first = os.path.join(work, "card.png")
        card(first, "Virtual hull and virtual squares", [
            "The LiDAR scans one flat plane. It meets the target's pillar, not the hull below it.",
            "Each scan: find the pillar, draw the 1.48 x 0.65 m hull around it, and give the policy\nthe scan with that hull in it. Static pillars get a 1 m square in the same way.",
            "Simulated field case hard_1 (head-on, three static obstacles), run through the field bridge.\nPillars 0.4 m a side; real time."])
        order += [first] * (CARD_S * FPS)
    for name, heading in PARTS:
        truth, rows = load(os.path.join(args.runs, name))
        if args.still is not None:
            jobs.append((heading, truth, rows, int(args.still * 2), 0.0, os.path.join(HERE, f"still_{name}.png"), walls, way))
            continue
        for n in range((len(truth) - 1) * FPS // 2 + 1):
            i, part = divmod(n, FPS // 2)
            path = os.path.join(work, f"{name}_{n:04d}.png")
            jobs.append((heading, truth, rows, i, part / (FPS // 2), path, walls, way))
            order.append(path)
        order += [order[-1]] * (END_S * FPS)
    with Pool(args.processes) as pool:
        pool.map(frame, jobs, chunksize=8)
    if args.still is None:
        listing = os.path.join(work, "frames.txt")
        with open(listing, "w") as fh:
            fh.writelines(f"file '{p.replace(os.sep, '/')}'\nduration {1 / FPS}\n" for p in order)
        out = os.path.join(HERE, "hull_and_squares_hard_1.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing, "-vf", f"fps={FPS}",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out], check=True)
        print(out)


if __name__ == "__main__":
    main()
