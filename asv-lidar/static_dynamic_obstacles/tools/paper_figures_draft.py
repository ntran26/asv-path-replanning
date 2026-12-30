"""Draft figures for Paper 3 that are drawn from the code's own geometry (2026-12-04).

Fig. 1  The three scenario families to scale (FORMULATION_PLAN Figure 1; revision brief:
        "(a) basin mode, decoupled; (b) channel mode; (c) basin mode, coupled layout"):
        facility walls, the map boundary the vessel must keep inside, static panels, the
        reference path and leg, the own ship at its start with its ship domain (dashed), and
        the target at its start with its constant-velocity track.  No policy is run: the
        episodes are only reset, so the figure shows the set-up, not an outcome.
Fig. F  The 15 field-trial cases (`src/field_test_cases.py`), set-up only: for each mode
        (rows) and encounter (columns) the leg, the panels, the own ship's position at the
        target's launch and the target's start, heading and speed with its track to the
        closest-approach time.  No simulated outcome is drawn.

Style: 8 pt text, vector PDF with embedded TrueType fonts, widths set once below so a change
of journal changes one line.

    python tools/paper_figures_draft.py [--out results/paper_figures_draft]
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools" / "tiers")]

import command_line
import constants as cfg
import cpa_cri as cc
import curriculum
import paper2_set as p2
import train_formulation as tf
from env import ASVLidarEnv
from field_test_cases import ENCOUNTERS, MODES, TestCase

FULL_W = 7.1          # in, full text width (journal not chosen: 7.0-7.5 in covers most)
COL_W = 3.5           # in, one column
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})

OWN, TGT = "#0969da", "#cf222e"
WALL, OUTSIDE, PANEL, PATH = "#24292f", "#d8dee4", "#6e7781", "#57606a"

# Fig. 1 episodes (test set v4): a decoupled basin head-on on a slanted leg, a channel
# encounter, and a coupled layout with three panels.  Chosen for clarity; override with --cases.
FIG1_CASES = ("BAS-CR-CV-005", "CH-HO-CV-001", "FS-HO-FIX-012")

# CONFIG: the usual choices.  An option in the command replaces them for that run only.
# output folder
OUT_DIR = ROOT / "results" / "paper_figures_draft"
CASES = ",".join(FIG1_CASES)  # Fig. 1: three episode IDs of test set v4, comma-separated
ONLY = None                   # None: all figures; or "fig1", "field"

FIG1_TITLES = ("(a) Basin, decoupled", "(b) Channel", "(c) Basin, coupled")


def make_env():
    warnings.filterwarnings("ignore")
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    env = ASVLidarEnv(render_mode=None)
    env.estop_enabled = False
    return env


def domain_outline(x, y, heading_deg, n=181):
    pts = []
    for k in range(n):
        b = 360.0 * k / (n - 1)
        r = cc.domain_scale(b)
        a = math.radians(heading_deg + b)
        pts.append((x + r * math.sin(a), y + r * math.cos(a)))
    return pts


def target_track(t, map_w, map_h, horizon_s=120.0, dt=0.5):
    """Straight constant-velocity track from the start until the target leaves the basin."""
    a = math.radians(t.heading)
    pts = []
    for k in range(int(horizon_s / dt) + 1):
        px, py = t.x + t.speed * k * dt * math.sin(a), t.y + t.speed * k * dt * math.cos(a)
        if not (-0.5 <= px <= map_w + 0.5 and -0.5 <= py <= map_h + 0.5):
            break
        pts.append((px, py))
    return pts


def draw_scene(ax, env, title):
    walls = env.wall_polygon
    ax.add_patch(Polygon(walls, closed=True, fc=OUTSIDE, ec=WALL, lw=1.6, zorder=0))
    ax.add_patch(Polygon([tuple(map(float, p)) for p in env.boundary_polygon], closed=True, fc="white",
                         ec="#8c959f", lw=0.7, ls="--", zorder=1))
    for poly in env.obstacles:
        ax.add_patch(Polygon(poly, closed=True, fc=PANEL, ec=WALL, lw=0.6, zorder=2))
    px, py = zip(*[tuple(map(float, p)) for p in env.path.points])
    ax.plot(px, py, color=PATH, lw=0.8, ls=(0, (3, 2)), zorder=3)
    ax.plot(env.asv_x, env.asv_y, "o", ms=2.5, color=WALL, zorder=6)
    ax.plot(env.goal_x, env.goal_y, "*", ms=7, color="#bf8700", mec="#7d4e00", mew=0.4, zorder=6)
    ax.add_patch(Polygon(domain_outline(env.asv_x, env.asv_y, env.asv_h), closed=True, fc="none",
                         ec=OWN, lw=0.7, ls=(0, (2, 1.5)), zorder=6))
    ax.add_patch(Polygon(env.hull_polygon(), closed=True, fc=OWN, ec="#0550ae", lw=0.4, zorder=7))
    for t in env.targets:
        tr = target_track(t, cfg.MAP_WIDTH, cfg.MAP_HEIGHT)
        if len(tr) > 2:
            xs, ys = zip(*tr)
            ax.plot(xs, ys, color=TGT, lw=0.9, ls=(0, (4, 2)), zorder=5)
            ax.annotate("", xy=tr[-1], xytext=tr[-3],
                        arrowprops=dict(arrowstyle="-|>", color=TGT, lw=0.8, mutation_scale=7), zorder=6)
        ax.add_patch(Polygon(t.hull(), closed=True, fc=TGT, ec="#a40e26", lw=0.4, zorder=7))
    ax.set_title(title, fontsize=7.5, pad=4)
    ax.set_xlim(-1.9, cfg.MAP_WIDTH + 1.9)
    ax.set_ylim(-1.9, cfg.MAP_HEIGHT + 1.9)
    ax.set_aspect("equal")
    ax.set_xticks([0, 5, 10])
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.tick_params(labelsize=6.5, length=2, pad=1)
    ax.set_xlabel("x (m)", fontsize=7, labelpad=1)


def fig1(cases, out):
    kept, _ = pickle.load(open(ROOT / "results" / "test_set" / "v4" / "set_v4.0.pkl", "rb"))
    items = {it["test_id"]: it for it in kept}
    env = make_env()
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 1.3, 4.3), sharey=True)
    for ax, case, title in zip(axes, cases, FIG1_TITLES):
        it = items[case]
        env.reset(seed=int(it["episode_seed"]), options={"generated": it["built"]})
        draw_scene(ax, env, title)
    axes[0].set_ylabel("y (m)", fontsize=7, labelpad=1)
    handles = [Line2D([], [], color=WALL, lw=1.6, label="Facility wall"),
               Patch(fc="white", ec="#8c959f", ls="--", lw=0.7, label="Map boundary"),
               Patch(fc=OUTSIDE, ec="none", label="Water outside the map"),
               Patch(fc=PANEL, ec=WALL, lw=0.6, label="Static panel"),
               Line2D([], [], color=PATH, lw=0.8, ls=(0, (3, 2)), label="Reference path"),
               Line2D([], [], color=OWN, lw=0.7, ls=(0, (2, 1.5)), label="Own ship's domain"),
               Line2D([], [], color=TGT, lw=0.9, ls=(0, (4, 2)), label="Target track (constant velocity)"),
               Line2D([], [], marker="*", ls="", ms=6, color="#bf8700", mec="#7d4e00", mew=0.4, label="Goal")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=6.3,
               handlelength=2.2, columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=0.3, rect=(0, 0.17, 1, 1))
    save(fig, out / "fig1_scenarios", cases)


def rot(x, y, map_w):
    """Basin frame -> drawing frame turned 90 deg clockwise: up the basin is to the right."""
    return y, map_w - x


def fig_field(out):
    tc = TestCase()
    titles = {1: "1 Head-on", 2: "2 Crossing, target\nto starboard", 3: "3 Crossing, target\nto port",
              4: "4 Overtaking", 5: "5 Being overtaken"}
    rows = {"easy": "Easy\n(open basin)", "medium": "Medium\n(layout L1)", "hard": "Hard\n(L2 or L3)"}
    W, H = cfg.MAP_WIDTH, cfg.MAP_HEIGHT
    fig, axes = plt.subplots(3, 5, figsize=(FULL_W, 3.1))
    for r, mode in enumerate(MODES):
        for c, num in enumerate(sorted(ENCOUNTERS)):
            ax = axes[r, c]
            name = f"{mode}_{num}"
            sh = tc.field_sheet(name)
            ax.add_patch(Polygon([rot(0, 0, W), rot(W, 0, W), rot(W, H, W), rot(0, H, W)], closed=True,
                                 fc="white", ec=WALL, lw=1.0))
            for poly in tc.obstacles(name):
                ax.add_patch(Polygon([rot(x, y, W) for x, y in poly], closed=True, fc=PANEL, ec=WALL, lw=0.4))
            (sx, sy), (gx, gy) = sh["leg_start"], sh["leg_goal"]
            ax.plot(*zip(rot(sx, sy, W), rot(gx, gy, W)), color=PATH, lw=0.7, ls=(0, (3, 2)))
            ax.plot(*rot(gx, gy, W), "*", ms=5, color="#bf8700", mec="#7d4e00", mew=0.3)
            ox, oy = sh["own_at_t0"]
            ax.plot(*rot(ox, oy, W), "o", ms=3, color=OWN)
            tx, ty = sh["target_start"]
            a, v, tc_s = math.radians(sh["target_heading_deg"]), sh["target_speed_mps"], sh["closest_approach_s"]
            ex, ey = tx + v * tc_s * math.sin(a), ty + v * tc_s * math.cos(a)
            ax.annotate("", xy=rot(ex, ey, W), xytext=rot(tx, ty, W),
                        arrowprops=dict(arrowstyle="-|>", color=TGT, lw=0.8, mutation_scale=6))
            ax.plot(*rot(tx, ty, W), "s", ms=2.6, color=TGT)
            ax.text(H, -0.9, f"target {v:.2f} m/s", ha="right", va="top", fontsize=5.5, color="#a40e26")
            if mode == "hard":
                ax.text(0, -0.9, f"layout {sh['layout']}", ha="left", va="top", fontsize=5.5, color="#424a53")
            ax.set_xlim(-0.6, H + 0.6)
            ax.set_ylim(-3.4, W + 0.6)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(titles[num], fontsize=6.8, pad=3)
            if c == 0:
                ax.set_ylabel(rows[mode], fontsize=6.8, rotation=0, ha="right", va="center", labelpad=4)
    handles = [Line2D([], [], color=PATH, lw=0.7, ls=(0, (3, 2)), label="Own ship's leg (up the basin to the right)"),
               Line2D([], [], marker="o", ls="", ms=3, color=OWN, label="Own ship at the target's launch"),
               Line2D([], [], marker="s", ls="", ms=2.6, color=TGT, label="Target start"),
               Line2D([], [], color=TGT, lw=0.8, marker=">", ms=3, label="Target run to the planned closest approach"),
               Patch(fc=PANEL, ec=WALL, lw=0.4, label="1 m panel")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6, handlelength=2.0,
               columnspacing=1.0)
    fig.tight_layout(w_pad=0.2, h_pad=0.3, rect=(0.04, 0.12, 1, 1))
    save(fig, out / "fig_field_cases", [f"{m}_{n}" for m in MODES for n in sorted(ENCOUNTERS)])


def save(fig, stem, cases):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"-> {stem}.pdf / .png  ({', '.join(cases)})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--cases", default=CASES, help="Fig. 1 test-set v4 episodes (three)")
    ap.add_argument("--only", choices=("fig1", "field"), default=ONLY)
    args = command_line.parse_args(ap)
    if args.only in (None, "fig1"):
        fig1([c.strip() for c in args.cases.split(",")], args.out)
    if args.only in (None, "field"):
        fig_field(args.out)


if __name__ == "__main__":
    main()
