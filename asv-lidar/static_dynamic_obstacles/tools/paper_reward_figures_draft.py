"""Draft reward figures for Paper 3, Section 2.3 (2026-12-08).

Replaces Table 12 (reward scale audit, Section 4.4) with plots placed in the reward design
section, so the design and its check sit together.

Fig. R1  Reward design, drawn from the reward code itself (`src/reward/terms.py`, weights from
         `src/constants.py`): (a) the weighted safety terms against distance, with the
         COLREGs-group cap and the path-following floor for reference; (b) the weighted
         task terms at cruise speed against cross-track error.  No policy is run.
Fig. R2  Reward check under the deployed policy (SAC seed 0, test set v4, 1000 episodes, run
         `sacs0_bl3_audit`, from `results/baseline_v3/reward_scale_audit.csv`): (a) each
         term's weight against its realised per-step magnitude when active, goal and
         collision episodes; (b) the mean episode integral of each term and the terminal
         reward, goal and collision episodes.

Style as `tools/paper_figures_draft.py`: 8 pt text, vector PDF with embedded TrueType fonts.

    python tools/paper_reward_figures_draft.py [--out results/paper_figures_draft]
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

import cpa_cri as cc
from reward import terms
from reward.config import RewardConfig

# CONFIG: the usual choices.  An option in the command replaces them for that run only.
# output folder
OUT_DIR = ROOT / "results" / "paper_figures_draft"

FULL_W = 7.1
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})

# Okabe-Ito (colour-vision-deficiency safe), paired with line styles for greyscale print.
BLUE, VERMILION, GREEN, ORANGE, PURPLE = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7"
INK, MUTED, GRID = "#24292f", "#6e7781", "#d0d7de"
GOAL_C, COLL_C = BLUE, VERMILION

AUDIT_CSV = ROOT / "results" / "baseline_v3" / "reward_scale_audit.csv"
TERM_ORDER = ("bnd", "dom", "obs", "col", "pf", "prog", "smooth", "exist")
TERM_LABEL = {"bnd": "Boundary", "dom": "Ship domain", "obs": "Static obstacle",
              "col": "COLREGs group", "pf": "Path following", "prog": "Progress",
              "smooth": "Smoothness", "exist": "Time penalty", "terminal": "Terminal"}


def load_cfg():
    return RewardConfig()


# ---------------------------------------------------------------------------
# Fig. R1: design
# ---------------------------------------------------------------------------
def fig_r1(out: Path) -> None:
    cfg = load_cfg()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FULL_W, 2.5),
                                     gridspec_kw={"wspace": 0.32})

    # (a) safety terms against distance, weighted
    d = np.linspace(0.0, 3.6, 721)
    bnd = [cfg.w_bnd * terms.r_bnd(SimpleNamespace(open_water=False, d_bnd=x), None, cfg)
           for x in d]
    obs = [cfg.w_obs * terms.r_obs(SimpleNamespace(d_clear=x), None, cfg) for x in d]
    dom_abeam = cc.domain_scale(90.0, fore=cfg.dom_fore, aft=cfg.dom_aft,
                                lateral=cfg.dom_abeam)
    dom_fore = cc.domain_scale(0.0, fore=cfg.dom_fore, aft=cfg.dom_aft,
                               lateral=cfg.dom_abeam)
    dom_a = [cfg.w_dom * terms.r_dom(SimpleNamespace(
        dom_intrusion=max(0.0, 1.0 - x / dom_abeam)), None, cfg) for x in d]
    dom_f = [cfg.w_dom * terms.r_dom(SimpleNamespace(
        dom_intrusion=max(0.0, 1.0 - x / dom_fore)), None, cfg) for x in d]

    ax_a.axhline(-cfg.w_col, color=MUTED, lw=0.8, ls=(0, (1, 1.5)))
    ax_a.text(3.6, -cfg.w_col - 0.35, f"COLREGs-group bound, $-{cfg.w_col:g}$",
              ha="right", va="top", color=MUTED, fontsize=7)
    ax_a.axhline(-cfg.w_pf, color=MUTED, lw=0.8, ls=(0, (4, 2)))
    ax_a.text(3.6, -cfg.w_pf - 0.35, f"Path-following bound, $-{cfg.w_pf:g}$",
              ha="right", va="top", color=MUTED, fontsize=7)
    ax_a.plot(d, bnd, color=BLUE, lw=1.6, label="Boundary")
    ax_a.plot(d, dom_a, color=VERMILION, lw=1.6,
              label="Ship domain, target abeam")
    ax_a.plot(d, dom_f, color=VERMILION, lw=1.2, ls=(0, (5, 2)),
              label="Ship domain, target ahead")
    ax_a.plot(d, obs, color=GREEN, lw=1.6, ls=(0, (1.5, 1)),
              label="Static obstacle")
    ax_a.set_xlim(0, 3.6)
    ax_a.set_ylim(-16, 0.8)
    ax_a.set_xlabel("Distance (m)")
    ax_a.set_ylabel("Weighted reward per step")
    ax_a.set_title("(a) Safety terms against distance", loc="left")
    ax_a.grid(axis="y", color=GRID, lw=0.5)
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.24), frameon=False,
                handlelength=2.0, ncol=2, columnspacing=0.8)

    # (b) task terms at cruise against cross-track error, weighted
    e = np.linspace(-1.0, 1.0, 401)          # e_y / (W_local / 2)
    w_local = 4.0                            # any width: the term uses e_y / (W/2)

    def pf(e_tilde, chi_deg):
        s = SimpleNamespace(open_water=False, w_local=w_local, e_y=e_tilde * w_local / 2,
                            chi=math.radians(chi_deg), chi_la=math.radians(chi_deg),
                            u=cfg.u_ref, estop_active=False)
        return cfg.w_pf * terms.r_pf(s, None, cfg, u_ref_eff=cfg.u_ref)

    # r_prog = N_ref * ds / L_path with ds = U_ref * cos(course error) * dt and
    # N_ref = L_path / (U_ref * dt) (`constants.N_REF_PROG`): cos(course error) at cruise.
    exist = cfg.w_exist * terms.r_exist(None, None, cfg)
    for chi, col, ls in ((0, BLUE, "-"), (45, ORANGE, (0, (5, 2))),
                         (90, PURPLE, (0, (1.5, 1)))):
        prog = cfg.w_prog * math.cos(math.radians(chi))
        net = [pf(x, chi) + prog + exist for x in e]
        ax_b.plot(e, net, color=col, lw=1.6, ls=ls,
                  label=f"{chi}$^\\circ$")
    ax_b.axhline(0.0, color=INK, lw=0.6)
    ax_b.set_xlim(-1, 1)
    ax_b.set_ylim(-3.5, 1.5)
    ax_b.set_xlabel("Cross-track error / half local width")
    ax_b.set_ylabel("Path following + progress\n+ time penalty")
    ax_b.set_title("(b) Task terms at cruise speed", loc="left")
    ax_b.grid(axis="y", color=GRID, lw=0.5)
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.12, -0.24), frameon=False,
                handlelength=2.6, ncol=3, columnspacing=1.0, title="Course error",
                title_fontsize=7, alignment="left")

    save(fig, out / "fig_r1_reward_design")


# ---------------------------------------------------------------------------
# Fig. R2: check under the deployed policy
# ---------------------------------------------------------------------------
def read_audit() -> dict:
    rows = {}
    with open(AUDIT_CSV, newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["scope"], r["term"])] = r
    return rows


def fig_r2(out: Path) -> None:
    rows = read_audit()
    scopes = (("Goal episodes", "Goal", GOAL_C, "o"),
              ("Collision episodes", "Collision", COLL_C, "s"))
    n = {s: int(rows[(s, "return")]["n"]) for s, *_ in scopes}

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FULL_W, 2.9),
                                     gridspec_kw={"wspace": 0.55, "width_ratios": (1, 1.1)})
    y = np.arange(len(TERM_ORDER))[::-1]

    # (a) weight against realised per-step magnitude when active
    for yi, t in zip(y, TERM_ORDER):
        w = float(rows[("All episodes", t)]["weight"])
        ax_a.plot([0, w], [yi, yi], color=GRID, lw=3.0, solid_capstyle="butt", zorder=0)
        ax_a.plot([w], [yi], marker="|", ms=9, mew=1.6, color=INK, zorder=2)
    for k, (s, short, col, mk) in enumerate(scopes):
        vals = [float(rows[(s, t)]["per_step_when_active"]) for t in TERM_ORDER]
        ax_a.plot(vals, y + (0.16 if k == 0 else -0.16), ls="none", marker=mk, ms=4.5,
                  mfc=col, mec="white", mew=0.6, color=col, zorder=3,
                  label=f"{short} episodes (n = {n[s]})")
    ax_a.plot([], [], marker="|", ms=9, mew=1.6, color=INK, ls="none",
              label="Weight (largest per-step value)")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([TERM_LABEL[t] for t in TERM_ORDER])
    ax_a.set_xlim(0, 16)
    ax_a.set_xlabel("Magnitude per step when active")
    ax_a.set_title("(a) Weight and realized magnitude", loc="left")
    ax_a.grid(axis="x", color=GRID, lw=0.5)
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.45, -0.17), frameon=False,
                handletextpad=0.4, ncol=2, columnspacing=1.0)

    # (b) mean episode integral by outcome, dense terms and the terminal reward
    terms_b = TERM_ORDER + ("terminal",)
    yb = np.arange(len(terms_b))[::-1]
    lim = 110.0
    h = 0.36
    for k, (s, short, col, _) in enumerate(scopes):
        vals = [float(rows[(s, t)]["mean_integral"]) for t in terms_b]
        off = h / 2 if k == 0 else -h / 2
        shown = [max(-lim, min(lim, v)) for v in vals]
        ax_b.barh(yb + off, shown, height=h, color=col, edgecolor="white", lw=0.6,
                  label=f"{short} episodes")
        for yi, v, sv in zip(yb, vals, shown):
            if abs(v) > lim:   # truncated bar: mark the break and print the value
                ax_b.text(sv + (6 if v < 0 else -6), yi + off, f"{v:+.0f}".replace("-", "−"),
                          ha="left" if v < 0 else "right", va="center", fontsize=7,
                          color="white", fontweight="bold")
    ax_b.axvline(0, color=INK, lw=0.6)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([TERM_LABEL[t] for t in terms_b])
    ax_b.set_xlim(-lim, lim)
    ax_b.set_xlabel("Mean episode integral")
    ax_b.set_title("(b) Episode totals by outcome", loc="left")
    ax_b.grid(axis="x", color=GRID, lw=0.5)
    ax_b.legend(loc="upper right", bbox_to_anchor=(1.03, 0.87), frameon=False, handlelength=1.2)

    save(fig, out / "fig_r2_reward_check")


def save(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args()
    fig_r1(a.out)
    fig_r2(a.out)


if __name__ == "__main__":
    main()
