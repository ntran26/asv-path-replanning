"""Thesis figures 3.2, 3.3, 4.3, 4.5 and 5.3 in the wording of the thesis (2026-12-24).

Data and geometry come from the code and results that the working figures use; only the labels,
the panels shown and the layout differ (own vessel, target, LOS-DWA, time penalty).

    python planning/THESIS/build/thesis_figures.py [--only 3.2,4.5]     (from static_dynamic_obstacles/)
Output: PhD/0 Thesis/drafts/figures_2026-12-24/
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402
from matplotlib.lines import Line2D                                    # noqa: E402
from matplotlib.patches import Circle, Patch, Rectangle                # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT.parents[2] / "0 Thesis" / "drafts" / "figures_2026-12-24"
sys.path[:0] = [str(ROOT / p) for p in ("src", "tools", "tools/tiers", "tools/diagnostics", "bluefin")]
TEXT_W = 6.3                                                           # in, thesis text width
BLUE, VERMILION, GREEN = "#0072B2", "#D55E00", "#009E73"


def style():
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5, "pdf.fonttype": 42,
                         "savefig.dpi": 300, "legend.frameon": False, "figure.facecolor": "white"})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("->", name, flush=True)


def fig_3_2():
    """Full-rudder turns of the model at 6 and 12 RPM, without a safety fence, and the logged radii."""
    import field_sessions_figures as fs
    style()
    fig, axes = plt.subplots(1, 2, figsize=(4.9, 4.4), sharey=True)
    for ax, rpm, runup, title in zip(axes, (6, 12), (14.0, 7.0), ("(a) 6 RPM", "(b) 12 RPM")):
        smp, _ = fs.run(fs.model_at(2.5, 2.0, 0.0), fs.turn_controller(rpm, 100, runup, 400.0), fence=False)
        turn = [p for p in smp if p[7] == "turn"]
        x, y = np.array([p[1] for p in turn]), np.array([p[2] for p in turn])
        print(f"   {rpm} RPM: x {x.min():.2f}-{x.max():.2f}, y {y.min():.2f}-{y.max():.2f}; radius from extent "
              f"{0.25 * (np.ptp(x) + np.ptp(y)):.2f} m")
        ax.add_patch(Rectangle((0, 0), 10, 25, fill=False, lw=1.6, ec="#24292f"))
        ax.plot([p[1] for p in smp], [p[2] for p in smp], color=BLUE, lw=1.6)
        for rad, ls in ((2.4, "-"), (3.9, (0, (4, 2)))):
            ax.add_patch(Circle((turn[0][1] + rad, turn[0][2]), rad, fill=False, ec=GREEN, lw=1.4, ls=ls))
        ax.plot(turn[0][1], turn[0][2], "o", ms=4, color="#24292f")
        ax.set_xlim(-0.8, 14.2); ax.set_ylim(-0.6, 16); ax.set_aspect("equal")
        ax.set_title(title, loc="left"); ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    h = [Line2D([], [], color=BLUE, lw=1.6, label="Model"), Line2D([], [], color="#24292f", lw=1.6, label="Basin wall"),
         Line2D([], [], color=GREEN, lw=1.4, label="Logged turn, 0.85 m/s (radius 2.4 m)"),
         Line2D([], [], color=GREEN, lw=1.4, ls=(0, (4, 2)), label="Logged turn, 1.34 m/s (radius 3.9 m)"),
         Line2D([], [], marker="o", ls="", ms=4, color="#24292f", label="Rudder put hard over")]
    fig.legend(handles=h, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, "Fig3-2_turning_circles")


def fig_3_3():
    """Three workspaces to scale: slanted basin leg, channel with the leg to starboard, layout L1."""
    import pickle
    import paper_figures_draft as pf
    style()
    kept, _ = pickle.load(open(ROOT / "results" / "test_set" / "v4" / "set_v4.0.pkl", "rb"))
    items = {it["test_id"]: it for it in kept}
    env = pf.make_env()
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 5.3), sharey=True)
    for ax, case, title in zip(axes, ("BAS-HO-CV-073", "CH-HO-CV-046", "P2v4-L1-CRS-VAR-R001"),
                               ("(a) Basin mode", "(b) Channel mode", "(c) Reference layout L1")):
        env.reset(seed=int(items[case]["episode_seed"]), options={"generated": items[case]["built"]})
        pf.draw_scene(ax, env, title)
        if case.startswith("CH"):                                      # centreline of the channel polygon
            P = [tuple(map(float, p)) for p in env.boundary_polygon]
            ys = np.linspace(0.05, 24.95, 60); mid = []
            for y in ys:
                xs = [a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) for a, b in zip(P, P[1:] + P[:1])
                      if (a[1] - y) * (b[1] - y) < 0]
                mid.append(0.5 * (min(xs) + max(xs)))
            ax.plot(mid, ys, color="#8c959f", lw=0.8, ls="-.", zorder=3)
    axes[0].set_ylabel("y (m)", fontsize=7.5)
    h = [Line2D([], [], color=pf.WALL, lw=1.6, label="Facility wall"),
         Patch(fc="white", ec="#8c959f", ls="--", lw=0.7, label="Navigable polygon"),
         Patch(fc=pf.OUTSIDE, ec="none", label="Water outside the polygon"),
         Patch(fc=pf.PANEL, ec=pf.WALL, lw=0.6, label="Panel"),
         Line2D([], [], color=pf.PATH, lw=0.8, ls=(0, (3, 2)), label="Reference leg"),
         Line2D([], [], color="#8c959f", lw=0.8, ls="-.", label="Channel centreline"),
         Line2D([], [], color=pf.OWN, lw=0.7, ls=(0, (2, 1.5)), label="Own vessel's ship domain"),
         Line2D([], [], color=pf.TGT, lw=0.9, ls=(0, (4, 2)), label="Target's track"),
         Line2D([], [], marker="*", ls="", ms=6, color="#bf8700", mec="#7d4e00", mew=0.4, label="Goal")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=7)
    fig.tight_layout(w_pad=0.4, rect=(0, 0.12, 1, 1))
    save(fig, "Fig3-3_workspaces")


def relabelled(module_file, swaps):
    """The module's own drawing code with its label strings swapped; every swap must be found."""
    src = (ROOT / "tools" / module_file).read_text(encoding="utf-8")
    for a, b in swaps:
        assert a in src, a
        src = src.replace(a, b)
    ns = {"__name__": "relabelled", "__file__": str(ROOT / "tools" / module_file)}
    exec(compile(src, module_file, "exec"), ns)
    return ns


def fig_4_3():
    ns = relabelled("paper_reward_figures_draft.py", (
        ("COLREGs group cap,", "COLREGs-group bound,"), ("Path-following floor,", "Path-following bound,"),
        ("Path following + progress + existence", "Path following + progress\\n+ time penalty"),
        ("Cross-track error / half channel width", "Cross-track error / half-width"),
        ("fig_r1_reward_design", "Fig4-3_reward_design")))
    ns["fig_r1"](OUT)


def fig_5_3():
    ns = relabelled("paper_snapshots.py", (
        ('label="Own ship"', 'label="Own vessel"'), ('label="Target ship"', 'label="Target"'),
        ('label="Planned path"', 'label="Reference leg"'), ('label="Static panel"', 'label="Panel"'),
        ('label="Outside navigable area"', 'label="Not navigable"'),
        ('label="Closest point of approach"', 'label="CPA"'), ('ncol=4, fontsize=6', 'ncol=3, fontsize=6'),
        ('3.0 * rows + 0.5', '3.0 * rows + 0.7'), ('rect=(0, 0.5 / height', 'rect=(0, 0.7 / height'),
        ('ROOT / "results" / "paper_snapshots"', 'OUT_DIR')))
    ns["OUT_DIR"] = OUT / "Fig5-3_snapshots"
    argv, sys.argv = sys.argv, ["x", "--name", "Fig5-3_encounter_snapshots", "--cols", "3"]
    try:
        ns["main"]()
    finally:
        sys.argv = argv


def iqm(v):
    v = np.sort(np.asarray(v, float)); n = len(v)
    return v[int(0.25 * n):n - int(0.25 * n)].mean()


def fig_4_5():
    """Success and RMS cross-track error by panel count, the deployed policy and both comparators."""
    import pandas as pd
    style()
    sd = ROOT / "results" / "static_eval"
    tab, old = pd.read_csv(sd / "summary_table.csv"), pd.read_csv(sd / "figure_data.csv")
    tab = tab[tab.panels != "all"]
    runs = (("sacs0_bl3", "Deployed policy", BLUE, "o"), ("los_dwa_v2", "LOS-DWA", VERMILION, "s"),
            ("encounter_vo_v2", "Encounter-specific VO", GREEN, "^"))
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_W, 4.6), sharex=True, sharey="row")
    rng = np.random.default_rng(0)
    for c, st in enumerate(("basin", "channel")):
        for k, (run, lab, col, mk) in enumerate(runs):
            t = tab[(tab.run == run) & (tab.stratum == st)].copy(); t["panels"] = t.panels.astype(int)
            t = t.sort_values("panels"); x = t.panels.to_numpy() + (k - 1) * 0.08
            e = pd.read_csv(sd / run / "episodes.csv")
            pc = "panels" if "panels" in e.columns else "n_panels"
            col_r = next(q for q in ("rms_cte_m", "rms_cte", "cte_rms_m") if q in e.columns)
            lo, hi = [], []
            for p, want in zip(t.panels, t.rms_cte_m_iqm):
                v = e[(e.stratum == st) & (e[pc] == p)][col_r].to_numpy()
                assert len(v) == 100 and abs(iqm(v) - want) < 1e-6, (run, st, p, len(v), iqm(v), want)
                b = [iqm(rng.choice(v, len(v))) for _ in range(2000)]
                lo.append(np.percentile(b, 2.5)); hi.append(np.percentile(b, 97.5))
                o = old[(old.run == run) & (old.stratum == st) & (old.panels == p)]
                if len(o):                                             # same interval as stored, to sampling error
                    assert abs(lo[-1] - o.rms_cte_ci_lo.iloc[0]) < 0.03 and abs(hi[-1] - o.rms_cte_ci_hi.iloc[0]) < 0.03
            kw = dict(color=col, marker=mk, ms=4.5, lw=1.4, capsize=2, elinewidth=0.9, label=lab)
            s, r = t.success.to_numpy(), t.rms_cte_m_iqm.to_numpy()
            axes[0, c].errorbar(x, s, yerr=np.maximum(0, [s - t.success_lo, t.success_hi - s]), **kw)
            axes[1, c].errorbar(x, r, yerr=np.maximum(0, [r - lo, np.array(hi) - r]), **kw)
        axes[0, c].set_title(f"({'ab'[c]}) {'Basin' if c == 0 else 'Channels'}", loc="left")
        axes[1, c].set_xlabel("Number of panels"); axes[1, c].set_xticks(range(4))
    axes[0, 0].set_ylabel("Success rate"); axes[1, 0].set_ylabel("RMS cross-track error,\nIQM (m)")
    axes[0, 0].set_ylim(0.6, 1.02); axes[1, 0].set_ylim(0, 2.3)
    for a in axes.flat:
        a.grid(axis="y", color="#d0d7de", lw=0.5); a.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "Fig4-5_static_eval_by_panels")


FIGS = {"3.2": fig_3_2, "3.3": fig_3_3, "4.3": fig_4_3, "4.5": fig_4_5, "5.3": fig_5_3}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(FIGS))
    OUT.mkdir(parents=True, exist_ok=True)
    for k in ap.parse_args().only.split(","):
        FIGS[k]()
