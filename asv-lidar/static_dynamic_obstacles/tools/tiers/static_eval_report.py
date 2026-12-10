"""summary.md, summary_table.csv, figure_data.csv and the figure for the static
evaluation set (`tools/tiers/static_eval.py`; thesis plan section 5, item 1).

Conventions follow the Paper 3 results tables (`tools/diagnostics/artifact_results.py`):
interquartile means (`metrics.iqm`, the mean of the middle 50 %) of the continuous
metrics; RMS cross-track error, mean speed and minimum boundary clearance over all
episodes; completion time over successful episodes; minimum obstacle clearance over
episodes with panels; rudder saturation (share of steps at the rudder limit) as a
mean, as the paper tables report it.  Success intervals are Wilson 95 %; the
figure's RMS cross-track-error intervals are bootstrap 95 % intervals of the IQM
(2,000 resamples, seed 0).

    python tools/tiers/static_eval.py --report
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from metrics import iqm  # noqa: E402

OUT = ROOT / "results" / "static_eval"
RUNS = [("sacs0_bl3", "Deployed policy (SAC seed 0)"), ("los_dwa_v2", "LOS-PID + DWA"),
        ("encounter_vo_v2", "Encounter-specific VO")]
STRATA = ("basin", "channel")
PANELS = (0, 1, 2, 3)
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 (validated default pair)
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def boot_iqm(v, n_boot=2000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    stats = [iqm(rng.choice(v, v.size, replace=True)) for _ in range(n_boot)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def row(d: pd.DataFrame) -> dict:
    o = d.outcome
    n, k = len(d), int((o == "goal").sum())
    lo, hi = wilson(k, n)
    ok = d[o == "goal"]
    obs = d[d.panels > 0]
    f = lambda s: iqm(s.astype(float).to_numpy()) if len(s) else float("nan")
    return {"n": n, "goal": k, "success": k / n if n else float("nan"), "success_lo": lo, "success_hi": hi,
            "coll_obstacle": int((o == "collision:obstacle").sum()), "coll_boundary": int((o == "collision:boundary").sum()),
            "coll_target": int((o == "collision:target").sum()), "timeout": int((o == "timeout").sum()),
            "rms_cte_m_iqm": f(d.rms_cte), "completion_time_s_iqm_success": f(ok.completion_time_s),
            "mean_speed_mps_iqm": f(d.mean_speed), "min_obstacle_clearance_m_iqm": f(obs.min_obstacle_clearance),
            "min_boundary_clearance_m_iqm": f(d.min_boundary_clearance),
            "rudder_saturation_mean": float(d.rudder_saturation_fraction.mean())}


def load():
    frames = {}
    for tag, _ in RUNS:
        p = OUT / tag / "episodes.csv"
        if p.exists():
            frames[tag] = pd.read_csv(p)
    return frames


def table(frames) -> pd.DataFrame:
    rows = []
    for tag, label in RUNS:
        if tag not in frames:
            continue
        d = frames[tag]
        for s in STRATA:
            for n in PANELS:
                rows.append({"run": tag, "controller": label, "stratum": s, "panels": str(n),
                             **row(d[(d.stratum == s) & (d.panels == n)])})
            rows.append({"run": tag, "controller": label, "stratum": s, "panels": "all",
                         **row(d[d.stratum == s])})
        for n in PANELS:
            rows.append({"run": tag, "controller": label, "stratum": "both", "panels": str(n),
                         **row(d[d.panels == n])})
        rows.append({"run": tag, "controller": label, "stratum": "both", "panels": "all", **row(d)})
    return pd.DataFrame(rows)


def fmt(x, nd=2):
    return "--" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def md_table(t: pd.DataFrame) -> list:
    head = ("| Stratum | Panels | n | Success | 95 % CI | Coll. obstacle | Coll. boundary | Timeout | "
            "RMS XTE (m) | Time, successes (s) | Mean speed (m/s) | Min obstacle clr. (m) | Min boundary clr. (m) | Rudder sat. |")
    lines = [head, "|" + "|".join(["---"] * 14) + "|"]
    for _, r in t.iterrows():
        lines.append(f"| {r.stratum} | {r.panels} | {r.n} | {r.goal}/{r.n} ({100 * r.success:.0f} %) | "
                     f"{100 * r.success_lo:.0f}-{100 * r.success_hi:.0f} % | {r.coll_obstacle} | {r.coll_boundary} | "
                     f"{r.timeout} | {fmt(r.rms_cte_m_iqm)} | {fmt(r.completion_time_s_iqm_success, 1)} | "
                     f"{fmt(r.mean_speed_mps_iqm, 3)} | {fmt(r.min_obstacle_clearance_m_iqm)} | "
                     f"{fmt(r.min_boundary_clearance_m_iqm)} | {fmt(r.rudder_saturation_mean, 3)} |")
    return lines


def figure(frames) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pairs = [("sacs0_bl3", "Deployed policy", BLUE), ("los_dwa_v2", "LOS-PID + DWA", ORANGE)]
    data = []
    for tag, label, _ in pairs:
        d = frames[tag]
        for s in STRATA:
            for n in PANELS:
                x = d[(d.stratum == s) & (d.panels == n)]
                k = int((x.outcome == "goal").sum())
                lo, hi = wilson(k, len(x))
                clo, chi = boot_iqm(x.rms_cte)
                data.append({"run": tag, "controller": label, "stratum": s, "panels": n, "n": len(x), "goal": k,
                             "success": k / len(x), "success_lo": lo, "success_hi": hi,
                             "rms_cte_m_iqm": iqm(x.rms_cte.to_numpy(float)), "rms_cte_ci_lo": clo, "rms_cte_ci_hi": chi})
    fd = pd.DataFrame(data)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    style = {"basin": ("-", "o"), "channel": ("--", "s")}
    off = {("sacs0_bl3", "basin"): -0.09, ("sacs0_bl3", "channel"): -0.03,
           ("los_dwa_v2", "basin"): 0.03, ("los_dwa_v2", "channel"): 0.09}
    for ax, (col, lo, hi, ylab) in zip(axes, [("success", "success_lo", "success_hi", "Success rate"),
                                              ("rms_cte_m_iqm", "rms_cte_ci_lo", "rms_cte_ci_hi",
                                               "RMS cross-track error, IQM (m)")]):
        for tag, label, color in pairs:
            for s in STRATA:
                x = fd[(fd.run == tag) & (fd.stratum == s)].sort_values("panels")
                xs = x.panels.to_numpy() + off[(tag, s)]
                ls, mk = style[s]
                ax.errorbar(xs, x[col], yerr=[x[col] - x[lo], x[hi] - x[col]], color=color, ls=ls, marker=mk,
                            ms=5, lw=1.6, elinewidth=1.0, capsize=0, mec="white", mew=0.8,
                            label=f"{label}, {s}")
        ax.set_xticks(PANELS)
        ax.set_xlabel("Panels")
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylim(0.6, 1.01)
    axes[1].set_ylim(0, None)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"static_eval_by_panels.{ext}", dpi=200)
    plt.close(fig)
    return fd


WIDTH_BINS = [0.0, 5.0, 7.0, 9.0, 11.0]
WIDTH_LABELS = ["< 5", "5-7", "7-9", ">= 9"]


def width_breakdown(frames) -> pd.DataFrame:
    """Channel episodes by nominal width (m): success over all and over episodes with panels."""
    rows = []
    for tag, label in RUNS:
        if tag not in frames:
            continue
        c = frames[tag][frames[tag].stratum == "channel"].copy()
        c["width_bin"] = pd.cut(c.width, WIDTH_BINS, labels=WIDTH_LABELS, right=False)
        for b in WIDTH_LABELS:
            x = c[c.width_bin == b]
            p = x[x.panels > 0]
            rows.append({"run": tag, "controller": label, "width_m": b, "n": len(x),
                         "goal": int((x.outcome == "goal").sum()), "n_with_panels": len(p),
                         "goal_with_panels": int((p.outcome == "goal").sum()),
                         "coll_obstacle": int((x.outcome == "collision:obstacle").sum()),
                         "coll_boundary": int((x.outcome == "collision:boundary").sum())})
    return pd.DataFrame(rows)


def path_offset(frames) -> pd.DataFrame:
    """Episodes without panels: signed lateral offset from the straight reference path,
    positive to port (opposite of the environment's starboard normal), from the trajectories."""
    rows = []
    for tag, label in RUNS:
        if tag not in frames:
            continue
        z = np.load(OUT / tag / "trajectories_off.npz")
        d = frames[tag]
        for s in STRATA:
            med, mabs = [], []
            for t in d[(d.panels == 0) & (d.stratum == s)].test_id:
                x, y, p = z[f"{t}|own_x"], z[f"{t}|own_y"], z[f"{t}|path"].astype(float)
                u = (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])
                port = np.array([-u[1], u[0]])
                e = (np.c_[x, y] - p[0]) @ port
                med.append(float(np.median(e)))
            med = np.asarray(med)
            rows.append({"run": tag, "controller": label, "stratum": s, "n": len(med),
                         "median_offset_m_iqm": iqm(med), "abs_median_offset_m_iqm": iqm(np.abs(med)),
                         "share_port": float((med > 0).mean()), "n_port": int((med > 0).sum())})
    return pd.DataFrame(rows)


def main() -> int:
    global TEST_CHANNEL_WIDTHS
    v4 = pd.read_csv(ROOT / "results" / "test_set" / "v4" / "sacs0_bl3" / "episodes.csv")
    TEST_CHANNEL_WIDTHS = (float(v4[v4.stratum == "channel"].width.min()), float(v4[v4.stratum == "channel"].width.max()))
    frames = load()
    if "sacs0_bl3" not in frames or "los_dwa_v2" not in frames:
        raise SystemExit("the policy and LOS-DWA runs are needed")
    meta = json.loads((OUT / "definition.json").read_text())
    defn = pd.read_csv(OUT / "definition.csv")
    rep = pd.read_csv(OUT / "replacements.csv") if (OUT / "replacements.csv").stat().st_size > 2 else pd.DataFrame()
    t = table(frames)
    t.to_csv(OUT / "summary_table.csv", index=False)
    fd = figure(frames)
    fd.to_csv(OUT / "figure_data.csv", index=False)

    ch = defn[defn.stratum == "channel"]
    lines = [
        "# Static evaluation by panel count (thesis plan section 5, item 1)", "",
        f"Built {meta['built']} by `tools/tiers/static_eval.py`; tables by `tools/tiers/static_eval_report.py`. "
        "Evaluation only: formulation baseline-v3 (digest 03a9c0c22f53ee0b) unchanged, safety layer off, no target.", "",
        "## Set", "",
        f"* {meta['episodes']} episodes: basin and channel x 0-3 panels, {meta['per_cell']} per cell; manifest digest "
        f"`{meta['manifest_digest']}` (first 16: `{meta['manifest_digest'][:16]}`; recipe: {meta['manifest_digest_recipe']}).",
        f"* Generator: {meta['generator']}. Basin legs as the stage-5 generator draws them "
        f"({int((defn[defn.stratum == 'basin'].slant_deg.abs() > 2).sum())} of {int((defn.stratum == 'basin').sum())} "
        "slanted more than 2 degrees). Channels by the Paper 3 test set's rule: " + meta["channel_width_rule"] + "; "
        f"realised nominal widths {ch.width_m.min():.2f}-{ch.width_m.max():.2f} m (median {ch.width_m.median():.2f}; "
        f"test set v4 channels {TEST_CHANNEL_WIDTHS[0]:.2f}-{TEST_CHANNEL_WIDTHS[1]:.2f} m); no bends "
        f"({int((ch.bend_deg.abs() > 0.5).sum())} of {len(ch)}; `CORRIDOR_BENDS = False` in the frozen formulation). "
        "In training, no-target episodes are always drawn in the basin (`scenario._sample_geometry`: the channel "
        "share applies to head-on, crossing and overtaking only), so the policy met channels only with a target present.",
        f"* Version {meta['version']}, superseding {meta['supersedes']}. Basin cells: {meta['basin_check']}.",
        f"* Seed blocks: basin generator seeds {meta['seed_block']['basin_generator']}, episode seeds "
        f"{meta['seed_block']['basin_episode']}; channel generator seeds {meta['seed_block']['channel_generator']}, episode "
        f"seeds {meta['seed_block']['channel_episode']} (cell order {', '.join(meta['seed_block']['cell_order'])}). Used: "
        + "; ".join(f"{k} {v[0]:,}-{v[1]:,}" for k, v in meta["seed_block"]["used"].items())
        + f". {meta['seed_block']['unused_elsewhere']}.",
        f"* Acceptance: every requested panel placed, own hull {meta['acceptance']['start_gap_m']} m clear of every panel "
        f"at reset, oracle solved after tracking with {meta['acceptance']['oracle_margin_m']} m margin. "
        f"{meta['draws']} draws, {meta['rejected']} replaced by the next draw of the cell "
        f"(`replacements.csv`):",
    ]
    for key, v in meta["rejected_by_cell_and_reason"].items():
        lines.append(f"  * {key}: {v}")
    if not meta["rejected_by_cell_and_reason"]:
        lines.append("  * none")
    lines += ["", "## Runs", ""]
    for tag, label in RUNS:
        if tag in frames:
            src = {"sacs0_bl3": "`runs/sac_formulation_seed0_bl3/kept_best_3M/best_model.zip` (best validation checkpoint)",
                   "los_dwa_v2": "LOS-PID + DWA at comparators-v2 (digest 617782d1483005d7), the settings of `results/test_set/v4/los_dwa_v2`",
                   "encounter_vo_v2": "encounter-specific VO at comparators-v2 (digest 617782d1483005d7), the settings of `results/test_set/v4/encounter_vo_v2`"}[tag]
            lines.append(f"* {label}: {src}; rows `{tag}/episodes.csv`, trajectories `{tag}/trajectories_off.npz`.")
    lines += ["", "Metric conventions (Paper 3 tables): IQM = interquartile mean (25 % trimmed each side, `metrics.iqm`). "
              "RMS cross-track error (XTE), mean speed and minimum boundary clearance over all episodes; time over "
              "successful episodes; minimum obstacle clearance over episodes with panels; rudder saturation = share of "
              "steps at the rudder limit, mean over episodes. Success interval: Wilson 95 %. Every number below is in "
              "`summary_table.csv`, computed from the `episodes.csv` files.", ""]
    lines += ["## Policy against LOS-PID + DWA", "",
              "| Stratum | Panels | Success, policy | Success, LOS-DWA | RMS XTE policy (m) | RMS XTE LOS-DWA (m) | Mean speed policy | Mean speed LOS-DWA |",
              "|---|---|---|---|---|---|---|---|"]
    a = t[t.run == "sacs0_bl3"].set_index(["stratum", "panels"])
    b = t[t.run == "los_dwa_v2"].set_index(["stratum", "panels"])
    for idx in a.index:
        p, q = a.loc[idx], b.loc[idx]
        lines.append(f"| {idx[0]} | {idx[1]} | {p.goal}/{p.n} ({100 * p.success:.0f} %) | {q.goal}/{q.n} ({100 * q.success:.0f} %) | "
                     f"{fmt(p.rms_cte_m_iqm)} | {fmt(q.rms_cte_m_iqm)} | {fmt(p.mean_speed_mps_iqm, 3)} | {fmt(q.mean_speed_mps_iqm, 3)} |")
    for tag, label in RUNS:
        if tag in frames:
            lines += ["", f"## {label}", ""] + md_table(t[t.run == tag])
    po = path_offset(frames)
    po.to_csv(OUT / "zero_panel_path_offset.csv", index=False)
    lines += ["", "## Episodes without panels: offset from the path", "",
              "Median signed lateral offset of each episode from the straight reference path, positive to port "
              "(from `trajectories_off.npz`). Data: `zero_panel_path_offset.csv`.", "",
              "| Controller | Stratum | n | Median offset, IQM (m) | Absolute median offset, IQM (m) | Episodes held to port |",
              "|---|---|---|---|---|---|"]
    for _, r in po.iterrows():
        lines.append(f"| {r.controller} | {r.stratum} | {r.n} | {r.median_offset_m_iqm:+.2f} | "
                     f"{r.abs_median_offset_m_iqm:.2f} | {r.n_port}/{r.n} |")
    lines += ["", "## Figure", "", "`static_eval_by_panels.png` / `.pdf`: success rate (Wilson 95 %) and RMS cross-track "
              "error (IQM, bootstrap 95 %) by panel count, deployed policy against LOS-PID + DWA, basin solid and channel "
              "dashed. Data: `figure_data.csv`.", ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
