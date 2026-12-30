"""Draft schematic diagrams for Paper 3, written as SVG for finishing in Figma (2026-12-04).

Fig. 2  The engagement state machine (`src/colregs/context.py`, `_advance_state`), with the
        thresholds of `src/constants.py` (T_ENGAGE, KAPPA_ENG, KAPPA_REL, N_CLEAR_STEPS) and the
        required separation d_req = 2 x DOMAIN_LATERAL (`colregs/geometry.d_req`).
Fig. 3  The perception pipeline from the scan to the six observation branches (70 values),
        following the revision brief: map gate, then (i) feasibility pooling of all gated
        returns -> lidar branch, and (ii) segmentation -> ego-motion compensation ->
        association -> Kalman filter -> free-space static/moving test -> moving track -> target
        branch and the encounter module; with the boundary, ego and path branches.
Fig. L  The vessel-computer link of the field trials (README_P3_BRIDGE.md, FIELD_SCRIPTS_GUIDE.md):
        the July UDP link and handshake, the command format, the bridge and its shadow safety
        worker; the ROS 2 relay drawn dashed as the lab-tested alternative.

Drawn in points (1 SVG unit = 1 pt; 511 pt = 7.1 in, the full text width of the matplotlib
figures) with the matplotlib figures' font, so the drafts import into Figma at print size.
The numbers in Fig. 2 are read from the code when the script runs.

    python tools/paper_diagrams_draft.py [--out results/paper_figures_draft]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

import constants as cfg
from colregs import geometry as geo

# CONFIG: the usual choices.  An option in the command replaces them for that run only.
# output folder
OUT_DIR = ROOT / "results" / "paper_figures_draft"

FONT = "DejaVu Sans, Arial, Helvetica, sans-serif"
INK, MUTED, LINE = "#24292f", "#57606a", "#8c959f"
FILL = {"in": "#f6f8fa", "proc": "#ddf4ff", "branch": "#dafbe1", "state": "#ffffff",
        "out": "#fff8c5", "alt": "#ffffff", "warn": "#ffebe9"}


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def box(self, x, y, w, h, text, kind="proc", size=6.5, bold=False, dashed=False, r=3):
        dash = ' stroke-dasharray="3,2"' if dashed else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{FILL[kind]}" '
                          f'stroke="{INK}" stroke-width="0.6"{dash}/>')
        lines = text.split("\n")
        y0 = y + h / 2 - (len(lines) - 1) * size * 0.6
        for i, ln in enumerate(lines):
            self.text(x + w / 2, y0 + i * size * 1.2, ln, size=size, bold=bold and i == 0)

    def text(self, x, y, s, size=6.5, anchor="middle", color=INK, bold=False, italic=False):
        style = (' font-weight="bold"' if bold else "") + (' font-style="italic"' if italic else "")
        self.parts.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{anchor}" dominant-baseline="middle"{style}>{escape(s)}</text>')

    def path(self, d, arrow=True, dashed=False, color=INK, width=0.7):
        dash = ' stroke-dasharray="3,2"' if dashed else ""
        end = ' marker-end="url(#a)"' if arrow else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash}{end}/>')

    def badge(self, x, y, n):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#ffffff" stroke="{INK}" stroke-width="0.6"/>')
        self.text(x, y + 0.3, str(n), size=6, bold=True)

    def save(self, path):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}pt" height="{self.h}pt" '
                f'viewBox="0 0 {self.w} {self.h}">\n<defs><marker id="a" viewBox="0 0 10 10" refX="9" '
                f'refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker></defs>\n'
                f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n')
        path.write_text(head + "\n".join(self.parts) + "\n</svg>\n", encoding="utf-8")
        print(f"-> {path}", flush=True)


def fig2(out):
    d_req = geo.d_req()
    t_eng, k_eng, k_rel = cfg.T_ENGAGE, cfg.KAPPA_ENG, cfg.KAPPA_REL
    t_clear = cfg.N_CLEAR_STEPS * cfg.UPDATE_RATE
    s = Svg(511, 205)
    W, H, y = 96, 34, 38
    xs = {"IDLE": 30, "ENGAGED": 208, "CLEARING": 386}
    for name, x in xs.items():
        s.box(x, y, W, H, name.capitalize(), kind="state", size=8, bold=True, r=17)
    ix, ex, cx = xs["IDLE"], xs["ENGAGED"], xs["CLEARING"]
    s.path(f"M{ix + W},{y + 11} L{ex - 2},{y + 11}")
    s.badge((ix + W + ex) / 2, y + 4, 1)
    s.path(f"M{ex + W},{y + 11} L{cx - 2},{y + 11}")
    s.badge((ex + W + cx) / 2, y + 4, 2)
    s.path(f"M{cx},{y + 25} L{ex + W + 2},{y + 25}")
    s.badge((ex + W + cx) / 2, y + 32, 3)
    s.path(f"M{cx + W / 2},{y + H} C{cx + W / 2},{y + H + 34} {ix + W / 2},{y + H + 34} {ix + W / 2},{y + H + 2}")
    s.badge(256, y + H + 26, 4)
    s.path(f"M{ex + 36},{y} C{ex + 30},{y - 26} {ex + 66},{y - 26} {ex + 60},{y - 2}")
    s.badge(ex + 48, y - 25, 5)
    rows = [
        (1, f"Engage: class ≠ none, 0 < TCPA ≤ T_eng = {t_eng:g} s and DCPA < κ_eng d_req = "
            f"{k_eng:g} × {d_req:g} m. Latched: class and crossing side, compliant turn sense σ,",
         "and the own ship's heading ψ_e, surge u_e and time t_e at engagement."),
        (2, f"Range opening (TCPA < 0) or DCPA > κ_rel d_req = {k_rel:g} × {d_req:g} m.", ""),
        (3, f"Risk returns (TCPA ≥ 0 and DCPA ≤ κ_rel d_req): the latch is restored, not decided again.", ""),
        (4, f"Passed clear, TCPA < 0 and range > d_req, for {t_clear:g} s without a break: the latch is released.", ""),
        (5, "Engaged or clearing: class, side and σ stay as latched (no re-classification).", ""),
    ]
    yy = 128
    for n, a, b in rows:
        s.badge(14, yy, n)
        s.text(24, yy, a, size=6.3, anchor="start")
        if b:
            yy += 9
            s.text(24, yy, b, size=6.3, anchor="start")
        yy += 13
    s.save(out / "fig2_engagement_state_machine.svg")


def fig3(out):
    s = Svg(511, 318)
    h = 24
    # inputs
    s.box(4, 10, 78, h, "LiDAR scan", "in")
    s.box(4, 100, 78, h, "Map\n(navigable polygon)", "in", size=6)
    s.box(4, 145, 78, h, "Estimated pose\nx, y, ψ", "in", size=6)
    s.box(4, 190, 78, h, "Measured ego\nmotion u, v, r", "in", size=6)
    s.box(4, 235, 78, h, "Reference path", "in")
    # row A: gate and pooling
    s.box(98, 10, 58, h, "Map gate")
    s.box(172, 10, 228, h, "Feasibility pooling of all gated returns (static panels and the target hull)")
    # row B: tracking chain
    chain = [(98, 58, "Segmentation"), (166, 62, "Ego-motion\ncompensation"), (238, 54, "Association"),
             (302, 46, "Kalman\nfilter"), (358, 52, "Free-space\nstatic/moving")]
    for x, w, t in chain:
        s.box(x, 55, w, h, t, size=6)
    for (x0, w0, _), (x1, _, _) in zip(chain, chain[1:]):
        s.path(f"M{x0 + w0},{55 + h / 2} L{x1 - 1},{55 + h / 2}")
    # row C: encounter module and reward
    s.box(238, 100, 162, h, "Encounter module: class, CPA/TCPA,\nengagement (Fig. 2), turn sense σ", size=6)
    s.box(98, 100, 92, h, "Reward (training only):\nperceived state, ground truth", "alt", size=5.4, dashed=True)
    # rows D-F
    s.box(98, 145, 162, h, "Boundary ray-cast from the map at the pose", size=6)
    s.box(98, 235, 162, h, "Path errors e_y, χ̃, χ̃_LA", size=6)
    # branches
    bx, bw = 420, 64
    branches = [(10, "lidar · 27"), (55, "target · 16"), (100, "context · 14"),
                (145, "boundary · 7"), (190, "ego · 3"), (235, "path · 3")]
    for yb, t in branches:
        s.box(bx, yb, bw, h, t, "branch", size=6.8, bold=True)
    m = h / 2
    s.path(f"M82,{10 + m} L97,{10 + m}")
    s.path(f"M156,{10 + m} L171,{10 + m}")
    s.path(f"M400,{10 + m} L{bx - 1},{10 + m}")
    s.path(f"M127,{10 + h} L127,54")
    s.path(f"M410,{55 + m} L{bx - 1},{55 + m}")
    s.text(388, 55 + h + 10, "moving track", size=5.2, anchor="start", color=MUTED, italic=True)
    s.path(f"M384,{55 + h} L384,99")
    s.path(f"M400,{100 + m} L{bx - 1},{100 + m}")
    s.text(410, 100 + h + 6, "+ previous action", size=5.2, anchor="end", color=MUTED, italic=True)
    s.path(f"M238,{100 + m} L191,{100 + m}")
    s.path(f"M260,{145 + m} L{bx - 1},{145 + m}")
    s.path(f"M82,{190 + m} L{bx - 1},{190 + m}")
    s.path(f"M212,{55 + h + 14} L212,{55 + h + 1}")
    s.text(212, 55 + h + 19, "u, v, r", size=5.2, color=MUTED, italic=True)
    s.path(f"M260,{235 + m} L{bx - 1},{235 + m}")
    s.path(f"M82,{235 + m} L97,{235 + m}")
    # pose and map feeds
    s.path(f"M82,{145 + m} L97,{145 + m}")
    s.path(f"M90,{145 + m} L90,{235 + 6} L97,{235 + 6}")
    s.path(f"M86,{145 + m} L86,{10 + 18} L97,{10 + 18}")
    s.path(f"M82,{100 + m} L92,{100 + m} L92,{145 + 6} L97,{145 + 6}")
    s.path(f"M92,{100 + m} L92,{10 + 6} L97,{10 + 6}", arrow=True)
    # observation, policy, commands
    s.path(f"M{bx + bw + 6},{10} L{bx + bw + 14},{10} L{bx + bw + 14},{235 + h} L{bx + bw + 6},{235 + h}", arrow=False)
    s.path(f"M{bx + bw + 14},{(10 + 235 + h) / 2} L{bx + bw + 20},{(10 + 235 + h) / 2} L{bx + bw + 20},282 L401,282")
    s.box(296, 272, 104, 22, "Observation, 70 values", "out", size=6.5, bold=True)
    s.box(186, 272, 92, 22, "Policy (SAC actor)", "out", size=6.5)
    s.box(52, 272, 116, 22, "Rudder and propeller rpm", "out", size=6.5)
    s.path("M296,283 L279,283")
    s.path("M186,283 L169,283")
    s.text(4, 308, "Inputs (grey), processing (blue), observation branches with their sizes (green). "
                   "The reward is used in training only.", size=5.6, anchor="start", color=MUTED)
    s.save(out / "fig3_perception_pipeline.svg")


def fig_link(out):
    s = Svg(511, 250)
    # vessel side
    s.parts.append(f'<rect x="4" y="6" width="166" height="214" rx="4" fill="none" stroke="{INK}" stroke-width="0.8"/>')
    s.text(87, 16, "Vessel (on-board computer, ROS 2)", size=6.8, bold=True)
    s.box(12, 28, 46, 22, "LiDAR", "in", size=6)
    s.box(64, 28, 46, 22, "SLAM pose", "in", size=6)
    s.box(116, 28, 46, 22, "IMU", "in", size=6)
    s.box(12, 80, 150, 36, "Vessel node (amsl_skipper):\nUDP out: pose and LiDAR lines, 2 Hz\nUDP in: $CMD", "proc", size=6)
    s.box(12, 140, 70, 22, "Rudder servo", "in", size=6)
    s.box(92, 140, 70, 22, "Propeller", "in", size=6)
    s.box(12, 184, 150, 26, "Radio-control override\n(safety operator)", "warn", size=6)
    s.path("M35,50 L35,79")
    s.path("M87,50 L87,79")
    s.path("M139,50 L139,79", dashed=True)
    s.text(143, 66, "not sent", size=5, anchor="start", color=MUTED, italic=True)
    s.path("M47,116 L47,139")
    s.path("M127,116 L127,139")
    s.path("M87,184 L87,163")
    # link
    s.text(260, 58, "Wi-Fi, UDP", size=6.6, bold=True)
    s.text(260, 68, "vessel port 5050 \u2194 shore port 5000", size=5.8)
    s.text(260, 81, "pose [ts]A,B,C and LiDAR scan lines", size=5.6)
    s.path("M163,88 L349,88")
    s.path("M349,106 L163,106")
    s.text(260, 114, "$CMD,<rudder>,<S2>", size=5.6)
    s.text(260, 123, "rudder sign \u22121; S2 = rpm/24 \u00d7 100", size=5.4, color=MUTED)
    s.text(260, 136, "handshake START \u2192 hey", size=5.4, color=MUTED)
    s.text(260, 145, "operator stop: S2 = \u2212100", size=5.4, color=MUTED)
    # relay alternative
    s.box(208, 164, 104, 46, "ROS 2 relay (lab-tested\n1 and 3 Dec 2026): topics\nas log lines, IMU included;\n$CMD forwarded",
          "alt", size=5.4, dashed=True)
    s.path("M170,130 L216,130 L216,163", dashed=True)
    s.path("M312,187 L349,187", dashed=True)
    # shore side
    s.parts.append(f'<rect x="350" y="6" width="157" height="214" rx="4" fill="none" stroke="{INK}" stroke-width="0.8"/>')
    s.text(428, 16, "Shore computer (Ubuntu laptop)", size=6.8, bold=True)
    s.box(358, 28, 136, 22, "Decoder (pose layout nov2026)", size=6)
    s.box(358, 58, 136, 22, "Observation, 70 values (Fig. 3)", size=6)
    s.box(358, 88, 136, 22, "Deployed policy (SAC, seed 0)", "out", size=6)
    s.box(358, 118, 136, 22, "$CMD every 0.5 s", size=6)
    s.box(358, 150, 136, 26, "Safety layer E1, shadow mode:\nlogged, never sent", "alt", size=6, dashed=True)
    s.box(358, 186, 136, 26, "Per-run logs: telemetry, decisions,\nshadow decisions, summary", "in", size=5.8)
    for y0 in (50, 80, 110):
        s.path(f"M426,{y0} L426,{y0 + 7}")
    s.path("M494,69 L500,69 L500,163 L495,163")
    s.text(4, 236, "Solid: the link of the trial plan (as in July 2026). Dashed: outside the command path "
                   "(shadow layer, IMU) or an alternative under test (relay).", size=5.6, anchor="start", color=MUTED)
    s.save(out / "fig_link_vessel_computer.svg")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig2(args.out)
    fig3(args.out)
    fig_link(args.out)


if __name__ == "__main__":
    main()
