"""The reward terms, each a pure function of the state and the encounter contexts.

    r = w_pf r_pf + w_prog r_prog + w_exist r_exist + w_smooth r_smooth
      + w_obs r_obs + w_bnd r_bnd + w_dom r_dom + w_COL r_col + r_term

Every dense term lies in [-1, 0] (`r_prog` in [-1, 1]), so its weight is its largest contribution
per step.  The COLREGs terms `v_*` are severities in [0, 1] that `colregs_group` combines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

import constants as cfg_mod
import cpa_cri as cc
from colregs import context as ctxmod
from colregs import geometry as geo
from polygon_geometry import wrap180


@dataclass
class RewardState:
    """The own ship and the scene in one step, except what belongs to a single target."""

    # --- own-ship motion (ground truth; the physical terms read it) --------------------------
    u: float = 0.0                     # surge, m/s
    v: float = 0.0                     # sway, m/s
    r: float = 0.0                     # yaw rate, **rad/s**
    heading_deg: float = 0.0

    # --- perceived motion, for terms compared with a perceived latch -------------------------
    # Perceived heading, compared with the perceived heading at the start of an encounter; None uses
    # the physical one.
    perceived_heading_deg: Optional[float] = None
    perceived_u: Optional[float] = None

    # --- path errors -------------------------------------------------------------------------
    e_y: float = 0.0                   # cross-track error, m, +ve to starboard
    chi: float = 0.0                   # course error, rad
    chi_la: float = 0.0                # lookahead course error, rad
    w_local: float = cfg_mod.MAP_WIDTH  # local channel width, m
    r_path: float = 0.0                # yaw rate required to track the path, rad/s

    # --- progress ----------------------------------------------------------------------------
    ds: float = 0.0                    # along-path advance this step, m
    l_path: float = 1.0                # total path length, m

    # --- clearances (ground truth, from the map and the true geometry) -----------------------
    d_bnd: float = float("inf")        # hull to channel boundary, m
    d_clear: float = float("inf")      # hull to nearest static obstacle in swath, m
    # Deepest intrusion of a *true* target into the ship domain: 0 clear, 1 at the centre.
    dom_intrusion: float = 0.0

    # --- action ------------------------------------------------------------------------------
    d_rudder: float = 0.0              # change in normalised rudder command
    d_throttle: float = 0.0            # change in normalised throttle command

    # --- bookkeeping -------------------------------------------------------------------------
    step_index: int = 0
    open_water: bool = False
    # The emergency stop holds the vessel in this step.
    estop_active: bool = False


# --- Speed reference -------------------------------------------------------------------------
def _slowing_clears(ctx) -> bool:
    """Would slowing down let the target pass clear?  (`R2_SLOWDOWN_TEST` chooses the test.)"""
    name = "stop_clears" if cfg_mod.R2_SLOWDOWN_TEST == "stop" else "slowdown_clears"
    return bool(getattr(ctx, name, True))


def effective_speed_reference(state: RewardState, contexts, cfg) -> dict:
    """Speed reference of the path term and scale of the time cost, with the reason for each.

    Two cases in which the correct action is to slow down:

    * the own ship gives way but has no room to turn (Rule 8(e)): the reference drops to
      `U_REF_SLOW_FACTOR * U_REF`;
    * it overtakes in a channel too narrow to pass: the reference is the target's speed, and the
      time cost is suspended while it stays astern.
    """
    result = {"u_ref_eff": float(cfg.u_ref), "w_exist_scale": 1.0,
              "reason": "nominal", "rule": ""}

    # During an emergency stop only the geometry counts, not the speed.
    if getattr(state, "estop_active", False):
        return {"u_ref_eff": float(cfg.u_ref), "w_exist_scale": 1.0,
                "reason": "emergency stop latched: speed gate suspended",
                "rule": "8(e) stop"}

    for ctx in _iter(contexts):
        if not ctx.engaged:
            continue
        if ctx.cls == ctxmod.enc.OVERTAKING and not ctx.a_port:
            return {"u_ref_eff": max(float(ctx.speed_ts), float(cfg.u_min_reachable)),
                    "w_exist_scale": 0.0,
                    "reason": "hold astern, port pass does not fit",
                    "rule": "R-5"}

    for ctx in _iter(contexts):
        # Slowing down is accepted only if the target then passes clear.
        if (ctx.engaged and ctx.gives_way and not ctx.turn_admissible
                and _slowing_clears(ctx)):
            result = {"u_ref_eff": float(cfg.u_ref) * float(cfg.u_ref_slow_factor),
                      "w_exist_scale": 1.0,
                      "reason": "8(e) slowdown, alteration inadmissible",
                      "rule": "R-2"}
            break
    return result


def overspeed_gate(u: float, u_ref: float, cfg) -> float:
    """1 up to `u_ref * (1 + tol)`, then falling linearly to 0 over `u_ref * span`.

    Uses the nominal reference, so that a lowered one does not penalise cruising.
    """
    tol = float(getattr(cfg, "overspeed_tol", float("inf")))
    span = max(float(getattr(cfg, "overspeed_span", 1.0)), 1e-6)
    excess = (float(u) - float(u_ref) * (1.0 + tol)) / (float(u_ref) * span)
    return float(np.clip(1.0 - excess, 0.0, 1.0))


# --- 1.  Task and safety terms ---------------------------------------------------------------
def r_pf(state: RewardState, contexts, cfg, u_ref_eff: float = None) -> float:
    """Path following, [-1, 0].

        e  = e_y / (W_local / 2)
        chi* = omega_LA chi_LA + (1 - omega_LA) chi
        q  = w_e exp(-gamma_e e^2) + (1 - w_e) (1 + cos chi*) / 2
        g  = clip(u / U_ref, 0, 1)
        r_pf = -(1 - g q)

    Dividing by the local half-width keeps the range of the term equal in all channels.  A vessel
    at rest gets the full penalty, even on the path.
    """
    if u_ref_eff is None:
        u_ref_eff = effective_speed_reference(state, contexts, cfg)["u_ref_eff"]

    width = float(cfg.w_ref_open_water) if state.open_water else float(state.w_local)
    half = max(0.5 * width, 1e-6)
    e_tilde = float(np.clip(state.e_y / half, -1.0, 1.0))

    chi_star = cfg.omega_la * state.chi_la + (1.0 - cfg.omega_la) * state.chi
    q = (cfg.w_e * math.exp(-cfg.gamma_e * e_tilde * e_tilde)
         + (1.0 - cfg.w_e) * 0.5 * (1.0 + math.cos(chi_star)))

    # During an emergency stop the speed is not judged.
    if getattr(state, "estop_active", False):
        g_u = 1.0
    else:
        g_u = float(np.clip(max(state.u, 0.0) / max(u_ref_eff, 1e-6), 0.0, 1.0))
        g_u *= overspeed_gate(state.u, cfg.u_ref, cfg)
    return float(np.clip(-(1.0 - g_u * q), -1.0, 0.0))


def r_bnd(state: RewardState, contexts, cfg) -> float:
    """Distance to the channel boundary, [-1, 0]: `-max(0, 1 - d_b / d_safe)^2`.

    `d_b` is measured from the hull on the map.  Zero in open water.
    """
    if state.open_water:
        return 0.0
    if not np.isfinite(state.d_bnd):
        return 0.0
    excess = max(0.0, 1.0 - float(state.d_bnd) / max(float(cfg.d_safe), 1e-9))
    return float(np.clip(-(excess ** 2), -1.0, 0.0))


def r_dom(state: RewardState, contexts, cfg) -> float:
    """Intrusion of a true target into the ship domain, [-1, 0].

        r_dom = -max(0, 1 - d_TS / d_dom(beta_TS))^2

    Measured between the centres, like DCPA and the required distance `d_req`.
    """
    return float(np.clip(-(float(state.dom_intrusion) ** 2), -1.0, 0.0))


def domain_intrusion(p_os, heading_os_deg: float, true_targets, cfg) -> float:
    """Deepest intrusion into the ship domain over the true targets, in [0, 1]."""
    worst = 0.0
    for target in true_targets or ():
        dx = float(target.x) - float(p_os[0])
        dy = float(target.y) - float(p_os[1])
        d_ts = float(np.hypot(dx, dy))
        beta = cc.relative_bearing_deg(p_os, heading_os_deg, (target.x, target.y))
        d_dom = cc.domain_scale(beta, fore=cfg.dom_fore, aft=cfg.dom_aft,
                                lateral=cfg.dom_abeam)
        worst = max(worst, max(0.0, 1.0 - d_ts / max(d_dom, 1e-9)))
    return float(np.clip(worst, 0.0, 1.0))


def r_obs(state: RewardState, contexts, cfg) -> float:
    """Distance to static obstacles, [-1, 0]; zero beyond `d_cut`.

        eps = exp(-d_cut / d_oa)
        r_obs = -clip((exp(-d_clear / d_oa) - eps) / (1 - eps), 0, 1)

    `d_clear` is the smallest hull clearance within the arc that the pooled LiDAR covers, so an
    obstacle that cannot be observed is not charged.
    """
    d = float(state.d_clear)
    if not np.isfinite(d):
        return 0.0
    eps_cut = math.exp(-float(cfg.d_cut) / max(float(cfg.d_oa), 1e-9))
    raw = (math.exp(-max(d, 0.0) / max(float(cfg.d_oa), 1e-9)) - eps_cut) / (1.0 - eps_cut)
    return float(np.clip(-raw, -1.0, 0.0))


def r_prog(state: RewardState, contexts, cfg) -> float:
    """Progress along the path, [-1, 1]: `clip(N_ref (s_t - s_{t-1}) / L_path, -1, 1)`.

    The sum over an episode is `N_ref` whatever the speed, so slowing down costs no progress
    reward.  Above `U_REF` the clip applies and speeding gains nothing.
    """
    l_path = max(float(state.l_path), 1e-6)
    return float(np.clip(cfg.n_ref_prog * float(state.ds) / l_path, -1.0, 1.0))


def r_exist(state: RewardState, contexts, cfg) -> float:
    """Time cost, always -1; its weight is zero while holding astern in a narrow channel."""
    return -1.0


def r_smooth(state: RewardState, contexts, cfg) -> float:
    """Change of the action, [-1, 0].

        r_smooth = -sigma clip((d_rudder / kappa_d)^2 + w_n (d_throttle / kappa_n)^2, 0, 1)

    `sigma` is reduced during the first steps of an encounter: Rule 8(b) asks for one large
    alteration, not a series of small ones.
    """
    quadratic = ((float(state.d_rudder) / max(float(cfg.kappa_delta), 1e-9)) ** 2
                 + float(cfg.w_n) * (float(state.d_throttle) / max(float(cfg.kappa_n), 1e-9)) ** 2)
    return float(np.clip(-smoothness_scale(state, contexts, cfg) * np.clip(quadratic, 0.0, 1.0),
                         -1.0, 0.0))


def smoothness_scale(state: RewardState, contexts, cfg) -> float:
    """`sigma_t`: `sigma_enc` inside the free window after engagement, else 1."""
    for ctx in _iter(contexts):
        if not ctx.engaged or ctx.t_engage < 0:
            continue
        since = int(state.step_index) - int(ctx.t_engage)
        if 0 <= since < int(cfg.n_free):
            return float(cfg.sigma_enc)
    return 1.0


# --- 2.  COLREGs terms -----------------------------------------------------------------------
def v_port(state: RewardState, ctx, cfg) -> float:
    """Turning the wrong way while giving way, [0, 1].

        v_port = rho clip((max(0, -s_c (r - r_path)) - r_dead) / r_ref, 0, 1)

    `s_c` is the side the encounter asks for (`compliant_turn_sense`).  Subtracting the yaw rate of
    the path leaves a turn that follows a bend uncharged.  The heading held the wrong way since the
    start of the encounter is charged as well; the larger of the two counts.
    """
    if not (ctx.engaged and ctx.gives_way):
        return 0.0
    s_c = int(ctx.compliant_turn_sense)
    if s_c == 0:
        return 0.0
    wrong_way = max(0.0, -s_c * (float(state.r) - float(ctx.r_path)))
    severity = (wrong_way - float(cfg.r_dead)) / max(float(cfg.r_ref), 1e-9)
    # Heading held the wrong way since the encounter began; not charged once the target has passed.
    heading = (state.heading_deg if state.perceived_heading_deg is None
               else state.perceived_heading_deg)
    held = max(0.0, -s_c * wrap180(float(heading) - float(ctx.psi_engage)))
    held_severity = ((held - float(cfg.v_port_heading_dead_deg))
                     / max(float(cfg.dpsi_min_deg), 1e-9))
    if cfg_mod.V_PORT_HEADING_NEEDS_ADMISSIBLE and not ctx.turn_admissible:
        held_severity = 0.0
    # Weighted by the peak risk, because the wrong turn itself lowers the current one.
    weight = (max(float(ctx.rho), float(getattr(ctx, "rho_latched", ctx.rho)))
              if cfg_mod.V_PORT_LATCHED_RHO else float(ctx.rho))
    return weight * float(np.clip(max(severity, held_severity), 0.0, 1.0))


def v_bow(state: RewardState, ctx, cfg) -> float:
    """Crossing ahead of the target, [0, 1]: `rho sigma_bow(beta_CPA) clip(1 - DCPA / d_req, 0, 1)`.

    Evaluated at the predicted CPA.  In an overtaking it catches cutting in after the pass.
    """
    if not (ctx.engaged and ctx.cls in (ctxmod.enc.CROSSING, ctxmod.enc.OVERTAKING)):
        return 0.0
    closeness = float(np.clip(1.0 - float(ctx.dcpa) / max(cfg.d_req, 1e-9), 0.0, 1.0))
    return float(ctx.rho) * geo.sigma_bow(ctx.beta_cpa, cfg.beta_bow_deg) * closeness


def v_side(state: RewardState, ctx, cfg) -> float:
    """Passing on the wrong side, [0, 1].

        head-on:     the target should pass to port       clip(+y_rel_CPA / d_req, 0, 1)
        overtaking:  the target should pass to starboard  clip(-y_rel_CPA / d_req, 0, 1)

    The signs are opposite.  Crossings are covered by `v_bow`.  In an overtaking the term applies
    only where there is room to pass.
    """
    if not ctx.engaged:
        return 0.0
    if ctx.cls == ctxmod.enc.HEAD_ON:
        signed = +float(ctx.y_rel_cpa)
    elif ctx.cls == ctxmod.enc.OVERTAKING:
        if not ctx.a_port:
            return 0.0
        signed = -float(ctx.y_rel_cpa)
    else:
        return 0.0
    return float(ctx.rho) * float(np.clip(signed / max(cfg.d_req, 1e-9), 0.0, 1.0))


def v_hold(state: RewardState, ctx, cfg) -> float:
    """Not holding course and speed while being overtaken (Rule 17(a)(i)).

        v_hold = rho clip(((r - r_path) / r_hold)^2 + ((u - u_start) / du_hold)^2, 0, 1)

    With `V_HOLD_GROWS` the speed part keeps growing up to `V_HOLD_CAP`.  The term is off when a
    collision is imminent, because Rule 17(b) then requires action.
    """
    if not (ctx.engaged and ctx.cls == ctxmod.enc.BEING_OVERTAKEN):
        return 0.0
    if ctx.in_extremis:
        return 0.0
    yaw = (float(state.r) - float(ctx.r_path)) / max(float(cfg.r_hold), 1e-9)
    perceived_u = state.u if state.perceived_u is None else state.perceived_u
    du = float(perceived_u) - float(ctx.u_engage)
    surge = du / max(float(cfg.du_hold), 1e-9)
    value = float(np.clip(yaw * yaw + surge * surge, 0.0, 1.0))
    if cfg_mod.V_HOLD_GROWS:
        excess = (abs(du) - float(cfg.du_hold)) / max(float(cfg.v_hold_excess_span), 1e-9)
        value += float(np.clip(excess, 0.0, float(cfg.v_hold_cap) - 1.0))
    return float(ctx.rho) * value


def v_r8(state: RewardState, ctx, cfg) -> float:
    """Late or insufficient action (Rule 8), [0, 1].

        A_req   = clip(Dy_req / d_req, 0, 1)                 action still needed
        A_t     = dpsi_correct / dpsi_min + du / du_min      action taken
        urgency = clip(1 - TCPA / T_act, 0, 1)
        v_r8    = urgency clip(A_req - A_t, 0, 1)

    A target that already passes at the required distance asks for no action.  Only a turn to the
    correct side counts, and only where there is room for it; otherwise slowing down does.
    """
    return r8_parts(state, ctx, cfg)["value"]


def r8_parts(state: RewardState, ctx, cfg) -> dict:
    """`v_r8` with its intermediate values, for the panel."""
    parts = {"a_req": float(ctx.a_req), "dpsi_c": 0.0, "du_red": 0.0,
             "a_t": 0.0, "urgency": 0.0, "value": 0.0}
    if not (ctx.engaged and ctx.gives_way):
        return parts
    s_c = int(ctx.compliant_turn_sense)
    if s_c == 0:
        return parts

    # The values at the start of the encounter were perceived, so the change is measured on perceived
    # values too.
    perceived_heading = (state.heading_deg if state.perceived_heading_deg is None
                         else state.perceived_heading_deg)
    perceived_u = state.u if state.perceived_u is None else state.perceived_u
    dpsi = wrap180(float(perceived_heading) - float(ctx.psi_engage))
    parts["dpsi_c"] = max(0.0, s_c * dpsi)
    parts["du_red"] = max(0.0, float(ctx.u_engage) - float(perceived_u))

    a_t = parts["du_red"] / max(float(cfg.du_min), 1e-9)
    # Where slowing down cannot clear the target, the turn counts even without enough room.
    if ctx.turn_admissible or not _slowing_clears(ctx):
        a_t += parts["dpsi_c"] / max(float(cfg.dpsi_min_deg), 1e-9)
    parts["a_t"] = a_t

    parts["urgency"] = float(np.clip(
        1.0 - float(ctx.tcpa) / max(float(cfg.t_act), 1e-9), 0.0, 1.0))
    parts["value"] = parts["urgency"] * float(np.clip(parts["a_req"] - a_t, 0.0, 1.0))
    return parts


def explain_colregs(state: RewardState, ctx, cfg) -> Dict[str, str]:
    """In words, why each COLREGs term has its value (for the panel)."""
    cls = ctx.cls
    if not ctx.engaged:
        common = f"not engaged ({ctx.state})"
        return {name: common for name in COLREGS_TERMS}

    sense = {1: "STBD", -1: "PORT", 0: "none"}[int(ctx.compliant_turn_sense)]
    out = {}

    if cls not in GIVE_WAY:
        out["port"] = f"n/a for {cls}"
    elif ctx.compliant_turn_sense == 0:
        out["port"] = "no compliant sense"
    else:
        excess = -ctx.compliant_turn_sense * (float(state.r) - float(ctx.r_path))
        if excess <= cfg.r_dead:
            out["port"] = f"turning {sense} or holding, compliant"
        else:
            out["port"] = f"turning against {sense} at {excess:+.3f} rad/s"

    if cls not in (ctxmod.enc.CROSSING, ctxmod.enc.OVERTAKING):
        out["bow"] = f"n/a for {cls}"
    elif ctx.dcpa >= cfg.d_req:
        out["bow"] = f"DCPA {ctx.dcpa / max(cfg.d_req, 1e-9):.2f} dreq, clear"
    else:
        out["bow"] = (f"beta_CPA {ctx.beta_cpa:.0f}, "
                      f"DCPA {ctx.dcpa / max(cfg.d_req, 1e-9):.2f} dreq")

    if cls == ctxmod.enc.HEAD_ON:
        side = "STBD" if ctx.y_rel_cpa > 0 else "PORT"
        out["side"] = f"TS to {side} at CPA, needs PORT"
    elif cls == ctxmod.enc.OVERTAKING:
        if not ctx.a_port:
            out["side"] = "port pass inadmissible, hold astern (R-5)"
        else:
            side = "STBD" if ctx.y_rel_cpa > 0 else "PORT"
            out["side"] = f"TS to {side} at CPA, needs STBD"
    else:
        out["side"] = f"n/a for {cls}"

    if cls != ctxmod.enc.BEING_OVERTAKEN:
        out["hold"] = f"wrong class ({cls})"
    elif ctx.in_extremis:
        out["hold"] = "in extremis, 17(b) release"
    else:
        out["hold"] = f"holding from psi {ctx.psi_engage:.0f} u {ctx.u_engage:.2f}"

    if cls not in GIVE_WAY:
        out["r8"] = f"n/a for {cls}"
    else:
        parts = r8_parts(state, ctx, cfg)
        if parts["a_req"] <= 1e-6:
            out["r8"] = "A_req 0: 9(a) compliance satisfies 14"
        elif not ctx.turn_admissible:
            out["r8"] = f"8(e) only: no {sense} room, A_t {parts['a_t']:.2f}"
        elif parts["a_t"] >= parts["a_req"]:
            out["r8"] = f"A_t {parts['a_t']:.2f} >= A_req {parts['a_req']:.2f}, discharged"
        else:
            out["r8"] = (f"A_t {parts['a_t']:.2f} < A_req {parts['a_req']:.2f}, "
                         f"urgency {parts['urgency']:.2f}")
    return out


GIVE_WAY = ctxmod.GIVE_WAY_CLASSES

COLREGS_TERMS = {
    "port": v_port,
    "bow": v_bow,
    "side": v_side,
    "hold": v_hold,
    "r8": v_r8,
}


def colregs_group(state: RewardState, contexts, cfg) -> dict:
    """The COLREGs terms combined.

        v_col = clip(0.55 v_port + 0.55 v_bow + 0.40 v_side + 0.45 v_hold + 0.50 v_r8, 0, 1)
        r_col = -v_col

    The clip keeps the group below the safety terms.  With several targets the worst one counts.
    """
    sub_w = {"port": cfg.w_port, "bow": cfg.w_bow, "side": cfg.w_side,
             "hold": cfg.w_hold, "r8": cfg.w_r8}
    best = {"v_col": 0.0, "parts": {k: 0.0 for k in COLREGS_TERMS},
            "pre_clip": 0.0, "track_id": None}

    if not cfg.colregs_terms_enabled:
        return best

    for ctx in _iter(contexts):
        parts = {}
        for name, fn in COLREGS_TERMS.items():
            parts[name] = fn(state, ctx, cfg) if name in cfg.colregs_term_mask else 0.0
        pre_clip = sum(sub_w[name] * value for name, value in parts.items())
        v_col = float(np.clip(pre_clip, 0.0, 1.0))
        if v_col >= best["v_col"]:
            best = {"v_col": v_col, "parts": parts, "pre_clip": float(pre_clip),
                    "track_id": ctx.track_id}
    return best


def r_col(state: RewardState, contexts, cfg) -> float:
    """The COLREGs group as a penalty in `[-1, 0]`."""
    return -colregs_group(state, contexts, cfg)["v_col"]


# --- Helpers ---------------------------------------------------------------------------------
DENSE_TERMS = {
    "pf": r_pf,
    "prog": r_prog,
    "exist": r_exist,
    "smooth": r_smooth,
    "obs": r_obs,
    "bnd": r_bnd,
    "dom": r_dom,
    "col": r_col,
}

# Range of each term
TERM_RANGE = {name: (-1.0, 0.0) for name in DENSE_TERMS}
TERM_RANGE["prog"] = (-1.0, 1.0)


def _iter(contexts):
    """Iterate contexts whether they arrive as a dict, a sequence or one object."""
    if contexts is None:
        return ()
    if isinstance(contexts, dict):
        return tuple(contexts.values())
    if hasattr(contexts, "track_id"):
        return (contexts,)
    return tuple(contexts)


def _bearing_from_ctx(ctx) -> float:
    """Perceived bearing, used for the radius of the ship domain."""
    return float(ctx.alpha)


