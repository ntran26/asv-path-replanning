"""`EncounterContext`: everything known about one target in one step.

The observation, the reward and the metrics all read this object, so they cannot disagree about
the encounter.  Its fields come from three sources:

* rules (class, DCPA, TCPA, risk, engagement): perceived values, so the agent is never penalised
  for a role that it was not shown;
* consequences (true range and DCPA): the simulated truth, because a collision is one whether or
  not the target was seen;
* room to turn: the map.

The true values are used by the reward during training and by the metrics, never by the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

import constants as cfg
import cpa_cri as cc
import encounter as enc
from colregs import geometry as geo

# Engagement states
IDLE = "idle"
ENGAGED = "engaged"
CLEARING = "clearing"

# The three classes that carry a give-way obligation.  `being_overtaken` is
# stand-on; `none` is nothing.
GIVE_WAY_CLASSES = (enc.HEAD_ON, enc.CROSSING, enc.OVERTAKING)

# Turn that each class asks for: +1 starboard, -1 port, 0 none.
_TURN_SENSE = {
    enc.HEAD_ON: +1,          # alter to starboard, subject to width
    enc.CROSSING: +1,                    # from starboard; -1 from port: pass astern of the target
    enc.OVERTAKING: -1,       # pass to PORT of the target, then regain starboard
    enc.BEING_OVERTAKEN: 0,   # hold course and speed
    enc.NONE: 0,
}


def compliant_turn_sense(encounter_class: str, crossing_side: str = enc.SIDE_NONE) -> int:
    """+1 starboard, -1 port, 0 no alteration required.

    In a crossing the own ship passes astern of the target, so the turn is towards the side the
    target comes from.
    """
    if encounter_class == enc.CROSSING and crossing_side == enc.SIDE_PORT:
        return -1
    return int(_TURN_SENSE.get(encounter_class, 0))


@dataclass
class EncounterContext:
    """Everything the reward, the observation and the metrics need about one target."""

    track_id: int

    # --- perceived: feeds the observation AND the COLREGs gating -----------------------------
    cls: str = enc.NONE
    alpha: float = 0.0                 # relative bearing OS->TS, deg
    ct: float = 0.0                    # heading intersection angle, deg
    dcpa: float = float("inf")
    tcpa: float = 0.0
    cri: float = 0.0
    y_rel_cpa: float = 0.0             # +ve = TS to starboard at the CPA
    beta_cpa: float = 0.0              # bearing of OS from TS at the CPA, deg
    rng: float = float("inf")          # present range, perceived
    speed_ts: float = 0.0
    # Perceived, measured to the edge of the ship domain
    d_domain: float = float("inf")     # range from the domain boundary to the TS
    dcpa_domain: float = float("inf")  # DCPA less the domain radius at the bearing
    v_rel: float = 0.0                 # relative speed magnitude, m/s
    # Range, bearing and heading angle from the fitted hull, for the stop test at close range;
    # None means that the track's values are used.
    stop_rng: Optional[float] = None
    stop_alpha: Optional[float] = None
    stop_ct: Optional[float] = None
    # Own surge speed when the context was built: the braking path starts from it.
    u_own: float = 0.0

    # --- latched on engagement ---------------------------------------------------------------
    state: str = IDLE
    psi_engage: float = 0.0            # OS heading when the encounter engaged, deg
    u_engage: float = 0.0              # OS surge when it engaged, m/s
    t_engage: int = -1                 # step index at engagement
    compliant_turn_sense: int = 0

    # --- admissibility: from the map, ground truth -------------------------------------------
    a_stbd: bool = True
    a_port: bool = True
    r_stbd: float = float("inf")
    r_port: float = float("inf")
    d_bnd_stbd: float = float("inf")
    d_bnd_port: float = float("inf")
    dy_req: float = 0.0
    a_req: float = 0.0
    admissibility_known: bool = False

    # --- path reference ----------------------------------------------------------------------
    # Yaw rate that the path asks for
    r_path: float = 0.0                # yaw rate required to track the path, rad/s

    # --- ground truth: safety terms and metrics only -----------------------------------------
    d_ts_true: float = float("inf")
    dcpa_true: float = float("inf")
    cls_true: str = enc.NONE
    crossing_side: str = enc.SIDE_NONE

    # --- gates -------------------------------------------------------------------------------
    rho: float = 0.0                   # proximity gate, [0, 1]
    rho_latched: float = 0.0             # largest rho since the start of the encounter
    engaged: bool = False
    in_extremis: bool = False

    @property
    def turn_admissible(self) -> bool:
        """Is there room for the turn that this class asks for?"""
        if self.compliant_turn_sense > 0:
            return bool(self.a_stbd)
        if self.compliant_turn_sense < 0:
            return bool(self.a_port)
        return True

    @property
    def misclassified(self) -> bool:
        """True when the perceived class differs from the true one."""
        return self.cls != self.cls_true

    @property
    def gives_way(self) -> bool:
        return self.cls in GIVE_WAY_CLASSES

    @property
    def dcpa_if_stopped(self) -> float:
        """Perceived DCPA if the own ship made an emergency stop now, along its braking path."""
        import stopping
        use_fit = self.stop_rng is not None
        return stopping.dcpa_over_stop(
            self.stop_rng if use_fit else self.rng,
            self.stop_alpha if use_fit else self.alpha,
            self.stop_ct if use_fit else self.ct,
            self.speed_ts, self.u_own)

    @property
    def dcpa_if_slowed(self) -> float:
        """Perceived DCPA if the policy itself slowed down now, coasting without reverse."""
        import stopping
        return stopping.dcpa_over_stop(self.rng, self.alpha, self.ct,
                                       self.speed_ts, self.u_own, mode="coast")

    @property
    def slowdown_clears(self) -> bool:
        """Would the policy's own slowdown let the target pass clear?"""
        return self.dcpa_if_slowed >= cfg.ESTOP_CLEAR_DCPA_M

    @property
    def stop_clears(self) -> bool:
        """Would an emergency stop let the target pass clear?"""
        return self.dcpa_if_stopped >= cfg.ESTOP_CLEAR_DCPA_M


class ContextManager:
    """Builds the context of every track and keeps what must be remembered between steps:

    * the class of each track, with hysteresis (`encounter.EncounterClassifier`);
    * the engagement state, and the class, side, heading and speed at its start;
    * whether there is room to turn, with a +/-0.15 m band against chatter.
    """

    def __init__(self, *, hold_steps: int = cfg.ENCOUNTER_HOLD_STEPS,
                 t_engage: float = cfg.T_ENGAGE,
                 kappa_eng: float = cfg.KAPPA_ENG,
                 kappa_rel: float = cfg.KAPPA_REL,
                 n_clear: int = cfg.N_CLEAR_STEPS,
                 n_switch: int = cfg.N_SWITCH_STEPS,
                 t_extremis: float = cfg.T_EXTREMIS,
                 admissibility_band: float = 0.15) -> None:
        self.classifier = enc.EncounterClassifier(hold_steps=hold_steps)
        self.t_engage = float(t_engage)
        self.kappa_eng = float(kappa_eng)
        self.kappa_rel = float(kappa_rel)
        self.n_clear = int(n_clear)
        self.n_switch = int(n_switch)
        self.t_extremis = float(t_extremis)
        self.band = float(admissibility_band)
        self.reset()

    def reset(self) -> None:
        self.classifier.reset()
        self.step_index = 0
        self._latch: Dict[int, dict] = {}
        self._held_adm: Dict[int, Dict[str, bool]] = {}
        self.contexts: Dict[int, EncounterContext] = {}

    def forget(self, track_id: int) -> None:
        self.classifier.forget(track_id)
        self._latch.pop(track_id, None)
        self._held_adm.pop(track_id, None)

    def update(self, *, tracks: Sequence, p_os, v_os, heading_os_deg: float,
               u_os: float = 0.0, r_path: float = 0.0,
               path=None, boundary_polygon=None,
               s_along: Optional[float] = None, cross_track: float = 0.0,
               true_targets: Sequence = (), open_water: bool = False,
               advance_clock: bool = True, static_points=None) -> Dict[int, EncounterContext]:
        """Build this step's contexts; returns `{track_id: EncounterContext}`.

        `path`, `boundary_polygon` and `s_along` are needed to judge the room to turn.  Without
        them both turns count as possible and `admissibility_known` is False.
        """
        if advance_clock:
            self.step_index += 1
        self.static_points = static_points       # fix 1 (`ADMISSIBILITY_STATIC`)

        speed_os = float(np.linalg.norm(np.asarray(v_os, dtype=np.float64)))
        d_required = geo.d_req()

        live = {t.id for t in tracks}
        for track_id in [track_id for track_id in list(self._latch) + list(self._held_adm)
                         if track_id not in live]:
            self.forget(track_id)

        # Classify against the course of the path, so that the own ship's turn cannot change the class.
        heading_cls = self._path_heading(path, s_along, heading_os_deg)

        contexts: Dict[int, EncounterContext] = {}
        for track in tracks:
            ctx = self._build(track, p_os, v_os, heading_os_deg, speed_os,
                              u_os, r_path, true_targets, d_required,
                              heading_cls_deg=heading_cls)
            self._attach_admissibility(ctx, path, boundary_polygon, s_along,
                                       cross_track, u_os, open_water, d_required)
            self._advance_state(ctx, heading_os_deg, u_os, d_required)
            self._attach_gates(ctx, d_required)
            contexts[track.id] = ctx

        self.contexts = contexts
        return contexts

    def attach_truth(self, *, tracks: Sequence, p_os, v_os,
                     heading_os_deg: float, true_targets: Sequence,
                     path=None, s_along: Optional[float] = None) -> None:
        """Add the true geometry when perception and physical state differ.

        Call after `update(..., true_targets=())`.  Tracks are paired by perceived position; the
        `*_true` fields use the physical states.  The perceived fields do not change.
        """
        speed_os = float(np.linalg.norm(np.asarray(v_os, dtype=np.float64)))
        heading_cls = self._path_heading(path, s_along, heading_os_deg)
        for track in tracks:
            ctx = self.contexts.get(track.id)
            if ctx is None:
                continue
            ctx.d_ts_true = ctx.dcpa_true = float("inf")
            ctx.cls_true = enc.NONE
            self._attach_truth(ctx, track.position, p_os, v_os, heading_cls,
                               speed_os, true_targets)

    @staticmethod
    def _path_heading(path, s_along, heading_os_deg: float) -> float:
        """Course of the path at the own ship [deg]; the own heading where there is no path."""
        if path is None or s_along is None:
            return float(heading_os_deg)
        idx = int(np.clip(np.searchsorted(path.s, float(s_along)), 0, len(path.points) - 1))
        tangent = path.tangent(idx)
        return float(np.degrees(np.arctan2(float(tangent[0]), float(tangent[1]))) % 360.0)

    def _build(self, track, p_os, v_os, heading_os_deg, speed_os, u_os,
               r_path, true_targets, d_required,
               heading_cls_deg: Optional[float] = None) -> EncounterContext:
        p_ts = track.position
        v_ts = track.velocity
        heading_ts = track.course_deg
        # Class and side use the course of the path, the CPA the actual heading and velocity.
        heading_cls = float(heading_os_deg if heading_cls_deg is None else heading_cls_deg)

        cls = self.classifier.update(track.id, p_os, heading_cls, speed_os,
                                     p_ts, heading_ts, track.speed)
        products = geo.cpa_products(p_os, v_os, heading_os_deg,
                                    p_ts, v_ts, heading_ts)

        ctx = EncounterContext(
            track_id=track.id,
            cls=cls,
            alpha=products["alpha"],
            ct=products["ct"],
            dcpa=products["dcpa"],
            tcpa=products["tcpa"],
            cri=cc.cri(p_os, v_os, heading_os_deg, p_ts, v_ts, heading_ts),
            y_rel_cpa=products["y_rel_cpa"],
            beta_cpa=products["beta_cpa"],
            rng=products["range"],
            speed_ts=float(track.speed),
            u_own=float(u_os),
            r_path=float(r_path),
            crossing_side=enc.crossing_side(p_os, heading_cls, p_ts, heading_ts),
            d_domain=cc.distance_to_domain(p_os, heading_os_deg, p_ts),
            dcpa_domain=max(0.0, products["dcpa"]
                            - cc.domain_scale(products["alpha"])),
            v_rel=float(np.linalg.norm(np.asarray(v_ts, dtype=np.float64)
                                       - np.asarray(v_os, dtype=np.float64))),
        )
        self._attach_stop_view(ctx, track, p_os, heading_os_deg)
        self._attach_truth(ctx, p_ts, p_os, v_os, heading_cls, speed_os,
                           true_targets)
        return ctx

    @staticmethod
    def _attach_stop_view(ctx, track, p_os, heading_os_deg: float) -> None:
        """Add the geometry from the fitted hull, which only the stop test reads."""
        centre = getattr(track, "last_fit_centre", None)
        if not cfg.STOP_TEST_USES_HULL_FIT or centre is None:
            return
        rng = float(np.linalg.norm(np.asarray(centre, dtype=np.float64)
                                   - np.asarray(p_os, dtype=np.float64)))
        if rng > float(cfg.STOP_TEST_FIT_RANGE_M):
            return
        ctx.stop_rng = rng
        ctx.stop_alpha = cc.relative_bearing_deg(p_os, heading_os_deg, centre)
        fit_heading = getattr(track, "last_fit_heading_deg", None)
        ctx.stop_ct = (cc.heading_intersection_deg(heading_os_deg, fit_heading)
                       if fit_heading is not None else ctx.ct)

    def _attach_truth(self, ctx, p_ts, p_os, v_os, heading_os_deg, speed_os,
                      true_targets) -> None:
        """Pair the track with the nearest true target.

        Paired by distance, so that a panel mistaken for a vessel is not matched to a real target.
        An unpaired track keeps infinite distances and adds nothing to the safety terms.
        """
        if not true_targets:
            return

        px, py = float(p_ts[0]), float(p_ts[1])
        best, best_gap = None, float("inf")
        for target in true_targets:
            gap = float(np.hypot(float(target.x) - px, float(target.y) - py))
            if gap < best_gap:
                best, best_gap = target, gap
        if best is None or best_gap > cfg.TARGET_MATCH_RADIUS:
            return

        p_true = (float(best.x), float(best.y))
        ctx.d_ts_true = float(np.hypot(p_true[0] - float(p_os[0]),
                                       p_true[1] - float(p_os[1])))
        ctx.dcpa_true = float(cc.cpa(p_os, v_os, p_true, best.velocity)[0])
        ctx.cls_true = enc.classify(p_os, heading_os_deg, speed_os,
                                    p_true, best.heading_deg, best.speed)

    def _attach_admissibility(self, ctx, path, polygon, s_along, cross_track,
                              u_os, open_water, d_required) -> None:
        ctx.dy_req = geo.lateral_deficit(ctx.dcpa, d_required)
        ctx.a_req = float(np.clip(ctx.dy_req / d_required, 0.0, 1.0))

        if open_water or path is None or polygon is None or s_along is None:
            # Without a boundary there is room on both sides.
            ctx.a_stbd = ctx.a_port = True
            ctx.r_stbd = ctx.r_port = float("inf")
            ctx.d_bnd_stbd = ctx.d_bnd_port = float("inf")
            ctx.admissibility_known = bool(open_water)
            return

        # Smallest room between here and the CPA; once that is past, the room here.
        run = max(0.0, float(ctx.tcpa)) * max(float(u_os), 0.0)
        d_stbd, d_port = geo.channel_room(path, polygon, float(s_along),
                                          float(s_along) + run, float(cross_track))
        ctx.d_bnd_stbd, ctx.d_bnd_port = d_stbd, d_port
        ctx.r_stbd = geo.usable_room(d_stbd)
        ctx.r_port = geo.usable_room(d_port)
        # Optionally, static obstacles also limit the room to turn.
        if getattr(cfg, "ADMISSIBILITY_STATIC", False) and getattr(self, "static_points", None) is not None:
            o_stbd, o_port = geo.obstacle_room(path, self.static_points, float(s_along),
                                               float(s_along) + run, float(cross_track))
            ctx.d_obs_stbd, ctx.d_obs_port = o_stbd, o_port
            ctx.r_stbd = min(ctx.r_stbd, geo.usable_room(o_stbd))
            ctx.r_port = min(ctx.r_port, geo.usable_room(o_port))
        ctx.a_stbd = self._hysteretic(ctx.track_id, "stbd", ctx.r_stbd - ctx.dy_req)
        ctx.a_port = self._hysteretic(ctx.track_id, "port", ctx.r_port - ctx.dy_req)
        ctx.admissibility_known = True

    def _hysteretic(self, track_id: int, side: str, margin: float) -> bool:
        """Change the answer only when the margin leaves a +/-`band` metre zone."""
        held = self._held_adm.setdefault(track_id, {})
        current = held.get(side)
        if margin >= self.band:
            current = True
        elif margin <= -self.band:
            current = False
        elif current is None:
            current = margin >= 0.0
        held[side] = current
        return bool(current)

    def _advance_state(self, ctx, heading_os_deg, u_os, d_required) -> None:
        latch = self._latch.get(ctx.track_id)
        state = latch["state"] if latch else IDLE

        if state == IDLE:
            if (ctx.cls != enc.NONE and 0.0 < ctx.tcpa <= self.t_engage
                    and ctx.dcpa < self.kappa_eng * d_required):
                latch = self._engage(ctx, heading_os_deg, u_os)

        elif state == ENGAGED:
            # `TCPA < 0` is exactly "range opening": TCPA is
            # `-(p . v)/|v|^2`, so a negative value and a positive range rate
            # are the same statement about the same two vectors.
            if ctx.tcpa < 0.0 or ctx.dcpa > self.kappa_rel * d_required:
                latch["state"] = CLEARING
                latch["clear_steps"] = 0
        # The class, side and turn at the start of an encounter hold until it is over: near the target,
        # bearing and course errors would otherwise change the class.
        elif state == CLEARING:
            # The encounter ends only after the geometry has stayed safe.  If risk returns, the original
            # encounter continues.
            remains_clear = (ctx.tcpa < 0.0
                             or ctx.dcpa > self.kappa_rel * d_required)
            if not remains_clear:
                latch["state"] = ENGAGED
                latch["clear_steps"] = 0
            else:
                # A predicted safe DCPA is not yet a completed passage.  Keep
                # the original obligation available while closing; release
                # only after continuously opening outside required separation.
                passed_clear = ctx.tcpa < 0.0 and ctx.rng > d_required
                latch["clear_steps"] = (latch.get("clear_steps", 0) + 1
                                        if passed_clear else 0)
                if passed_clear and latch["clear_steps"] >= self.n_clear:
                    self._latch.pop(ctx.track_id, None)
                    latch = None

        if latch is not None:
            self._latch[ctx.track_id] = latch
            ctx.state = latch["state"]
            ctx.cls = latch["cls"]
            ctx.crossing_side = latch.get("crossing_side", ctx.crossing_side)
            ctx.psi_engage = latch["psi_engage"]
            ctx.u_engage = latch["u_engage"]
            ctx.t_engage = latch["t_engage"]
            ctx.compliant_turn_sense = latch["turn_sense"]
        else:
            ctx.state = IDLE
            ctx.compliant_turn_sense = compliant_turn_sense(ctx.cls, ctx.crossing_side)

        ctx.engaged = ctx.state == ENGAGED

    def _engage(self, ctx, heading_os_deg, u_os) -> dict:
        latch = {
            "state": ENGAGED,
            "cls": ctx.cls,
            "psi_engage": float(heading_os_deg),
            "u_engage": float(u_os),
            "t_engage": int(self.step_index),
            "turn_sense": compliant_turn_sense(ctx.cls, ctx.crossing_side),
            "crossing_side": ctx.crossing_side,
            "switch_steps": 0,
            "clear_steps": 0,
        }
        self._latch[ctx.track_id] = latch
        return latch

    def _attach_gates(self, ctx, d_required) -> None:
        # `rho_t` -- the proximity gate every COLREGs severity multiplies by.
        # At a compliant pass (DCPA = d_req) it reads 0.33, but every severity
        # is zero there, so nothing accrues at the geometry the agent is being
        # asked to produce.
        ctx.rho = float(np.clip(1.0 - ctx.dcpa / (self.kappa_eng * d_required), 0.0, 1.0))
        # Keep the peak risk, so that a manoeuvre cannot lower the weight of its own violation.
        latch = self._latch.get(ctx.track_id) if ctx.engaged else None
        if latch is not None:
            latch["rho_max"] = max(float(latch.get("rho_max", 0.0)), ctx.rho)
            ctx.rho_latched = latch["rho_max"]
        else:
            ctx.rho_latched = ctx.rho
        ctx.in_extremis = bool(ctx.dcpa < d_required and 0.0 <= ctx.tcpa < self.t_extremis)
