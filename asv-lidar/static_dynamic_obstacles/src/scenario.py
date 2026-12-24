"""The scenario generator, used for training, validation and testing.

One draw:

1. encounter class
2. path and channel
3. target: heading intersection angle, speed ratio, DCPA and TCPA
4. start of the target, solved backwards from 3
5. checks: class, containment, spawn range; a failed draw is repeated
6. number of static obstacles (placed by the environment)

The class is computed again from the finished geometry, because the sampled angle does not fix the
bearing, and a mislabelled scenario would spoil the results per class.  Rejections are counted per
class and width: they show where an encounter cannot be constructed at all.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import constants as cfg
import corridor as corr
import cpa_cri as cc
import encounter as enc
import targets as tgt
from polygon_geometry import polygons_overlap
from ship import HULL_MARGIN, VESSEL_LENGTH, VESSEL_WIDTH, ShipModel


@dataclass
class Scenario:
    """One generated episode."""

    case_id: str
    encounter_class: str
    seed: int
    # corridor
    nominal_width: float = 0.0
    width_ratio: float = 1.0
    bend_deg: float = 0.0
    bend_requested_deg: float = 0.0
    path_offset_frac: float = 0.0
    # target
    target_spawn: Tuple[float, float] = (0.0, 0.0)
    target_heading: float = 0.0
    target_speed: float = 0.0
    target_behaviour: str = tgt.T_CV
    target_confined: bool = True
    speed_ratio: float = 1.0
    ct_deg: float = 0.0
    dcpa_m: float = 0.0
    tcpa_s: float = 0.0
    spawn_range_m: float = 0.0
    # own ship
    own_spawn: Tuple[float, float] = (0.0, 0.0)
    own_heading: float = 0.0
    # scene
    n_obstacles: int = 0
    obstacles: tuple = ()
    flags: Dict[str, object] = field(default_factory=dict)
    rejection_count: int = 0
    suite_version: str = cfg.SUITE_VERSION
    # geometry
    geometry_mode: str = "channel"
    slant_requested_deg: float = 0.0
    slant_realised_deg: float = 0.0
    path_midpoint: Tuple[float, float] = (0.0, 0.0)
    clearance_profile: Dict[str, list] = field(default_factory=dict)
    w_eff_at_cpa: float = 0.0
    field_replicable: bool = True

    def to_record(self) -> dict:
        """JSON-ready dict with sorted keys."""
        record = asdict(self)
        record["obstacles"] = [[list(map(float, p)) for p in poly]
                               for poly in self.obstacles]
        return record

    def digest(self) -> str:
        """SHA-256 of the record, for the test-set manifest."""
        serialised = json.dumps(self.to_record(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialised.encode("utf-8")).hexdigest()


@dataclass
class RejectionLog:
    """Rejected draws by (class, width group, reason)."""

    counts: Counter = field(default_factory=Counter)
    attempts: Counter = field(default_factory=Counter)
    capped: Counter = field(default_factory=Counter)

    def record(self, encounter_class: str, width: float, reason: str) -> None:
        self.counts[(encounter_class, _width_bucket(width), reason)] += 1

    def attempt(self, encounter_class: str, width: float) -> None:
        self.attempts[(encounter_class, _width_bucket(width))] += 1

    def cap_out(self, encounter_class: str, width: float) -> None:
        self.capped[(encounter_class, _width_bucket(width))] += 1

    def rate(self, encounter_class: str = None) -> float:
        rejects = sum(n for (c, _w, _r), n in self.counts.items()
                      if encounter_class in (None, c))
        tries = sum(n for (c, _w), n in self.attempts.items()
                    if encounter_class in (None, c))
        return 0.0 if tries == 0 else rejects / tries

    def summary(self) -> dict:
        return {
            "by_class_width_reason": {f"{c}|{w}|{r}": n
                                      for (c, w, r), n in sorted(self.counts.items())},
            "attempts": {f"{c}|{w}": n for (c, w), n in sorted(self.attempts.items())},
            "cap_outs": {f"{c}|{w}": n for (c, w), n in sorted(self.capped.items())},
            "overall_rate": self.rate(),
        }


def _width_bucket(width) -> str:
    """Width group, cut at the predicted thresholds; "basin" is a group of its own."""
    if isinstance(width, str):
        return width
    w_cross, w_over = width_thresholds()["crossing"], width_thresholds()["overtaking"]
    if width >= w_cross:
        return "wide"
    if width >= w_over:
        return "intermediate"
    return "narrow"


# --- Width thresholds ------------------------------------------------------------------------
def width_thresholds(a_abeam: float = None, w_wall: float = None,
                     u_nom: float = None, k: float = 0.5) -> dict:
    """Channel width [m] below which the usual manoeuvre of each class has no room.

    Crossing: a vessel that keeps to starboard has only a quarter of the width on that side.
    Overtaking: the vessels lie abreast for `t_exp`, over which the pose error grows.
    """
    a = cfg.DOMAIN_LATERAL if a_abeam is None else float(a_abeam)
    w = cfg.W_WALL if w_wall is None else float(w_wall)
    u = cfg.U_NOM if u_nom is None else float(u_nom)

    head_on = 2.0 * a + 2.0 * w
    crossing = 4.0 * (a + w)
    closing = max((1.0 - float(k)) * u, 1e-6)
    t_exp = (cfg.DOMAIN_FORE + cfg.DOMAIN_AFT + cfg.LBP) / closing
    overtaking = head_on + 2.0 * cfg.RHO_POSE_DRIFT * t_exp

    return {"head_on": head_on, "overtaking": overtaking, "crossing": crossing,
            "t_exp_s": t_exp}


# --- The generator ---------------------------------------------------------------------------
class ScenarioGenerator:
    """Samples and checks scenarios, and counts the rejections."""

    def __init__(self, *, stage: int = 5, seed_namespace: str = "training",
                 rejections: Optional[RejectionLog] = None) -> None:
        self.stage = int(stage)
        self.seed_namespace = str(seed_namespace)
        self.rejections = rejections if rejections is not None else RejectionLog()
        self._bend_debt = 0.0

    def sample(self, seed: int, *, case_id: str = "",
               encounter_class: Optional[str] = None,
               width: Optional[float] = None,
               behaviour: str = tgt.T_CV,
               flags: Optional[dict] = None,
               geometry_mode: Optional[str] = None) -> Optional[Scenario]:
        """One scenario, or None if no draw passed the checks.

        `geometry_mode` forces "basin" or "channel"; otherwise the stage's `p_basin` decides.  A
        given `width` implies a channel.
        """
        rng = np.random.default_rng(int(seed))
        stage = cfg.CURRICULUM_STAGES[self.stage]
        cls = encounter_class or self._sample_class(rng, stage)
        # Drawn once per scenario; drawn per attempt, rejections would shrink the realised share.
        self._want_unescapable = (cls == "crossing"
                                  and bool(rng.uniform() < cfg.CROSSING_UNESCAPABLE_FRAC))

        # The channel is sampled once: repeating it per attempt would favour easy widths.
        flags = dict(flags or {})
        # Optional stage key `dense_straight_share`: this share of the draws with at least
        # `dense_panels` panels gets a straight path.
        self._pre_obstacles, self._force_straight = None, False
        share = stage.get("dense_straight_share")
        if share is not None:
            self._pre_obstacles = self._sample_obstacle_count(rng)
            self._force_straight = (self._pre_obstacles >= int(stage.get("dense_panels", 3))
                                    and rng.uniform() < float(share))
        channel = self._sample_geometry(rng, stage, width, cls, geometry_mode, flags)
        key = _ledger_key(channel)

        for attempt in range(cfg.GENERATOR_MAX_ATTEMPTS):
            self.rejections.attempt(cls, key)
            scenario = self._attempt(rng, cls, channel, case_id, int(seed),
                                     behaviour, flags, attempt)
            if scenario is not None:
                scenario.rejection_count = attempt
                return scenario

        self.rejections.cap_out(cls, key)
        return None

    def _sample_geometry(self, rng, stage, width, cls, geometry_mode, flags=None):
        """Basin or channel for this episode.

        Null and being-overtaken targets are not drawn in the narrowest channels.
        """
        mode = geometry_mode
        if mode is None:
            p_basin = (float(stage.get("p_basin", 1.0)) if cls in cfg.CHANNEL_CLASSES
                       else 1.0)
            mode = ("channel" if width else
                    "basin" if rng.uniform() < p_basin else "channel")
        flags = flags or {}
        if mode == "basin":
            # A named case fixes its path.
            if flags.get("basin_leg"):
                start, goal = flags["basin_leg"]
                channel = corr.build_basin(tuple(start), tuple(goal))
                # ... and possibly where the own ship starts on it.
                if flags.get("own_start_s") is not None:
                    channel.start_s_override = float(flags["own_start_s"])
                return channel
            return corr.sample_basin(rng, slant_max_deg=(0.0 if getattr(self, "_force_straight", False)
                                                         else stage.get("slant_max")))
        if not width:
            lo, hi = stage["width"]
            lo = max(float(lo), float(cfg.CHANNEL_MIN_WIDTH_BY_CLASS.get(cls, 0.0)))
            stage = dict(stage, width=(min(lo, hi), hi))
        channel = self._sample_corridor(rng, stage, width)
        if "offset" in flags:
            channel.offset_frac = float(flags["offset"])
        return channel

    def _sample_class(self, rng, stage) -> str:
        allowed = stage["classes"]
        # A stage may set its own class weights.
        table = stage.get("weights") or cfg.CLASS_SAMPLE_WEIGHTS
        weights = np.array([table[c] for c in allowed], dtype=float)
        return str(rng.choice(allowed, p=weights / weights.sum()))

    def _sample_corridor(self, rng, stage, width):
        """Channel for this episode.

        `_bend_debt` counts how far the share of bends is behind its target, because a wide channel
        may not leave room for the bend that was asked for.
        """
        want_bend = stage["bend"] and self._bend_debt >= 0.0
        channel = corr.sample(
            rng,
            width_range=(width, width) if width else stage["width"],
            vary_width=stage["vary"],
            allow_bend=stage["bend"],
            force_bend=want_bend,
        )
        self._bend_debt += (cfg.CORRIDOR_BEND_FRACTION - (1.0 if channel.has_bend else 0.0))
        return channel

    def _attempt(self, rng, cls, channel, case_id, seed, behaviour, flags,
                 attempt) -> Optional[Scenario]:
        width = _ledger_key(channel)
        start_s = own_start_s(cls, channel)
        path_points = channel.reference_path_points(start_s=start_s)
        if len(path_points) < 2:
            self.rejections.record(cls, width, "degenerate_path")
            return None

        own = path_points[0].astype(float)
        tangent = path_points[1] - path_points[0]
        own_heading = math.degrees(math.atan2(float(tangent[0]), float(tangent[1])))

        scenario = Scenario(
            case_id=case_id or f"gen-{seed}", encounter_class=cls, seed=seed,
            nominal_width=channel.nominal_width, width_ratio=channel.width_ratio,
            bend_deg=channel.bend_deg,
            bend_requested_deg=channel.bend_requested_deg,
            path_offset_frac=channel.offset_frac,
            own_spawn=(float(own[0]), float(own[1])), own_heading=own_heading,
            target_behaviour=behaviour, flags=dict(flags),
        )
        # An attribute rather than a field, so the record and its hash are unchanged.
        scenario.channel = channel
        _record_geometry(scenario, channel, start_s)

        if cls == "no_target":
            scenario.n_obstacles = self._obstacle_count(rng)
            return scenario

        solved = (self._place_null(rng, own, own_heading) if cls == "null"
                  else self._backward_solve(rng, cls, own, own_heading, channel, flags))
        if solved is None:
            self.rejections.record(cls, width, "spawn_unsolvable")
            return None

        # --- the round-trip check ------------------------------------------------------------
        # Check the class of the finished geometry; the classifier calls a null encounter "none".
        expected = enc.NONE if cls == "null" else cls
        realised = self._classify(own, own_heading, solved)
        if realised != expected:
            self.rejections.record(cls, width, f"class_mismatch_{realised}")
            return None

        if not self._containment_ok(cls, solved, channel):
            self.rejections.record(cls, width, "containment")
            return None

        escapable = None
        if cls == "crossing":
            escapable = crossing_escape_feasible(own, own_heading, solved, channel)
            if escapable == bool(getattr(self, "_want_unescapable", False)):
                self.rejections.record(cls, width, "escape_label_mismatch")
                return None

        scenario.target_spawn = (solved["x"], solved["y"])
        scenario.target_heading = solved["heading"]
        scenario.target_speed = solved["speed"]
        scenario.target_confined = tgt.is_confined(cls)
        scenario.speed_ratio = solved["k"]
        scenario.ct_deg = solved["ct"]
        scenario.dcpa_m = solved["dcpa"]
        scenario.tcpa_s = solved["tcpa"]
        scenario.spawn_range_m = solved["range"]
        # Labels, kept out of the record
        scenario.dcpa_below_floor = solved.get("below_floor")
        scenario.dcpa_floor_m = solved.get("floor")
        scenario.crossing_escapable = escapable
        scenario.n_obstacles = self._obstacle_count(rng)
        # Clear width where the encounter happens
        scenario.w_eff_at_cpa = float(channel.width_at_s(
            start_s + cfg.U_NOM * max(float(solved.get("tcpa", 0.0)), 0.0)))
        return scenario

    def _backward_solve(self, rng, cls, own, own_heading, channel,
                        flags: Optional[dict] = None) -> Optional[dict]:
        """Start of a target that produces the sampled DCPA `d0` and TCPA `t0`.

            psi_TS    = psi_OS + CT
            v_rel     = U_OS h_OS - U_TS h_TS
            p_TS(t0)  = p_OS(0) + U_OS t0 h_OS + d0 n        n: unit normal of v_rel
            p_TS(0)   = p_TS(t0) - U_TS t0 h_TS

        Sampling the DCPA matters: if every target passed at zero distance, the policy would learn
        to alter always instead of when needed.
        """
        flags = flags or {}
        # Named cases may fix the crossing side and the speed ratio.
        port_share = (cfg.CROSSING_PORT_SHARE_TRAINING
                      if self.seed_namespace == "training" else None)
        ct = _sample_ct(rng, cls, side=flags.get("side"), port_share=port_share)
        k = (float(flags["speed_ratio"]) if flags.get("speed_ratio") is not None
             else float(rng.uniform(*cfg.CLASS_SPEED_RATIO[cls])))
        u_os, u_ts = cfg.U_NOM, k * cfg.U_NOM

        tcpa_lo, tcpa_hi = cfg.class_tcpa_range(cls)
        t0 = float(rng.uniform(tcpa_lo, tcpa_hi)) if tcpa_hi > 0 else 0.0

        dcpa_max = cfg.CLASS_DCPA_MAX[cls]
        below_floor = None
        if dcpa_max is None:
            d0 = float(rng.uniform(cfg.NULL_MIN_DCPA, cfg.NULL_MIN_DCPA + 3.0))
        elif cls == "being_overtaken":
            # DCPA starts where the hulls cannot touch, for this angle and speed ratio.
            floor = contact_free_dcpa(ct, k) + float(cfg.BEING_OVERTAKEN_FLOOR_MARGIN)
            upper = max(float(dcpa_max), floor + float(cfg.BEING_OVERTAKEN_ABOVE_FLOOR_SPAN))
            below_floor = bool(rng.uniform() < cfg.BEING_OVERTAKEN_BELOW_FLOOR_FRAC)
            d0 = float(rng.uniform(0.0, floor) if below_floor
                       else rng.uniform(floor, upper))
        else:
            d0 = float(rng.uniform(0.0, dcpa_max))
        side = float(rng.choice([-1.0, 1.0]))

        psi_ts = (own_heading + ct) % 360.0
        h_os = _unit(own_heading)
        h_ts = _unit(psi_ts)

        v_rel = u_os * h_os - u_ts * h_ts
        speed_rel = float(np.linalg.norm(v_rel))
        if speed_rel < 1e-6:
            return None
        n_hat = side * np.array([v_rel[1], -v_rel[0]]) / speed_rel

        at_cpa = own + u_os * t0 * h_os + d0 * n_hat
        spawn = at_cpa - u_ts * t0 * h_ts
        r0 = float(np.linalg.norm(spawn - own))

        lo, hi = cfg.class_spawn_range(cls, k)
        if not (lo <= r0 <= hi):
            return None

        return {"x": float(spawn[0]), "y": float(spawn[1]), "heading": psi_ts,
                "speed": u_ts, "k": k, "ct": ct, "dcpa": d0, "tcpa": t0,
                "range": r0, "below_floor": below_floor,
                "floor": floor if cls == "being_overtaken" else None}

    def _place_null(self, rng, own, own_heading) -> Optional[dict]:
        """Place a null target: at range, on a nearly parallel course, without a close approach.

        It has no CPA to solve backwards from, so it is placed and then checked.
        """
        ct = _sample_ct(rng, "null")
        k = float(rng.uniform(*cfg.CLASS_SPEED_RATIO["null"]))
        lo, hi = cfg.class_spawn_range("null")
        r0 = float(rng.uniform(lo, hi))

        # Neither dead ahead nor dead astern
        bearing = float(rng.uniform(20.0, 160.0)) * float(rng.choice([-1.0, 1.0]))
        psi_ts = (own_heading + ct) % 360.0
        direction = _unit(own_heading + bearing)
        spawn = np.asarray(own, dtype=float) + r0 * direction

        u_os, u_ts = cfg.U_NOM, k * cfg.U_NOM
        dcpa, tcpa = cc.cpa(tuple(own), u_os * _unit(own_heading),
                            tuple(spawn), u_ts * _unit(psi_ts))

        # The CPA must lie beyond the episode or be wide.
        horizon_s = cfg.MAX_EPISODE_STEPS * cfg.UPDATE_RATE
        if dcpa < cfg.NULL_MIN_DCPA and 0.0 < tcpa < horizon_s:
            return None

        return {"x": float(spawn[0]), "y": float(spawn[1]), "heading": psi_ts,
                "speed": u_ts, "k": k, "ct": ct, "dcpa": float(dcpa),
                "tcpa": float(tcpa), "range": r0}

    def _classify(self, own, own_heading, solved) -> str:
        """Class computed from the finished geometry."""
        return enc.classify(
            (float(own[0]), float(own[1])), own_heading, cfg.U_NOM,
            (solved["x"], solved["y"]), solved["heading"], solved["speed"])

    def _containment_ok(self, cls, solved, channel) -> bool:
        """Confined targets start and stay inside the channel; crossing targets start outside it."""
        import boundary_raycast as br
        band = confinement_geometry(cls, channel)
        poly = band.polygon()
        inside = br.point_in_polygon(solved["x"], solved["y"], poly)
        if tgt.is_confined(cls):
            # The whole hull, along its track up to the CPA
            return bool(inside) and self._track_inside(cls, solved, band, poly)
        # A crossing target (Rule 9(d)) starts in the basin but outside the channel ...
        in_basin = (0.0 <= solved["x"] <= cfg.MAP_WIDTH
                    and 0.0 <= solved["y"] <= cfg.MAP_HEIGHT)
        # ... or anywhere, if the channel is the whole basin.
        if channel.mode == "basin":
            envelope = br.rectangle(cfg.MAP_WIDTH, cfg.MAP_HEIGHT)
            return bool(in_basin and self._track_inside(cls, solved, channel, envelope))
        spans_basin = channel.nominal_width >= cfg.MAP_WIDTH - 1e-6
        return bool(in_basin and (spans_basin or not inside))

    @staticmethod
    def _track_inside(cls, solved, channel, poly) -> bool:
        horizon = (float(cfg.NULL_TRACK_CHECK_S) if cls == "null"
                   else max(float(solved.get("tcpa", 0.0)), 0.0))
        heading = float(solved["heading"])
        v = float(solved["speed"]) * _unit(heading)
        for t in np.arange(0.0, horizon + 1e-9, float(cfg.CONFINED_TRACK_CHECK_DT_S)):
            probe = tgt.Target(float(solved["x"] + v[0] * t), float(solved["y"] + v[1] * t),
                               heading, float(solved["speed"]), confined=True)
            if tgt.confinement_violation(probe, channel, poly) is not None:
                return False
        return True

    def _obstacle_count(self, rng) -> int:
        """Number of panels: drawn with the path if `dense_straight_share` is set, else here."""
        pre = getattr(self, "_pre_obstacles", None)
        return int(pre) if pre is not None else self._sample_obstacle_count(rng)

    def _sample_obstacle_count(self, rng) -> int:
        stage = cfg.CURRICULUM_STAGES[self.stage]
        lo, hi = stage["clutter"]
        weights = stage.get("clutter_weights")  # without weights every count is equally likely
        if weights:
            counts = [int(k) for k in sorted(weights, key=int) if lo <= int(k) <= hi]
            p = np.array([float(weights[k]) for k in sorted(weights, key=int) if lo <= int(k) <= hi])
            return int(rng.choice(counts, p=p / p.sum()))
        return int(rng.integers(lo, hi + 1))


# --- Helpers ---------------------------------------------------------------------------------
def own_start_s(encounter_class: str, channel) -> float:
    """Distance along the corridor at which the own ship starts [m].

    When it is overtaken, it starts further along, so that the target has water astern.
    """
    override = getattr(channel, "start_s_override", None)
    if override is not None:
        return float(override)           # a case that fixes its start
    if getattr(channel, "mode", "channel") == "basin":
        # The path starts clear of the walls.
        if encounter_class != "being_overtaken":
            return 0.0
        return float(min(cfg.BASIN_BEING_OVERTAKEN_START_S, 0.5 * channel.length))
    # The stern must start clear of the boundary penalty.
    if encounter_class != "being_overtaken":
        return float(cfg.SPAWN_INSET_M)
    # The goal, too, must stay clear of the end edge.
    spare = max(0.0, channel.length - cfg.REF_PATH_LENGTH_M - cfg.GOAL_END_INSET_M)
    return float(max(cfg.SPAWN_INSET_M,
                     min(spare, cfg.class_spawn_range("being_overtaken")[1])))


def confinement_geometry(encounter_class: str, channel):
    """The water a confined target keeps to.

    Channel mode: the channel.  Basin mode: the whole basin, except that head-on targets keep to
    the strip along the path.
    """
    if getattr(channel, "mode", "channel") == "basin" and str(encounter_class) != "head_on":
        return channel
    return channel.band()


def _ledger_key(channel):
    """Width of a channel, or "basin": the key under which rejections are counted."""
    return "basin" if getattr(channel, "mode", "channel") == "basin" else channel.nominal_width


def _record_geometry(scenario: Scenario, channel, start_s: float) -> None:
    """Fill in the geometry fields of the record."""
    scenario.geometry_mode = getattr(channel, "mode", "channel")
    if scenario.geometry_mode == "basin":
        scenario.slant_requested_deg = float(channel.slant_requested_deg)
        scenario.slant_realised_deg = float(channel.slant_realised_deg)
        mid = 0.5 * (channel.centre[0] + channel.centre[-1])
        scenario.path_midpoint = (float(mid[0]), float(mid[1]))
        scenario.clearance_profile = channel.clearance_profile()
        scenario.field_replicable = True
    else:
        scenario.field_replicable = bool(channel.fits_basin(0.0))
    scenario.w_eff_at_cpa = float(channel.width_at_s(start_s))


def _unit(heading_deg: float) -> np.ndarray:
    a = math.radians(float(heading_deg))
    return np.array([math.sin(a), math.cos(a)])


@lru_cache(maxsize=4096)
def _contact_free_dcpa_cached(ct_rounded: float, k_rounded: float) -> float:
    own_half_l = 0.5 * (VESSEL_LENGTH + 2.0 * HULL_MARGIN)
    own_half_w = 0.5 * (VESSEL_WIDTH + 2.0 * HULL_MARGIN)
    own = [(own_half_w, own_half_l), (-own_half_w, own_half_l),
           (-own_half_w, -own_half_l), (own_half_w, -own_half_l)]
    h_ts = _unit(ct_rounded)
    v_rel = k_rounded * h_ts - np.array([0.0, 1.0])
    speed = float(np.linalg.norm(v_rel))
    if speed < 1e-9:
        return 0.0
    v = v_rel / speed
    n = np.array([v[1], -v[0]])
    reach = VESSEL_LENGTH + 2.0

    def touches(d: float) -> bool:
        for s in np.arange(-reach, reach, 0.02):
            p = d * n + s * v
            if polygons_overlap(own, tgt.hull_polygon(float(p[0]), float(p[1]), ct_rounded)):
                return True
        return False

    lo, hi = 0.0, 4.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if touches(mid):
            lo = mid
        else:
            hi = mid
    return hi


def contact_free_dcpa(ct_deg: float, k: float) -> float:
    """Smallest DCPA at which the two hulls (with margin) never touch.

    For a relative course `ct_deg` and speed ratio `k`, rounded to 0.5 deg and 0.05 for the cache.
    """
    ct = ((float(ct_deg) + 180.0) % 360.0) - 180.0
    ct_r = math.copysign(math.ceil(abs(ct) * 2.0) / 2.0, ct)
    k_r = round(float(k) * 20.0) / 20.0
    return float(_contact_free_dcpa_cached(ct_r, k_r))


def crossing_escape_feasible(own, own_heading: float, solved: dict, channel) -> bool:
    """Can the own ship still avoid this crossing by a lawful action?

    It holds course for `CROSSING_ESCAPE_DELAY_S`, then either coasts to a stop or turns by
    `CROSSING_ESCAPE_TURN_DEG` to pass astern, on the nominal hull.  An action works if the hulls
    never touch and the own ship stays inside the boundary until `CROSSING_ESCAPE_TAIL_S` after
    the TCPA.
    """
    import boundary_raycast as br
    full = channel.polygon()
    # A coarser outline of a straight corridor is exact enough and much faster.
    poly = (list(full[::8]) + ([full[-1]] if (len(full) - 1) % 8 else [])
            if len(full) > 16 else list(full))
    sense = -1.0 if float(solved["ct"]) < 180.0 else +1.0
    horizon = max(float(solved.get("tcpa", 0.0)), 0.0) + float(cfg.CROSSING_ESCAPE_TAIL_S)
    dt = float(cfg.CROSSING_ESCAPE_DT_S)
    half_l = 0.5 * (VESSEL_LENGTH + 2.0 * HULL_MARGIN)
    half_w = 0.5 * (VESSEL_WIDTH + 2.0 * HULL_MARGIN)
    t_heading = float(solved["heading"])
    t_vel = float(solved["speed"]) * _unit(t_heading)

    def own_hull(x, y, heading):
        a = math.radians(heading)
        s, c = math.sin(a), math.cos(a)
        return [(x + f * s - l * c, y + f * c + l * s)
                for f, l in ((half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w))]

    for response in ("stop", "turn"):
        model = ShipModel()
        model._s[3, 0] = math.radians(float(own_heading))
        model._s[0, 0] = float(cfg.U_NOM)
        x, y, heading = float(own[0]), float(own[1]), float(own_heading)
        clear = True
        per_decision = max(1, int(round(float(cfg.UPDATE_RATE) / dt)))
        rpm, rudder, last_range = float(cfg.CRUISE_RPM), 0.0, float("inf")
        for i in range(int(math.ceil(horizon / dt))):
            t = (i + 1) * dt
            if i % per_decision == 0:
                # Commands change at the decision rate.
                responding = t > float(cfg.CROSSING_ESCAPE_DELAY_S)
                required = float(own_heading)
                rpm = float(cfg.CRUISE_RPM)
                if responding and response == "turn":
                    required = float(own_heading) + sense * float(cfg.CROSSING_ESCAPE_TURN_DEG)
                if responding and response == "stop":
                    rpm = float(cfg.CROSSING_ESCAPE_STOP_RPM)
                error = ((required - heading) + 180.0) % 360.0 - 180.0
                rudder = float(np.clip(error / 20.0, -1.0, 1.0)) * 100.0
            dx, dy, heading, _ = model.update(rpm, rudder, dt)
            x += dx
            y += dy
            hull = own_hull(x, y, heading)
            tx = float(solved["x"]) + float(t_vel[0]) * t
            ty = float(solved["y"]) + float(t_vel[1]) * t
            if polygons_overlap(hull, tgt.hull_polygon(tx, ty, t_heading)):
                clear = False
                break
            rng_now = math.hypot(tx - x, ty - y)
            if t > float(solved.get("tcpa", 0.0)) and rng_now > 3.0 and rng_now > last_range:
                break                    # passed and opening
            last_range = rng_now
            xs = np.array([p[0] for p in hull])
            ys = np.array([p[1] for p in hull])
            if not np.all(br.points_in_polygon(xs, ys, poly)):
                clear = False
                break
        if clear:
            return True
    return False


def _sample_ct(rng, cls: str, side: Optional[str] = None,
               port_share: Optional[float] = None) -> float:
    if cls in cfg.CONFINED_CT_CLASSES:
        # Users of the channel run nearly parallel to it.
        half = float(cfg.CONFINED_CT_HALF_DEG)
        return float(rng.uniform(-half, half))
    band = cfg.CLASS_CT_DEG[cls]
    if cls == "crossing":
        # First band: from port; second band: from starboard.
        index = (int(rng.integers(0, 2)) if port_share is None
                 else (0 if rng.uniform() < float(port_share) else 1))
        if side in ("port", "starboard"):
            index = 0 if side == "port" else 1
        chosen = band[index]
        return float(rng.uniform(*chosen))
    return float(rng.uniform(*band))


def seed_for(namespace: str, index: int) -> int:
    """The seed with this index in a namespace."""
    lo, hi = cfg.SEED_NAMESPACES[namespace]
    span = hi - lo + 1
    return int(lo + (int(index) % span))


def namespaces_are_disjoint() -> bool:
    spans = sorted(cfg.SEED_NAMESPACES.values())
    return all(a[1] < b[0] for a, b in zip(spans, spans[1:]))
