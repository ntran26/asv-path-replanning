"""All constants of the simulation: vessel, basin, sensors, tracking, reward and scenarios.

Upper-case names are recorded in the frozen configurations (`configs/baseline_*.json`), so
renaming, adding or changing one makes the configuration check fail on purpose.  The reasons
behind the values are in `CONSTANTS_AND_SCALES.md`.  Values marked *provisional* are assumed
until they are measured in the basin.  The hull and the manoeuvring model are in `ship.py`.
"""

from __future__ import annotations

import numpy as np

from ship import (MAX_RUD_ANGLE, MAX_RUD_RATE_DPS,  # noqa: F401
                  VESSEL_LENGTH, VESSEL_WIDTH, steady_speed)

# --- 1. Vessel reference lengths -------------------------------------------------------------
LOA = float(VESSEL_LENGTH)  # length overall [m]; sets the collision hull and the LiDAR position
LBP = 1.57  # length between perpendiculars [m]; scales the ship domain and the collision risk
BREADTH = float(VESSEL_WIDTH)            # breadth [m]

# --- 2. Simulation and workspace -------------------------------------------------------------
OBSERVATION_SCHEMA_VERSION = "a25-v3-context"  # observation layout a policy was trained on
UPDATE_RATE = 0.5                        # decision period [s], as on the vessel (one LiDAR frame)

DESIGN_DT = 0.1                          # step the reward weights were designed for [s]


def steps_for(seconds: float) -> int:
    """Duration in seconds as a whole number of decision steps (at least one)."""
    return max(1, int(round(float(seconds) / UPDATE_RATE)))


def discount(gamma_at_design_rate: float) -> float:
    """Discount factor with the same time horizon at `UPDATE_RATE` as at `DESIGN_DT`."""
    return float(gamma_at_design_rate) ** (UPDATE_RATE / DESIGN_DT)


# Collisions are tested at this step, so that two hulls cannot pass through each other
# between decisions.
PHYSICS_DT = 0.1                         # [s]

# Long enough for a vessel that slows down for a give-way manoeuvre to still finish.
MAX_EPISODE_STEPS = steps_for(90.0)      # 90 s
RENDER_FPS = int(round(1.0 / UPDATE_RATE))  # real time
RENDER_SCALE = 25                        # pixels per metre

MAP_WIDTH = 10.0                         # basin size [m]
MAP_HEIGHT = 25.0

CORRIDOR_WIDTHS_M = (10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.5)  # channel widths of the width sweep [m]

def predicted_thresholds(d_abeam=None, c_wall=None, breadth=None) -> dict:
    """Channel width [m] below which each encounter leaves no room for the usual manoeuvre.

    `d_abeam` is the lateral ship-domain radius and `c_wall` the clearance to each wall.
    """
    d_abeam = DOMAIN_LATERAL if d_abeam is None else float(d_abeam)
    c_wall = HEAD_ON_WALL_CLEARANCE if c_wall is None else float(c_wall)
    b = BREADTH if breadth is None else float(breadth)
    d_req = 2.0 * d_abeam
    return {
        "crossing": 2.0 * (d_req + c_wall + 0.5 * b),
        "head_on_centreline_target": 2.0 * d_req + 2.0 * c_wall,
        "overtaking": OVERTAKING_PRUDENCE * (d_req + 2.0 * c_wall + b),
        "head_on_compliant_target": d_req + 2.0 * c_wall,
    }


def widths_in_breadths(widths=CORRIDOR_WIDTHS_M) -> tuple:
    """Channel widths in ship breadths."""
    return tuple(round(w / BREADTH, 2) for w in widths)


HEAD_ON_WALL_CLEARANCE = 0.65            # clearance to each wall in a head-on [m], provisional

OVERTAKING_PRUDENCE = 1.15               # margin on the overtaking width, provisional

# Reference path
PATH_MODE = "straight"                   # "straight" | "curve" | "mixed"
CURVE_PROB = 0.0
LOOKAHEAD_FRACTION = 0.25

# Path points are float32, so a straight path shows about 2e-5 1/m of curvature noise.
CURVATURE_EPS = 1e-4                     # below this the path counts as straight [1/m]

VERTICAL_PATH_PROB = 0.70
START_Y = 2.0
GOAL_Y_MARGIN = 3.0
START_X_MARGIN_FRAC = 0.25
START_X_MARGIN_MIN = 2.0

# Goal acceptance region [m]
GOAL_RADIUS = 0.5
GOAL_ALONG_DIST = 1.25
GOAL_CTE_RADIUS = 1.60

# --- 3. Actuation ----------------------------------------------------------------------------
# Action = [rudder, throttle], both in [-1, 1].
CRUISE_RPM = 6.0                         # RPM command at the operating speed of 0.56 m/s
FIXED_RPM = False

# Throttle authority: each stage gives (change around cruise, lowest, highest) RPM.  Only
# stage 4 reaches 0 RPM, which slowing down under Rule 8(e) needs.
RPM_STAGE = 1                            # first stage; stage 4 is the last
_RPM_STAGES_AT_12 = {                    # designed around 12 RPM, rescaled to CRUISE_RPM below
    1: (3.0, 9.0, 15.0),
    2: (4.0, 8.0, 16.0),
    3: (6.0, 6.0, 18.0),
    4: (12.0, 0.0, 24.0),
}
RPM_STAGES = {stage: tuple(v * CRUISE_RPM / 12.0 for v in vals)
              for stage, vals in _RPM_STAGES_AT_12.items()}
RPM_DELTA, RPM_FLOOR, RPM_CEIL = RPM_STAGES[RPM_STAGE]

REVERSE_AVAILABLE = False  # the policy never commands reverse; the emergency stop does

# --- Rudder command limiter ------------------------------------------------------------------
RUDDER_COMMAND_LIMIT = False  # slew limit on the rudder command; must agree with the bridge

# --- Emergency stop (Rule 8(e) "take all way off") -------------------------------------------
# Emergency stop: full astern until stopped, a short hold, then control returns to the policy.
EMERGENCY_STOP_ENABLED = True
ESTOP_TRIGGER = "supervisor"             # "supervisor" (the safety layer may stop) | "manual"
ESTOP_STOP_SPEED = 0.05                  # speed at which braking becomes holding [m/s], provisional
ESTOP_MIN_HOLD_S = 2.0                   # hold at least this long [s]
ESTOP_MAX_HOLD_S = 10.0                  # then return control regardless [s]
ESTOP_MAX_BRAKE_S = 8.0                  # longest full astern [s]

# --- Plant randomisation and deployment timing (bluefin/REPORT.md section 9) -----------------
# Each training episode draws its hull from blends of the bootstrap parameter sets of the
# identified model; None keeps the nominal hull.  1.0 is the widest spread that gave only
# physical hulls.
VESSEL_RANDOMISATION_SCALE = 1.0

DEPLOYED_DECISION_DT = 0.5               # measured on the vessel [s]
assert abs(UPDATE_RATE - DEPLOYED_DECISION_DT) < 1e-9, "the simulator runs at the vessel's rate"

# Share of frames that repeat the previous pose.  The July bridge did this on 443 of 1,085
# frames; the current bridge waits for the pose of each frame.
MEASURED_POSE_STALE_PROB = 0.408         # the old bridge: 443 of 1,085 frames
POSE_STALE_PROB = 0.0

# --- U_REF -----------------------------------------------------------------------------------
U_REF_LOG_MEDIAN = 1.14                  # median speed over ground at 12 RPM in the July logs [m/s]
U_REF = steady_speed(CRUISE_RPM)         # reference speed: steady speed at CRUISE_RPM [m/s]

U_CRUISE = U_REF

U_NOM = U_REF                            # nominal speed of the scenario generator

GRAVITY = 9.81


def froude(speed: float = None, length: float = None) -> float:
    """Froude number `U / sqrt(g * Lpp)`."""
    u = U_NOM if speed is None else float(speed)
    lbp = LBP if length is None else float(length)
    return float(u / np.sqrt(GRAVITY * lbp))


def full_scale(lam: float = 50.0, speed: float = None) -> dict:
    """Full-scale equivalents at the geometric scale `lam` (Froude scaling)."""
    u = U_NOM if speed is None else float(speed)
    root = float(np.sqrt(lam))
    return {
        "lambda": float(lam),
        "Lpp_m": LBP * lam,
        "speed_mps": u * root,
        "speed_kn": u * root * 1.94384,
        "froude": froude(u),
        "corridor_wide_m": 10.0 * lam,
        "corridor_narrow_m": 3.5 * lam,
        "horizon_s": MAX_EPISODE_STEPS * UPDATE_RATE * root,
    }


# --- 4. Raw LiDAR (RPLidar C1) ---------------------------------------------------------------
LIDAR_BEAMS = 720                        # RPLidar C1: 720 beams per revolution
LIDAR_SWATH = 360.0
LIDAR_BEAM_RES_DEG = LIDAR_SWATH / LIDAR_BEAMS  # 0.5 deg
LIDAR_RANGE = 16.0                       # maximum range [m]

LIDAR_MIN_RANGE = 1.0                    # the sensor returns nothing closer than this [m]

LIDAR_DROPOUT_P = 0.0                    # probability that a beam returns nothing, provisional
# incidence angle below which a surface returns nothing [deg], provisional
LIDAR_NO_RETURN_GRAZING_DEG = 0.0

LIDAR_AFT_MASK_HALF_DEG = 0.0  # half-width of the masked arc dead astern [deg], provisional

# --- 5. Sector pooling -----------------------------------------------------------------------
# The scan is pooled into sectors that are narrow ahead and wide on the sides; the 90 deg
# astern is left to the tracker.
POOL_SWATH_HALF_DEG = 135.0              # pooled span is +/-135 deg

POOL_BANDS = (                           # (from, to, sector width) [deg], port to starboard
    (-135.0, -90.0, 22.5),               # 2 sectors
    (-90.0, -45.0, 11.25),               # 4 sectors
    (-45.0, 45.0, 6.0),                  # 15 sectors
    (45.0, 90.0, 11.25),                 # 4 sectors
    (90.0, 135.0, 22.5),                 # 2 sectors
)
LIDAR_SECTORS = 27

# added to the breadth when testing whether a gap is passable [m]; = ship.HULL_MARGIN
FEASIBILITY_SAFE_WIDTH_MARGIN = 0.15


def sector_edges() -> np.ndarray:
    """Sector boundaries in degrees, ascending (`LIDAR_SECTORS + 1` values)."""
    edges = [POOL_BANDS[0][0]]
    for lo, hi, width in POOL_BANDS:
        n = int(round((hi - lo) / width))
        edges.extend(lo + width * (k + 1) for k in range(n))
    return np.asarray(edges, dtype=np.float64)


_EDGES = sector_edges()
assert len(_EDGES) == LIDAR_SECTORS + 1, f"{len(_EDGES) - 1} sectors, expected {LIDAR_SECTORS}"
assert _EDGES[0] == -POOL_SWATH_HALF_DEG and _EDGES[-1] == POOL_SWATH_HALF_DEG
assert np.all(np.diff(_EDGES) > 0.0), "sector edges must be strictly increasing"

# --- 6. Boundary branch ----------------------------------------------------------------------
# Range to the edge of the navigable water along fixed bearings, cast on the map from the
# estimated pose, because a LiDAR cannot see a channel limit.
BOUNDARY_BEARINGS_DEG = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
BOUNDARY_RAYS = len(BOUNDARY_BEARINGS_DEG)
BOUNDARY_MAX_RANGE = LIDAR_RANGE         # same scale as the LiDAR sectors

# Returns beyond the water's edge (facility walls, people on the deck) are removed before
# tracking.
BOUNDARY_GATE_MARGIN = 0.30              # [m], provisional

# Pose noise in training, one standard deviation.
BOUNDARY_POSE_NOISE_XY = 0.03            # [m], provisional
BOUNDARY_POSE_NOISE_HEADING_DEG = 0.2    # [deg], provisional
BOUNDARY_POSE_NOISE_WALK = 0.0           # random walk [m per step], provisional

# --- 7. Target tracking pipeline -------------------------------------------------------------
CLUSTER_EPS = 0.35                       # clustering distance [m]
CLUSTER_MIN_POINTS = 4  # a taut rope returns on one or two beams and must not form a cluster

TRACK_GATE_DIST = max(2.5 * U_REF * UPDATE_RATE, 0.30)  # association gate [m]
TRACK_MAX_MISSES = steps_for(1.5)        # missed updates before a track is dropped
TRACK_MIN_HITS = 2                       # fewest updates that give a velocity

# Constant-velocity Kalman filter
KF_PROCESS_NOISE_ACCEL = 0.10            # [m/s^2], provisional
KF_MEAS_NOISE_POS = 0.05                 # [m], provisional
KF_INIT_VEL_VAR = 0.50                   # [(m/s)^2]

# Position given to the filter: "centroid" of the visible returns, or "hull_fit", the centre
# of a hull rectangle fitted to them.  The fit is better at close range but worsens the course
# estimate at the distance where encounters are classified.
TRACK_MEASUREMENT = "centroid"
TRACK_FIT_STEP_DEG = 2.0                 # orientation step of the fit
TRACK_FIT_AMBIGUOUS_M = 0.15             # below BREADTH + this extent the length axis is ambiguous
TRACK_FIT_FULL_EXTENT_TOL_M = 0.15       # extent within this of the dimension counts as fully seen
TRACK_FIT_PRIOR_SPEED = 0.15             # speed above which the course gives the length axis [m/s]
TRACK_FIT_DEAD_ZONE_TOL_M = 0.10         # an end this close to LIDAR_MIN_RANGE was cut off by it
TRACK_FIT_MIN_POINTS = 8                 # with fewer returns the previous offset is kept
TRACK_FIT_OFFSET_GAIN = 0.5              # blend of a new fit into the track's offset

STOP_TEST_USES_HULL_FIT = False          # use the fitted hull centre in the emergency-stop test
STOP_TEST_FIT_RANGE_M = 4.0              # within this distance [m]

# Thresholds of the "speed" motion classifier, with hysteresis
DYNAMIC_SPEED_ON = 0.15                  # static -> dynamic [m/s], provisional
DYNAMIC_SPEED_OFF = 0.08                 # dynamic -> static [m/s], provisional

# --- classify by free-space consistency, not by centroid speed -------------------------------
# "free_space": an object moves if it occupies space that was seen to be empty, or leaves
# space that is now seen through.  A static panel can do neither, whereas its apparent
# centroid speed ("speed") overlaps that of slow vessels.
MOTION_CLASSIFIER = "free_space"         # "free_space" | "speed"
MOTION_WINDOW_S = 2.0                    # compare with the scan this long ago [s]
MOTION_WINDOW_STEPS = steps_for(MOTION_WINDOW_S)          # 4 at 2 Hz
# tolerance for pose error [m]
MOTION_PASS_TOL_M = max(0.25, 5.0 * np.sqrt(2.0) * BOUNDARY_POSE_NOISE_XY)
MOTION_EXPLAIN_M = max(0.30, MOTION_PASS_TOL_M)  # a return this near explains a point [m]
MOTION_MIN_POINTS = 3                    # points in one update that count as motion
MOTION_MIN_FRAC = 0.10                   # and their share of the points compared
DYNAMIC_PROMOTE_STEPS = steps_for(0.8)   # consecutive evidence before a track becomes dynamic
DYNAMIC_DEMOTE_STEPS = steps_for(2.0)    # and without evidence before it becomes static
DYNAMIC_HOLD_STEPS = DYNAMIC_PROMOTE_STEPS  # hold time of the "speed" classifier

# --- Study 2 degradation axes ----------------------------------------------------------------
# Perception errors, varied in the degradation study
DETECTION_DROPOUT_P = 0.0                # probability that a track misses an update, provisional
TRACK_VELOCITY_NOISE = 0.0               # [m/s], one standard deviation, provisional

EGO_SPEED_NOISE = 0.05  # own surge and sway [m/s], one standard deviation, provisional
EGO_YAW_RATE_NOISE_DPS = 1.0             # own yaw rate [deg/s], one standard deviation, provisional

# --- 8. Ship domain --------------------------------------------------------------------------
# The LiDAR returns nothing inside LIDAR_MIN_RANGE, so a smaller domain could not be observed.
DOMAIN_ABEAM_FLOOR = LIDAR_MIN_RANGE + 0.5 * BREADTH  # 1.25 m

DOMAIN_FORE = 2.00 * LBP                 # [m], provisional
DOMAIN_AFT = 1.00 * LBP                  # [m], provisional
DOMAIN_LATERAL = max(0.75 * LBP, DOMAIN_ABEAM_FLOOR)  # [m], provisional


def check_domain(d_abeam=None) -> list:
    """Problems with a proposed lateral domain radius; empty if it is valid."""
    d = DOMAIN_LATERAL if d_abeam is None else float(d_abeam)
    problems = []
    if d < DOMAIN_ABEAM_FLOOR:
        problems.append(
            f"d_abeam {d:.3f} m is below the sensor-resolution floor "
            f"{DOMAIN_ABEAM_FLOOR:.3f} m (= LIDAR_MIN_RANGE + B/2): the domain "
            f"would sit inside the sensor blind zone and r_dom becomes "
            f"unlearnable (02b section 3.1)")
    return problems

DOMAIN_RADIUS_DCPA = DOMAIN_LATERAL  # scales the DCPA feature: closest approach is mostly beam-on

PREDICTED_THRESHOLDS_M = predicted_thresholds()  # values at the current domain

# --- 9. Collision Risk Index -----------------------------------------------------------------
# Risk is 1 inside the ship domain, otherwise max(CPA term, distance term), after Waltz and
# Okhrin (2023).  The decay lengths follow the sensor range rather than the ship length.
CRI_DCPA_SCALE = 4.0                     # [m]
CRI_TCPA_SCALE_BEFORE = 20.0             # approaching the CPA [s]
CRI_TCPA_SCALE_AFTER = 6.0               # past the CPA [s]

CRI_ED_SCALE = 5.0  # distance term, needed when courses are nearly parallel [m]

CRI_BOW_CROSSING_GAIN = 1.3              # higher risk when the CPA is across the target's bow
CRI_BOW_CROSSING_HALF_DEG = 45.0

# --- 10. Encounter classifier ----------------------------------------------------------------

# Thresholds of Waltz and Okhrin (2023), with a wider head-on band.  Bearing: own ship to
# target; CT: angle between the headings.
HEAD_ON_BEARING_HALF_DEG = 10.0          # was 5.0 in the source table
HEAD_ON_CT_HALF_DEG = 10.0

CROSSING_STBD_MAX_DEG = 112.5
CROSSING_PORT_MIN_DEG = 247.5
OVERTAKING_CT_HALF_DEG = 67.5

BEING_OVERTAKEN_BEARING_MIN_DEG = 112.5  # stern arc
BEING_OVERTAKEN_BEARING_MAX_DEG = 247.5  # ... upper bound
# the target must be this much faster [m/s], provisional
BEING_OVERTAKEN_SPEED_MARGIN = 0.15 * U_REF

# Hysteresis of the classifier, shared by the observation and the reward
ENCOUNTER_HOLD_STEPS = steps_for(0.8)    # 0.8 s before a new class is adopted
ENCOUNTER_BEARING_HYSTERESIS_DEG = 3.0   # band around every threshold

# Order of the one-hot code; trained policies depend on it.  Both crossing sides share one
# class, because the own ship gives way to either.
ENCOUNTER_CLASSES = (
    "none",
    "head_on",
    "crossing",
    "overtaking",
    "being_overtaken",
)
N_ENCOUNTER_CLASSES = len(ENCOUNTER_CLASSES)
assert N_ENCOUNTER_CLASSES == 5

# --- 11. Target slot and observation scales --------------------------------------------------
N_MAX_TARGETS = 1                        # target ships in the observation

TARGET_FEATURES = 16                     # 15 features and a presence bit (OBSERVATION_SPEC.md)

D_SCALE = LIDAR_RANGE                    # distance scale [m]

TCPA_CLIP = 40.0                         # symmetric clip [s]

SPEED_SCALE = 2.0 * U_REF                # [m/s]

# DCPA is clipped at the sensor range, in domain radii
DCPA_CLIP_DOMAINS = LIDAR_RANGE / DOMAIN_RADIUS_DCPA

# --- 12. Policy architecture -----------------------------------------------------------------
# Feed-forward network; the target branch has its own small encoder.
SCENE_ENCODER_HIDDEN = 128
SLOT_ENCODER_HIDDEN = (64, 64)
SLOT_EMBED_DIM = 32

USE_RECURRENCE = False

# --- 13. Reward ------------------------------------------------------------------------------
# Dense terms are normalised to [-1, 0] (progress to [-1, 1]), so each weight is the largest
# contribution per step.  Rewards at the end of an episode:
R_COLLISION = -300.0
R_GOAL = 100.0

R_TIMEOUT = 0.0  # a timeout is truncated, so the value of the last state is bootstrapped

R_ESTOP = -20.0                          # charged once per emergency stop

# --- 13.1 Weights ----------------------------------------------------------------------------
# The weights were designed for a 0.1 s step; the scale keeps the same reward per second.
REWARD_DT_SCALE = UPDATE_RATE / DESIGN_DT  # 5.0
W_BND = 3.00 * REWARD_DT_SCALE           # channel boundary
W_DOM = 2.50 * REWARD_DT_SCALE           # target's ship domain
W_OBS = 2.20 * REWARD_DT_SCALE           # static obstacles
W_COL = 1.80 * REWARD_DT_SCALE           # COLREGs group
W_PF = 0.60 * REWARD_DT_SCALE            # path following
W_PROG = 0.30 * REWARD_DT_SCALE          # progress
W_SMOOTH = 0.10 * REWARD_DT_SCALE        # action smoothness
W_EXIST = 0.05 * REWARD_DT_SCALE         # time

# longest encounter for which a collision must stay the worst outcome
MAX_ENCOUNTER_STEPS = steps_for(10.0)

# --- 13.2 Path following, r_pf ---------------------------------------------------------------
# The cross-track error is divided by the local half-width of the water.
PF_GAMMA_E = 4.0                         # cross-track decay
PF_W_E = 0.70                            # share of the cross-track term; the rest is course
PF_OMEGA_LA = 0.25                       # look-ahead share of the course error

# Slowing down for a give-way vessel (Rule 8(e)) is not charged as poor path following: the
# speed reference drops by this factor.
U_REF_SLOW_FACTOR = 0.40

# Above U_REF * (1 + TOL) the path reward falls to zero over U_REF * SPAN.
PF_OVERSPEED_TOL = 0.20
PF_OVERSPEED_SPAN = 0.50

# --- 13.3 Safety geometry --------------------------------------------------------------------
# distance at which the boundary penalty begins [m]; below HEAD_ON_WALL_CLEARANCE - BREADTH / 2
D_SAFE = 0.35
D_OA = 0.60                              # decay length of the obstacle penalty [m]

# The own ship starts clear of the penalty band at the end of the corridor.
SPAWN_INSET_M = 0.5 * LOA + 0.15 + D_SAFE + 0.05  # 0.15 = ship.HULL_MARGIN

# The path stops short of the end edge, so the bow stays inside on the step that reaches the
# goal.
GOAL_END_INSET_M = max(0.0, 0.5 * LOA + 0.15 - GOAL_ALONG_DIST
                       + steady_speed(2.0 * CRUISE_RPM) * UPDATE_RATE + 0.05)

# An emergency stop (or slowing down) is the answer only if the target then passes the stopped
# ship at this distance, for the worst orientation of the hulls.
ESTOP_CLEAR_DCPA_M = 0.5 * LOA + 0.5 * BREADTH + 2.0 * 0.15 + D_SAFE  # about 1.76 m

STOP_TEST_DT_S = 0.05                    # step of the braking profile [s]

POLICY_SLOWDOWN_RPM = 0.0                # slowest the policy can command: coasting
SLOWDOWN_TEST_MAX_S = 20.0               # longest coasting profile [s]
R2_SLOWDOWN_TEST = "stop"  # "stop" (braking path) | "coast" (the policy's own slowdown)

LOW_SPEED_START_ZERO_SHARE = 0.5  # of the low-speed starts: from rest; the others below 0.5 U_NOM
D_CUT = 2.00                             # beyond this the obstacle penalty is zero [m]
OBS_SWATH_HALF_DEG = POOL_SWATH_HALF_DEG  # same arc as the pooled LiDAR

# --- 13.4 Progress, r_prog -------------------------------------------------------------------
# r_prog = clip(N_REF_PROG * advance / path length, -1, 1).  Derived from U_REF, so that the
# clip does not bind at cruise and slowing down costs no progress reward.
L_REF_PATH = 20.0                        # [m]
N_REF_PROG = L_REF_PATH / (U_REF * UPDATE_RATE)  # steps along the path at U_REF

# --- 13.5 Smoothness, r_smooth ---------------------------------------------------------------
# rudder change per step at the actuator's limit
KAPPA_DELTA = MAX_RUD_RATE_DPS * UPDATE_RATE / MAX_RUD_ANGLE
KAPPA_N = 0.30                           # throttle change scale, provisional
SMOOTH_W_N = 0.50                        # share of the throttle

# Rule 8(b) asks for one large alteration: the first steps of an encounter are charged at a
# reduced rate.
SIGMA_ENC = 0.25
N_FREE_STEPS = steps_for(2.0)            # 2.0 s

# --- 13.6 Encounter state machine ------------------------------------------------------------
T_ENGAGE = 25.0                          # TCPA within which an encounter starts [s]
KAPPA_ENG = 1.5  # DCPA below this multiple of the required distance starts it
KAPPA_REL = 2.5                          # DCPA above this multiple ends it
N_CLEAR_STEPS = steps_for(3.0)           # 3.0 s
N_SWITCH_STEPS = steps_for(1.0)          # unused: an active encounter keeps its class

# --- 13.7 COLREGs sub-weights and thresholds -------------------------------------------------
# Severity of each violation; the group is clipped at 1.
V_PORT_W = 0.55                          # turning the wrong way while giving way
V_BOW_W = 0.55                           # crossing ahead of the target
V_SIDE_W = 0.40                          # passing on the wrong side
V_HOLD_W = 0.45                          # not holding course and speed while standing on
V_R8_W = 0.50                            # late or insufficient action

R_REF = 0.20                             # yaw rate of full severity [rad/s], provisional
R_DEAD = 0.02                            # below this it is not a turn [rad/s], provisional
# heading held the wrong way since the start counts beyond this [deg], provisional
V_PORT_HEADING_DEAD_DEG = 5.0
V_PORT_LATCHED_RHO = True                # weigh the wrong turn by the peak risk of the encounter
# charge the held heading only where the usual turn has room
V_PORT_HEADING_NEEDS_ADMISSIBLE = False
BETA_BOW_DEG = 67.5                      # bow arc of the crossing-ahead term
R_HOLD = 0.05                            # yaw-rate tolerance while standing on [rad/s]
DU_HOLD = 0.10                           # speed tolerance while standing on [m/s], provisional
# The speed part keeps growing beyond DU_HOLD: +1 per SPAN of further change, up to CAP.
V_HOLD_GROWS = True
V_HOLD_EXCESS_SPAN = 0.10                # [m/s]
V_HOLD_CAP = 3.0                         # times full severity
T_EXTREMIS = 5.0  # TCPA below which the stand-on vessel may act (Rule 17(b)) [s]

# Rule 8: the smallest change of course or speed that counts as action, and the time left to act
DPSI_MIN_DEG = 20.0                      # [deg]
DU_MIN = 0.30 * U_REF                    # [m/s]
T_ACT = 15.0                             # [s]

U_MIN_REACHABLE = 0.20                   # lowest steady speed without reverse [m/s]

# --- 13.8 Open-water fallback ----------------------------------------------------------------
W_REF_OPEN_WATER = 10.0  # width used where there is no channel: the widest one trained [m]

# --- 14. Static obstacles --------------------------------------------------------------------
MAX_OBS = 3                              # static obstacles per episode, at most
OBSTACLE_SIZE = 1.0                      # [m]

TRAIN_OBS_COUNTS = [0, 1, 2, 3]
TRAIN_OBS_PROBS = [0.20, 0.25, 0.35, 0.20]

TRAIN_SCENARIO_MODES = ["normal", "target_side", "field_repair", "gate", "offpath"]
TRAIN_SCENARIO_PROBS = [0.40, 0.35, 0.15, 0.05, 0.05]

OBSTACLE_PATH_START_FRAC = 0.25
OBSTACLE_PATH_END_FRAC = 0.70
OBSTACLE_CENTER_PROB = 0.30
OBSTACLE_LATERAL_OFFSET_MIN = 0.25
OBSTACLE_LATERAL_OFFSET_MAX = 0.95

GATE_GAP_RANGE = (1.35, 2.25)
GATE_PATH_FRAC_RANGE = (0.35, 0.70)
GATE_CENTER_JITTER_ALONG = 0.45
GATE_CENTER_JITTER_LATERAL = 0.20
GATE_LATERAL_EXTRA = (0.05, 0.30)

FIELD_REPAIR_PATH_FRACS = (0.43, 0.66, 0.66)
FIELD_REPAIR_LATERALS = (0.0, +1.95, -1.95)
FIELD_REPAIR_FRAC_JITTER = 0.035
FIELD_REPAIR_LAT_JITTER = 0.25

TARGET_SIDE_PATH_FRAC_RANGE = (0.38, 0.68)
TARGET_SIDE_CORRIDOR_OFFSET_RANGE = (0.65, 1.05)
TARGET_SIDE_BLOCKED_OFFSET_RANGE = (1.40, 2.30)
TARGET_SIDE_ALONG_JITTER = 0.45
TARGET_SIDE_LATERAL_JITTER = 0.20
TARGET_SIDE_RIGHT_PROB = 0.50

OFFPATH_LATERAL_MIN = 1.4
OFFPATH_LATERAL_MAX = 3.2

# --- 15. Dynamic target ----------------------------------------------------------------------
TARGET_SPAWN_BEYOND_RANGE = True         # let the sensor pick it up as it approaches
TARGET_SPAWN_MARGIN = 1.0                # beyond LIDAR_RANGE [m]
# Must include speeds above cruise, or the own ship is never overtaken.
TARGET_SPEED_RANGE = (0.35 * U_REF, 1.35 * U_REF)  # [m/s]

TARGET_MATCH_RADIUS = LOA  # a track within this distance is "the target" (metrics only)

NO_TARGET_EPISODE_PROB = 0.25            # training episodes without a target

# targets that keep to their own starboard side, where holding course is right
TARGET_COMPLIANT_SPAWN_PROB = 0.5


# --- 16. Corridor and the out-of-corridor world ----------------------------------------------
# Corridor: hard limit for the own ship, invisible to the LiDAR.  Facility walls: seen by the
# LiDAR and removed by the boundary gate.
FACILITY_WALL_MARGIN = 1.5               # walls stand this far outside the basin [m]
SIMULATE_FACILITY_WALLS = True


CORRIDOR_LENGTH_M = MAP_HEIGHT           # length of the basin
SPAWN_SPAN_M = 21.0                      # usable length for spawning [m]
REF_PATH_LENGTH_M = L_REF_PATH           # 20 m, unchanged from Paper 2

# --- 16.1 Generator ranges -------------------------------------------------------------------
CORRIDOR_WIDTH_RANGE = (3.50, 10.00)     # [m]
CORRIDOR_WIDTH_VARIATION = (1.0, 1.8)    # widest / narrowest
CORRIDOR_WIDTH_CONTROL_POINTS = (2, 4)   # piecewise linear along the corridor
CORRIDOR_BEND_RANGE_DEG = (0.0, 60.0)    # total change of heading
CORRIDOR_BEND_MIN_DEG = 20.0             # smallest change that counts as a bend
CORRIDOR_BENDS = False                   # straight paths only; the bend code is kept for tests
STRAIGHT_REFERENCE_PATH = True
CORRIDOR_BEND_FRACTION = 0.40 if CORRIDOR_BENDS else 0.0  # share of episodes with a bend
CORRIDOR_BEND_CENTRE_FRAC = (0.30, 0.70)  # position of the bend along the corridor
CORRIDOR_BEND_SPAN_FRAC = 0.40           # share of the length it takes
PATH_OFFSET_FRAC_RANGE = (-0.30, 0.30)   # of the local half-width; positive = starboard
PATH_OFFSET_MEAN_FRAC = 0.12             # positive: Rule 9(a) keeps the vessel to starboard

# highest correlation between cross-track error and a boundary ray
BOUNDARY_DECORRELATION_MAX = 0.90

CORRIDOR_BASIN_MARGIN = 0.25             # slack when fitting a bend into the basin [m]

# --- 17. Scenario generator ------------------------------------------------------------------

ENCOUNTER_SAMPLE_CLASSES = ("head_on", "crossing", "overtaking",
                            "being_overtaken", "null", "no_target")

# --- 17.1 Class-conditional intervals --------------------------------------------------------
# Ranges per encounter class: heading intersection angle CT and speed ratio k = target / own.
CLASS_CT_DEG = {
    "head_on": (170.0, 190.0),
    "crossing": ((67.5, 175.0), (185.0, 292.5)),
    "overtaking": (-67.5, 67.5),
    "being_overtaken": (-67.5, 67.5),
    "null": (-20.0, 20.0),
}
CLASS_SPEED_RATIO = {
    "head_on": (0.70, 1.30),
    "crossing": (0.60, 1.40),
    "overtaking": (0.40, 0.55),          # slower targets cannot be told from static objects
    "being_overtaken": (1.50, 2.20),
    "null": (0.85, 1.15),
}
# The TCPA ranges below were written for this speed [m/s].
_TCPA_REF_SPEED = 0.55


def class_tcpa_range(name: str, u_nom: float = None) -> tuple:
    """Range of the TCPA at the start of an episode [s], scaled to the operating speed."""
    u = U_NOM if u_nom is None else float(u_nom)
    base = {
        "head_on": (12.5, 17.3),
        "crossing": (8.0, 15.0),
        "overtaking": (20.0, 32.0),
        "being_overtaken": (10.0, 16.0),
        "null": (0.0, 0.0),
    }[name]
    scale = _TCPA_REF_SPEED / max(u, 1e-6)
    return (base[0] * scale, base[1] * scale)


def class_spawn_range(name: str, k: float = None, u_nom: float = None) -> tuple:
    """Range of the distance at which a target starts [m].

    Only a head-on target can start outside sensor range; the other classes close too slowly
    for the length of the basin.
    """
    if name == "head_on":
        return (1.15 * LIDAR_RANGE_EFFECTIVE, 19.0)
    if name == "crossing":
        return (5.0, 10.0)               # limited by the basin's width
    if name == "overtaking":
        kk = 0.5 if k is None else float(k)
        return (6.0, min(12.0, 16.0 * (1.0 - kk)))
    if name == "being_overtaken":
        return (4.0, 6.0)                # water astern of the own ship's start
    if name == "null":
        return (8.0, 15.0)
    raise ValueError(f"unknown class {name!r}")


LIDAR_RANGE_EFFECTIVE = 12.0             # range the head-on spawn is based on [m], provisional

CLASS_DCPA_MAX = {                       # [m]
    "head_on": 2.0, "crossing": 2.5, "overtaking": 2.0,
    "being_overtaken": 2.0, "null": None,  # a null target passes wide instead (below)
}
NULL_MIN_DCPA = 4.0

# Being overtaken: DCPA starts at the distance where the hulls cannot touch, plus a margin, so
# that holding course is safe.
BEING_OVERTAKEN_BELOW_FLOOR_FRAC = 0.0   # share drawn below that distance
BEING_OVERTAKEN_FLOOR_MARGIN = D_SAFE    # [m]
BEING_OVERTAKEN_ABOVE_FLOOR_SPAN = 0.50  # [m]

# Targets that keep to the channel run nearly parallel to it, and stay inside up to the CPA.
CONFINED_CT_HALF_DEG = 10.0
CONFINED_CT_CLASSES = ("overtaking", "being_overtaken", "null")
CONFINED_TRACK_CHECK_DT_S = 0.5

# A crossing is accepted only if the own ship can still escape, by coasting to a stop or by
# turning, after a delay at cruise.
CROSSING_ESCAPE_DELAY_S = 1.5            # [s]
CROSSING_ESCAPE_TURN_DEG = 60.0          # size of the turn
CROSSING_ESCAPE_STOP_RPM = 0.0           # coasting
CROSSING_ESCAPE_TAIL_S = 6.0             # simulated beyond the TCPA [s]
CROSSING_ESCAPE_DT_S = 0.1               # physics step [s]
CROSSING_UNESCAPABLE_FRAC = 0.20         # share kept although no escape works (labelled)
NULL_TRACK_CHECK_S = 15.0                # [s]

# "null": a target on a similar course that never comes close; the right action is to hold.
CLASS_SAMPLE_WEIGHTS = {
    "head_on": 0.20, "crossing": 0.22, "overtaking": 0.16,
    "being_overtaken": 0.14, "null": 0.11, "no_target": 0.17,
}

GENERATOR_MAX_ATTEMPTS = 200             # draws before a scenario is given up

# --- 17.2 Static obstacles -------------------------------------------------------------------
OBSTACLE_CPA_GUARD_FRAC = 0.40           # share of the TCPA around the CPA kept free of panels
OCCLUSION_DURATIONS_S = (1.0, 2.0, 4.0)

# --- 17.3 Curriculum -------------------------------------------------------------------------
A31_STAGE3_WEIGHTS = False               # stage 3 draws crossings as often as head-ons
STAGE3_CROSSING_WEIGHTS = {"head_on": 0.35, "crossing": 0.35, "null": 0.15, "no_target": 0.15}

# width [m], classes and number of panels per stage; "p_basin": share of episodes in the full
# basin; "slant_max": largest slant of the path [deg] (None: no limit); "tcpa": "full" range
# or its "upper" half.
CURRICULUM_STAGES = {
    1: {"width": (8.0, 10.0), "vary": False, "bend": False,
        "classes": ("no_target",), "clutter": (0, 1), "tcpa": "full",
        "p_basin": 1.00, "slant_max": 6.0},
    2: {"width": (5.0, 10.0), "vary": True, "bend": CORRIDOR_BENDS,
        "classes": ("no_target",), "clutter": (0, 3), "tcpa": "full",
        "p_basin": 1.00, "slant_max": None},
    3: {"width": (7.0, 10.0), "vary": True, "bend": CORRIDOR_BENDS,
        "classes": ("head_on", "crossing", "null", "no_target"), "clutter": (0, 1),
        "tcpa": "upper", "p_basin": 0.85, "slant_max": None,
        "weights": STAGE3_CROSSING_WEIGHTS if A31_STAGE3_WEIGHTS else None},
    4: {"width": (4.5, 10.0), "vary": True, "bend": CORRIDOR_BENDS,
        "classes": ENCOUNTER_SAMPLE_CLASSES, "clutter": (0, 2), "tcpa": "full",
        "p_basin": 0.75, "slant_max": None},
    5: {"width": (3.5, 10.0), "vary": True, "bend": CORRIDOR_BENDS,
        "classes": ENCOUNTER_SAMPLE_CLASSES, "clutter": (0, 3), "tcpa": "full",
        "p_basin": 0.75, "slant_max": None},
}
CROSSING_PORT_SHARE_TRAINING = 0.60      # training crossings that come from port

# A narrower channel is drawn only for the classes whose rule depends on its width.
DEFAULT_GEOMETRY_MODE = "basin"
CHANNEL_CLASSES = ("head_on", "crossing", "overtaking")

# --- 17.4 Basin mode -------------------------------------------------------------------------
# Basin: the path is straight between a fixed start line and goal line, with both x drawn
# independently, as in Paper 2.
GEOMETRY_MODES = ("basin", "channel")
BASIN_NAV_INSET_M = D_SAFE + 0.05        # navigable area: the basin shrunk by this [m]
BASIN_START_Y = START_Y                  # [m]
BASIN_GOAL_Y = MAP_HEIGHT - GOAL_Y_MARGIN  # [m]
BASIN_X_RANGE = (2.5, 7.5)               # [m]
BASIN_H_SIDE_CLIP = (0.60, 5.00)         # clip of the clearance to each side [m]
BASIN_BEING_OVERTAKEN_START_S = 6.0 + 0.5 * LOA  # starts further along the path, for water astern

CHANNEL_NARROW_EDGE_M = 4.26             # below this only classes that depend on the width [m]
CHANNEL_MIN_WIDTH_BY_CLASS = {"null": CHANNEL_NARROW_EDGE_M,
                              "being_overtaken": CHANNEL_NARROW_EDGE_M}

# --- 17.5 Static feasibility (Paper 2's A* filter) -------------------------------------------
# Every layout must leave a route: A* on a grid, with inflated walls and panels, and a route no
# longer than MAX_ROUTE_RATIO times the path.  A failed layout is redrawn, then thinned.
FEASIBILITY_GRID_M = 0.25
FEASIBILITY_WALL_INFLATION_M = 0.5 * VESSEL_WIDTH + 0.15  # 0.15 = ship.HULL_MARGIN
FEASIBILITY_OBSTACLE_INFLATION_M = FEASIBILITY_WALL_INFLATION_M + 0.05
FEASIBILITY_MAX_ROUTE_RATIO = 2.25
FEASIBILITY_REDRAWS = 20
# (share of the training budget, stage)
CURRICULUM_STAGE_FRACTIONS = ((0.00, 1), (0.08, 2), (0.18, 3), (0.32, 4), (0.50, 5))
CURRICULUM_STAGE_STEPS = CURRICULUM_STAGE_FRACTIONS

# Values that wait for a basin measurement
DEFERRED_TODOS = {
    "04-1": "w_wall from measured pose drift -- basin session 1 (B4); nominal 0.65 m",
    "04-2": "D_max effective, black-wall side -- basin session 1; nominal 12.0 m",
}

NO_TARGET_TRAINING_FRACTION = (0.15, 0.20)

# --- 18. Evaluation suite --------------------------------------------------------------------
# --- 18.1 Width thresholds -------------------------------------------------------------------
W_WALL = HEAD_ON_WALL_CLEARANCE          # [m], provisional

RHO_POSE_DRIFT = 0.0101                  # pose drift in the overtaking margin [m/s], provisional

# --- 18.2 Study 1 ----------------------------------------------------------------------------
STUDY1_WIDTHS_M = (10.0, 8.0, 7.0, 6.0, 5.0, 4.5, 4.0, 3.5)  # width sweep [m]
STUDY1_BASE_CONSTELLATIONS = 12

# --- 18.3 Tier B strata ----------------------------------------------------------------------
TIER_B_EPISODES_PER_CELL = 20            # 48 cells x 20 = 960 episodes
TIER_B_BEHAVIOURS = ("cv", "re", "nc")
TIER_A_ROLLOUTS = 10
AROUND_THE_CLOCK_SPOKES = 24
AROUND_THE_CLOCK_WIDTHS_M = (10.0, 6.0, 4.26)

# --- 18.4 Study 2 ----------------------------------------------------------------------------
STUDY2_MULTIPLIERS = (0.0, 0.5, 1.0, 2.0, 4.0)
STUDY2_AXES = ("pose_drift", "dropout_rate", "occlusion_duration",
               "velocity_noise")

# --- 18.5 Seed namespaces --------------------------------------------------------------------
# Seeds never overlap, so no evaluation scenario is seen in training.
SEED_NAMESPACES = {
    "training": (0, 99_999),
    "development": (200_000, 209_999),
    "frozen_eval": (300_000, 309_999),
    "study1": (400_000, 409_999),
    "study2": (500_000, 509_999),
}

SUITE_VERSION = "3.0"                    # changes with every change of the generator
