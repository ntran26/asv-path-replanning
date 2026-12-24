# RL policy: perception, encounters and the observation

Code reference for the chain that turns a LiDAR scan and an estimated pose into the policy's
70-value observation:

| File | Role |
| --- | --- |
| `src/tracking.py` | clustering, the Kalman-filter tracker, and the static/dynamic decision |
| `src/cpa_cri.py` | closest-point-of-approach geometry, the ship domain, and the collision risk index |
| `src/encounter.py` | COLREGs encounter classification, with hysteresis |
| `src/colregs/geometry.py` | CPA products, channel room, and whether the compliant turn fits |
| `src/colregs/context.py` | the per-target encounter context and its engagement state machine |
| `src/observation.py` | assembling the observation |
| `src/features_extractor.py` | the network layer that encodes the observation for the policy |

All under `asv-lidar/static_dynamic_obstacles/`. The sensors are described in
`rl_policy_vessel_sensors.md`, and the environment that calls this chain in `rl_policy_env.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Turn sensor data into the 70 numbers the policy reads. |
| **Input** | 720 LiDAR ranges [m], the estimated pose, the measured motion and the map |
| **Output** | the observation, in six branches; the tracks and the encounter contexts |
| **Used by** | the environment, the reward, the safety layer and the field bridge |
| **Read first** | [rl_policy_vessel_sensors.md](rl_policy_vessel_sensors.md) |
| **Read next** | [rl_policy_reward.md](rl_policy_reward.md) |

## Contents

1. The perception pipeline
2. Tracking (`tracking.py`)
3. CPA, ship domain and risk (`cpa_cri.py`)
4. Encounter classification (`encounter.py`)
5. The COLREGs package (`colregs/`)
6. The observation (`observation.py`)
7. The feature extractor (`features_extractor.py`)
8. Glossary

---

## 1. The perception pipeline

```text
 raw scan (720) ──▶ gate (boundary_raycast.gate_beams) ──▶ pooled sectors c_t (27)      → "lidar"
                          │
                          ▼
                     cluster (segment_scan) ──▶ track (Tracker: Kalman filter, association)
                                                   │
                                                   ▼
                              static or dynamic? (free-space motion evidence)
                                                   │ dynamic tracks
                                                   ▼
                              EncounterContext per track (ContextManager):
                              class, CPA, risk, engagement latch, admissibility
                                                   │
                                                   ▼
                              observation: target slot (16) + context (12) + previous action (2)
 map + estimated pose ──▶ boundary rays (7) → "boundary"; path errors (3) → "path"; ego (3) → "ego"
```

One **encounter context** per target and step is shared by three consumers: the observation, the
reward and the metrics. None of them recomputes the class or the CPA on its own. If two consumers
disagreed at a threshold, the policy would be penalised for a role it was never shown.

The context deliberately mixes three kinds of input:

| Group | Source | Why |
| --- | --- | --- |
| Class, DCPA, TCPA, the gates | **perceived** (the tracker) | the policy is never penalised for a role it was not shown |
| True range, true DCPA, true class | **ground truth** (simulation only, the reward) | the policy pays for hitting things whether or not it saw them |
| Room for the compliant turn | **the map** | where the vessel fits is a physical fact |

The ground-truth fields reach only the reward, which exists only in training. The policy itself
reads only the observation, which carries perceived and map information.

---

## 2. Tracking (`tracking.py`)

### 2.1 Why tracking

The pooled sectors cannot tell a wall 4 m away from a vessel closing at 1 m/s from 4 m away. The
tracker estimates each object's velocity, which the encounter logic needs.

Steps:

1. gate (outside this module);
2. cluster the remaining returns;
3. lift them into the world frame with the **estimated** pose, from the **sensor's** position;
4. associate clusters with tracks;
5. estimate each track's velocity with a Kalman filter;
6. classify static or dynamic.

The pipeline is biased toward **under**-detection: taking a static panel for a vessel is a false
positive with COLREGs consequences, and can trigger an emergency stop.

### 2.2 Clustering

@code static_dynamic_obstacles/src/tracking.py | _next_track_id | _MAX_LATERAL_BEAMS

Process-wide counters give tracks and scans unique identifiers. `_MAX_LATERAL_BEAMS` caps a check
in section 2.4.

@code static_dynamic_obstacles/src/tracking.py::scan_to_points

Converts each return to a world point: bearing b relative to heading ψ at range r, from sensor
position (x, y), gives $(x + r\sin(\psi + b),\ y + r\cos(\psi + b))$. No-returns are dropped.

@code static_dynamic_obstacles/src/tracking.py::sensor_origin

The LiDAR sits 0.86 m ahead of the vessel's reference point. Lifting from the reference point
instead would make every static object appear to move by 0.86 m per radian of heading change.

@code static_dynamic_obstacles/src/tracking.py::Cluster

A cluster's centroid, its world points, and the sensor position they were seen from. The extra
methods let a cluster be used where a plain centroid array is expected.

@code static_dynamic_obstacles/src/tracking.py::segment_scan

**Adaptive-breakpoint segmentation.** The scan is already ordered by bearing, so clustering is one
pass. Two consecutive returns join the same cluster when:

- they are on adjacent beams (a skipped beam is a no-return between them, itself a sign of a gap);
- they are closer than ε + the arc one beam subtends at that range, $\varepsilon + \theta r$. At 0.5°
  that arc is 1.7 cm at 2 m and 14 cm at 16 m, so a fixed threshold would either split distant
  objects or merge near ones.

A cluster spanning the ±180° seam is rejoined. Clusters with fewer than 4 points are discarded
(a rope gives 1–2).

### 2.3 Hull fitting (diagnostic)

@code static_dynamic_obstacles/src/tracking.py::hull_fit_centre

A centroid sits on the visible faces, up to half a hull length toward the sensor. This function
fits a known-size rectangle (1.725 m × 0.50 m) to the points:

1. **L-shape fit** (Zhang et al. 2017): try orientations every 2° over 0–90°. For each, score how
   close every point lies to the nearest edge of the bounding rectangle in that orientation (the
   sum of 1 / distance), and keep the best.
2. Decide which axis is the length: from the track's course if known, otherwise the longer extent.
   Too short a cluster gives no answer.
3. For each axis, complete the extent to the known size **away from the sensor**, since the unseen
   faces are the far ones. An end cut off by the 1 m dead zone is not a real end, so the other end
   anchors the fit.

The tracker feeds centroids (`TRACK_MEASUREMENT = "centroid"`). The fit is computed for diagnostics
and an optional stop-test view, both off in the baseline.

@code static_dynamic_obstacles/src/tracking.py::cluster_scan

### 2.4 Free-space motion evidence

@code static_dynamic_obstacles/src/tracking.py::ScanFrame.from_scan

One revolution, as the motion test needs it: the sensor origin, heading, all ranges and world
points. It is built from the **raw** scan, walls included, because a ray that ends on a wall has
passed through everything in front of it.

@code static_dynamic_obstacles/src/tracking.py::ScanFrame.passes_through

For each point: did this scan's rays go **clearly beyond** it (by at least `tol`)?

1. The point's range ρ and bearing are computed relative to the sensor, and the nearest beam found.
2. Points inside the 1 m dead zone are unknown (false).
3. The beam toward the point must have **returned** from beyond ρ + tol. An empty beam certifies
   nothing, because the sensor reports nothing inside 1 m and dark surfaces may not return.
4. Every beam within the angle $\arctan(tol/\rho)$ either side must also reach beyond ρ + tol, so
   the result survives a pose error of `tol` in any direction, not only along the ray.

@code static_dynamic_obstacles/src/tracking.py::ScanFrame.explains

For each point: did this scan have a return within `radius` of it? The scan's points are first
narrowed to the bounding box of the query, then the nearest distances are computed in one array
operation.

@code static_dynamic_obstacles/src/tracking.py::MotionEvidence

@code static_dynamic_obstacles/src/tracking.py::motion_evidence

Between a track's observation now and its observation 2 s ago:

- **appear**: a current point where the old scan's rays passed clearly through, and the old scan had
  no return near it. Something now occupies space that was seen to be empty.
- **vacate**: an old point where the current scan's rays pass clearly through, and the current scan
  has no return near it. Something left space that is now seen through.

A static solid can do neither from any viewpoint: a ray through a point of its boundary would have
hit it. A face newly revealed was hidden, not empty, so it does not count. The update counts as
moving with at least 3 violations, making up at least 10 % of the points compared.

### 2.5 The Kalman filter: `Track`

@code static_dynamic_obstacles/src/tracking.py::Track.__init__

The state is $[x, y, v_x, v_y]$ with covariance P, initialised at the detection with zero velocity
and a velocity variance of 0.5 (m/s)². Also held:

- hit, miss and age counts, and the longest run of misses;
- the observation slot;
- the velocity noise of the robustness study;
- the hull-fit offset;
- the motion classifier's state: the recent points history and the evidence and quiet runs.

@code static_dynamic_obstacles/src/tracking.py | def position | return self.hits >=

Position, velocity (with any injected noise), speed, the course of the velocity (atan2(vx, vy),
compass), and `confirmed`: at least 2 hits.

@code static_dynamic_obstacles/src/tracking.py::Track._matrices

The **constant-velocity model**: position advances by velocity × dt,

$$F = \begin{bmatrix}1 & 0 & dt & 0\\ 0 & 1 & 0 & dt\\ 0 & 0 & 1 & 0\\ 0 & 0 & 0 & 1\end{bmatrix}$$

The process noise Q models a random acceleration held constant over each step (variance q = 0.1²).
Per axis its block is $q\begin{bmatrix}dt^4/4 & dt^3/2\\ dt^3/2 & dt^2\end{bmatrix}$.

@code static_dynamic_obstacles/src/tracking.py::Track.predict

Prediction: $x \leftarrow Fx$, $P \leftarrow FPF^\top + Q$.

@code static_dynamic_obstacles/src/tracking.py::Track.update

Correction with a position measurement z, where H picks the position out of the state and
R = 0.05² I:

$$y = z - Hx,\quad S = HPH^\top + R,\quad K = PH^\top S^{-1},\quad x \leftarrow x + Ky,\quad P \leftarrow (I - KH)P$$

K, the Kalman gain, weighs the measurement against the prediction by their uncertainties.

@code static_dynamic_obstacles/src/tracking.py::Track.mark_missed

@code static_dynamic_obstacles/src/tracking.py::Track.set_velocity_noise

@code static_dynamic_obstacles/src/tracking.py::Track.update_motion_class

The original speed-based classifier, kept as the ablation: dynamic above 0.15 m/s, back to static
below 0.08 m/s, each change held for 2 steps.

@code static_dynamic_obstacles/src/tracking.py::Track.apply_evidence

The free-space classifier's **asymmetric hysteresis**: promote to dynamic after 2 consecutive
moving updates (0.8 s); demote after 4 consecutive quiet ones (2 s).

### 2.6 The tracker

@code static_dynamic_obstacles/src/tracking.py::Tracker.__init__

A **nearest-neighbour** tracker. At one target, the more elaborate probabilistic association
methods offer nothing once returns from beyond the boundary are gated out. Detection dropout and
velocity noise are the robustness-study degradations, zero by default. The last 5 scans are kept
for the motion test.

@code static_dynamic_obstacles/src/tracking.py::Tracker.update

One step:

1. apply any detection dropout;
2. **predict** every track over dt (more than one step after a lost frame);
3. **associate** detections with tracks;
4. **update** each matched track with its measurement, recording the hull fit;
5. mark unmatched tracks as missed;
6. for matched tracks, compute the **motion evidence** against their observation of 2 s ago, and
   add the new points to their history;
7. start a new track for every unmatched detection;
8. drop tracks with more than 3 misses, draw each track's velocity noise, and run the speed
   classifier where the free-space one cannot;
9. store this scan, and return the confirmed tracks.

@code static_dynamic_obstacles/src/tracking.py::Tracker._evidence

The track's oldest stored observation inside the window, paired with that scan, against now.

@code static_dynamic_obstacles/src/tracking.py::Tracker._fit

@code static_dynamic_obstacles/src/tracking.py::Tracker._measure

The measurement fed to the filter: the centroid (baseline), or with hull fitting, the centroid plus a
learned offset to the fitted centre, blended 50/50 with each new fit.

@code static_dynamic_obstacles/src/tracking.py::Tracker._apply_dropout

@code static_dynamic_obstacles/src/tracking.py::Tracker._draw_velocity_noise

@code static_dynamic_obstacles/src/tracking.py::Tracker._associate

**Greedy nearest-neighbour association:**

1. Compute the distance between every track's predicted position and every detection.
2. Take the pairs in order of increasing distance (`argsort` over the whole matrix), skipping any
   track or detection already used.
3. Stop at the first pair beyond the gate (0.70 m): every later pair is further.

The result is stable and easy to inspect, and at one target it agrees with the optimal assignment.

@code static_dynamic_obstacles/src/tracking.py | def confirmed_tracks | return detection

Confirmed, dynamic (the target branch) and static (left to the sector branch) tracks.

---

## 3. CPA, ship domain and risk (`cpa_cri.py`)

@code static_dynamic_obstacles/src/cpa_cri.py::cpa

With relative position p = p_TS − p_OS and relative velocity v = v_TS − v_OS, and both vessels
holding course and speed:

$$TCPA = -\frac{p\cdot v}{|v|^2},\qquad DCPA = |p + v\,TCPA|$$

A positive TCPA means the closest approach is ahead; a negative one means it has passed and the
range is opening. Without relative motion, the closest approach is now.

@code static_dynamic_obstacles/src/cpa_cri.py::relative_bearing_deg

@code static_dynamic_obstacles/src/cpa_cri.py::heading_intersection_deg

- `relative_bearing_deg`: the bearing α of the target from the own ship, relative to its heading,
  in [0°, 360°) (0 ahead, 90 abeam to starboard).
- `heading_intersection_deg`: CT, the target's heading minus the own ship's (180 reciprocal, 0 the
  same course).

@code static_dynamic_obstacles/src/cpa_cri.py::domain_scale

The **ship domain** is two half-ellipses sharing the lateral semi-axis: 3.14 m ahead, 1.57 m astern,
1.25 m abeam. At bearing a, with the ahead and abeam components cos a and sin a, the radius is

$$R(a) = \Bigl[(\cos a / L)^2 + (\sin a / W)^2\Bigr]^{-1/2}$$

with L the fore or aft semi-axis and W the lateral one.

@code static_dynamic_obstacles/src/cpa_cri.py::distance_to_domain

@code static_dynamic_obstacles/src/cpa_cri.py::inside_domain

The distance from the domain's boundary to the target (0 inside), and whether it is inside.

@code static_dynamic_obstacles/src/cpa_cri.py::bow_crossing_factor

Risk is raised when the own ship lies across the target's bow: ×1.3 dead ahead of it, tapering
linearly to ×1 at 45° off its bow. Crossing ahead is more dangerous than astern at the same
distance.

@code static_dynamic_obstacles/src/cpa_cri.py::cri

The **collision risk index** in [0, 1]:

- 1 if the target is inside the ship domain;
- otherwise the larger of:
  - $CR_{CPA} = e^{-DCPA_{eff}/4}\,e^{-|TCPA|/T}\times$ the bow factor, where $DCPA_{eff}$ is the
    DCPA less the domain radius, and T is 20 s before the closest approach and 6 s after, so the
    risk falls quickly once it has passed;
  - $CR_{ED} = e^{-d/5}$, with d the distance to the domain. This covers vessels on near-parallel
    courses, whose closest approach is far away in time although they are close now, the normal
    case in a channel.

---

## 4. Encounter classification (`encounter.py`)

### 4.1 Classes and their obligations

| Class | Governing rule | Own-ship obligation |
| --- | --- | --- |
| none | — | follow the path |
| head-on | Rule 14 | alter to starboard, if the width allows |
| crossing | Rules 15, 16, 9(b) | give way, from either side |
| overtaking | Rules 13, 16, 9(e) | keep clear of the vessel being overtaken |
| being overtaken | Rules 13, 17(a)(i) | hold course and speed |

The thresholds follow Waltz & Okhrin (2023), with three changes:

- port and starboard crossings are one class (Rule 9(b));
- the head-on band is widened to ±10°;
- the "being overtaken" class is added.

@code static_dynamic_obstacles/src/encounter.py | # Public | return a

- The class names, in the frozen one-hot order.
- The crossing side labels, which the reward needs but the observation does not.
- `_in_arc(angle, lo, hi, widen)` tests whether an angle lies on the clockwise arc from lo to hi,
  allowing for the wrap at 360° (350° to 10° contains 355°). `widen` enlarges the arc at both
  ends, for the hysteresis.

### 4.2 The classifier

@code static_dynamic_obstacles/src/encounter.py::classify

With α the bearing of the target from the own ship, β the bearing of the own ship from the target,
and CT the heading difference:

1. **Rule 13 first** (overtaking overrides the crossing rules), when the courses are near-parallel
   (CT within ±67.5° of 0):
   - **overtaking:** the own ship is in the target's stern arc (β in 112.5°–247.5°) and faster by
     more than the margin;
   - **being overtaken:** the target is in the own ship's stern arc (α in 112.5°–247.5°) and faster
     by more than the margin.
2. **Head-on:** the target is within ±10° of the bow and the courses are within ±10° of reciprocal.
3. **Crossing:** the target is on the starboard bow and crossing left to right, or on the port bow
   and crossing right to left.
4. Otherwise **none**.

The `sticky` class has its bands widened by `widen`, so a class already held does not flicker at its
own boundary.

@code static_dynamic_obstacles/src/encounter.py::_crossing_starboard

@code static_dynamic_obstacles/src/encounter.py::_crossing_port

@code static_dynamic_obstacles/src/encounter.py::crossing_side

@code static_dynamic_obstacles/src/encounter.py::one_hot

### 4.3 Hysteresis: `EncounterClassifier`

@code static_dynamic_obstacles/src/encounter.py::EncounterClassifier

Two mechanisms keep the class stable, with state kept per track:

- **sticky bands:** the class currently held is re-tested with its bands widened by 3°;
- **hold steps:** a different class must persist for 2 consecutive updates (0.8 s) before it is
  adopted.

It also records the **classification latency**: the step at which a track first received a class
other than none.

---

## 5. The COLREGs package (`colregs/`)

@code static_dynamic_obstacles/src/colregs/__init__.py | from encounter

The package re-exports the classifier from `encounter.py` (one definition of the bands) and the
context classes.

### 5.1 Geometry (`colregs/geometry.py`)

@code static_dynamic_obstacles/src/colregs/geometry.py::d_req

The **required separation** of two identical vessels abeam: twice the abeam domain, 2.50 m, centre
to centre.

@code static_dynamic_obstacles/src/colregs/geometry.py::body_offset

A point in a vessel's body frame: ahead = Δx sin ψ + Δy cos ψ, starboard = Δx cos ψ − Δy sin ψ.

@code static_dynamic_obstacles/src/colregs/geometry.py::cpa_products

DCPA and TCPA, plus two quantities evaluated **at the projected closest approach**:

- `y_rel_cpa`: the target's lateral offset from the own ship then, positive to starboard. It says
  which side they will pass on;
- `beta_cpa`: the bearing of the own ship from the target then (near 0 means crossing its bow).

It also returns the present bearing, CT and range.

@code static_dynamic_obstacles/src/colregs/geometry.py::sigma_bow

The severity of crossing ahead of the target, smooth in the bearing:

$$\sigma_{bow} = \operatorname{clip}\!\left(\frac{\cos\beta_{CPA} - \cos 67.5°}{1 - \cos 67.5°},\ 0,\ 1\right)$$

It is 1 dead ahead of the target and 0 at the edge of its bow arc. A sharp beam test would put a
jump in the reward where crossing geometries cluster.

@code static_dynamic_obstacles/src/colregs/geometry.py::channel_room

The distance from the own ship's centre to the channel's limits on each side, **minimised over the
passage from now to the closest approach**. Nine stations are sampled along the path, carrying the
present cross-track offset forward, and at each a ray is cast to starboard and to port. A turn that
fits now but not by the closest approach does not count (Rule 8(b)).

@code static_dynamic_obstacles/src/colregs/geometry.py::obstacle_room

The same for perceived static obstacles beside the passage (an optional switch, off in the
baseline). Each point is placed on the path by its nearest vertex and lateral offset, and the
nearest points on each side within the passage limit the room.

@code static_dynamic_obstacles/src/colregs/geometry.py::usable_room

@code static_dynamic_obstacles/src/colregs/geometry.py::lateral_deficit

The **admissibility predicate**:

$$\Delta y_{req} = \max(0,\ d_{req} - DCPA),\qquad r_{stbd} = d_{bnd,stbd} - B/2 - c_{wall}$$

The starboard turn is admissible when $r_{stbd} \ge \Delta y_{req}$, and likewise to port. A pass
already clear of the required separation needs no alteration at all.

### 5.2 The encounter context (`colregs/context.py`)

@code static_dynamic_obstacles/src/colregs/context.py | # Engagement | return int

- The three engagement states: idle, engaged, clearing.
- The give-way classes.
- **The compliant turn sense**, as a lookup table:

| Class | Sense |
| --- | --- |
| head-on | +1 (starboard) |
| crossing from starboard | +1 (pass astern of it) |
| crossing from port | −1 (port, to pass astern of it) |
| overtaking | −1 (pass to port of the target) |
| being overtaken, none | 0 (hold course) |

There is no global rule that "port turns are penalised" anywhere in the code, because overtaking
requires one.

@code static_dynamic_obstacles/src/colregs/context.py::EncounterContext

Everything known about one target at one step:

- **perceived:** class, bearing, CT, DCPA, TCPA, risk, the CPA products, range, target speed, the
  domain distances, relative speed, and the own surge;
- **latched at engagement:** the state, the own heading, surge and step at engagement, and the
  compliant turn sense;
- **admissibility, from the map:** which turns fit, the room on each side, the deficit, and the
  share of the required separation still owed (`a_req`);
- **ground truth** (reward and metrics only): true range, true DCPA, true class, crossing side;
- **gates:** ρ (proximity), its peak since engagement, engaged, in extremis.

Derived properties:

- `turn_admissible`: whether the compliant turn fits, read off the sense;
- `gives_way` and `misclassified` (perceived class differs from the true one);
- `dcpa_if_stopped`: the target's closest approach along the own ship's braking path
  (`stopping.dcpa_over_stop`), and `stop_clears`: whether that reaches the 1.76 m clearance;
- `dcpa_if_slowed` and `slowdown_clears`: the same for the policy's own coasting slowdown.

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager.__init__

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager.update

Builds this step's contexts:

1. Latches of tracks that no longer exist are forgotten.
2. **The class is judged against the path's course, not the momentary heading** (decision A19), so
   the own ship's compliant alteration cannot re-label the encounter.
3. For each track: build the context, attach the admissibility, advance the engagement state, attach
   the gates.

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager.attach_truth

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager._path_heading

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager._build

Classifies (with hysteresis) against the path course, computes the CPA products from the real
heading and velocities, and fills the perceived fields: risk, domain distances, relative speed and
crossing side.

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager._attach_stop_view

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager._attach_truth

Pairs the track with the **nearest** true target within one hull length. Pairing by list position
would quietly turn a phantom track into the real target. An unpaired track keeps infinite true
values, so a safety term reading them adds nothing.

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager._attach_admissibility

1. The deficit $\Delta y_{req}$, and $a_{req} = \Delta y_{req}/d_{req}$.
2. Without a boundary (open water), both turns are admissible.
3. Otherwise: the passage runs from here over TCPA × surge; the channel room is minimised over it
   (and the obstacle room, if switched on); and each side's usable room is compared with the
   deficit, through the hysteresis below.

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager._hysteretic

A ±0.15 m dead band on the margin (room − deficit): admissible above +0.15 m, inadmissible below
−0.15 m, unchanged in between. Without it, a vessel exactly at the width where a turn just fits
would flip the answer every step.

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager._advance_state

**The engagement state machine:**

```text
 IDLE ──(class not none, 0 < TCPA ≤ 25 s, DCPA < 1.5 d_req)──▶ ENGAGED
 ENGAGED ──(TCPA < 0 or DCPA > 2.5 d_req)──▶ CLEARING
 CLEARING ──(risk returns)──▶ ENGAGED  (the original latch restored)
 CLEARING ──(passed, range > d_req, held 3 s)──▶ IDLE
```

At engagement, the class, crossing side, turn sense, heading, surge and step are **latched**, and
they stand until the encounter clears (decision A20). The encounter is decided when risk of
collision first develops; re-deciding it from close-range angles let tracker noise turn a head-on
into a crossing and flip the turn sense. While latched, the context reports the latched values.

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager._engage

@code static_dynamic_obstacles/src/colregs/context.py::ContextManager._attach_gates

- **ρ**, the proximity gate every COLREGs severity is multiplied by:
  $\rho = \operatorname{clip}(1 - DCPA/(1.5\,d_{req}),\ 0,\ 1)$.
- Its **peak since engagement**, so a manoeuvre that opens the DCPA cannot lower the weight of its
  own violation.
- **In extremis:** DCPA below $d_{req}$ and the closest approach under 5 s away.

---

## 6. The observation (`observation.py`)

### 6.1 Layout

| Branch | Contents | Size |
| --- | --- | --- |
| `lidar` | pooled sector closeness of every gated return: panels and the target hull alike | 27 |
| `boundary` | the 7 virtual boundary rays, as closeness | 7 |
| `ego` | surge u, sway v, yaw rate r | 3 |
| `path` | cross-track error, course error, look-ahead course error | 3 |
| `target` | 15 target features + a presence bit | 16 |
| `context` | 12 encounter-memory features + the previous executed action (2) | 14 |
| **total** | | **70** |

The order of every element is frozen. Every checkpoint depends on it.

@code static_dynamic_obstacles/src/observation.py | # Per-slot | NORMALISED_CONTEXT_INDICES

The target slot's 16 features and the 12 context features, by name:

| # | Target feature | Value |
| --- | --- | --- |
| 0 | distance to domain | clip(d / 16 m, 0, 1) |
| 1, 2 | bearing sin, cos | of α |
| 3, 4 | CT sin, cos | of CT |
| 5 | target speed | / (2 U_REF) |
| 6 | relative speed | / (2 U_REF) |
| 7 | DCPA | in domain radii, clipped at 12.8, scaled to [0, 1] |
| 8 | TCPA | clipped to ±40 s, scaled to [−1, 1] |
| 9 | risk index | [0, 1] |
| 10–14 | class one-hot | none, head-on, crossing, overtaking, being overtaken |
| 15 | presence | 1 if the slot holds a target |

| # | Context feature | Value |
| --- | --- | --- |
| 0, 1 | engaged, clearing | 0/1 |
| 2 | compliant turn sense | −1, 0, +1 |
| 3 | heading change since engagement | / 180° |
| 4 | speed change since engagement | / (2 U_REF) |
| 5 | compliant turn admissible | 0/1 |
| 6 | slowdown clears | 0/1 |
| 7 | admissibility known | 0/1 |
| 8 | action required (`a_req`) | [0, 1] |
| 9 | proximity gate ρ | [0, 1] |
| 10 | in extremis | 0/1 |
| 11 | engagement age | / 25 s |

Angles enter as sine and cosine, so the jump between +180° and −180° is not a discontinuity the
network must learn around. The **presence bit** is essential: zero is a legitimate bearing and
relative speed, so an empty slot of zeros would read as a target on top of the vessel.

@code static_dynamic_obstacles/src/observation.py::branch_feature_names

@code static_dynamic_obstacles/src/observation.py | TARGET_DIM | })

`observation_space` declares each branch's shape and limits for Gymnasium: [0, 1] for the lidar and
boundary branches, [−1, 1] for the others. The total is 70 at one slot.

### 6.2 Features

@code static_dynamic_obstacles/src/observation.py::slot_features

A pure read of the encounter context, in the frozen order, with the scalings above. The observation
does not recompute the encounter.

@code static_dynamic_obstacles/src/observation.py::context_features

The encounter memory the reward also reads, so the policy can see the obligation it is scored on.
The heading and speed changes and the age count only while the encounter is latched. Only perceived
state, the map and the encounter history enter; no ground truth.

### 6.3 Slots

@code static_dynamic_obstacles/src/observation.py::SlotManager

Assigns tracks to the fixed slots and keeps each assignment until the track is lost, so the
observation changes only at real events. With one slot this is "the first target acquired keeps the
slot". The rest is a hook for several targets: free slots go to the highest-risk targets, and a full
board is contested only by a riskier newcomer.

### 6.4 Assembly

@code static_dynamic_obstacles/src/observation.py::ObservationBuilder.__init__

The builder **owns** the context manager, and the reward reads the contexts back from it. The
observation cannot be built without the contexts, so the reward always sees exactly the ones the
observation used.

@code static_dynamic_obstacles/src/observation.py | def encounters( | return {track_id: ctx.crossing_side

@code static_dynamic_obstacles/src/observation.py::ObservationBuilder.build

1. Build this step's contexts.
2. Assign the slots by risk.
3. Fill each occupied slot's target and context features; empty slots stay zero (presence 0).
4. Assemble the branches:
   - `ego`: u / (2 U_REF), v / (2 U_REF), r / 180°/s, each clipped to [−1, 1];
   - `path`: the cross-track error over the normalising width, and the course and look-ahead course
     errors over 180°;
   - `context`: the context features plus the previous **executed** action, clipped to [−1, 1].

@code static_dynamic_obstacles/src/observation.py::split_target

---

## 7. The feature extractor (`features_extractor.py`)

Stable-Baselines3 (SB3) policies first pass the observation through a **feature extractor**, then
through the actor and critic networks (two layers of 256 units here). This extractor:

- concatenates `lidar`, `boundary`, `ego`, `path` and the previous action, and encodes them with a
  small network (128 units);
- encodes each target slot together with its context features with a shared network
  (64 → 64 → 32), **gated by the presence bit**.

@code static_dynamic_obstacles/src/features_extractor.py::_mlp

A multilayer perceptron: linear layers with ReLU activations (max(0, x)), including after the output
layer.

@code static_dynamic_obstacles/src/features_extractor.py::ASVFeaturesExtractor.__init__

Checks the observation widths, works out the number of slots, and builds the two encoders. The
output size is 128 + 32 × the number of slots: 160.

@code static_dynamic_obstacles/src/features_extractor.py::ASVFeaturesExtractor.forward

1. The scene inputs are concatenated and encoded.
2. The target branch is reshaped into slots, and the presence bit read.
3. Each slot is joined with its context features.
4. The slot inputs are multiplied by the presence bit **before** encoding, and the output again
   after. Gating only the output would still let the encoder's bias terms leak an empty slot through.
5. The scene and slot features are concatenated.

@code static_dynamic_obstacles/src/features_extractor.py::policy_kwargs

---

## 8. Glossary

| Term | Meaning |
| --- | --- |
| Cluster | a group of neighbouring LiDAR returns taken to come from one object |
| Track | an object followed over time, with an estimated position and velocity |
| Kalman filter | a recursive estimator that blends a motion prediction with each new measurement by their uncertainties |
| Association | deciding which cluster belongs to which track |
| Free-space evidence | motion inferred from space becoming occupied or emptied, rather than from centroid speed |
| Hysteresis | thresholds that differ for entering and leaving a state, so it does not flicker |
| Ship domain | the area around a vessel that another should not enter |
| Required separation d_req | twice the domain's abeam extent, 2.50 m |
| Admissible turn | a compliant alteration that fits the channel up to the closest approach |
| Engagement latch | the encounter's class, side and turn sense, fixed when it engages |
| Proximity gate ρ | how close the projected closest approach is, in [0, 1] |
| In extremis | closest approach inside d_req and less than 5 s away |
| Presence bit | 1 when a slot holds a target, so an empty slot is not read as one |
| Feature extractor | the network layer that turns the observation into the policy's input features |
