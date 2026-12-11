# Chapter 6 sources: the runtime safety layer, condensed record (2026-12-10)

Condensed by the thesis-check session from the safety records, for the Chapter 6 chat, which
does not read the 137 KB record itself. Every figure below is copied from the file named with
it. Paths are relative to `asv-lidar/static_dynamic_obstacles/`.

Sources:
- `planning_records/SAFETY_LAYER_VERSIONS.md` (catalogue of V1-V21);
- `planning_records/SAFETY_ESTOP_PROTOCOL.md` (stop protocol, window choice, first stop results);
- `planning_records/SAFETY_V21_PLAN.md` (refinements, objective restated, final test run,
  decision of section 15);
- `planning_records/SAFETY_LAYER_COMPLETE_SUMMARY.md` (V1-V19; sections 4, 10-12);
- `planning/MASTER_ARTIFACT_FACTS.md` section 5;
- `planning/PAPER3_CLAIMS_AND_TABLES.md` (C-7, C-20);
- `planning/FIELD_CALIBRATION_PLAN.md` (P-10, T-14).

## 1. The reported layer

- Decision 2026-10-25 (`SAFETY_V21_PLAN.md` section 15): the layer reported is **E1**. It is
  the predictive filter V16 with a permanent emergency stop, triggered by the map boundary and
  the targets. The detector predicts contact with the collision hull, the hull inflated by
  0.15 m, as the environment scores a collision. The window is W = 2.5 s.
- Code: `src/safety_v21.py`, `SafetyFilterV21EC(estop_window_s=2.5, use_static_points=False,
  braking_fallback=False)`, on `src/safety_v16.py`, which builds on the sampled filter of
  `src/safety_v2.py`, with the stop detector in `src/safety_estop.py`.
- Paper 3 and the thesis describe this layer alone (user decision 2026-12-10: "agree on only
  one (best) safety layer"). Earlier versions and other configurations are not chapter
  content (section 5).
- The bridge and the records call it "E1"; the thesis calls it "the runtime safety layer".
- Purpose (decision 2026-10-25): to reduce collisions made by the own vessel. It is not
  required to raise success or to stop a target striking the own vessel.

## 2. Position and information

- **Position.** The safety hook runs at the top of the environment step, before the rudder and
  propulsion commands are applied. The environment then applies its command limits and the
  brake-to-zero conversion (full astern becomes zero propulsion once the estimated surge speed
  is at most 0.05 m/s; `src/env.py`, `ESTOP_STOP_SPEED`), and records the command actually
  issued.
  (`SAFETY_LAYER_COMPLETE_SUMMARY.md` section 4.)
- **When it is on.**
  - It is off in training and in every validation-set evaluation used for selection.
  - It is on only in the safety evaluation (Paper 3 Section 4.4; Chapter 6).
  - In the field trials it runs in shadow mode: it decides and logs at every step without
    commanding the vessel, and an operator stop is the physical safety.
- **Executed action.** When the layer overrides, the executed command is the one recorded as
  the previous action in the next observation (Paper 3 Section 2.3.4).
- **Information.** Onboard estimates only: the estimated pose and motion; the LiDAR returns and
  the static points remembered from them; the map boundary; the target tracks. Simulator truth
  never enters a decision. Truth is used only to end and score episodes.
- **Its own perception, the snapshot** (Paper 3 Section 2.3.4; version table):
  - a motion observer on the identified model, driven by the issued commands (V4);
  - static returns remembered until fresh rays pass through the space they occupied
    (free-space clearing, V4);
  - target hypotheses admitted on observed motion before the tracker confirms them (V6), and
    kept for a bounded time when a track is lost (V11);
  - partly seen hulls completed along their measured axis of motion with the known dimensions
    (V16).
  - The snapshot leaves out static points within 2 m of any track (`classical.common.Perception`,
    shared with the classical comparators) (`SAFETY_V21_PLAN.md` section 8).
  - The policy's observation is unchanged by any of this.

## 3. The predictive filter (V16)

Paper 3 Algorithm 3 and Table 7 give the parameters. Details from the records:
- **Hazard in reach** (Table 7): a track within 7 m; a static return within 7 m and not more
  than 1 m astern of the own vessel; or the boundary within 1.5 m. With no hazard in reach, the
  policy's command passes unchecked.
- **Rollout.** Each first command is held 1 s, then followed by a recovery to 8 s.
  - The rollout uses the identified model with its rudder delay and servo lag (Chapter 3),
    starting from the layer's snapshot and the actuator history.
  - Targets are moved at constant velocity with a fixed-orientation hull.
  - Only 0.5 s of a first command is executed before the next decision replans
    (`SAFETY_LAYER_COMPLETE_SUMMARY.md` section 4).
- **First commands.** The policy's command; rudder {−1, −0.5, 0, 0.5, 1} × propulsion {floor,
  cruise, ceiling}; a command that rejoins the path; and, with a track within 7 m, full astern
  at rudder {−1, 0, 1}.
- **Recoveries.** Hard port or hard starboard at cruise for 2 s, then the rudder centred; the
  rudder centred at the propulsion floor; with a track within 7 m, full astern at rudder
  {−1, 0, 1}.
- **Pass test.**
  - The hull, inflated by its 0.15 m margin, must keep extra gaps of 0.05 m to static returns,
    0.02 m to the map boundary and 0.10 m to target hulls.
  - Terminal run-out: a hull still moving faster than 0.10 m/s at 8 s needs a clear straight
    run ahead of static returns of 2.0 m, or 3 s at its final speed if that is shorter,
    sampled at eight points.
  - The run-out is not a robust invariant terminal set (`SAFETY_LAYER_COMPLETE_SUMMARY.md`
    section 4).
- **Choice.**
  - The policy's command is kept when it passes with clearance of at least 0.15 m.
  - Otherwise the layer issues the passing command nearest to the policy's, by rudder
    difference² + 2 × propulsion difference², with full astern counted as −1.5. It chooses
    among the commands whose clearance is at least min(0.15 m, best clearance − 0.20 m).
- **Search.** When no first command passes, a cross-entropy search runs: 3 rounds × 64 sampled
  sequences, 8 elites {de Boer, 2005}.
- **Stored plan.**
  - The selected plan is stored, shifted and rechecked at each decision (V3). Its next command
    is issued while it holds.
  - If nothing passes and no plan holds, the policy's command goes through unchecked: the
    branches named "no escape" and "last certificate" in the records.
- **Where the stop comes in.** On the validation set, most of the contacts that the filter
  alone failed to prevent ended after runs of decisions at which no plan passed and the
  policy's command went through unchecked (`SAFETY_V21_PLAN.md` section 3; no count in the
  chapter). The emergency stop is tested at exactly those decisions (section 4). No breakdown
  of the reported layer's 70 test-set collisions by what preceded them is recorded; contacts
  while braking or drifting after a stop also count.

## 4. The permanent emergency stop

From `SAFETY_ESTOP_PROTOCOL.md` sections 1-2 and 8, and Paper 3 Table 7.
- **When tested.** Only at a decision where the filter has no checked plan.
- **First commands.** The policy's command, the filter's issued command, the
  rudder-by-propulsion grid, and the three full-astern rows.
- **Continuations.**
  - Hold the first command.
  - 43 stop and turn-then-stop tails.
  - 68 turn-cruise-stop tails.
  - All are truncated to the window.
  - Paper 3 groups them as: hold; stop; turn, then stop; turn, cruise, then stop.
- **Reverse thrust.** Sequences that brake are rolled out under two models: weak, 25 %
  efficiency with a 0.75 s delay; and strong, 50 % with no delay. Each sequence's contact time
  takes the later of the two.
- **Contact** (E1). The collision hull leaves the map boundary or overlaps a target's hull on
  its constant-velocity track. Remembered static points are not part of the test.
- **Trigger.** Every sequence makes contact within W = 2.5 s (5 decisions).
- **Action.** Full astern with the rudder centred, for the rest of the episode; the vessel
  never resumes.
- **Choice of W** (protocol sections 4, 6 and 8):
  - The rule, fixed before any episode: maximise the contacts caught, with zero false alarms,
    on 68 saved development traces.
  - With static points in the check, no window qualified. Every false alarm came from
    remembered static points 0.6-26 cm from, or inside, the hull.
  - With the boundary and targets only, the rule selected W = 2.5 s: zero false alarms and 9
    caught contacts.
  - False alarm: a trace in which the filter alone reaches the goal and the detector would
    fire. Caught contact: a trace in which the filter alone makes contact and the detector
    first fires at least one decision before the last (protocol section 4).
  - The screen judged contact on the true hulls, without the 0.15 m inflation. The reported
    layer keeps W = 2.5 s and judges contact on the collision hull (the hull inflated by
    0.15 m), as the environment scores a collision.
- **Stopping profiles.** The full-astern profile is the one Chapter 5's stopping test S_stop
  assumes. The policy's own slowdown is the coast at zero RPM (S_coast). `src/stopping.py`
  computes both profiles from the identified model and caches them by initial speed. The
  policy cannot reverse: only the layer uses astern thrust (Chapter 3).

## 5. Design history: not chapter content

User decision 2026-12-10: Chapter 6 reports the one (best) layer, as Paper 3 does. Earlier
versions (V1-V20), the refinements, the other stop configurations, the gatekeeper, the
reachability prototype and the model audits are not described, and their figures are not
quoted. The reason the reported layer was chosen is kept for reference only in
`planning_records/SAFETY_V21_PLAN.md` section 15.

## 6. Evaluation protocol and scoring

From `SAFETY_ESTOP_PROTOCOL.md` section 1, Paper 3 Section 4.4 and `MASTER_ARTIFACT_FACTS.md`
section 5.
- **Pairing.** The deployed policy runs the 1,000 test episodes with the layer off and on,
  and nothing else changes. Episodes are paired by test ID, episode seed and scenario digest.
  The layer-off run reproduces the deployed policy's recorded test run in all 1,000 episodes.
- **After a stop.** Every target brakes in a straight line at 0.471 m/s² until at rest. The
  value is the simulator's strongest own-vessel braking: the reverse unit at efficiency 0.5.
  This is an evaluation convention, not a model of real targets. A target at 1 m/s needs about
  1.1 m and 2.1 s to stop.
- **Stopped.** The episode ends as stopped once the own vessel is still (at most 0.05 m/s and
  1°/s) and every target has stopped.
- **Counted against the layer.** Own-vessel collisions: an obstacle, the boundary, or a target
  struck by the own vessel, including contacts while braking or drifting after a stop.
- **Reported apart.** A target striking the stopped own vessel. The count depends on the
  braking convention.
- **Ranking.** A stop ranks like a timeout: worse than a goal, better than a collision.
- **Changed decisions.** The share of decisions at which the issued command differs from the
  policy's, counting every decision held after a stop.
- **Registered prediction** (September 2026 draft, C-7): a validation-set intervention rate of
  at most 5 %. Not met (section 7).

## 7. Results (C-7)

Paper 3 Table 13 and Section 4.4; `SAFETY_V21_PLAN.md` section 15;
`results/safety_dev/testset_v4_main/reports/ts4_final/` (`report.md`, `paired.csv`).

| | Layer off | Layer on |
|---|---|---|
| Own-vessel collisions | 135 (0.135) | 70 (0.070) |
| — obstacle / boundary / target | 70 / 12 / 53 | 45 / 17 / 8 |
| — decoupled / coupled | 46 / 89 | 18 / 52 |
| Goals | 865 | 868 |
| Stopped | — | 52 |
| Target strikes on the stopped own vessel | — | 9 |
| Timeouts | 0 | 1 |
| Decisions with a changed command | — | 0.089 |
| Episodes with a changed command | — | 0.361 |

- **Paired by episode** (Paper 3 Section 4.4):
  - Of the 135 layer-off collisions, 39 reach the goal with the layer, 32 end stopped, 3 end
    with a target strike on the stopped vessel, and 61 still end in a collision.
  - Of the 865 goals, 829 remain goals; 20 become stops, 9 own-vessel collisions, 6 target
    strikes and 1 a timeout.
  - Scenario by scenario (`SAFETY_V21_PLAN.md` section 13): the layer removes 74 own-vessel
    collisions and adds 9, a net of −65.
- **Validation set (270).** Own-vessel collisions 53 → 24; goals 217 → 222; 23 stops. Changed
  decisions 13.5 %, or 4.6 % outside the episodes that end in a stop.
- **Prediction not met.** The registered validation intervention rate of at most 5 % was not
  met (13.5 %).
- **Reading** (Paper 3 Sections 4.4 and 6.1):
  - Collisions fall mainly with targets and obstacles, while boundary collisions rise.
  - The layer removes about half of the own-vessel collisions without the policy's success
    depending on it.
  - Its purpose is fewer collisions, not more goals.

## 8. Limits and what can be claimed

From `SAFETY_LAYER_COMPLETE_SUMMARY.md` sections 11-12 and Paper 3 Section 6.2.
- **Claim.** An empirically evaluated predictive intervention layer, with measured rescues and
  regressions. It is not a guarantee, not a verified barrier function, and not "100 % safe".
  The name "safety layer" describes its purpose, not a property.
- **Missing for a formal guarantee:**
  - an uncertainty set for the model and state known to contain reality;
  - a recoverable admitted initial state;
  - an invariant terminal backup;
  - assured feasibility under the input and delay constraints;
  - bounded checks between samples.
- **Why collisions remain** (coupled limitations, each with evidence in the record):
  - bias in the own-motion forecast;
  - bias in the target's extent and heading;
  - target behaviour that departs from constant velocity;
  - missing or duplicated obstacle evidence;
  - the finite search;
  - the trade-off between margin and preference;
  - loss of future feasibility after new observations;
  - physical limits: steering needs thrust, the delay is long against the 0.5 s decision, and
    stopping does not stop another vessel striking the own vessel;
  - distribution shift when the vessel recovers into slow, off-path or wall-adjacent states.
- **Information trade-off.** Two situations can share the same onboard observations and differ
  in the target's future manoeuvre. No deterministic filter can both leave every eventually
  successful policy run untouched and prevent collision in every such future, without stronger
  assumptions on behaviour.
- **Development on the test set.** As Paper 3 Section 4.4 states it: the layer was chosen on
  the validation set, but the test set had been used during its development, so its test-set
  figures are not a fully held-out estimate.
- **Braking convention.** The strike count depends on it.

## 9. Run time and active use

From `FIELD_CALIBRATION_PLAN.md` (P-10, T-14).
- **Without the layer.** The command path alone has a p99 on test-set streams of 0.038 s on
  the development laptop, 0.027 s on the personal laptop and 0.018 s on the Ubuntu lab laptop;
  from the LiDAR line to the sent command on the July logs, 0.09 s (development and personal
  laptops) and 0.05 s (lab laptop) (`field_deployment/DYNAMIC/README_P3_BRIDGE.md`, Run time).
- **With the layer in the loop.**
  - p99 0.89 s on test-set streams (personal laptop, 2026-11-14, 5 % of decisions above 0.5 s);
  - 2.06 s on the July logs;
  - 0.70 s on the Ubuntu lab laptop (2026-11-25, 3.9 % above 0.5 s).
- **Consequence.** Active mode does not run at 2 Hz on these laptops, so the layer runs in
  shadow mode on the water. Shadow mode is unaffected.
- **Shadow results** (C-20): would-be changes and stop commitments per run belong to
  Chapter 8.

## 10. Candidate references for the chapter

Only `{de Boer, 2005}` (cross-entropy method) and `{Fox, 1997}` (dynamic window) are in
`REFERENCES.md`. The following come from `planning_records/SAFETY_LAYER_REFERENCES.bib` and
the record's reference list. Each is a [NEW REF] until the references session checks it
(`briefs/REFERENCES_SESSION_BRIEF.md`, item E):
- Wabersich, K.P.; Zeilinger, M.N. A predictive safety filter for learning-based control of
  constrained nonlinear dynamical systems (arXiv 1812.05506, v4, 2021; published version to
  confirm). For predictive safety filters, and the terminal safe set they require.
- Wabersich, K.P.; Zeilinger, M.N. Predictive control barrier functions: Enhanced safety
  mechanisms for learning-based control. IEEE Trans. Autom. Control 2023, 68, 2638-2651.
- Bastani, O. Safe reinforcement learning with nonlinear dynamics via model predictive
  shielding (arXiv 1905.10691, v3, 2020). For a backup policy over a learned controller.
- Chen, Y.; Jankovic, M.; Santillo, M.; Ames, A.D. Backup control barrier functions:
  Formulation and comparative study (arXiv 2104.11332, 2021).
- Ames, A.D.; Xu, X.; Grizzle, J.W.; Tabuada, P. Control barrier function based quadratic
  programs for safety critical systems. IEEE Trans. Autom. Control 2017 (volume and pages to
  confirm).
- Eriksen, B.-O.H.; Breivik, M.; Wilthil, E.F.; Flåten, A.L.; Brekke, E.F. The branching-course
  model predictive control algorithm for maritime collision avoidance. J. Field Robot. 2019,
  36, 1222-1249. For a maritime predictive method.
- Inevitable collision states (Fraichard and Asama): for the idea of a state from which no
  command avoids collision. Details to find.
- Optional: Luenberger (1971), observers; Hornung et al. (2013), OctoMap, for free-space
  clearing.
