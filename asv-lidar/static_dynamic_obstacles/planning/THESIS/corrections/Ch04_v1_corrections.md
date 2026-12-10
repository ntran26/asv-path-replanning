# Chapter 4 v1 corrections (Sections 4.1-4.4), checked 2026-12-10

Draft: `D\Ch04_path-following-static_v1.md`. Labels W1-W7. Line numbers refer to v1.

## What checked out

- Scope: 40 of the 70 values in this chapter (27 + 7 + 3 + 3); the previous action (2) named and left to Chapter 5 with the target (16) and the other encounter features (12).
- Task: one policy, continuous rudder and propulsion at 2 Hz, no separate avoidance mode; POMDP by pointer to Section 3.6; Eq. (3.8) limits (±40°, 0 to twice cruise, no astern).
- Cross-track error positive to starboard, the reverse of Paper 2 (`src/path.py`, P3 Section 2.3.2); signed distance to the closest point.
- Basin legs straight or slanted by up to about 14°; basin inset 0.40 m; walls registered 1-2 m beyond the navigable limit; channel polygon is the boundary.
- LiDAR: 720 beams at 0.5°, 1.0-16 m, one scan per decision; map gate before pooling and tracking.
- Feasibility pooling prose: candidates ascending, free beyond ρ, arc Δθ ρ, first candidate with no opening, farthest range if every candidate is feasible; the minimum and maximum pooling failures and the two limits, all as Paper 2 Section 2.3.2 states them; raw-scan input less stable (P2 Section 2.3.2).
- Safe width 0.80 m = B + 2 × 0.15 m; c_k = clip(1 − ρ̄_k/16, 0, 1).
- 27 sectors (15 × 6°, 8 × 11.25°, 4 × 22.5°) over ±135°; the per-side split is right.
- The three changes, cited to Paper 3; Paper 2's 25 sectors of 10.8° and 1.205° spacing (270°/224); the factor of about 2.4 marked as derived; pooled values not comparable.
- The sectors include the target's hull; the aft 90° left to the tracker; the target reaches the policy twice.
- Boundary: seven rays at −90° to +90° in 30° steps, 16 m, same encoding; from the map at the estimated pose; pose noise 0.03 m and 0.2°; the reward's boundary term reads ground truth.
- Own-vessel motion: U_s = 2 U_ref = 1.116 m/s, the nominal model's speed at 12 RPM (P3 Table 1); r̂ over 180°/s; noise 0.05 m/s and 1°/s.
- Path features: e_y over h_side, course errors over 180° (`src/observation.py`; the cross-track scale is `half_width_on_side`, `src/env.py`). The ±1 navigable-edge wording matches the recorded purpose.
- No global position or heading and no clearance cue observed; no ground truth in the observation.
- Citations: Meyer et al. for the idea, Paper 2 Algorithm 1 for the form, Paper 3 for the changes, as the brief sets out. No Additional Material cited.

## Corrections

### W1. Eq. (4.2): the pooled range is the first candidate with no opening, not the largest feasible range (line 51)

Replace:

> $$\bar{\rho}_k = \max\{\rho : \text{sector } k \text{ holds a run of free beams at range } \rho \text{ whose arc } \Delta\theta\,\rho \text{ exceeds } w_s\}, \qquad w_s = B + 2 \times 0.15\ \mathrm{m} = 0.80\ \mathrm{m}. \tag{4.2}$$

With:

> $$\bar{\rho}_k = \min\bigl\{\rho \in \{d_i\}_{i \in S_k} : \text{no run of free beams at range } \rho \text{ spans an arc } \Delta\theta\,\rho \text{ wider than } w_s\bigr\}, \qquad \bar{\rho}_k = \max_{i \in S_k} d_i \ \text{if no candidate qualifies}, \qquad w_s = B + 2 \times 0.15\ \mathrm{m} = 0.80\ \mathrm{m}. \tag{4.2}$$

The prose above the equation is right and matches Paper 2 Section 2.3.2 ("the first candidate range at which no opening wider than the safety-adjusted vessel width remains") and `src/lidar_pooling.py` `feasibility_pool`. A maximum over the ranges at which an opening exists is a different quantity: as ρ rises, fewer beams are free but each gap's arc grows, so feasibility is not monotonic in ρ, and the largest feasible candidate can lie beyond the first infeasible one. Here $d_i$ are the beam ranges of sector $k$ and $S_k$ its beams. In the Facts used of 4.2, replace the line beginning "Summary form" with: "Eq. (4.2) written as the first infeasible candidate: P2 Section 2.3.2 and Algorithm 1; `src/lidar_pooling.py` (`feasibility_pool`)."

### W2. Section 4.4: the three clearance features were not in Paper 2 (line 140)

Replace:

> [REF NEEDED: Paper 3]. Paper 2's front clearance, side-clearance difference and local target cross-track error were dropped for this reason [CHECK: `THESIS_FACTS.md` §3 and the brief attribute these three features to Paper 2, but Paper 2's published observation, its Eq. (13), lists only the sector closeness vector, u, v, r, e_y and the two course errors, and Paper 2 has no target; confirm where these features were used before they are attributed to Paper 2]. The passing side matters

With:

> [REF NEEDED: Paper 3]. The passing side matters

Paper 2's published observation (Eq. 13) is the closeness vector, u, v, r, e_y and the two course errors; it has no clearance feature and no target. The draft's [CHECK] was right. Paper 2's published text is the only source for Paper 2, so nothing about these features is attributed to it, and the thesis does not mention them. What remains is Paper 3's statement that no clearance cue is observed, which the paragraph already makes. In the Facts used of 4.4, delete the line beginning "Front clearance, side-clearance difference". (The brief and `THESIS_FACTS.md` have been corrected to match.)

### W3. Section 4.1: course error resolved (line 17)

Replace:

> The course error $\tilde{\chi}$ is the angle between the vessel's course and $\psi_p$ [CHECK: whether the final formulation's $\tilde{\chi}$ uses the course over ground or the heading; Paper 2 Section 2.4.2 says "course or heading error"].

With:

> The course error $\tilde{\chi}$ is the angle between the vessel's course over ground, estimated from $\hat{u}$, $\hat{v}$ and the estimated heading, and $\psi_p$; below 0.10 m/s, where the course cannot be estimated, the heading is used instead.

Source: `src/env.py` (`_get_obs`: course from the estimated velocity, heading below max(0.10, 2 × the 0.05 m/s speed noise) = 0.10 m/s) and `src/path.py` (`project`). Facts used of 4.1: add this line.

### W4. Section 4.1: look-ahead distance resolved (line 17)

Replace:

> a point a look-ahead distance further along the path [CHECK: look-ahead distance in the final formulation; Paper 2 used max($D_\mathrm{min}$, 0.25 $L_\mathrm{path}$), its Eq. (15) and Table 2].

With:

> a point further along the path by $D_{LA} = \max(2.0\ \mathrm{m},\ 0.25\,L_\mathrm{path})$, where $L_\mathrm{path}$ is the length of the leg: about 5 m on a basin leg and 6.25 m on a channel leg.

Source: `src/path.py` (`lookahead_distance = max(2.0, lookahead_fraction × length)`) and `src/constants.py` (`LOOKAHEAD_FRACTION = 0.25`); basin legs run from y = 2 m to y = 22 m, slanted by up to about 14° (20.0-20.6 m), channel legs are 25 m (P3 rev09Dec Section 2.1.3). No comparison with Paper 2's value: its Table 2 does not state κ legibly in the extraction, and none is needed. In the Facts used of 4.1, replace the line "Paper 2 look-ahead distance max(D_min, κ L_path), κ = 0.25: P2 Eq. (15) and Table 2." with the sources above.

### W5. Section 4.1: cite the joint action to Paper 2 once (brief, section 2) (line 11)

Replace:

> which Eq. (3.8) converts into a rudder angle of up to 40° either side and a propeller command from stopped to twice the cruise setting, with no astern.

With:

> which Eq. (3.8) converts into a rudder angle of up to 40° either side and a propeller command from stopped to twice the cruise setting, with no astern. Paper 2 introduced this joint rudder and propulsion action, in place of the rudder-only control of the first study {Tran, 2026}[Drones].

Source: P2 Section 1, contribution 3 ("Extension of the action space from rudder-only control to joint rudder and propulsion control"). Facts used of 4.1: add this line.

### W6. Section 4.2: Paper 2's border visibility modes (line 60)

Replace:

> and, because a wall could appear on one side and be occluded on the other, trained under several visibility modes for the boundary

With:

> and, because a wall could appear on one side and be occluded on the other, offered several border visibility modes for the observation scan so that the policy would not overfit to one view of the boundary

Paper 2 Section 2.3.3 says the environment "supports" the modes; it does not say the policy was trained under several of them.

### W7. Section 4.4: what h_side is in each geometry (line 138)

Replace:

> where $h_\mathrm{side}$ is the distance from the path to the boundary on the side the vessel is on. Dividing by it makes ±1 mark the navigable edge at any width, so a given value of the feature means the same share of the available room in the basin and in every channel. The room on each side changes from episode to episode, with the slant of a basin leg, the width of a channel and the leg's offset from the channel centreline (Section 3.5), and a cross-track error in metres would mean something different in each.

With:

> where $h_\mathrm{side}$ is the distance from the path to the boundary on the side the vessel is on, clipped to 0.60–5.00 m; in a channel it is half the local width. Dividing by it makes ±1 mark the navigable edge at any width, so a given value of the feature means the same share of the available room in the basin and in every channel. The room changes from episode to episode, with the slant and position of a basin leg and the width of a channel (Section 3.5), and a cross-track error in metres would mean something different in each.

In channel mode `half_width_on_side` returns half the local width, whatever the leg's offset from the centreline (`src/corridor.py`, channel class; the code's docstring: "In a channel h_+ = h_- = W/2"). The offset therefore does not enter h_side, and the draft's list of what changes the room should not name it. In the basin the clearance on the vessel's side is clipped to 0.60–5.00 m (`src/constants.py`, `BASIN_H_SIDE_CLIP`). Facts used of 4.4: add both sources.

## Not changed

- The word count of 4.1 (635 against 600) is within tolerance.
- The factor of about 2.4 in 4.2 stays, marked as derived in the facts list.
- "Where the choice of heading is made … being passed rather than approached" (4.2) stays as drafting rationale; it is consistent with Paper 3's "fine at the bow and coarse abeam".
- The pose on the vessel from scan registration to the basin map (4.3) matches Chapter 3 Section 3.1.
- The [REF NEEDED: Paper 3] markers stay until Paper 3 has its key.

## Instruction

Apply W1-W7 to v1, update the Facts used lists as each correction says, and save as `D\Ch04_path-following-static_v2.md`. Then draft Sections 4.5-4.6 from the brief in the same file.
