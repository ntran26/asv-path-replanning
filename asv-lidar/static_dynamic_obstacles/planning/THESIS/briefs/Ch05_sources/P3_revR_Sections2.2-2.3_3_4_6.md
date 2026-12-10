# Paper 3, Sections 2.2-2.3, 3, 4 and 6 (condensed draft rev. R, 9 Dec 2026)

Extracted from `Paper3_condensed_R_tracked.docx` with tracked changes as accepted text; tables
rebuilt from the Word tables; equations as plain text. Figures are placeholders in the draft.
Additional Material is not included and is never cited in the thesis.

### 2.2. COLREGs scope and constrained encounter responses

#### 2.2.1. Rule scope

The formulation implements Rule 9 for narrow channels, as keeping to the starboard side of the fairway and not impeding; Rules 13–15 for overtaking, head-on, and crossing situations; give-way action under Rules 8 and 16, which the reward charges when late or insufficient and which includes slowing down; and Rule 17 for the stand-on vessel being overtaken [6]. Each rule is implemented as the reward and the encounter classification encode it, which states the formulation's interpretation, not a claim of compliance [8]. Restricted visibility, lights and sound signals, multi-vessel encounters, and independent action by a stand-on vessel are excluded.

#### 2.2.2. Encounter classification

The encounter class is decided from perceived quantities only, the tracked target and the estimated own-ship pose, through the relative bearing α of the target (0° ahead, 90° to starboard) and the heading-crossing angle c = (ψTS − ψ) mod 360° (180° for reciprocal courses), both measured against the path tangent ψp at the own ship rather than its heading ψ, so that an avoidance turn does not relabel the encounter. The class bands (Table 2) follow Waltz and Okhrin [41], with the two crossing sides merged, the head-on band widened, and a being-overtaken class added; overtaking is tested first, because its provisions apply notwithstanding the head-on and crossing rules.

Collision risk is quantified from the CPA. With p = pTS − pOS and v = vTS − vOS the target's position and velocity relative to the own ship, both taken from the tracker,

TCPA=−𝐩·𝐯𝐯2, DCPA=𝐩+𝐯 TCPA	(9)

A positive TCPA places the CPA ahead; a negative TCPA means that the vessels have passed. When |v|² < 10⁻¹², DCPA = |p| and TCPA = 0.

Separation from the target is measured to an asymmetric ship domain rather than to its hull, with semi-axes af = 2L ahead, aa = L astern, and b abeam (Table 2); its radius at relative bearing α is

Rdomα=cosα/a2+sinα/b2−1/2	(10)

with a = af when cos α ≥ 0 and a = aa otherwise. The distance to the target's domain, the DCPA measured to the domain, and the required passing distance are

ddom=max0,𝐩−Rdomα, DCPAdom=max0,DCPA−Rdomα

dreq=2b=2.5 m	(11)

The domain is compressed relative to open-water domains, which would fill most of a 10 m channel, as in confined-water practice [2] [CITE: ship-domain review, e.g., Szłapczyński and Szłapczyńska (2017)]. DCPA is the center-to-center value of Eq. (9); DCPAdom enters only the collision-risk index (CRI) and the observation. The CRI follows Waltz and Okhrin [41]:

CRI=1, if ddom=0min1,maxCRCPA,CRED, otherwise	(12a)

CRCPA=exp−DCPAdom4 mexp−TCPATsfbow, CRED=exp−ddom5 m	(12b)

with the time scale Ts and the bow factor fbow of Table 2. The distance term CRED keeps the risk high on the near-parallel courses that are normal in a corridor.

#### 2.2.3. Engagement and the held encounter

A classified encounter becomes an obligation only when it is close enough to matter. With 𝒞 the class and 𝒞 = ∅ the class none, the encounter engages when

engage⇔𝒞≠∅∧0<TCPA≤25 s∧DCPA<1.5dreq	(13)

At engagement, the class, the crossing side, the required turn sense σ, the heading ψe = ψ̂, the speed ue = û, and the time te are fixed and held until the encounter clears (Fig. 2, Table 2), so that tracker noise cannot reverse the required turn. The encounter passes to clearing when TCPA < 0 or DCPA > κreldreq and returns to engaged if that condition fails, so that a give-way vessel cannot shed its obligation by turning back toward the target; the held values are released after Nclr steps with TCPA < 0 and range greater than dreq.

The required turn sense σ ∈ {+1, 0, −1} (Table 2) gives the direction of the give-way alteration, or zero for holding course and speed when being overtaken. Under an adopted narrow-channel convention, the own ship gives way to a crossing target from either side, passing astern of it, because it should not impede a vessel that can navigate safely only within the channel; under the open-water roles, it would stand on for a target from port.

[Figure 2 placeholder] State machine with three states. Idle → Engaged when Eq. (13) holds; on entry, hold the class, crossing side, required turn sense σ, heading ψ_e, speed u_e, and time t_e. Engaged → Clearing when TCPA < 0 or DCPA > 2.5 d_req. Clearing → Engaged when that condition fails again. Clearing → Idle after N_clr = 6 consecutive steps with TCPA < 0 and range > d_req; the held values are released. Annotate that the same state feeds the encounter features of the observation and the COLREGs reward terms. To draw. [CHECK — Figure 2 placeholder terminology: “compliant sense σ” now reads “required turn sense σ”, following the term replacements of 8 December 2026; confirm in the drawn figure]

Figure 2. Engagement state machine and the quantities held from engagement.

#### 2.2.4. Geometric framework for constrained encounter responses

The required lateral offset Δyreq is the sideways offset still owed for a required pass, and the proximity weight ρ measures how close the encounter is to contact:

Δ𝑦req=max0,dreq−DCPA	(14)

ρ=clip1−DCPAκengdreq,0,1, ρpk=maxte≤τ≤tρτ	(15)

where ρ rises from zero at the engagement distance to one at zero miss distance and ρpk is its peak since engagement. The room on each side of the own ship is

Rside=mins∈𝒫dsides−B2−cwall	(16)

where dside(s) is the beam-on map distance from the own ship, with its current cross-track offset carried forward, to the boundary on that side at along-path position s, over the passage 𝒫 from s0 to s0 + max(TCPA, 0) û, and cwall = 0.65 m is the wall clearance [CHECK — wall-margin convention: the reference widths measure dwall = 0.65 m from each vessel's track, whereas Eq. (16) measures cwall = 0.65 m from the hull side. Measured from the hull, each margin grows by a half-breadth (0.25 m): the head-on and overtaking widths grow by one breadth (to 4.30, 6.80 and 4.76 m) and the crossing width, where the margin enters four times, by two breadths (to 8.60 m)]. The room test makes the turn toward a side feasible when this room covers the required lateral offset, with a ±0.15 m hysteresis band:

Aside=1, if Rside−Δyreq≥+0.15 m0, if Rside−Δyreq≤−0.15 munchanged, otherwise	(17)

with the initial value Aside = 1 if Rside ≥ Δyreq, and A = Astbd, Aport, or 1 for σ = +1, −1, or 0. The room comes from the map boundary only, not from perceived obstacles, and the test does not prove that a dynamically executable, obstacle-free trajectory exists.

Where the turn is not feasible, slowing is credited only where it would let the target pass clear, not as a general remedy for limited space. With the target on its constant-velocity track pTS(τ) and the own ship braking along its heading, at pb(τ),

Dstop=minτ𝐩TSτ−𝐩bτ	(18a)

S=1⇔Dstop≥dclr, dclr=LOA2+B2+2·0.15+dsafe=1.76 m	(18b)

where the minimum is taken over the braking maneuver and then over the CPA with the own ship stopped, and dsafe is a safety margin. The stopping test Sstop uses the full-astern stop of the runtime safety layer (Section 2.3.4) and gates the reward's slowdown credits (Eqs. 25b and 34b); the coasting test Scoast, at zero RPM, is what the policy can do unaided and what it observes. Against a head-on target converging on the own ship's track both tests fail, because stopping in its path preserves the conflict.

Table 3 summarizes the resulting responses; in a narrow channel, vessels that keep to their starboard sides pass head-on port to port without altering course, and an overtaking own ship passes to port, where the room lies.

Channel width enters only as geometry, not as a legal criterion: reference widths from the same geometry, with b = 1.25 m and 0.65 m from each vessel's track to the wall, show where each open-water maneuver stops fitting, as design reasoning rather than predictions tested by a width sweep. A head-on pass at the required distance needs W ≥ 3.80 m (7.6 breadths) when the target keeps to its own side and W ≥ 6.30 m (12.6 breadths) when it holds the centerline, below which the starboard alteration is infeasible. A give-way alteration in a crossing, from the own ship's starboard station, needs W ≥ 7.60 m (15.2 breadths). Overtaking needs about W ≈ 4.26 m (8.5 breadths), the head-on width plus a margin for pose drift while abreast.

Algorithm 1 runs these steps in order at each decision step, with the parameters of Table 2.

Table 2. Encounter parameters: classification bands and test order, hysteresis and persistence, engagement, held quantities, clearing and release, required passing distance and domain, in extremis, and the room and stopping tests. Angles are measured against the path tangent at the own ship.

| Quantity | Value |
|---|---|
| Reference direction | path tangent ψp at the own ship, not the heading ψ |
| Test order | 1, overtaking and being overtaken; 2, head-on; 3, crossing; otherwise none. A geometry that satisfies an earlier test takes that class |
| Overtaking | own ship in the target's stern arc (112.5°–247.5° from the target's bow); c ∈ [−67.5°, 67.5°] (near-parallel courses); UOS > UTS + 0.15 Uref |
| Being overtaken | target in the own ship's stern arc (α ∈ [112.5°, 247.5°]); c ∈ [−67.5°, 67.5°]; UTS > UOS + 0.15 Uref |
| Head-on | α ∈ [−10°, 10°] (source ±5°) and c ∈ [170°, 190°] (source 175°–185°) |
| Crossing from starboard | α ∈ [10°, 112.5°] and c ∈ [190°, 292.5°] |
| Crossing from port | α ∈ [247.5°, 350°] and c ∈ [67.5°, 170°]; one class with the starboard case, the side kept for the turn sense and the passing-side term; the crossing bands follow Waltz and Okhrin [41], trimmed at the widened head-on band |
| Collision-risk index (Eq. 12) | Ts = 20 s for TCPA ≥ 0 and 6 s for TCPA < 0; bow factor fbow = 1 + 0.3 (1 − φ/45°) when the own ship lies within φ < 45° of the target's bow, φ being the bearing of the own ship from the target's heading, else 1 |
| Bearing hysteresis; class persistence Nper | 3°: the bands of the held class are widened by 3°; a new class must hold for Nper = 2 decision steps (1 s) before it replaces the held one |
| Engagement (Eq. 13) | class ≠ none, 0 < TCPA ≤ Teng = 25 s, and DCPA < κengdreq = 3.75 m (κeng = 1.5) |
| Held at engagement | class, crossing side, σ, ψe = ψ̂, ue = û, te |
| Required turn sense σ | head-on +1 (starboard); crossing from starboard +1; crossing from port −1 (pass astern of the target, never ahead); overtaking −1 (pass to port of the target); being overtaken 0 (hold course and speed); none 0 |
| Clearing | TCPA < 0 or DCPA > κreldreq = 6.25 m (κrel = 2.5); back to engaged, with the held values, when the condition fails again |
| Release | Nclr = 6 consecutive steps (3 s) with TCPA < 0 and range > dreq |
| Required passing distance and domain (Eqs. 10, 11) | dreq = 2b = 2.5 m; domain semi-axes af = 3.14 m fore (2L), aa = 1.57 m aft (1L), b = 1.25 m abeam |
| In extremis | DCPA < dreq and 0 ≤ TCPA < Text = 5 s |
| Room test (Eqs. 16, 17) | wall clearance cwall = 0.65 m from the hull side; hysteresis band ±0.15 m; breadth B = 0.50 m; room from the map boundary only |
| Stopping test (Eq. 18) | dclr = LOA/2 + B/2 + 2 × 0.15 m + dsafe = 1.76 m, with dsafe = 0.35 m and LOA = 1.725 m; full astern (Sstop) and coasting at zero RPM (Scoast) |

| Algorithm 1: Encounter assessment |
|---|
| Require: pOS, ψ, vOS, u: estimated own-ship position, heading, velocity, and surge ψp, s0: path tangent and along-path position at the own ship pTS, vTS, ψTS: position, velocity, and heading of a confirmed moving track ℋ: the track's held state (state, class, side, σ, ψe, ue, te, count n, ρpk), initially idle Ensure: 𝒞, σ, A, Sstop, Scoast, areq, ρ, ρpk: encounter features and reward gates Function: AssessEncounter(pOS, ψ, vOS, u, pTS, vTS, ℋ) 1:𝒞* ← Classify(α, c, UOS, UTS)    ▷ Table 2 2:if 𝒞* ≠ 𝒞held for Nper steps then 𝒞held ← 𝒞* 3:(DCPA, TCPA) ← CPA(p, v)    ▷ Eq. (9) 4:Δyreq ← max(0, dreq − DCPA);  areq ← clip(Δyreq/dreq, 0, 1)    ▷ Eqs. (14), (34a) 5:for side ∈ {stbd, port} do 6:Rside ← min𝒫 dside(s) − B/2 − cwall    ▷ Eq. (16) 7:Aside ← RoomTest(Rside, Δyreq, Aside)    ▷ Eq. (17) 8:Sstop ← [Dstop(full astern) ≥ dclr];  Scoast ← [Dstop(coast) ≥ dclr]    ▷ Eq. (18) 9:if state = idle and 𝒞held ≠ ∅ and 0 < TCPA ≤ Teng and DCPA < κengdreq then    ▷ Eq. (13) 10:state ← engaged; hold 𝒞held, side, σ ← Sense(𝒞held, side), ψe ← ψ, ue ← u, te ← t 11:else if state = engaged and (TCPA < 0 or DCPA > κreldreq) then state ← clearing; n ← 0 12:else if state = clearing then 13:if TCPA ≥ 0 and DCPA ≤ κreldreq then state ← engaged 14:else if TCPA < 0 and range > dreq then n ← n + 1 else n ← 0 15:if n ≥ Nclr then state ← idle 16:if state = idle then (𝒞, σ) ← (𝒞held, Sense(𝒞held, side)) else (𝒞, σ) ← held values 17:A ← Astbd if σ = +1; Aport if σ = −1; 1 if σ = 0 18:ρ ← clip(1 − DCPA/(κengdreq), 0, 1);  ρpk ← max(ρpk, ρ)    ▷ Eq. (15) 19:extremis ← [DCPA < dreq and 0 ≤ TCPA < Text] 20:return 𝒞, σ, A, Sstop, Scoast, areq, ρ, ρpk, extremis |

Table 3. Constrained encounter responses under the adopted operating convention.

| Encounter | Wide channel | Narrow channel | Rules | Fallback when the alteration is not feasible |
|---|---|---|---|---|
| Head-on | Alter to starboard | Hold the starboard side; keeping to it satisfies the head-on rule without alteration | 14 | Slacken speed, only where the stopping test clears (Eq. 18) |
| Crossing | Give way: turn toward the target's side and pass astern (Table 2) | Give way where the room test allows (Eq. 17) | 15, 16 | Slacken speed or stop |
| Overtaking | Pass on either side | Pass to port of the target | 13 | Hold astern of the target at its speed |
| Being overtaken | Hold course and speed | Hold course and speed, keeping to starboard | 13, 17 | — |

Responses in a narrow channel follow Rule 9 as implemented in Section 2.2.1.

---

### 2.3. Perception, observation, reward, runtime safety layer, and curriculum

#### 2.3.1. Perception

Target information reaches the policy only through onboard sensing (Fig. 3). The simulated sensor is a 360° two-dimensional LiDAR (Table 4), cast once per decision step, and a single noisy estimate of the own ship's pose and motion per decision feeds every downstream computation: the boundary ray-cast, the tracker, the path errors, and the encounter geometry, so localization error affects both the boundary features and the perceived motion of obstacles. Ranges are exact ray casts: no per-beam range noise or beam dropout is applied in training, pending their characterization from field data (Section 5).

Returns outside the map polygon are first gated out, because the sensor, mounted above the basin edge, would otherwise register structures beyond the navigable limit as obstacles or as phantom targets. The range-sensor features are pooled from the gated scan, so they contain every gated return, the target's hull included, by the feasibility pooling of Meyer et al. [35] as stated in the authors' previous study [13], with three changes: the input is the map-gated scan; the 27 sectors are non-uniform, fine at the bow and coarse abeam, and beams are assigned to them by bearing; and the beam spacing Δθ is the sensor's true 0.5°. Pooled values are therefore not comparable between the two studies.

The remaining returns are segmented by adaptive breakpoint detection [65], associated with tracks by greedy global nearest neighbor, and filtered by a constant-velocity Kalman filter with piecewise-constant white acceleration [66,67] (Algorithm 2). Each track is labeled static or moving from free-space motion evidence: returns that appear where earlier beams passed through empty water, or that vacate space an object occupied, indicate motion. The label is biased toward under-detection, because calling a panel a vessel has COLREGs consequences, and no speed threshold is used, because the centroid of a panel slides as the viewpoint changes; in development, a speed test promoted static panels to vessels in 28–33 % of frames.

| Algorithm 2: Detection and tracking |
|---|
| Require: 𝐆, 𝐑: gated scan and raw scan of one revolution p̂, ψ̂: estimated pose 𝒯: tracks, each with state [x, y, vx, vy], covariance, hits, misses, motion flag, and window W Ensure: 𝒯m: confirmed moving tracks Function: Track(𝐆, 𝐑, p̂, ψ̂, 𝒯) 1:P ← world positions of the returns of 𝐆 short of Rmax 2:𝒦 ← Segment(P, Δbrk + Δθ · range)    ▷ Table 4 3:𝒟 ← centroids of the clusters of 𝒦 with at least nmin points 4:for each τ ∈ 𝒯 do Predict(τ, Δt)    ▷ Table 4 5:M ← greedy nearest-neighbor pairs (τ, z) within the gate g 6:for each (τ, z) ∈ M do KalmanUpdate(τ, z); hits ← hits + 1; misses ← 0 7:for each unmatched τ do misses ← misses + 1 8:for each unmatched z do start a track at z with zero velocity 9:F ← free-space record of 𝐑 10:for each (τ, z) ∈ M do 11:(F0, Z0) ← oldest entry of W(τ) 12:k ← Appear(z, F0) + Vacate(Z0, F) 13:moved ← [k ≥ max(nmv, fmv · points compared)] 14:update the moving and quiet runs of τ with moved 15:if moving run ≥ non then moving ← true; if quiet run ≥ noff then moving ← false 16:append (F, z) to W(τ) 17:remove the tracks with misses > nmiss 18:return the tracks with hits ≥ nhit and moving |

Table 4. Perception parameters.

| Quantity | Value |
|---|---|
| Sensor | two-dimensional LiDAR, 360°, 720 beams per revolution at Δθ = 0.5°, range 1.0–16 m (Rmax = 16 m); one scan per decision step |
| Pose and motion noise | nominal 0.03 m and 0.2° on pose, 0.05 m/s on surge speed, 1°/s on yaw rate; ranges are exact ray casts, without per-beam range noise or dropout |
| Pooling swath and sectors | ±135°; 27 sectors: 15 × 6° within ±45°, 8 × 11.25° abeam, 4 × 22.5° on the quarters |
| Safe width ws | B + 2 × 0.15 m = 0.80 m (the inflated hull, as in [13]) |
| Boundary rays | 7, at βi ∈ {−90°, −60°, …, +90°}, ranges ≤ 16 m |
| Update period Δt | 0.5 s (2 Hz) |
| Segmentation Δbrk, nmin | break threshold 0.35 m plus the beam arc Δθ × range, the clusters on either side of the ±180° seam merged; at least 4 points per cluster |
| Association gate g | 0.70 m (2.5 × cruise speed × update period) |
| Process noise | 0.10 m/s² standard deviation (piecewise-constant white acceleration) |
| Measurement noise | 0.05 m standard deviation (position) |
| Initial velocity variance | 0.50 (m/s)² |
| Confirmation nhit, deletion nmiss | 2 hits; dropped after more than 3 consecutive misses (coasting up to 1.5 s) |
| Motion window W | 4 updates (2 s) |
| Motion evidence nmv, fmv | at least 3 points and 10 % of the points compared; “saw through” tolerance 0.25 m (the larger of 0.25 m and 5√2 times the 0.03 m pose noise); “near” radius 0.30 m |
| Promote non, demote noff | after 2 updates with motion (1 s); after 4 without (2 s) |

The moving track feeds the target features and the encounter assessment of Section 2.2, which the observation and the reward read alike (Fig. 3). The classical comparators consume the same tracks (Section 3.3), and in the field trials the same modules run on the real scan and pose (Section 5).

[Figure 3 placeholder] Block diagram. LiDAR scan → map gate → segmentation → own-ship motion compensation at the estimated pose → nearest-neighbor association (0.70 m gate; confirm after 2 hits, drop after more than 3 misses) → constant-velocity Kalman filter → free-space static/moving test (2 s window). Gated scan → feasibility pooling over ±135° → range-sensor features (every gated return, static panels and the target hull alike; pooled before segmentation). Estimated pose and motion → own-ship motion features and path features. Moving track → target features and the encounter module (class, CPA, CRI, engagement and holding, room test, stop and coast tests), which feeds two consumers: the encounter features of the observation and the COLREGs reward terms. Map polygon ray-cast at the estimated pose → boundary features. Ground truth → physical reward terms only, in training. To draw.

Figure 3. Perception pipeline and the two consumers of the encounter context.

#### 2.3.2. Observation

The observation is the concatenation of six feature vectors,

ot=𝐜,𝐛,𝐱OS,𝐱path,𝐱TS,𝐱enc	(19)

with c ∈ [0, 1]²⁷ the range-sensor features, b ∈ [0, 1]⁷ the boundary features, xOS ∈ [−1, 1]³ the own-ship motion features, xpath ∈ [−1, 1]³ the path features, xTS ∈ ℝ¹⁶ the target features, and xenc ∈ ℝ¹⁴ the encounter features: 70 values in total (Table 5). Every value is perceived, estimated, or derived from the map; no ground-truth target state enters the observation.

The range-sensor features cover a ±135° swath, the aft 90° being left to the tracker, so a target reaches the policy twice: as an obstacle in the pooled sectors and as a track in the target features. With the pooled range d̄k of sector k and the ranges ℓi ≤ 16 m of the boundary ray-cast at the bearings βi ∈ {−90°, −60°, …, +90°},

ck=clip1−dkRmax,0,1, bi=clip1−ℓi16,0,1	(20)

where Rmax = 16 m. With the speed scale Us = 2Uref = 1.116 m/s, the own-ship motion and path features are

𝐱OS=clipuUs,−1,1,clipvUs,−1,1,clipr180,−1,1	(21)

𝐱path=clipeyhside,−1,1,clipχ180°,−1,1,clipχLA180°,−1,1	(22)

where û, v̂, and r̂ are the estimated surge, sway, and yaw rate (r̂ in °/s); êy is the cross-track error, positive to starboard, the reverse of the convention in Tran et al. [13]; hside is the distance from the path to the boundary on the side the vessel is on, so that ±1 marks the navigable edge at any width; and χ̃ and χ̃LA are the course and look-ahead course errors. No global position or heading and no clearance cue are observed, so the passing side is learned from the range-sensor and boundary features.

The target features describe the single tracked vessel (Table 5) and are zero, with presence 0, when no track is held, the presence bit marking the empty slot because zero is a valid value of several features. Pooled ranges are velocity-blind, so target kinematics enter through tracking, as for the classical comparators. The slot is indexed, so a multi-vessel extension requires retraining rather than redesign.

The encounter features make the reward's judgment of the encounter observable: the held encounter state of Section 2.2.3, including the required turn sense and the heading and speed changes since engagement, the room test, the proximity weight, and the action still required, together with the previous executed action, which records any override by the runtime safety layer. The observation and the reward read the same encounter object, so the policy is never scored on a role it was not shown, except that the observation reports the coasting test and the reward uses the full-astern stop (Section 2.2.4). The in-extremis flag adds no stand-on intervention to the scope.

Table 5. Observation: 70 values in six feature groups.

| Features | Values | Contents | Encoding |
|---|---|---|---|
| Range-sensor | 27 | All gated returns over ±135°, static obstacles and the target hull alike: 15 × 6° sectors within ±45°, 8 × 11.25° abeam, 4 × 22.5° on the quarters; feasibility-pooled range per sector | ck = clip(1 − d̄k/16 m, 0, 1), with d̄k the pooled range (Eq. 20) |
| Boundary | 7 | Map ray-cast at −90°, −60°, …, +90° from the estimated pose | bi = clip(1 − ℓi/16 m, 0, 1) (Eq. 20) |
| Own-ship motion | 3 | û, v̂, r̂ | clip(û/Us, −1, 1), clip(v̂/Us, −1, 1), clip(r̂/180, −1, 1); Us = 1.116 m/s (Eq. 21) |
| Path | 3 | êy (positive to starboard), χ̃, χ̃LA | clip(êy/hside, −1, 1), clip(χ̃/180°, −1, 1), clip(χ̃LA/180°, −1, 1) (Eq. 22) |
| Target | 16 | ddom (Eq. 11); α (sin, cos); c (sin, cos); UTS; vrel = /vTS − vOS/; DCPAdom; TCPA; CRI (Eq. 12); encounter class as five binary indicators (none, head-on, crossing, overtaking, being overtaken); presence | clip(ddom/16, 0, 1); sin, cos; clip(UTS/Us, 0, 1); clip(vrel/Us, 0, 1); clip(DCPAdom/1.25, 0, 12.8)/12.8; clip(TCPA, −40, 40)/40; CRI ∈ [0, 1]; {0, 1}; zeros with presence 0 when no track is held |
| Encounter | 14 | Engaged; clearing; σ; heading change since engagement; speed change since engagement; turn feasible A (Eq. 17); coasting slowdown clears Scoast (Eq. 18); room test known; action required; proximity weight ρ (Eq. 15); in extremis; engagement age; previous rudder and throttle | Flags {0, 1}; σ ∈ {+1, 0, −1}; wrap(ψ̂ − ψe)/180° (0 when idle); clip((û − ue)/Us, −1, 1); room test known = 1 when Eq. 17 was evaluated on a boundary; areq = clip(Δyreq/dreq, 0, 1); in extremis: DCPA < dreq and 0 ≤ TCPA < 5 s; clip((t − te)Δt/25 s, 0, 1); executed at−1, after any override |
| Total | 70 |  |  |

#### 2.3.3. Reward

The reward is

rt=wpfrpf+wprogrprog+wtimeκexrtime+wsmoothrsmooth

+wobsrobs+wbndrbnd+wdomrdom+wcolrcol+rterm	(23)

with the weights, ranges, and constants of Table 6; the time penalty is rtime = −1 per step, with κex = 0 only under exception R-5 (Eq. 25a). Every dense term is bounded before weighting, so each weight is the term's largest per-step contribution, and the hierarchy collision ≫ boundary ≫ ship domain and obstacle clearance ≫ COLREGs ≫ path following ≫ smoothness holds by construction: a rule-consistent collision always scores worse than a near miss that departs from the rules. The COLREGs terms read the perceived, held encounter; the other terms read ground truth, which enters only the reward.

Table 6. Reward terms: weights, ranges, activity, and constants. Dense terms are bounded before weighting, so each weight is the term's largest per-step contribution; the five COLREGs terms are combined within the group before its weight is applied (Eq. 29).

| Term | Eq. | Weight | Range | Input; active | Constants |
|---|---|---|---|---|---|
| Path following rpf | (24) | 3.0 | [−1, 0] | Estimated pose and surge; every step | 0.7 cross-track and 0.3 heading quality; course blend 0.25 look-ahead and 0.75 course error; cross-track scale Wloc/2; speed gate to Ueff, withdrawn between 1.2 Uref and 1.7 Uref |
| Speed-reference exceptions | (25) | — | — | Engaged encounter; R-5: overtaking with the port pass not feasible; R-2: give-way with A = 0 and Sstop = 1 | R-5: Ueff = max(UTS, 0.2 m/s) and κex = 0; R-2: Ueff = 0.4 Uref; otherwise Ueff = Uref |
| Progress rprog | (26) | 1.5 | [−1, 1] | Along-path position; every step | Nref = Lref/(Uref Δt) = 71.7, Lref = 20 m |
| Time penalty rtime | (23) | 0.25 | −1 | Every step, except under R-5 | κex = 0 under R-5, else 1 |
| Smoothness rsmooth | (27) | 0.5 | [−1, 0] | Executed action change; every step | scales 0.25 (rudder) and 0.30 (throttle, weighted 0.5); ηt = 0.25 for the first 4 steps after engagement, else 1 |
| Obstacles robs | (28c) | 11.0 | [−1, 0] | Ground truth; nearest static obstacle within ±135° | decay length 0.6 m; zero beyond dobs = 2.0 m |
| Boundary rbnd | (28a) | 15.0 | [−1, 0] | Ground truth | penalty from dbnd = 0.35 m |
| Ship domain rdom | (28b) | 12.5 | [−1, 0] | Ground truth; target present | domain radius of Eq. (10): 3.14 m fore, 1.57 m aft, 1.25 m abeam |
| COLREGs group rcol | (29) | 9.0 | [−1, 0] | Perceived, held encounter; engaged only | vcol = clip(0.55 vport + 0.55 vbow + 0.40 vside + 0.45 vhold + 0.50 vr8, 0, 1) |
| Wrong-way turn or heading vport | (30) | 0.55 in group | [0, 1] | Give-way classes (σ ≠ 0) | yaw-rate deadband 0.02 rad/s, scale 0.2 rad/s; heading deadband 5°, scale 20°; weighted by max(ρ, ρpk) |
| Bow crossing vbow | (31) | 0.55 in group | [0, 1] | Crossing, overtaking | bow cone 67.5° (ωbow); DCPA scale dreq; weighted by ρ |
| Wrong side vside | (32) | 0.40 in group | [0, 1] | Head-on; overtaking with Aport = 1 | lateral scale dreq; weighted by ρ |
| Hold course and speed vhold | (33) | 0.45 in group | [0, 3] | Being overtaken, not in extremis | yaw-rate scale 0.05 rad/s, speed scale 0.10 m/s; extra speed term above 0.10 m/s; weighted by ρ |
| Give-way action vr8 | (34) | 0.50 in group | [0, 1] | Give-way classes | horizon 15 s; speed credit per Δumin = 0.167 m/s; heading credit per 20°, counted when A = 1 or Sstop = 0 |
| Terminal rterm | (23) | — | +100, −300, 0 | Goal, collision, timeout | goal within 0.5 m of the goal point, or within 1.25 m of the end along the path with /ey/ ≤ 1.60 m and no overshoot beyond 1.60 m; collision of the hull enlarged by a 0.15 m margin |

Path-following and efficiency terms

The path-following term is width-normalized and speed-gated:

e=clipeyWloc/2,−1,1, χ∗=0.25χLA+0.75χ	(24a)

q=0.7exp−4e2+0.31+cosχ∗2	(24b)

gu=clipmaxu,0Ueff,0,1goveru, goveru=clip1−u−1.2Uref0.5Uref,0,1	(24c)

rpf=−1−guq	(24d)

where Wloc is the local width of the navigable corridor; q combines cross-track and heading alignment on the blended course error χ∗; the speed gate gu pays for tracking only while the vessel moves forward, and gover withdraws it above 1.2 Uref. Ueff is Uref except under an exception (Eq. 25).

Because rpf charges any speed below Ueff, a rule-consistent slowdown would be unlearnable without an exception. While an encounter is engaged, two exceptions lower the speed reference:

Ueff=maxUTS,0.2 m/s, κex=0 (R‑5)	(25a)

Ueff=0.4Uref (R‑2)	(25b)

R-5 applies in overtaking when the port pass is not feasible, so holding astern of the target at its speed meets the reference and the time penalty is suspended; R-2 applies to a give-way encounter whose required turn is not feasible (A = 0) and in which the full-astern stop would clear (Sstop = 1). Without these gates, always proceeding slowly would be rewarded. Progress and smoothness are

rprog=clipNrefst−st−1Lpath,−1,1	(26)

rsmooth=−ηtclipΔaδ0.252+0.5Δan0.302,0,1	(27)

where s is the along-path position, Lpath the path length, and Nref = Lref/(Uref Δt) = 71.7, with Lref = 20 m, so the progress term sums to a constant over a completed path and slowing costs no progress reward; ηt = 0.25 for the first four steps after engagement and 1 otherwise, which relaxes the smoothness penalty when a substantial alteration is most likely.

Safety terms

The boundary, domain, and obstacle terms are squared or exponential penalties on ground-truth clearances:

rbnd=−max0,1−dbnd0.352	(28a)

rdom=−maxTSmax0,1−𝐩TS−𝐩OSRdomα2	(28b)

robs=−clipe−dobs/0.6−e−2.0/0.61−e−2.0/0.6,0,1	(28c)

where dbnd is the hull-to-boundary distance, the domain term uses the domain radius of Eq. (10), and dobs is the hull-to-hull clearance to the nearest static obstacle within ±135°; robs = 0 beyond 2.0 m.

COLREGs terms

The COLREGs group reads the perceived, held encounter and is zero unless the encounter is engaged:

vcol=clip0.55vport+0.55vbow+0.40vside+0.45vhold+0.50vr8,0,1

rcol=−vcol	(29)

Its five terms use σ, the yaw rate rp needed to track the path, and headings on the perceived frame. A wrong-way turn or heading in the give-way classes (σ ≠ 0) is charged by

vport=maxρ,ρpkclipmaxmr,mψ,0,1	(30a)

mr=max0,−σr−rp−0.02 rad/s0.2 rad/s, mψ=max0,−σwrapψ−ψe−5°20°	(30b)

which is weighted by the peak proximity weight, so that a wrong-way swerve cannot discount its own penalty by opening the DCPA. Crossing ahead of the target in the crossing and overtaking classes is charged by

vbow=ρωbowβCPAclip1−DCPAdreq,0,1	(31a)

ωbowβ=clipcosβ−cos67.5°1−cos67.5°,0,1	(31b)

where βCPA is the bearing of the own ship from the target at the projected CPA. With yCPA the target's lateral offset at the projected CPA in the own ship's body frame, positive to starboard, passing on the wrong side is charged in head-on encounters and, when the port pass is feasible (Aport = 1), in overtaking by

vside=ρclip+yCPAdreq,0,1 (head‑on)	(32a)

vside=ρclip−yCPAdreq,0,1 (overtaking, Aport=1)	(32b)

When being overtaken, departures from course and speed are charged by

vhold=ρclipr−rp0.052+u−ue0.102,0,1+clipu−ue−0.100.10,0,2	(33)

which is zero in extremis and ranges over [0, 3]: its speed part keeps rising past 0.10 m/s, so fleeing an overtaking vessel is not free. Late or insufficient give-way action (Section 2.2.1) in the give-way classes is charged by

areq=clipΔ𝑦reqdreq,0,1, Δψc=max0,σwrapψ−ψe, Δu=max0,ue−u	(34a)

adone=Δu0.167 m/s+𝟙A=1∨Sstop=0Δψc20°	(34b)

vr8=clip1−TCPA15 s,0,1clipareq−adone,0,1	(34c)

where the speed credit is normalized by Δumin = 0.30 Uref = 0.167 m/s, and the heading change counts when the turn is feasible, or when slowing cannot clear and turning is the only help.

Figure 4 shows the reward at the deployed weights, drawn from the reward code with no policy run. At contact, the boundary term reaches −15, the ship-domain term −12.5, and the static-obstacle term −11, all below the COLREGs-group bound of −9 and the path-following bound of −3, so the order of the weights is visible, and each term is exactly zero beyond its range: 0.35 m from the hull to the boundary, 2.0 m of hull clearance for the obstacle term (decay scale 0.6 m), and, center to center, 1.25 m with the target abeam and 3.14 m with it ahead for the domain term (Figure 4a). At cruise speed, path following, progress, and the time penalty sum to +1.25 per step on the path with the heading along it; the sum turns negative beyond 0.48 of the half-width at a course error of 0° and beyond 0.31 at 45°, and it is negative everywhere at 90° (−0.70 on the path) (Figure 4b). The weights also guarantee that a collision always costs more than the largest COLREGs penalty over an encounter: |rcollision| = 300 > 9 × 20 = 180, the COLREGs-group bound over 20 decision steps (10 s).

Figure 4. Reward design at the deployed weights, drawn from the reward code (no policy run). (a) Weighted safety terms against distance: boundary (hull to boundary), ship domain with the target abeam and ahead (center to center), and static obstacle (hull clearance); the dashed and dotted lines mark the path-following bound (−3) and the COLREGs-group bound (−9). (b) Sum of path following, progress, and the time penalty at cruise speed against the cross-track error divided by half the local width, for course errors of 0°, 45°, and 90°.

The preference that Eqs. (23)–(34) encode was verified directly, with no policy involved. From the same engagement state, a scripted 30° crossing turn in the required direction earns a discounted return 61 higher than the same turn made the wrong way, whether the target crosses from port or from starboard. The reward is thus symmetric about the crossing direction and decisive about it. This is a property of the reward, established before training, and not a result about any learner or a guarantee for arbitrary trajectories.

#### 2.3.4. Runtime safety layer

Taking all way off is assigned to an engineered runtime safety layer, separate from the policy and the only element that can reverse the propeller; the policy can only slacken speed. The layer aims to reduce the own ship's collisions and has two parts (Algorithm 3, Table 7). A predictive safety filter acts at every decision with a hazard in reach: it rolls out the policy's command and a bank of alternative first commands, each followed by recovery maneuvers, on the identified vessel model with its rudder delay and servo lag, keeps the policy's command when it passes with margin, and otherwise issues the passing command closest to it or a plan found by cross-entropy search [68]. A permanent emergency stop, full astern with the rudder centered, is committed only at a decision without a checked plan, when every tested sequence makes contact within a short window under both a weak and a strong model of reverse thrust.

The layer has its own perception from onboard estimates only, leaving the policy's observation unchanged: a motion observer on the identified model, static returns remembered until fresh rays pass through them, target hypotheses admitted on observed motion and kept for a bounded time when a track is lost, and partly seen hulls completed from their axis of motion. Its banks, horizons, and models are finite, so it gives no guarantee and is evaluated empirically (Section 4.4). It is off during training and in every result for the learned policy outside Section 4.4, and its interventions are never attributed to the policy; when it acts, the overridden commands are recorded as the executed action in the next observation. In the field trials it runs in shadow mode, deciding and logging at every decision step without commanding the vessel, and an operator stop is the physical safety (Section 5.1).

| Algorithm 3: Runtime safety layer |
|---|
| Require: aπ: the policy's command [aδ, an] 𝒮, H: the layer's own snapshot (Section 2.3.4) and the actuator history Π, stop: the stored plan, if any, and the stop flag Ensure: a, stop: the executed command and the stop flag Function: SafetyLayer(aπ, 𝒮, H, Π, stop) 1:if stop then return (0, full astern) 2:if no hazard is in reach then return aπ    ▷ Table 7 3:for each first command a1 ∈ 𝒜 and recovery r ∈ ℛ do    ▷ Table 7 4:roll out a1 for T1, then r to Th, on the identified model from H 5:pass(a1) ← hard gaps kept and terminal run-out clear for some r 6:clr(a1) ← smallest gap over the rollout 7:if pass(aπ) and clr(aπ) ≥ ckeep then return aπ 8:if some a1 passes then 9:a ← the nearest passing a1 to aπ with clr ≥ min(ckeep, clrbest − ctol) 10:Π ← plan of a; return a 11:Π ← CrossEntropySearch(𝒮, H)    ▷ Table 7 12:if Π passes then return its first command 13:for each a1 ∈ 𝒜′, continuation k ∈ 𝒦, and reverse-thrust model m do 14:tc(a1, k, m) ← time to contact within Tstop 15:if max tc ≤ Tstop then stop ← true; return (0, full astern) 16:return the next command of Π while it holds, else aπ |

Table 7. Parameters of the runtime safety layer.

| Quantity | Value |
|---|---|
| Hazard in reach | a track within 7 m; a static return within 7 m and not more than 1 m astern of the own ship's position; the boundary within 1.5 m |
| Filter rollout T1, Th | first command held 1 s, then the recovery to 8 s, on the identified model with its rudder delay and servo lag; target hulls moved at constant velocity |
| First commands 𝒜 | the policy's command; rudder {−1, −0.5, 0, 0.5, 1} × propulsion {floor, cruise, ceiling}; a command that rejoins the path; with a track within 7 m, full astern at rudder {−1, 0, 1} |
| Recoveries ℛ | hard port or hard starboard at cruise for 2 s, then the rudder centered; the rudder centered at the propulsion floor; with a track within 7 m, full astern at rudder {−1, 0, 1} |
| Hard gaps (hull inflated by its 0.15 m margin) | 0.05 m to static returns, 0.02 m to the map boundary, 0.10 m to target hulls |
| Terminal run-out | a hull still moving faster than 0.10 m/s at 8 s needs a clear run ahead of static returns of 2.0 m, or 3 s at its final speed if shorter |
| Policy kept ckeep | when its command passes with clearance ≥ 0.15 m |
| Selection ctol | nearest to the policy's command by rudder difference² + 2 × propulsion difference² (full astern counted as −1.5), among the commands with clearance ≥ min(0.15 m, best clearance − 0.20 m) |
| Search | cross-entropy method [68], 3 rounds × 64 sampled sequences, 8 elites |
| Stop: when tested | only at a decision without a checked plan |
| Stop: first commands 𝒜′ | the policy's command, the command the filter would issue, the grid of 𝒜, and the full-astern commands |
| Stop: window Tstop | 2.5 s (5 decisions) |
| Stop: continuations 𝒦 | hold the command; stop; turn, then stop; turn, cruise, then stop |
| Stop: reverse thrust | weak, 25 % efficiency with 0.75 s delay; strong, 50 % with no delay (sequences that brake) |
| Stop: contact | the hull inflated by 0.15 m, the geometry by which a collision is scored, leaving the map boundary or overlapping a target's hull on its constant-velocity track; remembered static returns are not part of the test |
| Stop: action | full astern with the rudder centered for the rest of the episode |

#### 2.3.5. Curriculum

Training follows the seven stages of Table 8 over 3.0 × 10⁶ environment steps. In every stage, 15 % of episodes start slow, from rest or at up to half the cruise speed. Reactive and noncompliant targets are excluded from training, because a reactive opponent makes the training environment nonstationary and blurs the attribution of the policy's behavior to the formulation.

Table 8. Training curriculum over 3.0 × 10⁶ environment steps (stage boundaries on a 2.5 × 10⁶-step base budget).

| Stage | From step | Episode types | Obstacles | Channel share and widths | Coupled layouts |
|---|---|---|---|---|---|
| 1 | 0 | No target | 0–1 | basin only | — |
| 2 | 0.16 × 10⁶ | No target | 0–3 | basin only | — |
| 3 | 0.36 × 10⁶ | Head-on, crossing (both sides), null, no target; longer times to CPA | 0–1 | 0.15; 7–10 m | — |
| 4 | 0.64 × 10⁶ | All six types | 0–2 | 0.25; 4.5–10 m | — |
| 5 | 1.00 × 10⁶ | All six types | 0–3 (0/1/2/3 at 0.10/0.20/0.30/0.40) | 0.25; 3.5–10 m | — |
| 6 | 1.50 × 10⁶ | All six types | 1–3 (1/2/3 at 0.2/0.3/0.5) | 0.25; 3.5–10 m | 25 %; CPA guard halved |
| 7 | 2.00 × 10⁶ | All six types; 30 % of coupled targets change speed once | 1–3 (1/2/3 at 0.2/0.3/0.5) | 0.25; 3.5–10 m | 45 %; no CPA guard |

Channel share is the fraction of head-on, crossing, and overtaking draws placed in channels; the other episode types are always drawn in the basin, and in stages 6–7 the share applies to the episodes that are not coupled layouts.

#### 2.3.6. Reward check

The reward was checked with the deployed policy of Section 4 on the test set (1,000 episodes: 865 goal and 135 collision episodes; Figure 5). No term exceeds its weight, its largest per-step value, and the safety terms are larger per active step in collision episodes than in goal episodes: boundary 9.16 against 2.70, static obstacle 3.32 against 1.82, and ship domain 0.63 against 0.20 (Figure 5a). The −300 collision reward is about 12 times the integral of the COLREGs group in collision episodes (−24.7), so a collision outweighs any rule-related cost (Figure 5b).

Over all episodes, the realized order of the per-step magnitudes departs from the order of the weights in three places: the domain term realizes 0.47 of its 12.5 and is nonzero in 8.4 % of the episodes; the COLREGs group (2.34 of 9.0) lies above the obstacle term (2.06 of 11.0); and progress (1.45) lies above path following (1.37). The second departure depends on the scenario: in the coupled episodes, the obstacle term is nonzero in 97.3 % of the episodes and its per-step value, 2.44, exceeds that of the COLREGs group, 2.35, whereas in the decoupled episodes it is nonzero in 43.5 % of them.

Figure 5. Reward check with the deployed policy on the test set (1,000 episodes; 865 goal and 135 collision episodes). (a) Each term's weight, its largest per-step value, against its mean magnitude per step when active, for goal and collision episodes. (b) Mean episode integral of each term and of the terminal reward, by outcome. The mean return is +26.2 in goal episodes and −361.1 in collision episodes.

---

## 3. Training, baselines, and evaluation design

### 3.1. Deployed learner, baselines, and policy architecture

The deployed policy is trained with SAC [69], an off-policy maximum-entropy actor–critic method and the learner of the authors' earlier studies on the same vessel [13]. In the first study, with raw LiDAR beams and rudder-only control, SAC completed 90.0–95.5 % of 1,000 randomized static-obstacle episodes against 49.4–67.4 % for PPO across five reward weightings [62]. In the second, against a PPO baseline on the same observation, action, reward, and curriculum, its three seeds reached 92.4 % against 90.5 % for PPO on 500 episodes [13]; both studies concern static obstacles without a target vessel, so they motivate the choice rather than establish it. PPO [70], recurrent PPO with long short-term memory (LSTM) [71], and TQC [72] are therefore trained as baselines on the frozen formulation under the same protocol, all from Stable-Baselines3 2.3.2 and sb3-contrib 2.3.0 [73], from scratch, and with the defaults of their implementation except for the settings of Table 9. The formulation was developed with PPO, but it refers to no learning algorithm.

All four learners share one network: a scene encoder takes the range-sensor, boundary, own-ship motion, and path features and the previous action, 42 inputs in all, through two layers of 128 units; a target-slot encoder takes the target features and 12 of the 14 encounter features (all but the previous action), 28 inputs, through layers of 64, 64, and 32 units, gated by the presence bit; and the 160 concatenated features feed actor and critic heads of two layers of 256 units, with rectified linear units throughout. Recurrent PPO adds one LSTM layer of 256 units each for the actor and the critic. Each learner is trained with three seeds, every run to 3.0 × 10⁶ steps, and every SAC and TQC run reaches its best validation score at 2.8 × 10⁶ steps or later.

Table 9. Learner settings: the settings common to all four learners and, per learner, its own settings.

| Learner | Settings |
|---|---|
| All four | Discount γ = 0.951 per 0.5 s decision; reward normalization only (running scale, clipped at 10); 10 parallel simulators; 3.0 × 10⁶ environment steps; three seeds; validation-set evaluation every 2 × 10⁵ steps (SAC and TQC also at 2.5 × 10⁶), best checkpoint by goal rate − 2 × collision rate; the network of Section 3.1 |
| PPO [70] | Learning rate 3 × 10⁻⁴; 512 steps × 10 simulators per update; minibatch 512; 10 epochs; generalized advantage estimation [74] with a smoothing factor of 0.95; clipping range 0.2; target Kullback–Leibler divergence 0.03 (rollout length, minibatch size, and Kullback–Leibler limit set while the formulation was developed with PPO) |
| Recurrent PPO [71] | PPO settings, plus one 256-unit LSTM layer for the actor and a separate one for the critic |
| SAC [69] | Learning rate 3 × 10⁻⁴; replay buffer 10⁶ transitions; batch 256; target smoothing coefficient 0.005; 10⁴ random warm-up steps; automatic entropy temperature with target entropy −2, the negative dimension of the action, as in the library default [75]; one gradient step per environment step |
| TQC [72] | SAC settings; 2 critics × 25 quantiles; the top 2 quantiles of each critic dropped |

### 3.2. Training protocol and checkpoint selection

Every 2 × 10⁵ steps, each policy is evaluated on the validation set with the runtime safety layer off and scored as goal rate − 2 × collision rate; each seed is represented by its best validation checkpoint, and the final model of every run is also tested, as decided beforehand. The deployed learner family is the better of SAC and TQC on the test set by the three-seed mean, and the deployed seed the one of that family with the best validation score, so the test set decides which family is deployed as well as measuring it; the field trials of Section 5 are the independent evaluation of the deployed policy.

### 3.3. Classical comparators

Two nonlearned comparators run on the same test set. Both act on onboard quantities only, within the policy's actuator limits, follow the path by line-of-sight (LOS) guidance with a 2.5 m look-ahead [76,77], and are tuned on the 120 decoupled validation episodes with the learners' selection score before the test set is run.

LOS-DWA adds a dynamic-window avoidance layer [21] to LOS guidance with proportional–integral–derivative (PID) heading control: within 9 m of a track or scan point, or 1.0 m of the boundary, it simulates 56 candidate yaw-rate set-points and speeds for 16 s through the identified vessel model, rejects those that come within 0.20 m of a scan point or target hull, and scores the rest by heading, clearance, speed, path keeping, and smoothness. It knows obstacles but no rules, so it shows what collision avoidance without the COLREGs does in the same encounters. Its defaults are kept, because the best setting of a coordinate-descent search scored the same as the defaults.

The encounter-specific velocity-obstacle (VO) method is this study's interpretation of the method that Thyri and Breivik [31] designed for confined waters, not their implementation. It reads the encounter assessment of Algorithm 1 and follows its narrow-channel convention: candidate courses within ±90° at five speeds are swept for 20 s along a model of the hull's response; a candidate that brings the hull within 0.20 m of a target moved at constant velocity, or too close to a scan point or the boundary, is a velocity obstacle [78]; the passing side is a hard constraint while an encounter is engaged, released in extremis; and the rest are ranked by a cost on course deviation, speed loss, domain intrusion, course change, and static clearance. Coordinate descent over its horizon, hard gap, stand-on release, and two cost weights moved only the course-change weight, from 0.3 to 0.8. Sharing the encounter assessment and convention, it isolates the method from the rule set.

### 3.4. Evaluation design

#### 3.4.1. Data sets and the feasibility check

Training, validation, and test episodes are drawn by the generator of Section 2.1.4 from disjoint seed ranges, so no episode is shared between the sets (Table 10). The test set has 1,000 held-out episodes and is run once per policy; its coupled episodes include 108 on three fixed reference layouts, L1–L3, which are the basin layouts of the previous study [13], with the target drawn on their legs, and of its 301 crossings, 166 come from port and 135 from starboard.

Table 10. Composition of the validation and test sets.

| Set and part | Episodes | Composition | Use |
|---|---|---|---|
| Validation, decoupled | 120 | 20 per episode type (no target, null, head-on, crossing, overtaking, being overtaken), drawn at the stage-5 setting of the curriculum | Checkpoint selection; comparator tuning; learning curves |
| Validation, coupled | 150 | Three-obstacle layouts: 20 without a target and, for each of head-on, crossing from port, crossing from starboard, overtaking, and being overtaken, 20 with a constant-speed and 6 with a varying-speed target; all pass the space-time solvability check | Checkpoint selection; learning curves |
| Test set, decoupled | 664 | Basin and channel encounters of every type (basin head-on, crossing, overtaking, being overtaken, and null; channel head-on, crossing, and overtaking), with constant-velocity targets and, in the same scenarios, reactive targets and noncompliant head-on targets; near-duplicates removed | Headline evaluation, once per policy |
| Test set, coupled | 336 | Three-obstacle layouts: 156 with a constant-speed target, 150 with a varying-speed target, and 30 without a target; 228 in the three motifs of Section 2.1.4 and 108 on three fixed reference layouts | Headline evaluation, once per policy |

Every test episode passes a feasibility check: with perfect knowledge of the target's motion and the true vessel model, some maneuver of a library of up to 574 within the policy's action space (an A∗ route around the panels with a course alteration between −70° and +70° or a throttle command between −1 and +1 held for 4, 8, or 14 s), started once the onboard perception first tracks the target, about 2 s into the episode, must reach the goal with a clearance of 0.2 m throughout; 67 of the 1,000 episodes failed and were replaced by fresh ones of the same kind. The check shows that a solution exists, not that the policy can find it.

#### 3.4.2. Target behaviors

The test set adds target behaviors that training never shows. In the decoupled part, a reactive target avoids the own ship by the COLREGs-aware VO rule of Kuwata et al. [19], applied from its own side with the open-water role assignment, by course changes only and with a hard gap of 0.75 m, and a noncompliant target in a head-on encounter turns to port instead of to starboard, against Rule 14; in the coupled part, the target holds its speed or changes it once, as in stage 7.

#### 3.4.3. Metrics and reporting

The metrics are the success rate, the collision rate by type, the RMS cross-track error, the completion time, the mean speed, and, for target-ship safety, the ship-domain intrusion rate and the minimum hull-to-hull clearance. COLREGs-aware behavior is shown by encounter snapshots checked against track-based rule conditions (the side of the alteration, the passing side at the CPA, crossing ahead of the target, and course and speed held while being overtaken), not by per-rule compliance rates. Learner results are three-seed means with the seed range, because comparisons based on a few runs require an explicit statement of their uncertainty [60,61]; rates are pooled over the seeds, and continuous metrics are interquartile means [60].

---

## 4. Simulation results

This section reports the results on the test set; the runtime safety layer is off in every result outside Section 4.4. Each learner is represented by its three seeds at their best validation-set checkpoints; the deployed policy is a single run, and the two classical comparators are deterministic and run once. By the rule of Section 3.2, SAC is the deployed learner, because its three-seed mean success (0.846) exceeds that of TQC (0.830), and within SAC, seed 0 is the deployed policy, because it has the best validation score of the three seeds (+0.411).

### 4.1. Overall performance on the test set

Table 11 gives the principal results, the deployed policy first. Its success, 0.865, is the highest of the three SAC seeds, beside a three-seed mean of 0.846 (seed range 0.827–0.865). The coupled episodes are the main difficulty for every method, and obstacle collisions become the deployed policy's main failure there: 0.167 of the 336 coupled episodes end in an obstacle collision and 0.077 in a target collision. In the decoupled episodes, success in basin and channel encounters differs by at most 0.03 for every method except the encounter-specific VO (0.800 in the basin and 0.729 in channels); SAC, for example, completes 0.905 and 0.893, and LOS-DWA 0.880 and 0.854.

Table 11. Principal results on the test set (1,000 episodes; safety layer off).

| Metric | Deployed policy (SAC seed 0) | SAC (three seeds) | TQC | PPO | Recurrent PPO | LOS-DWA | Encounter-specific VO |
|---|---|---|---|---|---|---|---|
| Success | 0.865 | 0.846 0.827–0.865 | 0.830 0.815–0.838 | 0.750 0.747–0.753 | 0.717 0.638–0.757 | 0.770 | 0.675 |
| Success, decoupled (664 episodes) | 0.931 | 0.901 | 0.891 | 0.822 | 0.799 | 0.870 | 0.774 |
| Success, coupled (336 episodes) | 0.735 | 0.737 | 0.709 | 0.608 | 0.555 | 0.571 | 0.479 |
| Target collision | 0.053 | 0.063 | 0.067 | 0.154 | 0.184 | 0.080 | 0.116 |
| Obstacle collision | 0.070 | 0.074 | 0.082 | 0.066 | 0.065 | 0.109 | 0.130 |
| Boundary collision | 0.012 | 0.017 | 0.021 | 0.030 | 0.035 | 0.038 | 0.079 |
| Ship-domain intrusion | 0.087 | 0.112 | 0.125 | 0.239 | 0.251 | 0.142 | 0.177 |
| Minimum hull-to-hull clearance to the target (m) | 1.69 | 1.62 | 1.52 | 1.30 | 1.21 | 1.33 | 0.96 |
| RMS cross-track error (m) | 1.42 | 1.37 | 1.27 | 0.99 | 0.90 | 0.51 | 0.45 |
| Completion time, successful episodes (s) | 26.2 | 25.8 | 27.3 | 30.1 | 31.0 | 36.5 | 35.2 |

Learner columns are three-seed means, with the seed range below the success. Success, collision, and ship-domain intrusion rates are fractions of the episodes (LOS-DWA also times out in 0.003 of them; neither the learned policies nor the encounter-specific VO time out); the other rows are interquartile means. The RMS cross-track error is taken over all episodes, so a collision that ends an episode early can lower it. The target-ship rows cover the episodes with a target, and a ship-domain intrusion is the target's center entering the own ship's domain (3.14 m ahead, 1.57 m astern, 1.25 m abeam). Clearances are measured from the hull polygon with its 0.15 m margin.

On the same 1,000 episodes, 176 are completed only by the deployed policy and 81 only by LOS-DWA (exact McNemar test, p = 3.0 × 10⁻⁹); in the decoupled part, 75 against 35 (p = 1.7 × 10⁻⁴), and in the coupled part, 101 against 46 (p = 6.7 × 10⁻⁶). The deployed policy also collides with the target less often, enters its domain less often, and keeps a larger clearance. The learned policies travel faster than the cruise speed of 0.558 m/s and finish sooner (SAC: a mean speed of 0.749 m/s), whereas LOS-DWA travels more slowly (0.495 m/s) and follows the path more closely. The rudder saturation fraction is 0.050 for SAC, 0.110 for TQC, 0.303 for PPO, 0.342 for recurrent PPO, and 0.279 for LOS-DWA.

The encounter-specific VO has the lowest success of all methods, below that of LOS-DWA, which knows no rules. On the same episodes, 249 are completed only by the deployed policy and 59 only by the encounter-specific VO (exact McNemar test, p = 6.3 × 10⁻²⁹), 133 against 29 in the decoupled part (p = 4.1 × 10⁻¹⁷) and 116 against 30 in the coupled part (p = 3.9 × 10⁻¹³). It also has the highest boundary-collision rate and the smallest hull-to-hull clearance to the target. These results describe this study's interpretation of the method (Section 3.3), not the original.

Among the learned baselines, every off-policy seed succeeds more often than every on-policy seed (lowest off-policy seed 0.815, highest on-policy seed 0.757). The gap lies in the target collisions and the ship-domain intrusions, which roughly double from the off-policy to the on-policy learners, whereas the obstacle collisions are similar for all four (0.065–0.082). This agrees with the authors' earlier studies, in which SAC succeeded more often than PPO [13,62], although the formulation of this paper was developed with PPO. The seed ranges of SAC and TQC overlap, so the 0.016 between their means lies within the seed spread and no ranking between the two is claimed. The final models change no conclusion and would also select SAC (mean success 0.841 for SAC and 0.830 for TQC).

By encounter type (Figure 6), the deployed policy completes 0.914 of the head-on, 0.735 of the port-crossing, 0.778 of the starboard-crossing, 0.877 of the overtaking, and 0.943 of the being-overtaken episodes. Its weakest case is the coupled crossing from port, with 19 of 51 episodes completed (0.373) and 16 target and 15 obstacle collisions; over the three SAC seeds, this case reaches 0.490 (seed range 0.37–0.67). Crossings are the weakest type for every learner and for LOS-DWA (SAC 0.741 for crossings from port and 0.743 from starboard, against 0.859–0.901 for the head-on, overtaking, and being-overtaken episodes; LOS-DWA 0.699 and 0.630).

[Figure 6 placeholder] Success by encounter type on the test set (no encounter, that is, null and no-target episodes; head-on; crossing from port; crossing from starboard; overtaking; being overtaken; and all episodes): grouped bars, learners as the three-seed mean with the individual seeds and the seed range, LOS-DWA and the encounter-specific VO hatched without an interval.

Figure 6. Success by encounter type on the test set (safety layer off).

### 4.2. COLREGs-aware behavior by encounter type

Figure 7 shows the deployed policy in six successful test episodes, one per encounter type; it is a selection, not a sample. In the coupled layout without a target (a), the own ship passes to one side of three panels that crowd a slanted leg and rejoins the path near the goal (26.0 s). Head-on (b), on a reference layout, it alters about 48° to starboard (its first lateral departure, 3.2 m, is to starboard) and passes port to port (CPA 4.27 m at 13.0 s). Crossing from port (c), in a channel with one panel on the path, it turns about 40° to port, slows to 0.29 m/s, and passes astern of the target (CPA 2.53 m at 8.5 s) before clearing the panel. Crossing from starboard (d), on a reference layout with a target that changes speed, it turns about 50° to starboard and passes astern (CPA 3.02 m at 7.0 s). Overtaking (e), in the basin, it moves out to port of the slower target and passes it (CPA 3.04 m at 18.0 s).

When being overtaken (f), the own ship keeps within 0.10 m of its track and within 0.074 m/s of its speed, at 0.53–0.60 m/s, until the target is within 2.5 m; as the target passes to port (CPA 1.9 m at 9.5 s), it moves up to 0.52 m off its path, then speeds up to about 0.9 m/s and reaches the goal at 18.5 s. Each encounter panel passes the track-based rule conditions of Section 3.4.3, with course and speed held within 0.15 m and 0.15 m/s while being overtaken until the target is within 2.5 m, and panel (f) stays inside the 0.10 m/s at which the speed part of the hold term grows linearly (Eq. 33). The small room it then gives, which appears in each of the 29 successful being-overtaken episodes with a CPA of 1.2–4.5 m, reflects the competition between stand-on course keeping and the ship-domain term (Section 6.2).

[Figure 7 placeholder] Six trajectory panels, (a)–(f), one test episode per encounter type, as described in the caption.

Figure 7. Trajectories of the deployed policy (SAC seed 0) in six test episodes, one per encounter type: (a) no target, (b) head-on, (c) crossing from port, (d) crossing from starboard, (e) overtaking, and (f) being overtaken. Panels (a), (b), and (d) are coupled: (a) a generated layout without a target, and (b) and (d) two of the three fixed reference layouts, where the encounter takes place beside the panels. Panels (c), (e), and (f) are decoupled, with the panels clear of the encounter (a channel and the basin). The layouts also differ in the number of panels and the leg shape. Own-ship (blue) and target (red) hulls are drawn every 5 s; equal numbers mark the same instant, and later hulls are darker. The dotted segment marks the closest point of approach. The targets keep their course and do not give way; the target of panel (d) changes speed once.

### 4.3. Performance by target behavior

Table 12 gives the success by target behavior. In the decoupled part, reactive targets leave the success of the deployed policy essentially unchanged, whereas LOS-DWA and the encounter-specific VO succeed more often against reactive targets, which also maneuver to avoid the own ship.

Table 12. Success by target behavior (test set; safety layer off).

| Part and target behavior | n | Deployed policy (SAC seed 0) | SAC | TQC | PPO | Recurrent PPO | LOS-DWA | Encounter-specific VO |
|---|---|---|---|---|---|---|---|---|
| Decoupled, constant velocity | 340 | 0.941 | 0.903 | 0.885 | 0.775 | 0.755 | 0.835 | 0.726 |
| Decoupled, reactive | 258 | 0.922 | 0.901 | 0.895 | 0.877 | 0.823 | 0.888 | 0.787 |
| Decoupled head-on, constant velocity | 66 | 0.985 | 0.975 | 0.934 | 0.783 | 0.818 | 0.818 | 0.773 |
| Decoupled head-on, reactive | 66 | 0.924 | 0.919 | 0.914 | 0.924 | 0.884 | 0.939 | 0.909 |
| Decoupled head-on, noncompliant | 66 | 0.909 | 0.889 | 0.904 | 0.854 | 0.934 | 0.985 | 0.970 |
| Coupled, constant speed | 156 | 0.808 | 0.776 | 0.724 | 0.613 | 0.528 | 0.564 | 0.455 |
| Coupled, one speed change | 150 | 0.620 | 0.662 | 0.653 | 0.556 | 0.524 | 0.553 | 0.427 |
| Coupled, no target | 30 | 0.933 | 0.911 | 0.911 | 0.844 | 0.844 | 0.700 | 0.867 |

n: episodes per run; learners as three-seed means. Noncompliant targets occur only in head-on encounters, and the 340 and 258 decoupled episodes include the head-on rows' constant-velocity and reactive cases; the reactive target follows the velocity-obstacle rule of Kuwata et al. [19] from its own side (Section 3.4.2).

The head-on rows hold 66 episodes per run, so one episode is 0.015 of a row and differences below about 0.05 are not interpreted. Against the noncompliant head-on target, the deployed policy completes 60 of the 66 episodes, five of the others ending in a target collision, whereas LOS-DWA and the encounter-specific VO do better against it than against a constant-velocity head-on target.

In the coupled part, a target that changes speed once lowers the success of every method, and that of the deployed policy more than that of the classical comparators, although 30 % of the coupled targets of training stage 7 changed speed once; of the deployed policy's 150 episodes with a speed change, 35 end in an obstacle collision, 16 in a target collision, and 6 at the boundary.

### 4.4. Runtime safety layer

The deployed policy runs the 1,000 test episodes with the layer off and with it on, and nothing else changes. After a stop, every target brakes in a straight line at 0.471 m/s² until it is at rest, a convention of this evaluation, and the episode ends as stopped once the own ship is still (at most 0.05 m/s and 1°/s) and every target has stopped; a target that still strikes the stopped own ship is counted apart, and that count depends on the braking convention. The layer was chosen on the validation set, but the test set had been used during its development, so its test-set figures are not a fully held-out estimate.

Table 13. Runtime safety layer on the test set (deployed policy; 1,000 episodes).

| Metric | Layer off | Layer on |
|---|---|---|
| Own-vessel collisions | 135 (0.135) | 70 (0.070) |
| — with a static obstacle / the boundary / the target | 70 / 12 / 53 | 45 / 17 / 8 |
| — decoupled / coupled | 46 / 89 | 18 / 52 |
| Goals | 865 | 868 |
| Stopped | — | 52 |
| Target strikes on the stopped own ship | — | 9 |
| Timeouts | 0 | 1 |
| Decisions with a changed command | — | 0.089 |
| Episodes with a changed command | — | 0.361 |

Every episode has exactly one outcome (868 + 70 + 9 + 52 + 1 = 1,000); the changed decisions include every decision held after a stop.

With the layer, own-vessel collisions fall from 135 to 70 (Table 13), mainly target and obstacle collisions, whereas boundary collisions rise. Paired by episode, of the 135 episodes that end in an own-vessel collision without the layer, 39 reach the goal with it, 32 end stopped, 3 end with the target striking the stopped own ship, and 61 still end in a collision; of the 865 goals, 829 remain goals, 20 become stops, 9 own-vessel collisions, 6 target strikes, and 1 a timeout. The layer's purpose is fewer collisions, not more goals. On the validation set (270 episodes), own-vessel collisions fall from 53 to 24 and goals rise from 217 to 222, with 23 stops, and the layer changes 13.5 % of the decisions, 4.6 % outside the episodes that end in a stop.

---

## 6. Discussion

### 6.1. Answers to the central questions

The deployed policy completes the task with encounter-consistent behavior in most test episodes; its limit lies where the encounter and the static obstacles meet. It completes 0.865 of the test episodes (Table 11), 0.931 of the decoupled and 0.735 of the coupled ones. In the decoupled episodes, basin and channel encounters differ in success by at most 0.03 for the learned policies (Section 4.1), so the channel itself is not the difficulty. By encounter type, success ranges from 0.735 for crossings from port to 0.943 for being overtaken (Figure 6), and the encounter episodes of Figure 7, a selection rather than a sample, meet the track-based rule conditions of Section 3.4.3. In the coupled episodes, obstacle collisions become the main failure (0.167 of the 336, against 0.077 target collisions), the coupled crossing from port is the weakest case (19 of 51), and a target that changes speed once lowers coupled success to 0.620 (Table 12). When the panels take the room an avoiding turn needs, the vessel's slow yaw response and long stopping distance leave few feasible maneuvers. The runtime safety layer lowers own-vessel collisions from 135 to 70 while goals stay at 865–868 (Table 13), removing about half of the collisions without the policy's success depending on it.

The deployed policy succeeds more often than both classical comparators and avoids the target better, and the off-policy learners lead the on-policy ones. On the same 1,000 episodes, paired by episode, it succeeds more often than LOS-DWA (0.770) and the encounter-specific VO (0.675): 176 episodes are completed only by the deployed policy against 81 only by LOS-DWA (p = 3.0 × 10⁻⁹), and 249 against 59 for the encounter-specific VO (Section 4.1). It also collides with the target less often (0.053 against 0.080 and 0.116) and keeps a larger clearance to it (1.69 m against 1.33 m and 0.96 m; Table 11). LOS-DWA follows the path more closely (RMS cross-track error 0.51 m against 1.42 m) and more slowly, and both classical comparators gain against reactive targets, which also avoid the own ship (Table 12). Every off-policy seed succeeds more often than every on-policy seed, the gap lying in target collisions and ship-domain intrusions, whereas SAC and TQC are not ranked, because their seed ranges overlap. The deployed learner was chosen on the test set (Section 6.2), which is why the field trials are its independent evaluation.

How the deployed policy performs in physical basin trials is answered by the field runs of Section 5.4, reported per scenario as counts n/N beside their simulated twins (Section 5.2) and holding under the conditions of the trials: one basin, calm water, and constant-velocity targets. [PENDING — field results, Section 5.4]

### 6.2. Limitations

The study is bounded by its scope. It is posed at model scale and read at full scale under Froude similarity, which does not scale viscous effects, sensor range, perception latency, or actuator time constants (Section 2.1.5); the vessel model is used below the speed band of its identification data (Section 2.1.2); the water is calm; and each episode holds one target, so multi-vessel situations are not addressed. Within the COLREGs scope of Section 2.2.1, the stand-on vessel only keeps course and speed when being overtaken, its last-moment action is excluded by construction, and course keeping competes with the ship-domain term, whose weight (12.5) exceeds the cap of the COLREGs group (9.0). Channel width was not varied, so behavior in channels narrower than those of the test set is not established, and perception was not degraded beyond its nominal noise, with a two-dimensional LiDAR the only sensor tested.

The deployed learner family was chosen on the test set, so its test-set figures include that choice; the field trials are the independent evaluation of the deployed policy. The trials use constant-velocity targets only, because reactive, noncompliant, and speed-changing targets cannot be reproduced with the control available on the water, and they use the reference layouts and open basin legs but no channel; behavior against such targets and in channels therefore rests on simulation alone. Three seeds per learner give a limited estimate of training variability, so no ranking between SAC and TQC is drawn, and because every SAC and TQC run reached its best validation score at 2.8 × 10⁶ steps or later, a longer budget might change their results. The safety layer's test-set figures are not fully held out, its finite banks and models give no guarantee, and its count of target strikes depends on the braking convention. The encounter-specific VO is this study's interpretation, tuned here, not the original method, and no comparator keeps the open-water roles, so the effect of the narrow-channel convention is not measured. Finally, the classifier supplies the rule regime, so rule-related behavior is partly supplied rather than learned; ground truth drives the collision and clearance rewards in training; and the feasibility check uses perfect knowledge of the target's motion, so it shows that a solution exists, not that the policy can find it.

### 6.3. Future work

The indexed target slot (Section 2.3.2) allows concurrent multi-vessel encounters by retraining rather than redesign, and the stand-on scope can be widened to independent and last-moment action against noncompliant targets. A channel-width sweep would test the reference widths of Section 2.2.4 directly, a perception study with range noise and beam dropout characterized from the field logs would measure how encounter safety degrades with detection and tracking, and another range sensor, such as radar, would test the sensor independence of the interface. A comparator that keeps the open-water roles, a reference implementation of the encounter-specific VO, an ablation that hides the encounter features while keeping the COLREGs reward terms, and a second held-out set for choosing the deployed learner would each remove one of the limits above. Disturbance rejection under waves and current, and closing the gap between simulation and the vessel with the logged field runs, by fine-tuning in a field-calibrated simulator or by offline reinforcement learning, would carry the policy beyond the basin.
