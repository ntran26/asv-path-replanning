# Paper 3, Additional Material (rev. 9 Dec 2026)

Extracted 2026-12-09 from `Revision/Paper3_Additional_Material_rev09Dec.docx`. Tables S1-S20 and Algorithms S2, S7, S12, S14 support the paper's Sections 2-4; Table S8 (identification) is still a placeholder. Table layouts are flattened to rows; check a value against `MASTER_ARTIFACT_FACTS.md` when a row reads ambiguously.

Additional material. This file accompanies the paper for review. It collects material that a reviewer may ask for but that the paper does not need; items are numbered S1–S20 in the order of the paper, and each names the section it supports. Table, figure, equation, and reference numbers without an S refer to the paper.
Table S1. Target speeds by encounter type: generator band and realized range in the training, validation, and test sets. Supports Section 2.1.4.
| Encounter type | Speed ratio UTS/Uref (band) | Realized speed, training | Validation set | Test set |
| Head-on | 0.70–1.30 | 0.39–0.72 m/s | 0.39–0.72 m/s | 0.39–0.72 m/s |
| Crossing | 0.60–1.40 | 0.34–0.67 m/s (sample) | 0.34–0.75 m/s | 0.33–0.77 m/s |
| Own ship overtaking | 0.40–0.55 | 0.22–0.30 m/s | 0.22–0.30 m/s | 0.22–0.31 m/s |
| Being overtaken | 1.50–2.20 (realized ≤ about 2.0) | 0.85–1.11 m/s | 0.84–1.07 m/s | 0.84–1.10 m/s |
| Null (no conflict) | 0.85–1.15 | 0.48–0.64 m/s | 0.49–0.64 m/s | 0.48–0.64 m/s |
| No target | — | — | — | — |

Training: a sample of 40 decoupled draws per encounter type, so the generator band is the full-range statement for training; validation and test sets: every episode. The same bands generate the three sets, and the realized speeds agree across them. The being-overtaken band is drawn up to 2.20 times cruise, but realized ratios do not exceed about 2.0, so those targets move at 0.84–1.11 m/s, at most about twice the cruise speed. Crossings realize ratios up to about 1.4 in the decoupled scenarios and up to about 1.2 in the coupled layouts, whose targets are kept within 0.20–1.10 m/s.
| Algorithm S2: Episode generation (supports Section 2.1.4) |
| Require:seed: a seed from the set's own rangestage: the stage's classes and weights, channel share and widths, obstacle counts, CPA guard fraction gCPA, coupled share, speed-change share, and solvability flagF: a fixed layout (a leg and three panels), for the reference layouts; optionalEnsure:episode: the geometry, the own ship's start, the target (or none) with its initial state and behavior, and the panelsFunction: GenerateEpisode(seed, stage, F)	1:	if F is given, or with the stage's coupled share, then return CoupledLayout(F)	2:	draw 𝒞 from the stage's classes and weights    ▷ Table S4	3:	geometry ← channel with the stage's share if 𝒞 ∈ {head-on, crossing, overtaking}, else basin	4:	own ship at the start of the path, on its heading ψ, at UOS = Uref	5:	if 𝒞 = crossing then label it unescapable with probability pu	6:	repeat at most Ntry times	7:	if 𝒞 = null then place the target by the null bands    ▷ Table S3	8:	else draw c, UTS/UOS, T0, d0 from the class bands and a side    ▷ Tables S1, S3	9:	pTS(0) ← pOS(0) + (vOS − vTS) T0 + d0 n̂	10:	reject if the spawn range is outside the band, Classify ≠ 𝒞, or the track leaves the water	11:	if 𝒞 = crossing then reject unless the escape check agrees with the label	12:	until accepted	13:	draw panels along the panel span, outside gCPA T0 UOS of the CPA and off the spawn	14:	require an A∗ route ≤ rA times the leg, else redraw the panels, then thin them	15:	if the stage requires it and 𝒞 ≠ no target and not SpaceTimeSolvable() then redraw the episode	16:	return the episode	17:	function CoupledLayout(F): the leg and panels of F, or a basin leg and three panels in one motif	18:	the encounter by lines 2–12 on this leg, with the panels fixed and no CPA guard	19:	in stage 7, the target changes speed once with probability pv	20:	if the panels were drawn then reject unless SpaceTimeSolvable(); return the episode |

Table S3. Encounter classes of Algorithm S2: heading-crossing angle, speed ratio, time to CPA, miss distance, and spawn range. Supports Section 2.1.4.
| Class | c | UTS/UOS | T0 (s) | d0 (m) | Spawn range (m) |
| Head-on | 170–190° | 0.70–1.30 | 12.3–17.0 | uniform on [0, 2.0] | 13.8–19 |
| Crossing | 67.5–175° or 185–292.5° (60 % from port in training) | 0.60–1.40 | 7.9–14.8 | uniform on [0, 2.5] | 5–10 |
| Overtaking | −10° to 10° | 0.40–0.55 | 19.7–31.5 | uniform on [0, 2.0] | 6 to min(12, 16 (1 − UTS/UOS)) |
| Being overtaken | −10° to 10° | 1.50–2.20 | 9.9–15.8 | uniform on [floor, max(2.0, floor + 0.5)], floor = contact-free miss distance + 0.35 | 4–6 astern (own ship starts 6.9 m along the leg) |
| Null | −10° to 10° | 0.85–1.15 | — (placed) | — | 8–15 |

Times to CPA in seconds, miss distances and spawn ranges in meters; the floor of the being-overtaken miss distance is the contact-free miss distance plus 0.35 m. In training, 60 % of crossings come from port.
Table S4. Further parameters of Algorithm S2. Supports Section 2.1.4.
| Quantity | Value |
| Episode-type shares (training) | head-on 0.20; crossing 0.22 (60 % from port); overtaking 0.16; being overtaken 0.14; null 0.11; no target 0.17 |
| Speed ratio UTS/Uref | Table S1 |
| Miss distance d0 | 0–2.0 m; crossing 0–2.5 m; being overtaken, at least the contact-free miss distance plus 0.35 m |
| Unescapable crossings pu | 0.20, once per episode; escape check: hold course for 1.5 s, then coast to a stop or make a 60° alteration in the required direction |
| Null target | range 8–15 m, bearing 20–160° to either side, course within ±10° of the own ship's, speed ratio 0.85–1.15; accepted only if its CPA is at least 4 m or after the episode |
| Attempts Ntry | 200 per draw; on cap-out, the seed is redrawn, at most 20 times |
| Channel width | nominal width from the stage range; ratio of widest to narrowest drawn uniformly from [1.0, 1.8] |
| Panels (decoupled) | 1.0 m panels along 25–70 % of the path with lateral offsets |
| CPA guard fraction gCPA | 0.4 in stages 1–5, 0.2 in stage 6, none in stage 7 |
| A∗ route rA | 0.25 m grid; walls inflated by 0.40 m, panels by 0.45 m; route ≤ 2.25 × the leg; panels redrawn up to 20 times, then thinned |
| Space-time solvability | forward reachability on the A∗ grid; the own ship a point moving at up to 1.1 m/s in any direction, or waiting; every 0.5 s the reachable set grows by 0.55 m and every cell within 1.3 m of the target is removed; solvable if a cell within 0.5 m of the goal is reached in time; episode redrawn up to 30 times |
| Coupled layouts | basin leg with start and goal at x ∈ [2, 8] m (slant ≤ 14.1°); three 1 m panels in one motif along 28–85 % of the leg, ≥ 0.9 m from the walls and ≥ 0.4 m apart: gate with an on-path panel (0.40), slalom (0.30), side panel with an on-path panel (0.30) |
| Coupled targets pv | start inside the basin, keep 0.20–1.10 m/s, stop short of the wall, and their straight track clears every panel by 0.30 m; in stage 7, a single speed change with bounded acceleration with probability 0.30 |

Table S5. Rule-by-rule treatment of the COLREGs in the formulation. Supports Section 2.2.1.
| Rule | Content | Treatment |
| 8 | Action to avoid collision | Implemented: 8(b) readily apparent action (a 20° alteration or a 30 % slowdown counts as one full action, Rule 8 term, Eq. 34); 8(d) passing at a safe distance (required passing distance dreq, Eq. 11, and the ship-domain term); 8(e) slackening speed where no alteration fits (learned, Eq. 25) and taking all way off (runtime safety layer, Section 2.3.4). 8(a) only as timing pressure: the Rule 8 penalty grows as TCPA falls below 15 s, and many confined-water encounters begin inside that horizon, so ample time is not claimed. |
| 9 | Narrow channels | Adopted operating convention: 9(a) starboard stationing of the reference path; 9(b) motivates the crossing convention (Section 2.2.3); 9(e) represented by its geometric part only (no signals or agreement) |
| 13 | Overtaking | Implemented as two classes: own ship overtaking and own ship being overtaken |
| 14 | Head-on situation | Implemented: port-to-port passing. Keeping to the starboard side of the channel (Rule 9(a)) satisfies the rule without an alteration; a starboard alteration is required only when the target is not already clear, subject to the available width (Section 2.2.4). |
| 15 | Crossing situation | Implemented under the adopted convention: the own ship gives way to a crossing target from either side, passing astern of it — a starboard alteration for a target from starboard and a port alteration for a target from port. Stated explicitly, because a port alteration in a crossing reads as a departure from the open-water role assignment. |
| 16 | Action by give-way vessel | Implemented: early and substantial action through the Rule 8 terms |
| 17 | Action by stand-on vessel | Partially: 17(a)(i) course and speed keeping when being overtaken; the hold penalty is released in extremis (DCPA < dreq, TCPA < 5 s), so the reward never pays for holding course into a collision. 17(b) is out of scope by construction (being-overtaken draws are contact-free, Section 2.1.4); 17(a)(ii) is out of scope and left to future work. |
| 2, 5, 6, 7 | Responsibility, lookout, safe speed, risk of collision | Acknowledged and operationalized implicitly: Rule 5 by the perception pipeline, Rule 7 by the collision-risk index |
| 18 | Responsibilities between vessels | Out of scope: no vessel-status responsibilities are modeled; the crossing convention rests on Rule 9(b), not on Rule 18 |
| 19; 20–37 | Restricted visibility; lights, shapes, sound and light signals | Out of scope: no corresponding sensing or signaling on the platform |

Table S6. Reference widths: derivation and comparison with the test set. Supports Section 2.2.4.
| Encounter | Condition | Width | Value | Breadths |
| Head-on | Target keeps to its own side: the vessels pass port to port, each at its station, without altering course; the channel holds two vessels abreast at the required passing distance | W ≥ dreq + 2dwall | 3.80 m | 7.6 |
| Head-on | Target holds the centerline: the own ship produces the whole separation, its centerline dreq from the target's and dwall from the wall, so W/2 ≥ dreq + dwall | W ≥ 2dreq + 2dwall | 6.30 m | 12.6 |
| Crossing | Own ship at its starboard station, a quarter of the width from the starboard wall; the give-way alteration needs one abeam semi-axis of starboard room | W ≥ 4(b + dwall) | 7.60 m | 15.2 |
| Overtaking | Head-on width plus a margin for pose drift over the time the vessels remain abreast | W ≈ 3.80 m + 2 × 0.0101 m/s × 22.8 s | 4.26 m | 8.5 |

With b = 1.25 m the abeam semi-axis of the ship domain (dreq = 2b = 2.5 m) and dwall = 0.65 m the lateral margin between each vessel's track and the wall. Above 6.30 m, a head-on pass at the required distance fits whatever the target does; between 3.80 m and 6.30 m, it fits only if the target keeps to its own side, and otherwise the starboard alteration is not feasible and slowing does not help, because the stopping test fails against a reciprocal target converging on the own ship's track; below 3.80 m, no head-on pass at the required distance exists. The difference between the two head-on widths is the room that a target keeping to its own side gives back. In the test set, the channel encounters have nominal widths of about 6.9–10.6 m, narrowing to about 5.6–6.2 m at the CPA in the narrowest cases, so the head-on and overtaking encounters lie entirely above their 3.80 m and 4.26 m widths and mostly above the 6.30 m centerline case, whereas channel crossings span the 7.60 m crossing width. Measured from the hull side, as the room test measures its wall clearance, the widths grow to 4.30, 6.80, 4.76, and 8.60 m (the wall-margin check of Section 2.2.4).
| Algorithm S7: Feasibility sector pooling (supports Section 2.3.1) |
| Require:d1, …, dN: gated beam ranges, returns beyond the boundary set to Rmaxedge1, …, edgeM+1: sector edges (bearings)ws, Δθ, Rmax: safe width, beam spacing, and maximum range (Table 4 of the paper)Ensure:d̄k, ck, k = 1, …, M: pooled distance and closeness of each sectorFunction: SectorPooling(d)	1:	for k = 1, …, M do	2:	D ← ranges of the beams with bearing in [edgek, edgek+1), in angular order	3:	if D = ∅ then d̄k ← Rmax; continue	4:	d̄k ← max(D)	5:	for each ξ ∈ D with ξ > 0, in ascending order do	6:	a ← Δθ ξ;  y ← a/2;  open ← false	7:	for each dj ∈ D, in angular order do	8:	if dj > ξ then y ← y + a else y ← y + a/2	9:	if y > ws then open ← true; break	10:	if dj ≤ ξ then y ← 0	11:	if not open then d̄k ← ξ; break	12:	ck ← 1 − min(d̄k, Rmax)/Rmax    ▷ Eq. (20) of the paper	13:	return d̄, c |

Changes from the form in the previous study [13]: the input is the map-gated scan, so the pooled sectors contain every gated return, the target's hull included; the 27 sectors are non-uniform, fine at the bow and coarse abeam, so beams are assigned to sectors by bearing against explicit sector edges rather than by index (the previous study used 25 uniform sectors); and Δθ is the sensor's true beam spacing of 0.5°, whereas the previous study used the swath divided by the beam count (1.205°). Pooled values are therefore not comparable between the two studies. [13] and [35] refer to the reference list of the paper.
Table S8. Identification procedure and fit statistics of the vessel model. Supports Section 2.1.2.
[Placeholder] The identification procedure of the three-degree-of-freedom maneuvering model with actuator dynamics, and its fit statistics, for each identified parameter and for the 28 bootstrap solutions.
Table S9. Reward scale audit of the deployed policy on the test set (1,000 episodes). Supports Section 2.3.6.
| Term | Weight | Episode integral | Share of the absolute dense reward | Episodes with the term active | Magnitude per active step |
| Boundary rbnd | 15.0 | −1.25 | 0.004 | 0.034 | 5.36 |
| Ship domain rdom | 12.5 | −0.17 | 0.002 | 0.084 | 0.47 |
| Obstacles robs | 11.0 | −20.60 | 0.094 | 0.616 | 2.06 |
| COLREGs group rcol | 9.0 | −26.86 | 0.126 | 0.840 | 2.34 |
| Path following rpf | 3.0 | −66.39 | 0.306 | 1.000 | 1.37 |
| Progress rprog | 1.5 | +69.71 | 0.338 | 1.000 | 1.45 |
| Smoothness rsmooth | 0.5 | −14.62 | 0.071 | 1.000 | 0.30 |
| Time penalty rtime | 0.25 | −11.94 | 0.058 | 1.000 | 0.25 |
| Terminal rterm (+100 goal, −300 collision) | — | +46.00 | — | 1.000 | — |
| Episode return | — | −26.12 | — | — | — |

Terms in the order of the weights of Table 6, largest first. Weight: the largest per-step contribution (Table 6); episode integral: the mean weighted integral over an episode; share: the mean share of the episode's absolute dense reward; active: the share of episodes in which the term is ever nonzero; per active step: the mean magnitude per step on the steps where the term is nonzero. The run reproduces the test-set run of Table 11 episode for episode (outcome and length identical in all 1,000 episodes), and the terms add up to every episode's return (largest difference 1.3 × 10⁻¹³). The terminal mean reflects 865 goals and 135 collisions. Over whole episodes, path following and progress make up most of the dense reward (shares 0.306 and 0.338) and nearly cancel (−66.39 and +69.71); the COLREGs group and the obstacle term make up 0.126 and 0.094, and the boundary and domain terms together less than 0.01. Goal episodes return +26.16 on average and collision episodes −361.11; in the collision episodes, the mean integral of the COLREGs group is −24.67. Against the failure of the earlier formulation, in which the obstacle term was about 49 times weaker than the path-following term at contact distance [13], the obstacle term here is larger than the path-following term on the steps on which it acts (2.06 against 1.37 per step; 3.32 in the collision episodes). The time penalty equals its weight on every step on which it applies, by construction.
[Figure S10 placeholder] Validation-set success rate every 2 × 10⁵ steps for the four learners: three-seed mean, individual seeds and seed-range band, with the curriculum stage boundaries marked.
Figure S10. Validation-set success rate of the four learners during training. Supports Section 3.1.
Run histories. Seed 0 of each learner was first trained to 2.5 × 10⁶ steps and then continued in stage 7 to 3.0 × 10⁶ steps; seeds 1 and 2 were each trained in one run to 3.0 × 10⁶ steps with the same stage timing, except that TQC seed 2 was interrupted once and resumed from its 7.5 × 10⁵-step checkpoint with its replay buffer. SAC and TQC were also evaluated on the validation set at 2.5 × 10⁶ steps. A run is retrained only for a documented defect, namely a mismatch with the frozen configuration or an interrupted or corrupted run, and no seed is retrained or replaced because of its result; further seeds, if any are added, are added for every learner. Every SAC and TQC run reaches its best validation score (goal rate − 2 × collision rate) at 2.8 × 10⁶ steps or later and scores higher at 3.0 × 10⁶ than at 2.0 × 10⁶ steps; the best scores range from +0.300 to +0.411 for SAC, from +0.267 to +0.378 for TQC, from −0.033 to +0.100 for PPO, and from −0.289 to +0.033 for recurrent PPO (Table S20).
Table S11. Inputs and steps shared by the classical comparators. Supports Section 3.3.
| Input | Content |
| Own ship | estimated pose (pOS, ψ); measured surge u, sway v, and yaw rate r; sideslip = clip(atan2(v, max(u, 0.15 m/s)), −20°, 20°) |
| Path | the path tangent ψp at the nearest station; the cross-track offset ey (positive to starboard) |
| Map | the boundary polygon, known exactly |
| Static points | gated returns short of the 16 m maximum range, placed from the sensor origin (LOA/2 ahead of the center); returns within 1.8 m of a track removed as the target's own; the last 4 scans (2 s) kept, so that the aft mask and the dead zone do not drop a passed obstacle; remembered returns within 2.0 m of a track's present position removed; thinned to one per 0.25 m cell |
| Tracks | the confirmed moving tracks of Algorithm 2: pTS, vTS, and a hull heading (the axis of a hull fit when the cluster gives a reliable fit, else the direction of vTS when its speed exceeds 0.05 m/s, else 0°) |

Both comparators build one snapshot of these inputs at each 0.5 s decision from onboard quantities only; simulator truth never enters the selection of an action. The encounter context of Algorithm 1 is computed in every episode; the encounter-specific VO reads it, and LOS-DWA does not. Shared steps: the LOS course is ψp + atan2(−ey, 2.5 m), a ground course with a look-ahead of 2.5 m, about 1.6 hull lengths between perpendiculars [76,77]. Clearances are computed at hull level: the own hull is the LOA × B rectangle enlarged by the 0.15 m hull margin, the collision hull of the environment, and a track's hull is the same rectangle and margin at the track's hull heading, moved along its constant-velocity track. The gap between two hulls is their separating-axis gap, a lower bound on their distance; the clearance from the hull to a point is the distance from the rectangle to the nearest static point; and the clearance to the boundary is the distance from the center to each polygon edge less the rectangle's extent along that edge's normal. The yaw-rate loop, YawRateLoop, maps a demand in °/s to aδ = clip(demand/10.4 + 0.08 (demand − r), −1, 1), and the speed loop, SpeedLoop, maps a speed demand to an RPM demand of speed/(0.093 m/s per RPM) + 6 (speed − u), zero for a zero demand and clipped to [0, 12], and that to an = clip((RPM demand − 6)/6, −1, 1), the inverse of Eq. (2). The action [aδ, an] has the limits of the policy: a rudder angle of ±40°, 0–12 RPM, and no astern.
| Algorithm S12: Encounter-specific VO comparator at each decision step (supports Section 3.3) |
| Require:𝒮: the snapshot of shared inputs (Table S11)𝒞, σ, engaged, extremis: the encounter features of each track (Algorithm 1)χprev: the course chosen at the previous decision, none at the startEnsure:[aδ, an]: the actionFunction: VOComparator(𝒮, χprev)	1:	χLOS ← ψp + atan2(−ey, ΔLOS)	2:	𝒱 ← ({ψ + θ : θ ∈ Θ} ∪ {χLOS}) × {1, 0.75, 0.5, 0.25, 0} Uref    ▷ Table S13	3:	for each candidate (χ, U) ∈ 𝒱 do	4:	sweep: hold ψ for td, turn toward χ at ωmax; speed toward U with τdown or τup; samples to Ttrk	5:	tc ← first sample with a hull gap < ghull;  ts ← first sample within Tst closer than gst to a point or gbnd to the boundary	6:	pst ← static soft-margin penalty;  pdom ← largest class-scaled domain intrusion	7:	wrong ← an engaged head-on, crossing, or overtaking track on which the candidate closes is passed on the wrong side	8:	J ← wχ|χ − χLOS| + wU max(0, Uref − U)/Uref + wdompdom + wΔ|χ − χprev| + wstpst	9:	clear ← [tc = ∞ and ts = ∞];  preferred ← the candidate nearest to (χLOS, Uref)	10:	if a track is being overtaken, min(tc, ts) of preferred > Trel, and preferred is not wrong then choice ← preferred	11:	else	12:	allowed ← clear and not wrong	13:	if a track is in extremis or no candidate is allowed then allowed ← clear	14:	if some candidate is allowed then choice ← the allowed candidate of least J	15:	else choice ← the candidate with the latest min(tc, ts); ties by J	16:	χprev ← the course of choice	17:	aδ ← YawRateLoop(clip(kψ wrap(χ − β − ψ), −ωmax, ωmax));  an ← SpeedLoop(U)	18:	return [aδ, an] |

Table S13. Parameters of the encounter-specific VO comparator (Algorithm S12). Supports Section 3.3.
| Parameter | Value |
| Look-ahead ΔLOS | 2.5 m (Table S11) |
| Candidate courses Θ | −90° to +90° in steps of 5°, plus the LOS course (38) |
| Candidate speeds | {1, 0.75, 0.5, 0.25, 0} × Uref, Uref = 0.558 m/s (6 RPM); 0 = zero RPM, coasting; 38 × 5 = 190 candidates |
| Horizons Ttrk, Tst and sample step | 20 s for tracks; 10 s for static points and the boundary; samples every 0.25 s |
| Maneuver model of the sweep td, ωmax, τdown, τup | 1 s before the turn starts, then 6°/s; speed time constants of 60 s down and 20 s up |
| Hard gaps ghull, gst, gbnd | 0.20 m between the enlarged hulls, tracks moved at constant velocity; 0.15 m to a static point; 0.05 m to the boundary |
| Ship domain | the own ship's, 3.14 m ahead, 1.57 m astern, and 1.25 m abeam; scaled (ahead, astern, abeam) by (1.0, 1.0, 1.2) head-on, (1.5, 1.0, 1.0) crossing, (1.0, 1.0, 1.2) overtaking, and (1, 1, 1) otherwise; domain distance 1 on the edge and 0 at the center, penalty max(0, 1 − distance) |
| Passing side | head-on: the target to port at the CPA; crossing: the own ship astern of the target at the CPA (no test if the target moves slower than 0.05 m/s); overtaking: the side that σ names (σ = −1, a port pass, also when σ = 0); judged on the CPA of the candidate velocity, TCPA clipped to [0, 20 s]; binds every closing candidate while the encounter is engaged (engaged when 0 < TCPA ≤ 25 s and DCPA < 3.75 m, held until TCPA < 0 or DCPA > 6.25 m); released in extremis or when no clear candidate keeps it |
| Stand-on Trel | being overtaken: the preferred candidate, while it stays clear for more than 12 s and keeps any passing side |
| Cost weights wχ, wU, wdom, wΔ, wst | course 1.0, speed 0.5, domain 3.0, course change 0.8, static 1.0 (course terms per 180°, the speed term per Uref) |
| Static soft margin | penalty max(0, 0.60 m − smallest static clearance within 10 s)/0.45 m: 1 at 0.15 m and 0 at 0.60 m (the boundary clearance raised by 0.10 m) |
| Course autopilot kψ | yaw-rate demand 0.3 s⁻¹ × heading error, capped at ±6°/s, the turn rate of the sweep; β is the sideslip of Table S11 |
| Tuning | coordinate descent on the decoupled part of the validation set, in the build used for checkpoint selection (search on 60 episodes, 10 per type; the winner rescored on all 120; score goal rate − 2 × collision rate): horizon {12, 20, 30} s, hard gap {0.20, 0.35, 0.50} m, stand-on release {8, 12, 18} s, course-change weight {0, 0.3, 0.8}, domain weight {1.5, 3, 6}; only the course-change weight moved, 0.3 → 0.8 (all 120 episodes: score +0.350 → +0.475, success 0.783 → 0.825) |

The encounter-specific VO reads the held class, the required turn sense, the engagement state, and the in-extremis flag that the learned policy observes. Its candidate velocities are swept along a model of the hull's turn and speed response rather than taken as immediately available. Its passing side follows the narrow-channel convention: in a head-on encounter the target must pass down the own ship's port side, in a crossing the own ship passes astern of the target from either side, and in overtaking it passes on the side that the required turn sense names. The constraint is judged on the encounter and held while the encounter is engaged, so that a candidate cannot escape it by opening the pass on its own, and it is also released when no clear candidate satisfies it. Intrusion into a ship domain scaled per encounter class is penalized rather than forbidden, so that a narrow channel can admit a small intrusion where no clear pass exists, and when being overtaken the method holds the LOS course at cruise while that velocity stays clear, as the stand-on rule requires.
| Algorithm S14: LOS-DWA comparator at each decision step (supports Section 3.3) |
| Require:𝒮: the snapshot of shared inputs (Table S11)H, I: the controller's copy of the rudder delay line and servo, advanced with every issued aδ; the heading PID's integralcprev: the previous choice (set-point or LOS-PID, and speed fraction), none at the startEnsure:[aδ, an]: the actionFunction: LOSDWA(𝒮, H, I, cprev)	1:	if no track or static point is within Reng and the boundary is farther than dbnd then	2:	cprev ← none; return LOSPID(Uref)	3:	𝒞 ← set-points Ω × speeds {1, 0.5, 0} Uref × holds {3, 6} s, plus LOS-PID at {1, 0.5} Uref    ▷ Table S15	4:	for each candidate c ∈ 𝒞 do	5:	simulate Tp in closed loop on the identified model from u, v, r, ψ and H: YawRateLoop(ω) within the hold, then the LOS heading law	6:	clr ← min(static clearance over dwin, target-hull gap over Twin);  tv ← first sample with clr < g	7:	score(c) ← wh heading + wd distance + wv velocity + wp path − ws smoothness    ▷ Table S15	8:	if some candidate has tv = ∞ then choice ← the feasible candidate of highest score	9:	else choice ← the candidate with the latest tv; ties by clr, then by score	10:	cprev ← choice	11:	if choice is LOS-PID then return LOSPID(its speed)	12:	I ← 0;  aδ ← YawRateLoop(its set-point);  an ← SpeedLoop(its speed)	13:	return [aδ, an]	14:	function LOSPID(U): e ← wrap(χLOS − β − ψ)	15:	aδ ← clip(e/ke − r/kr + I, −1, 1)	16:	if |e| < eI then I ← clip(I + eΔt/ki, −Imax, Imax) else I ← 0.9 I	17:	return [aδ, SpeedLoop(U)] |

Table S15. Parameters of the LOS-DWA comparator (Algorithm S14). Supports Section 3.3.
| Parameter | Value |
| Engagement Reng, dbnd | a track or a static point within 9 m (the point no more than 1 m abaft the own-ship center); the hull within 1.0 m of the boundary |
| Yaw-rate set-points Ω | −9 to +9°/s in steps of 2.25°/s (9); demands to the yaw-rate loop, not achieved rates; 54 + 2 = 56 candidates |
| Speeds | {1, 0.5, 0} × Uref (0 = zero RPM, coasting); LOS-PID at {1, 0.5} × Uref |
| Hold times | 3 s, 6 s; then the prediction hands back to the LOS heading law without its integral, on the LOS course at the predicted position, less the predicted sideslip |
| Prediction Tp | 16 s, RK4 at 0.125 s on the identified model, from the measured u, v, r, ψ, the servo state, and the commands still in the delay line; the identified rudder delay of 0.73 s, modeled as 6 samples of 0.125 s; at each 0.5 s decision the speed loop and the yaw-rate loop or heading law set the command |
| Feasibility windows dwin, Twin | static points and boundary: the first 5.5 m traveled (10 s at cruise; the first sample at least); tracks: the first 10 s |
| Feasibility gap g | 0.20 m to a static point and between the enlarged hulls; 0.05 m to the boundary (the boundary clearance enters raised by 0.15 m) |
| Objective terms | heading: 1 − |wrap(LOS course at the window's last position − predicted heading there)|/180°; distance: clip(clr, 0, 1.5 m)/1.5 m; velocity: clip(mean predicted speed in the first 10 s/Uref, 0, 1); path: 1 − clip(mean |ey| in the window/2 m, 0, 1); smoothness: 0 if cprev = none, else |speed fraction − previous fraction| plus |set-point − previous set-point|/(18°/s) if both are set-points, 0 if both are LOS-PID, and 1 if one of each |
| Objective weights wh, wd, wv, wp, ws | heading 1.0, distance 1.0, velocity 0.5, path 0.6, smoothness 0.25 |
| Heading PID ke, kr, ki, eI, Imax | 35° per unit rudder, 18°/s per unit rudder of yaw rate, 600 °·s per unit integral inside eI = 10° (limit ±0.15), decaying by 10 % per decision outside |
| Tuning | defaults kept: the preferred setting of the search (a 14 s target window and a 1.0 m distance cap) scored the same as the defaults on all 120 decoupled validation episodes, in an earlier build of the same 120 episodes with the same encounters but three panels in 29 rather than 53 of them |

LOS-DWA follows the path alone while no track or scan point lies within 9 m and the hull is more than 1.0 m from the boundary. Its window is the set of trajectories that the vessel can fly, transport delay and servo lag included, rather than a set of arcs of constant curvature, because this hull needs about 5 s to build its turn rate; a track enters it with no classification, turn sense, or stand-on behavior.
Table S16. Seed ranges and identifiers of the episode sets. Supports Section 3.4.1.
| Set | Seeds and identifier |
| Training | seeds 0–99,999 |
| Validation, coupled | a block starting at 360,000; the validation set is regenerated from its seed blocks by the frozen generator (formulation digest 03a9c0c22f53ee0b) |
| Test, coupled | blocks at 310,000–349,999, from 450,000, and from 600,000, which no training or validation draw uses |
| Test set | frozen and identified by its digest (test set v4, a8c40beb234ea7f9); 67 of the 1,000 episodes were replaced to pass the feasibility check |

Table S17. Full results on the test set (1,000 episodes; safety layer off). Supports Section 4.1. Tables S17–S19 give every metric for all 1,000 test episodes and for the 664 decoupled and 336 coupled episodes; the values of the deployed policy itself are in Table 11.
| Metric | SAC | TQC | PPO | Recurrent PPO | LOS-DWA | Encounter-specific VO |
| Success | 0.846[0.834, 0.857] | 0.830[0.817, 0.842] | 0.750[0.736, 0.764] | 0.717[0.702, 0.731] | 0.770[0.747, 0.793] | 0.675[0.649, 0.700] |
| Target collision | 0.063[0.055, 0.072] | 0.067[0.058, 0.076] | 0.154[0.142, 0.166] | 0.184[0.171, 0.197] | 0.080[0.065, 0.096] | 0.116[0.098, 0.134] |
| Obstacle collision | 0.074[0.066, 0.083] | 0.082[0.072, 0.091] | 0.066[0.058, 0.075] | 0.065[0.057, 0.073] | 0.109[0.092, 0.127] | 0.130[0.111, 0.149] |
| Boundary collision | 0.017[0.013, 0.022] | 0.021[0.016, 0.026] | 0.030[0.024, 0.036] | 0.035[0.029, 0.041] | 0.038[0.027, 0.050] | 0.079[0.064, 0.095] |
| Timeout | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] | 0.003[0.000, 0.007] | 0.000[0.000, 0.000] |
| RMS cross-track error (m) | 1.370[1.342, 1.398] | 1.269[1.240, 1.298] | 0.994[0.967, 1.021] | 0.905[0.878, 0.933] | 0.515[0.483, 0.548] | 0.445[0.413, 0.480] |
| Completion time, successful episodes (s) | 25.8[25.8, 26.0] | 27.3[27.1, 27.5] | 30.1[29.6, 30.2] | 31.0[30.8, 31.2] | 36.5[36.2, 36.9] | 35.2[35.2, 35.4] |
| Path-length ratio, successful episodes | 0.990[0.988, 0.991] | 0.986[0.985, 0.987] | 0.970[0.969, 0.971] | 0.965[0.964, 0.966] | 0.953[0.952, 0.954] | 0.949[0.948, 0.950] |
| Mean speed (m/s) | 0.749[0.746, 0.752] | 0.713[0.711, 0.716] | 0.608[0.604, 0.612] | 0.602[0.599, 0.605] | 0.495[0.491, 0.499] | 0.528[0.526, 0.530] |
| Minimum speed (m/s) | 0.504[0.500, 0.508] | 0.503[0.499, 0.506] | 0.389[0.383, 0.395] | 0.429[0.423, 0.434] | 0.322[0.312, 0.333] | 0.390[0.384, 0.395] |
| Minimum clearance to the obstacles (m) | 0.664[0.641, 0.688] | 0.599[0.578, 0.620] | 0.746[0.718, 0.778] | 0.838[0.808, 0.870] | 0.634[0.591, 0.677] | 0.360[0.332, 0.387] |
| Minimum clearance to the boundary (m) | 0.813[0.810, 0.816] | 0.818[0.816, 0.821] | 0.818[0.815, 0.821] | 0.816[0.814, 0.819] | 0.824[0.820, 0.828] | 0.819[0.815, 0.824] |
| Ship-domain intrusion | 0.112[0.101, 0.123] | 0.125[0.114, 0.137] | 0.239[0.225, 0.253] | 0.251[0.236, 0.265] | 0.142[0.123, 0.162] | 0.177[0.158, 0.197] |
| Deepest domain intrusion, episodes with an intrusion (fraction of the domain radius) | 0.208[0.188, 0.230] | 0.192[0.175, 0.210] | 0.232[0.217, 0.247] | 0.271[0.257, 0.285] | 0.215[0.182, 0.250] | 0.226[0.197, 0.258] |
| Time inside the domain, episodes with an intrusion (s) | 1.567[1.422, 1.638] | 1.622[1.430, 1.681] | 1.755[1.617, 1.809] | 2.296[1.811, 2.351] | 2.117[1.890, 2.316] | 1.897[1.668, 2.174] |
| Closest approach, center to center (m) | 2.828[2.785, 2.872] | 2.705[2.660, 2.749] | 2.462[2.421, 2.505] | 2.351[2.310, 2.392] | 2.473[2.407, 2.542] | 2.054[2.009, 2.102] |
| Minimum hull-to-hull clearance to the target (m) | 1.619[1.581, 1.658] | 1.519[1.482, 1.557] | 1.299[1.257, 1.341] | 1.205[1.162, 1.247] | 1.330[1.281, 1.382] | 0.957[0.928, 0.987] |
| Rudder saturation fraction | 0.050[0.048, 0.053] | 0.110[0.106, 0.113] | 0.303[0.298, 0.308] | 0.342[0.335, 0.349] | 0.279[0.271, 0.288] | 0.162[0.157, 0.167] |
| Mean absolute rudder rate (°/s) | 23.7[23.5, 23.9] | 26.8[26.6, 27.0] | 31.5[31.0, 32.0] | 38.6[38.1, 39.1] | 26.2[25.7, 26.6] | 29.5[29.2, 29.9] |
| Control effort (integrated squared rudder command) | 10.4[10.3, 10.5] | 12.9[12.8, 13.1] | 12.4[12.1, 12.6] | 11.7[11.5, 12.0] | 14.1[13.6, 14.5] | 11.6[11.3, 12.0] |

Point estimates with 95 % intervals in brackets. Rates and the rudder saturation fraction are means of per-episode values, pooled over the three seeds; the other rows are interquartile means [60]. The intervals come from a stratified bootstrap over the test-set cells, pooled over runs, with 5,000 resamples; LOS-DWA and the encounter-specific VO are deterministic, so their intervals reflect episode variance only. Completion time and path length cover the successful episodes, because a collision truncates an episode, and the RMS cross-track error covers all episodes; the target-ship rows cover the episodes with a target, the obstacle clearance the episodes with a static obstacle, and intrusion depth and time the episodes with an intrusion. Clearances are measured from the hull polygon with its 0.15 m margin, and a path-length ratio below 1 reflects the goal test (within 1.25 m of the path end) and cut corners. By encounter type, the encounter-specific VO completes 0.811 of the head-on, 0.548 of the port-crossing, 0.496 of the starboard-crossing, 0.521 of the overtaking, and 0.814 of the being-overtaken episodes; its weakest case is coupled overtaking, 40 of 115 episodes (0.348), with 44 obstacle and 28 boundary collisions.
Table S18. Full results on the decoupled episodes of the test set (664 episodes; safety layer off). Supports Section 4.1.
| Metric | SAC | TQC | PPO | Recurrent PPO | LOS-DWA | Encounter-specific VO |
| Success | 0.901[0.888, 0.913] | 0.891[0.878, 0.904] | 0.822[0.806, 0.838] | 0.799[0.783, 0.816] | 0.870[0.845, 0.893] | 0.774[0.744, 0.803] |
| Target collision | 0.060[0.050, 0.070] | 0.056[0.046, 0.066] | 0.132[0.118, 0.147] | 0.161[0.146, 0.176] | 0.060[0.044, 0.077] | 0.093[0.074, 0.114] |
| Obstacle collision | 0.025[0.019, 0.032] | 0.033[0.025, 0.041] | 0.021[0.015, 0.028] | 0.022[0.016, 0.029] | 0.038[0.024, 0.053] | 0.069[0.051, 0.089] |
| Boundary collision | 0.015[0.010, 0.020] | 0.020[0.014, 0.027] | 0.025[0.018, 0.032] | 0.018[0.012, 0.024] | 0.032[0.020, 0.045] | 0.063[0.047, 0.081] |
| Timeout | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] |
| RMS cross-track error (m) | 1.245[1.215, 1.274] | 1.165[1.135, 1.196] | 0.960[0.929, 0.989] | 0.806[0.775, 0.838] | 0.436[0.399, 0.476] | 0.351[0.315, 0.392] |
| Completion time, successful episodes (s) | 25.8[25.6, 26.1] | 27.5[27.2, 27.6] | 29.6[29.5, 30.0] | 30.8[30.6, 31.0] | 35.7[35.6, 36.0] | 35.0[34.9, 35.2] |
| Path-length ratio, successful episodes | 0.983[0.982, 0.984] | 0.980[0.979, 0.982] | 0.965[0.964, 0.966] | 0.960[0.959, 0.961] | 0.951[0.950, 0.952] | 0.948[0.947, 0.949] |
| Mean speed (m/s) | 0.745[0.741, 0.748] | 0.708[0.705, 0.711] | 0.617[0.613, 0.622] | 0.607[0.604, 0.610] | 0.516[0.512, 0.520] | 0.533[0.532, 0.535] |
| Minimum speed (m/s) | 0.513[0.508, 0.517] | 0.509[0.505, 0.513] | 0.417[0.409, 0.424] | 0.467[0.461, 0.472] | 0.377[0.364, 0.389] | 0.406[0.400, 0.412] |
| Minimum clearance to the obstacles (m) | 0.975[0.932, 1.021] | 0.784[0.747, 0.819] | 1.142[1.083, 1.204] | 1.192[1.133, 1.249] | 0.874[0.803, 0.949] | 0.446[0.404, 0.493] |
| Minimum clearance to the boundary (m) | 0.798[0.795, 0.801] | 0.799[0.796, 0.802] | 0.802[0.800, 0.805] | 0.802[0.799, 0.804] | 0.800[0.796, 0.803] | 0.795[0.791, 0.799] |
| Ship-domain intrusion | 0.104[0.091, 0.117] | 0.108[0.094, 0.121] | 0.200[0.184, 0.217] | 0.221[0.205, 0.238] | 0.101[0.080, 0.123] | 0.133[0.110, 0.157] |
| Deepest domain intrusion, episodes with an intrusion (fraction of the domain radius) | 0.205[0.180, 0.232] | 0.181[0.157, 0.207] | 0.233[0.213, 0.253] | 0.266[0.245, 0.287] | 0.205[0.152, 0.269] | 0.234[0.187, 0.282] |
| Time inside the domain, episodes with an intrusion (s) | 1.536[1.391, 1.775] | 1.465[1.402, 1.678] | 1.728[1.549, 1.804] | 2.108[1.778, 2.326] | 2.081[1.667, 2.420] | 1.679[1.544, 2.080] |
| Closest approach, center to center (m) | 2.755[2.707, 2.804] | 2.657[2.606, 2.709] | 2.446[2.400, 2.495] | 2.361[2.315, 2.412] | 2.546[2.460, 2.634] | 2.040[1.987, 2.100] |
| Minimum hull-to-hull clearance to the target (m) | 1.589[1.547, 1.631] | 1.502[1.459, 1.546] | 1.341[1.294, 1.386] | 1.284[1.237, 1.332] | 1.466[1.405, 1.532] | 0.997[0.966, 1.032] |
| Rudder saturation fraction | 0.040[0.038, 0.043] | 0.095[0.090, 0.099] | 0.285[0.279, 0.291] | 0.267[0.259, 0.276] | 0.229[0.219, 0.239] | 0.153[0.147, 0.160] |
| Mean absolute rudder rate (°/s) | 23.2[23.0, 23.4] | 26.5[26.2, 26.7] | 30.8[30.2, 31.3] | 36.0[35.4, 36.6] | 24.5[24.0, 25.1] | 29.5[29.1, 29.9] |
| Control effort (integrated squared rudder command) | 10.1[9.9, 10.2] | 12.7[12.5, 12.9] | 12.1[11.9, 12.3] | 10.4[10.1, 10.6] | 12.7[12.2, 13.2] | 11.7[11.3, 12.1] |

Notes as for Table S17.
Table S19. Full results on the coupled episodes of the test set (336 episodes; safety layer off). Supports Section 4.1.
| Metric | SAC | TQC | PPO | Recurrent PPO | LOS-DWA | Encounter-specific VO |
| Success | 0.737[0.711, 0.762] | 0.709[0.684, 0.735] | 0.608[0.579, 0.636] | 0.555[0.526, 0.583] | 0.571[0.521, 0.619] | 0.479[0.432, 0.527] |
| Target collision | 0.070[0.056, 0.085] | 0.088[0.071, 0.105] | 0.196[0.173, 0.219] | 0.228[0.205, 0.252] | 0.119[0.089, 0.152] | 0.161[0.128, 0.196] |
| Obstacle collision | 0.171[0.148, 0.192] | 0.180[0.158, 0.202] | 0.156[0.134, 0.178] | 0.149[0.128, 0.170] | 0.250[0.208, 0.292] | 0.250[0.208, 0.292] |
| Boundary collision | 0.022[0.014, 0.031] | 0.023[0.015, 0.032] | 0.040[0.029, 0.052] | 0.068[0.054, 0.083] | 0.051[0.030, 0.074] | 0.110[0.080, 0.140] |
| Timeout | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] | 0.000[0.000, 0.000] | 0.009[0.000, 0.021] | 0.000[0.000, 0.000] |
| RMS cross-track error (m) | 1.759[1.700, 1.818] | 1.588[1.527, 1.650] | 1.104[1.047, 1.161] | 1.137[1.085, 1.188] | 0.671[0.617, 0.726] | 0.646[0.588, 0.709] |
| Completion time, successful episodes (s) | 26.0[25.8, 26.1] | 27.2[26.9, 27.4] | 30.4[30.1, 31.0] | 31.9[31.5, 32.3] | 39.9[39.2, 41.1] | 36.2[36.0, 36.5] |
| Path-length ratio, successful episodes | 1.011[1.008, 1.013] | 1.007[1.004, 1.011] | 0.988[0.985, 0.992] | 0.982[0.980, 0.985] | 0.961[0.959, 0.963] | 0.954[0.952, 0.956] |
| Mean speed (m/s) | 0.759[0.753, 0.765] | 0.726[0.721, 0.731] | 0.582[0.573, 0.591] | 0.577[0.566, 0.587] | 0.452[0.444, 0.459] | 0.513[0.508, 0.517] |
| Minimum speed (m/s) | 0.486[0.479, 0.493] | 0.489[0.482, 0.496] | 0.337[0.327, 0.347] | 0.342[0.330, 0.353] | 0.243[0.230, 0.256] | 0.349[0.335, 0.361] |
| Minimum clearance to the obstacles (m) | 0.440[0.413, 0.468] | 0.449[0.421, 0.476] | 0.474[0.445, 0.503] | 0.590[0.555, 0.623] | 0.422[0.245, 0.475] | 0.276[0.161, 0.313] |
| Minimum clearance to the boundary (m) | 0.841[0.836, 0.845] | 0.849[0.845, 0.852] | 0.842[0.839, 0.845] | 0.840[0.836, 0.843] | 0.856[0.851, 0.860] | 0.855[0.850, 0.860] |
| Ship-domain intrusion | 0.129[0.109, 0.148] | 0.163[0.143, 0.185] | 0.324[0.296, 0.351] | 0.314[0.286, 0.341] | 0.232[0.190, 0.275] | 0.275[0.235, 0.314] |
| Deepest domain intrusion, episodes with an intrusion (fraction of the domain radius) | 0.214[0.182, 0.248] | 0.205[0.183, 0.227] | 0.232[0.209, 0.255] | 0.278[0.259, 0.296] | 0.224[0.186, 0.267] | 0.218[0.182, 0.258] |
| Time inside the domain, episodes with an intrusion (s) | 1.493[1.422, 1.753] | 1.653[1.428, 1.908] | 1.791[1.665, 2.198] | 2.320[1.924, 2.560] | 2.148[1.915, 2.357] | 1.965[1.786, 2.375] |
| Closest approach, center to center (m) | 3.009[2.919, 3.096] | 2.815[2.727, 2.900] | 2.492[2.406, 2.578] | 2.319[2.240, 2.397] | 2.372[2.261, 2.489] | 2.084[2.004, 2.172] |
| Minimum hull-to-hull clearance to the target (m) | 1.692[1.611, 1.774] | 1.547[1.463, 1.625] | 1.173[1.078, 1.267] | 0.658[0.601, 1.078] | 1.060[0.978, 1.149] | 0.825[0.750, 0.901] |
| Rudder saturation fraction | 0.071[0.067, 0.076] | 0.139[0.132, 0.146] | 0.339[0.331, 0.348] | 0.488[0.476, 0.500] | 0.380[0.365, 0.394] | 0.179[0.170, 0.188] |
| Mean absolute rudder rate (°/s) | 24.9[24.5, 25.2] | 27.6[27.1, 28.1] | 33.2[32.3, 34.2] | 44.0[43.1, 44.8] | 30.3[29.3, 31.5] | 29.7[29.0, 30.4] |
| Control effort (integrated squared rudder command) | 11.1[10.9, 11.4] | 13.5[13.2, 13.7] | 12.9[12.5, 13.3] | 15.2[14.7, 15.7] | 17.5[16.5, 18.6] | 11.4[10.7, 12.1] |

Notes as for Table S17.
The final model changes the success of a run by at most 0.039 (PPO seed 0, from 0.751 to 0.712) and that of an off-policy run by at most 0.008; the order of the learners is unchanged, and the deployment rule would choose SAC from the final models as well. This is the selection-sensitivity check decided before any final model was tested (Section 3.2).
Table S20. Test-set success by run: the best validation-set checkpoint and the final model. Supports Sections 3.2 and 4.1.
|  | Best validation-set checkpoint | Final model |
| Learner and seed | Step (10⁶) | Validation score | Success | Decoupled | Coupled | Success | Decoupled | Coupled |
| SAC seed 0 | 3.0 | +0.411 | 0.865 | 0.931 | 0.735 | 0.859 | 0.929 | 0.720 |
| SAC seed 1 | 3.0 | +0.300 | 0.827 | 0.884 | 0.714 | 0.819 | 0.875 | 0.708 |
| SAC seed 2 | end | +0.367 | 0.845 | 0.887 | 0.762 | same model |
| SAC mean |  |  | 0.8460.827–0.865 | 0.9010.884–0.931 | 0.7370.714–0.762 | 0.8410.819–0.859 | 0.8970.875–0.929 | 0.7300.708–0.762 |
| TQC seed 0 | end | +0.267 | 0.837 | 0.895 | 0.723 | same model |
| TQC seed 1 | 2.8 | +0.311 | 0.815 | 0.883 | 0.682 | 0.814 | 0.881 | 0.682 |
| TQC seed 2 | 3.0 | +0.378 | 0.838 | 0.896 | 0.723 | 0.839 | 0.904 | 0.711 |
| TQC mean |  |  | 0.8300.815–0.838 | 0.8910.883–0.896 | 0.7090.682–0.723 | 0.8300.814–0.839 | 0.8930.881–0.904 | 0.7050.682–0.723 |
| PPO seed 0 | 2.8 | −0.033 | 0.751 | 0.827 | 0.601 | 0.712 | 0.780 | 0.577 |
| PPO seed 1 | 2.4 | +0.089 | 0.747 | 0.830 | 0.583 | 0.777 | 0.849 | 0.634 |
| PPO seed 2 | 3.0 | +0.100 | 0.753 | 0.810 | 0.640 | 0.756 | 0.818 | 0.634 |
| PPO mean |  |  | 0.7500.747–0.753 | 0.8220.810–0.830 | 0.6080.583–0.640 | 0.7480.712–0.777 | 0.8160.780–0.849 | 0.6150.577–0.634 |
| Recurrent PPO seed 0 | 2.4 | +0.011 | 0.757 | 0.834 | 0.604 | 0.774 | 0.858 | 0.607 |
| Recurrent PPO seed 1 | 1.6 | −0.289 | 0.638 | 0.730 | 0.455 | 0.669 | 0.789 | 0.432 |
| Recurrent PPO seed 2 | end | +0.033 | 0.756 | 0.833 | 0.604 | same model |
| Recurrent PPO mean |  |  | 0.7170.638–0.757 | 0.7990.730–0.834 | 0.5550.455–0.604 | 0.7330.669–0.774 | 0.8270.789–0.858 | 0.5480.432–0.607 |

Step: the training step of the best validation check, in 10⁶ steps; end: the check made after the last update, whose model is the final model (same model). A check at 3.0 × 10⁶ steps runs before the last policy update, so its model can differ slightly from the final model. Mean rows: three-seed means, with the seed range below. Recurrent PPO seed 1 reaches 0.638, against 0.757 and 0.756 for seeds 0 and 2: between 1.0 × 10⁶ and 2.4 × 10⁶ steps, 258 of its 273 updates stopped at the first epoch on the Kullback–Leibler limit (Table 9), and its validation score fell to −0.91 at 2.0 × 10⁶ steps before it recovered; no defect was found, so the seed is reported, not replaced (Section 3.2).
