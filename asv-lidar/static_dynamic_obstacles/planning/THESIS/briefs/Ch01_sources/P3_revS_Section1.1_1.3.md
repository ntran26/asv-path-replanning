# Paper 3 rev. S, Sections 1.1 and 1.3 (source for thesis Chapter 1)

Extracted on 2026-12-11 from `PhD/3 Second Journal Paper - Dynamic Obstacle/Revision/
Paper3_condensed_S_tracked.docx` (tracked changes accepted). The bracketed reference numbers
are replaced by the thesis citation keys of `REFERENCES.md` (Paper 3 [1]-[16], [24], [34] and
[65]). Section 1.2, the literature review, is left out; Chapter 2 covers it. American spelling
as in the paper; the thesis uses British spelling.

---

1.1. Problem statement and importance



Autonomous surface vessels (ASVs) are approaching routine operation {Negenborn, 2023}, much of it in ports, rivers, and other restricted waterways, where an ASV must follow a prescribed route while keeping clear of navigable boundaries, fixed hazards, and other traffic. These requirements are coupled: an avoidance maneuver increases the path-following error, and a course alteration that gives an adequate passing distance in open water may be blocked by a bank, a wall, or a stationary object. Research on restricted-water planning and inland navigation therefore treats maneuvering space as part of the navigation problem {Thyri, 2022}[MPC]{Paulig, 2024}{Waltz, 2025}{He, 2025}.



Safe navigation also requires behavior consistent with the International Regulations for Preventing Collisions at Sea (COLREGs) {International Maritime Organization, 1972}. The encounter-specific requirements interact with the requirement for timely and readily apparent action, by course or speed, and, in a narrow channel, with keeping to the starboard side and not impeding other vessels, so the response depends on the encounter, the obligations, and the space available. Because the rules were written for human mariners, expressing them algorithmically requires interpretive choices about angles, distances, and timing, which are a recurring source of error {García Maza, 2022}{Hagen, 2023}{Sánchez-González, 2026}.



Perception adds a further difficulty. Target position, course, and speed must be estimated from onboard range sensing, such as light detection and ranging (LiDAR) or radar, before collision risk and encounter type can be assessed, and detection and tracking depend strongly on the environment {Helgesen, 2022}, so a poorly tracked vessel can change both the predicted passing distance and the encounter class that selects the response. Sensor-driven learning studies show that perception and control can be integrated {Lin, 2025}{Wu, 2025}[risk-aware] and motivate evaluating the whole sensing-to-action chain rather than a policy supplied with idealized target states.



This paper considers the combined problem of path following, static-obstacle avoidance, and rule-aware maneuvering in a two-vessel encounter in laterally bounded water, as in a survey leg within an allocated corridor or a channel transit; such bounds motivate the problem but are not assumed to make the narrow-channel rule legally applicable. It uses model-scale basin and channel environments based on the basin in which the authors' previous static-obstacle policy was tested {Tran, 2026}[Drones], and deploys a policy trained in simulation on the model-scale vessel in that basin.



In full-scale survey practice, restricted water carries the strictest survey requirements: the survey standard of the International Hydrographic Organization (IHO) places harbors, berthing areas, fairways, and channels among the areas surveyed to its most demanding orders, Order 1a and the Special Order, the latter for berthing areas, harbors, and critical areas of fairways and shipping channels {International Hydrographic Organization, 2020}. Hydrographic offices increasingly use uncrewed surface vessels for systematic seafloor survey, in settings that range to harbor areas where other vessels are sure to be met {Schmidt, 2020}, and an uncrewed surface vessel has surveyed a marina harbor basin at the harbor master's request {Specht, 2024}. A vessel proceeding along a narrow channel or fairway is subject to Rule 9, under which a vessel shall not cross such a channel if the crossing impedes a vessel that can navigate safely only within it (Rule 9(d)) {International Maritime Organization, 1972}. In a trafficked channel, the survey lines therefore run along its axis, so each survey leg is a reach of the channel and the encounter happens on the leg; replanning the leg and acting under the channel rule are then one problem. This is the step after the previous study {Tran, 2026}[Drones]: restricted water without traffic there, and restricted water with traffic here, the situation that Rule 9 governs.



1.3. Scope, objective, and contributions



The objective is to develop a deep reinforcement learning formulation, driven by onboard perception, for path following, static-obstacle avoidance, and COLREGs-aware two-vessel encounters in confined water, and to deploy a policy trained on it on a model-scale vessel. The central questions are whether the deployed policy completes the navigation task with encounter-consistent behavior, including in channels and among static obstacles where the room to maneuver is limited; how it compares with learned and classical baselines on the same episodes; and how it performs in physical basin trials.



The study considers one model-scale ASV, one moving target, and up to three static obstacles in a 10 × 25 m basin and in channels of variable width, with continuous rudder and propulsion commands at 2 Hz. Target information comes only from onboard perception, here a two-dimensional LiDAR with detection and tracking, never from AIS or simulator ground truth, which drives only the collision and clearance rewards in training; navigable boundaries come from a map at the estimated pose. The rules implemented are those for narrow channels, overtaking, head-on and crossing situations, give-way action, and the stand-on vessel being overtaken (Section 2.2.1), so the behavior is described as COLREGs-aware and shown through encounter snapshots rather than compliance rates: with static obstacles in confined water and targets that may not follow the rules, a rule-consistent maneuver is not always feasible.



The contributions are as follows.



1.  **A sensor- and encounter-aware learning formulation.** One observation and reward design combines tracked targets, map-derived boundaries, own-ship and path states, and explicit encounter features; the classifier supplies the encounter class and the policy learns the response, and reward shaping is not treated as a safety guarantee.



2.  **A geometric framework for constrained encounter responses.** A room test and a stopping test relate the available space to course alteration, holding astern, or speed reduction, and reference widths state in ship breadths where each open-water maneuver stops fitting, without inferring legal precedence from width.



3.  **A deployed policy and its benchmark.** The deployed policy, trained with soft actor–critic (SAC), the learner of the authors' earlier studies {Tran, 2026}[Drones]{Tran, 2026}[ICMCR], is benchmarked on a held-out test set against PPO, recurrent PPO, and truncated quantile critics (TQC), trained under one protocol with three seeds each, and against an encounter-specific velocity-obstacle method {Thyri, 2022}[ES-VO] and line-of-sight guidance with a dynamic-window layer {Fox, 1997}, all with the same perception.



4.  **An evaluation design separating task completion, safety, and robustness to target behavior.** Decoupled and coupled scenarios with constant-velocity, reactive, and noncompliant targets distinguish task completion from collision type and target-ship safety.



5.  **Physical encounter trials.** The deployed policy runs on the model-scale vessel in the basin, with its observation built from the real LiDAR scan and pose by the same perception modules, and is evaluated in encounters with a moving target (Section 5.3), reported separately from the numerical results.



Section 2 presents the formulation, Section 3 the learners and the evaluation design, Sections 4 and 5 the simulation and field results, and Sections 6 and 7 the discussion and conclusions.
