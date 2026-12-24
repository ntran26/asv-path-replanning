# Reference pass on Thesis_master.docx (2026-12-23)

**Progress.** Complete (all 84 markers have a row). Nothing to resume.

**Source.** `PhD/0 Thesis/Thesis_master.docx`, saved 15 Dec 2026 23:12. Only the current text was
read: deleted text (`w:del`) was ignored and inserted text was included. Footnotes and comments carry
no markers. The docx and `REFERENCES.md` were not edited. Proposed entries are in Section 9.

**Recount.** The current text holds 84 markers:
- 66 `[REF NEEDED]`: 65 of them `[REF NEEDED: Paper 3]`, the other one for Froude scaling. The
  count includes the figure and table source lines ("Adapted from ...", "source: ...").
- 8 `[NEW REF]`.
- 10 `[CHECK]`: 6 literature items and 4 decisions by the candidate.

**How each source was checked:**
- **full text**: the publisher text or the arXiv HTML was read.
- **abstract**: the abstract was read (publisher, OpenAlex or arXiv record).
- **metadata**: only the Crossref, PMLR or JOSS record was read.

PDF files were not downloaded. Pages that refused automated access are named in their rows. No
search carried a thesis title, a name or project details.

**Outcomes:**
- **found**: a source supports the sentence as worded.
- **found, reword**: a source supports a narrower wording, which is given.
- **needs PDF**: the claim cannot be checked without the text.
- **candidate**: a source is likely, but a project fact must be confirmed first.
- **none found**: no verifiable source.
- **not literature**: a decision or record of the candidate.
- **own work**: Paper 3, see Section 8.

Markers are numbered #1-#84 in document order. "p" is the paragraph index in `word/document.xml`.

## 1. Front matter (abbreviations)

**#1 (p422, Abbreviations: MMG)**: `[CHECK: expansion of MMG; not given in the abstract of Yasukawa and Yoshimura (2015), full text needed]`
- Sentence: "Manoeuvring Modelling Group".
- Claim: MMG stands for Manoeuvring Modelling Group.
- Source: `{Yasukawa, 2015}` (in `REFERENCES.md` section 2). Yasukawa, H.; Yoshimura, Y. Introduction
  of MMG standard method for ship maneuvering predictions. *Journal of Marine Science and Technology*
  2015, 20(1), 37-52. https://doi.org/10.1007/s00773-014-0293-y (open access, CC BY).
- Verified: abstract (OpenAlex record of the article). Its first sentence reads "simulation methods
  based on Maneuvering Modeling Group (MMG) model". The publisher's HTML page refused automated access.
- Supports: yes. "Manoeuvring Modelling Group" is the British spelling of the same name.
- Outcome: **found**. Remove the `[CHECK]`. The `REFERENCES.md` note for the entry ("The abstract
  gives no expansion of MMG") is out of date: the article's own abstract expands MMG (Section 9).

## 2. Chapter 1

**#2 (p467, Section 1.1)** and **#11 (p583, Section 2.4.2)**: `[CHECK: S-44 edition]`
- Sentence (1.1): "... gives berthing areas, harbours and critical areas of fairways and shipping
  channels as examples of areas that may call for its most demanding order of survey, the Special
  Order {International Hydrographic Organization, 2020} [CHECK: S-44 edition]."
- Claim: the current S-44 still lists these as examples of Special Order areas.
- Source: `{International Hydrographic Organization, 2020}`, Edition 6.0.0, section 1.5. The full
  text was read on 2026-12-10, and the claim holds for 6.0.0. Edition 6.2.0 (October 2024) is the
  current edition.
- Verified: 6.0.0 full text, earlier. 6.2.0 has not been read: it is a PDF only, and the IHO page did
  not return its listing.
- Outcome: **needs PDF** (S-44 Edition 6.2.0, free from iho.int). If 6.2.0 keeps the examples, the
  key becomes the 6.2.0 entry and both markers go. If it does not, the sentence cites 6.0.0 as "the
  2020 edition".

**#3 (p469, 1.1)** and **#5 (p478, 1.2)**: `[REF NEEDED: Paper 3]`. **own work**: Section 8.

**#4 (p477, 1.2)**, **#6 (p480, 1.3)**: `[CHECK: decision T3 ...]` (optional multi-leg survey; scope list).
- **not literature**: the candidate's decision T3 (`THESIS_PLAN.md` section 5, item 3) settles both.
  No source is involved.

**#7 (p484, 1.3)**: `[CHECK: reason for the platform change; the frame record states none]`
- **not literature**: the reason for replacing the WAM-V with the Bluefin is the candidate's
  record. No published source can supply it.

## 3. Chapter 2

**#8 (p533, 2.1)**: `[CHECK: decision T3, optional multi-leg survey]`. **not literature** (as #4).

**#9 (p537, 2.2.1)**: `[CHECK: verify the definition in the paper]`
- Sentence: "Path following requires the vessel to converge to a geometric path and travel along it,
  without a schedule for where it must be at a given time {Breivik, 2004}".
- Claim: (a) the vessel converges to and follows a geometric path; (b) there is no timing requirement.
- Source: `{Breivik, 2004}`. Breivik, M.; Fossen, T.I. Path following for marine surface vessels.
  *Oceans '04 MTS/IEEE Techno-Ocean '04*, Kobe, 2004, pp. 2282-2289.
  https://doi.org/10.1109/OCEANS.2004.1406507 (IEEE, paywalled).
- Verified: abstract (OpenAlex). It supports (a): the velocity vector is controlled so that vehicles
  "converge to and follow desired geometrical paths". It says nothing on (b).
- Outcome: **needs PDF** for (b). Until it is read, the narrower wording is supported by the
  abstract: "Path following requires the vessel to converge to a geometric path and follow it
  {Breivik, 2004}." The timing clause then needs its own source or is dropped.

**#10 (p537, 2.2.1)**: `[CHECK: verify the definition in the paper]`
- Sentence: "LOS guidance steers the vessel towards a point a look-ahead distance along the path, so
  that the cross-track error is removed through a commanded course rather than corrected directly
  {Fossen, 2003}".
- Source: `{Fossen, 2003}`. Fossen, T.I.; Breivik, M.; Skjetne, R. Line-of-sight path following of
  underactuated marine craft. *IFAC Proceedings Volumes* 2003, 36(21), 211-216.
  https://doi.org/10.1016/S1474-6670(17)37809-6 (Elsevier, paywalled).
- Verified: metadata only. Neither Crossref nor OpenAlex holds an abstract, and the Breivik (2004)
  abstract does not describe the look-ahead.
- Outcome: **needs PDF**.

**#11**: see #2.

## 4. Chapter 3

**#13 (p707, 3.1)**: `[REF NEEDED: Froude scaling of ship manoeuvring models]`
- Sentence: "At the cruise speed the Froude number based on the length between perpendiculars is about
  0.14, and under Froude similarity at a scale factor of 50 the vessel represents a 78.5 m ship at
  about 7.7 kn".
- Claim: under Froude similarity, speed scales with the square root of the length scale. The
  sentence's arithmetic is consistent: 78.5 m / 50 = 1.57 m; 7.7 kn / √50 = 0.56 m/s; Fn =
  0.56 / √(9.81 × 1.57) ≈ 0.14.
- Candidates:
  - `{Yasukawa, 2015}` (open access) covers the full-scale prediction from model tests. Whether it
    states Froude similarity was not read: the publisher's HTML refused access.
  - `{Fossen, 2021}` (book, in `REFERENCES.md`) has not been checked for a Froude-scaling passage.
- Outcome: **none found**, no verifiable source yet. The user is to name a naval-architecture text
  and page, or supply the Yasukawa and Yoshimura PDF (open access) for a check. No new source is
  proposed unread.

**#12, #14-#27**: `[REF NEEDED: Paper 3]`. **own work**: Section 8.
- **#17 (3.6)**: "The task is posed as a partially observable Markov decision process ...". Besides
  Paper 3, a general source for the POMDP fits. Optional: Kaelbling, L.P.; Littman, M.L.; Cassandra,
  A.R. Planning and acting in partially observable stochastic domains. *Artificial Intelligence*
  1998, 101(1-2), 99-134. https://doi.org/10.1016/S0004-3702(98)00023-X. Metadata only, cited as the
  origin of the formal setting; a [NEW REF] until it is read.

## 5. Chapter 4

**#41 (p1102, 4.6)**: `[NEW REF: Pardo, F.; ... Time limits in reinforcement learning ...]`
- Sentence: "Bootstrapping instead treats the truncated episode as a partial one, whose value
  continues beyond the limit".
- Source: `{Pardo, 2018}`, in `REFERENCES.md` section 3 since 2026-12-11. Pardo, F.; Tavakoli, A.;
  Levdik, V.; Kormushev, P. Time limits in reinforcement learning. *ICML 2018*, PMLR 80, 4045-4054.
  https://proceedings.mlr.press/v80/pardo18a.html (no DOI).
- Verified: PMLR page (pages) and arXiv 1712.00378 abstract. For time limits used only to facilitate
  learning, the abstract says to bootstrap "from the value of the state at the end of each partial
  episode".
- Outcome: **found**. Replace the marker with `{Pardo, 2018}`.

**#28-#40, #42-#45**: `[REF NEEDED: Paper 3]`. **own work**: Section 8.

## 6. Chapter 5

**#49 (p1316, 5.2)**: `[NEW REF: review of ship safety domains, proposed by Paper 3 as Szłapczyński and Szłapczyńska (2017) ...]`
- Sentence: "It is compressed relative to open-water domains, which would fill most of a 10 m channel, as
  in confined-water practice {Thyri, 2022}[MPC] [NEW REF: ...]".
- Claim: confined-water methods use a smaller target-ship domain than open-water ones.
- Sources, both already in `REFERENCES.md`:
  - `{Thyri, 2022}[ES-VO]` (IFAC-PapersOnLine 55(31), 37-43, https://doi.org/10.1016/j.ifacol.2022.10.406,
    open access). Verified from the abstract: the domain size is set from a measure of the available
    space to manoeuvre, "which ensures an appropriate separation ... in both confined spaces and open
    waters".
  - `{Thyri, 2022}[MPC]` (MIC 43(2), 55-77, https://doi.org/10.4173/mic.2022.2.2, open access).
    Verified from the abstract: the method "considers the available room to maneuver when determining
    the appropriate safe distance".
- `{Szlapczynski, 2017}` (*Ocean Engineering* 145, 277-289, https://doi.org/10.1016/j.oceaneng.2017.09.020):
  paywalled, no abstract in Crossref or OpenAlex, so unchecked.
- Supports: the Thyri abstracts support domains sized by the room available. "Compressed" and
  "confined-water practice" go a little further than the abstracts.
- Suggested rewording: "It is smaller than open-water domains, which would fill most of a 10 m
  channel; methods for confined water likewise size the target-ship domain by the room available to
  manoeuvre {Thyri, 2022}[MPC]{Thyri, 2022}[ES-VO]."
- Outcome: **found, reword**. The [NEW REF] can go. The Szłapczyński review is optional (PDF).

**#59 (p1515, 5.7.1)**: `[NEW REF: McNemar, 1947]`
- Sentence: "... the exact McNemar test [NEW REF: McNemar, 1947] compares the counts that only one of
  the two completes."
- Source: McNemar, Q. Note on the sampling error of the difference between correlated proportions or
  percentages. *Psychometrika* 1947, 12(2), 153-157. https://doi.org/10.1007/BF02295996 (paywalled).
- Verified: details from Crossref. The abstract (OpenAlex) presents formulas for "the significance of
  the difference between correlated proportions", which supports it as the source of the paired
  test. The exact (binomial) form is not in the abstract.
- Second source for the exact form: Fagerland, M.W.; Lydersen, S.; Laake, P. The McNemar test for
  binary matched-pairs data: mid-p and asymptotic are better than exact conditional. *BMC Medical
  Research Methodology* 2013, 13, 91. https://doi.org/10.1186/1471-2288-13-91 (open access).
  Verified from the abstract: it examines "the McNemar exact conditional test for the analysis of
  paired binomial proportions".
  - Caution: the paper finds the exact conditional test conservative and recommends the mid-p
    version. Citing it for the exact test invites that remark, so the thesis could note that the
    exact test is conservative.
- Outcome: **found**, at the abstract level. The McNemar PDF is advisable before the key replaces the
  marker.

**#66 (p1721, 5.9.1)**: `[CHECK: COLREGs text]`
- Sentence: "Rule 8(e) of the COLREGs ... requires a vessel, where this is needed to avoid collision or
  to allow more time to assess the situation, to slacken its speed or to take all way off by stopping
  or reversing its means of propulsion".
- Source: `{International Maritime Organization, 1972}`. Quoting requires the official text. The USCG
  amalgamated rules page and the Australian Treaty Series copy both refused automated access (HTTP 403).
- Outcome: **needs PDF**: the IMO Consolidated Edition, the USCG *Navigation Rules* handbook or MCA
  MSN 1781, Rules 8, 9 and 13-17. The same text closes the Chapter 5 rule-wording check (Sections 5.1,
  5.6, Table 5.2) and the Rule 9 sentence of Section 3.5.

**#69 (p1783, 5.9.5)**: `[NEW REF: Wabersich, 2021]`
- Sentence: "Predictive safety filters require a terminal safe set".
- Source: Wabersich, K.P.; Zeilinger, M.N. A predictive safety filter for learning-based control of
  constrained nonlinear dynamical systems. *Automatica* 2021, 129, 109597.
  https://doi.org/10.1016/j.automatica.2021.109597 (arXiv 1812.05506).
- Verified: arXiv full text (ar5iv HTML). Backup plans must reach "a safe terminal set ... in N
  steps" (Eq. (5f)), and Assumption 4.2 posits "a terminal safe set" with a locally valid safety
  filter. The published *Automatica* text was not read.
- Outcome: **found**. Proposed key `{Wabersich, 2021}`.

**#70 (p1783, 5.9.5)**: `[NEW REF: Bastani, 2021]`
- Sentence: "model predictive shielding a backup policy that keeps the system safe indefinitely".
- Source: Bastani, O. Safe reinforcement learning with nonlinear dynamics via model predictive
  shielding. *2021 American Control Conference (ACC)*, pp. 3488-3494.
  https://doi.org/10.23919/ACC50511.2021.9483182 (arXiv 1905.10691).
- Verified: arXiv full text (ar5iv HTML).
  - A state is recoverable if the backup policy keeps it in the safe set and reaches an invariant set
    within N steps.
  - The method "maintains the invariant that the backup policy can always recover the robot".
  - "Indefinitely" is not the paper's word.
  - The published ACC text was not read.
- Suggested rewording: "model predictive shielding a backup policy that can always recover the
  system into an invariant safe set {Bastani, 2021}".
- Outcome: **found, reword**.

**#46-#48, #50-#58, #60-#65, #67-#68, #71-#72**: `[REF NEEDED: Paper 3]`. **own work**: Section 8.
- **#47 (5.1)** is a claim, not only a pointer: "in confined water encounters tend to follow one
  another rather than overlap". No external source was found, and Paper 3 states it as a scope
  argument. Unless a source is found, state the scope as a choice: "this thesis treats one
  encounter at a time; multi-vessel encounters are outside its scope".

## 7. Chapter 6 and Appendix F

**#75 (p1796, 6.1.1)**: `[NEW REF: software, ROS 2 Jazzy]`
- Sentence: "The vessel-control computer on the Bluefin runs ROS 2 Jazzy".
- Source: Macenski, S.; Foote, T.; Gerkey, B.; Lalancette, C.; Woodall, W. Robot Operating System 2:
  design, architecture, and uses in the wild. *Science Robotics* 2022, 7(66), eabm6074.
  https://doi.org/10.1126/scirobotics.abm6074 (open copy: arXiv 2211.07752).
- Verified: details from Crossref, abstract from OpenAlex (ROS 2 redesigned from ROS 1 for
  production robots). The distribution name is supported by the documentation:
  https://docs.ros.org/en/jazzy/.
- Outcome: **found**. Proposed key `{Macenski, 2022}`; "Jazzy" with the documentation URL.

**#76 (p1796, 6.1.1)**: `[NEW REF: software, slam_toolbox]`
- Sentence: "... a simultaneous localisation and mapping (SLAM) node that estimates the pose against
  a map of the basin".
- Source: Macenski, S.; Jambrecic, I. SLAM Toolbox: SLAM for the dynamic world. *Journal of Open
  Source Software* 2021, 6(61), 2783. https://doi.org/10.21105/joss.02783 (open access).
- Verified: details from Crossref, abstract from OpenAlex. The vessel's use of `slam_toolbox` is
  recorded in `briefs/Ch07_sources/Ch07_bridge_record.md` section 1 and
  `field_deployment/DYNAMIC/LAB_SESSION_2026-12-01.md`.
- Outcome: **found**. Proposed key `{Macenski, 2021}`.

**#77 (p1796, 6.1.1)**: `[NEW REF: software, the EKF package on the vessel]`
- Project fact: the vessel's ROS graph has a node `ekf` that publishes `/odometry/filtered`
  (`LAB_SESSION_2026-12-01.md`, line 474; `ROS2_BASICS.md`, topic table). These are the default
  names of the `ekf_node` of `robot_localization`, but no project file names the package.
- Candidate: Moore, T.; Stouch, D. A generalized extended Kalman filter implementation for the Robot
  Operating System. In *Intelligent Autonomous Systems 13*, Advances in Intelligent Systems and
  Computing 302, Springer, pp. 335-348. https://doi.org/10.1007/978-3-319-08338-4_25. Metadata only;
  paywalled. Crossref dates it online 2015, and the conference was IAS-13 in 2014: the key year is to
  be fixed from the printed volume.
- Outcome: **candidate**. Confirm the package on the vessel (`ros2 pkg list`, or the operator) before
  it is cited. The logs also show `rf2o_laser_odometry`, which the thesis does not name.

**#73-#74, #78-#83 (Chapter 6)** and **#84 (Appendix F)**: `[REF NEEDED: Paper 3]`. **own work**:
Section 8.

## 8. `[REF NEEDED: Paper 3]` markers (own work)

All 65 point to Paper 3, the candidate's own manuscript in preparation. There is nothing external
to find. Once Paper 3 has a citable record (submitted manuscript, preprint or published version),
one EndNote key replaces all of them. Pointers to a Paper 3 table, figure or algorithm keep that
item after the key, for example "Adapted from {key}, Table 6". Whether each sentence matches the
Paper 3 text is the thesis-check session's work, not a reference question.

| # | Chapter, section | Sentence (start) | Points to |
|---|---|---|---|
| #3 | 1.1 Motivation: autonomous survey in confined an | The third study [REF NEEDED: Paper 3], on which most of Chapters 3 to 6 draw, adds a second vessel to the r... | Paper 3 |
| #5 | 1.2 The survey mission and the two-level archite | The policy receives no messages from the automatic identification system (AIS) and no ground truth from the... | Paper 3 |
| #12 | Chapter 3. Vessel, simulation and learning setup | It draws on the formulation of Paper 3 [REF NEEDED: Paper 3] and, for the platform, the joint rudder and pr... | Paper 3 |
| #14 | 3.2 The manoeuvring model and actuator model | The values are collected in Table 3.1, as in [REF NEEDED: Paper 3], Table 1. | Table 1. |
| #15 | 3.2 The manoeuvring model and actuator model | Adapted from [REF NEEDED: Paper 3], Table 1. | Table 1. |
| #16 | 3.5 Workspace: basin, channels and reference lay | (c) reference layout L1 with an encounter, source: [REF NEEDED: Paper 3] Figure 1, generated from render.py] | Figure 1 |
| #17 | 3.6 The simulator | The task is posed as a partially observable Markov decision process, whose state (both vessels, the obstacl... | Paper 3 |
| #18 | 3.6 The simulator | Adapted from [REF NEEDED: Paper 3]. | Paper 3 |
| #19 | 3.8 Learners and network | It was developed with one learner, frozen, and then used to train four under a single protocol [REF NEEDED:... | Paper 3 |
| #20 | 3.8 Learners and network | [Figure: the network shared by the four learners: scene encoder (42 → 128 → 128), target-slot encoder (28 →... | Section 3.1 |
| #21 | 3.8 Learners and network | Adapted from [REF NEEDED: Paper 3]. | Paper 3 |
| #22 | 3.9 Curriculum | Training presents the task in a fixed order of difficulty, as a curriculum {Bengio, 2009}: the own vessel l... | Paper 3 |
| #23 | 3.9 Curriculum | Adapted from [REF NEEDED: Paper 3]. | Paper 3 |
| #24 | 3.10 Training protocol and checkpoint selection | Each learner was trained with three seeds on the frozen formulation (digest 03a9c0c22f53ee0b), every run fr... | Paper 3 |
| #25 | 3.11 Evaluation design | Every policy and comparator is evaluated on episodes drawn by the generator of Section 3.6, in two fixed se... | Paper 3 |
| #26 | 3.11 Evaluation design | Adapted from [REF NEEDED: Paper 3]. | Paper 3 |
| #27 | Chapter summary | Four learners, three seeds each, were trained on the formulation of Chapters 4 and 5 [REF NEEDED: Paper 3] ... | Paper 3 |
| #28 | Chapter 4. Path following and static obstacle av | The chapter draws on Paper 3 Sections 2.1.1, 2.3.1–2.3.3, 2.3.6 and 4.1 [REF NEEDED: Paper 3]. | Sections 2.1.1, 2.3.1–2.3.3, 2.3.6 and 4.1 |
| #29 | 4.1 The leg-following task and the path-relative | It issues continuous rudder and propulsion commands at 2 Hz for the whole leg, from the start point to the ... | Paper 3 |
| #30 | 4.2 Range-sensor features: feasibility pooling a | The gate is needed because the sensor sees past the edge of the navigable water: in the basin it registers ... | Paper 3 |
| #31 | 4.2 Range-sensor features: feasibility pooling a | {Meyer, 2020}[Taming], in the form of Paper 2's Algorithm 1 {Tran, 2026}[Drones], with three changes [REF N... | Paper 3 |
| #32 | 4.2 Range-sensor features: feasibility pooling a | It differs from Paper 2's version in three ways [REF NEEDED: Paper 3]. - Map-gated input. | Paper 3 |
| #33 | 4.3 Boundary features | The boundary is therefore taken from the map, as a charted contour or a regulatory limit would be in a wate... | Paper 3 |
| #34 | 4.4 Own-vessel motion and path features | The vessel's own motion is observed as its estimated surge, sway and yaw rate [REF NEEDED: Paper 3]: | Paper 3 |
| #35 | 4.4 Own-vessel motion and path features | The second is any clearance cue: the policy is not told how far ahead the nearest return lies or which side... | Paper 3 |
| #36 | 4.5 Path-following and static-safety reward | The reward of the final formulation is a weighted sum of dense terms and a terminal reward [REF NEEDED: Pap... | Paper 3 |
| #37 | 4.5 Path-following and static-safety reward | Figure 4.3, drawn from the reward code with no policy run, shows what these weights mean [REF NEEDED: Paper... | Paper 3 |
| #38 | 4.5 Path-following and static-safety reward | Adapted from [REF NEEDED: Paper 3] Table 6. | Table 6. |
| #39 | 4.5 Path-following and static-safety reward | (b) the sum of path following, progress and the time penalty at cruise speed against the cross-track error ... | Figure 4 |
| #40 | 4.6 Terminal conditions | An episode ends in one of three ways [REF NEEDED: Paper 3]. | Paper 3 |
| #42 | 4.7 Results | The results of Sections 4.7.1–4.7.4 are those of the deployed policy, SAC seed 0 at its best validation-set... | Paper 3 |
| #43 | 4.7.4 The reward check for the static terms | The scales that the reward terms reached were checked with the deployed policy over the 1,000 test episodes... | Paper 3 |
| #44 | 4.8 Development: from raw beams to the final obs | The final formulation kept the pooling, the path-relative frame and the joint action, and changed the obser... | Paper 3 |
| #45 | Chapter summary | {Meyer, 2020}[Taming], in the form of Paper 2, with three changes, and the navigable limit through seven ra... | Paper 3 |
| #46 | Chapter 5. COLREGs-aware encounters | The chapter draws on Paper 3 Sections 2.2–2.3, 3, 4.1–4.3 and 6, and Sections 2.3.4 and 4.4 for the runtime... | Sections 2.2–2.3, 3, 4.1–4.3 and 6, and |
| #47 | 5.1 The two-vessel scope and the rules as encode | The encounter rules of the COLREGs {International Maritime Organization, 1972} are written for pairs of ves... | Paper 3 |
| #48 | 5.2 Encounter assessment: classification, CPA, s | At every decision step, the encounter assessment turns the confirmed moving track of the target (Section 5.... | Paper 3 |
| #49 | 5.2 Encounter assessment: classification, CPA, s | It is compressed relative to open-water domains, which would fill most of a 10 m channel, as in confined-wa... | Paper 3 |
| #50 | 5.2 Encounter assessment: classification, CPA, s | Adapted from [REF NEEDED: Paper 3] Table 2. | Table 2. |
| #51 | 5.2 Encounter assessment: classification, CPA, s | Adapted from [REF NEEDED: Paper 3] Algorithm 1. | Algorithm 1. |
| #52 | 5.3 Engagement and the held encounter | A classified encounter therefore becomes an obligation only when it is close enough to matter [REF NEEDED: ... | Paper 3 |
| #53 | 5.3 Engagement and the held encounter | Clearing → Idle after N_clr = 6 consecutive steps with TCPA < 0 and range > d_req, releasing the held value... | Figure 2 |
| #54 | 5.4 Geometric framework for constrained encounte | In a basin 20 breadths wide, or a channel as narrow as 3.5 m in training (Section 3.9), a starboard alterat... | Paper 3 |
| #55 | 5.5 Tracking and the target and encounter featur | Target information reaches the policy only through onboard sensing [REF NEEDED: Paper 3]. | Paper 3 |
| #56 | 5.6 Ship-domain and COLREGs reward terms | Two terms remain, both tied to the target: the ship-domain term , with weight 12.5, and the COLREGs group ,... | Paper 3 |
| #57 | 5.6 Ship-domain and COLREGs reward terms | Adapted from [REF NEEDED: Paper 3] Table 6. | Table 6. |
| #58 | 5.7 Results | Section 5.9 reports the layer [REF NEEDED: Paper 3]. | Paper 3 |
| #60 | 5.7.1 Overall performance against the comparator | Adapted from [REF NEEDED: Paper 3] Table 11. | Table 11. |
| #61 | 5.7.3 Encounter types and behaviour | [REF NEEDED: Paper 3] Figure 6] | Figure 6 |
| #62 | 5.7.3 Encounter types and behaviour | [REF NEEDED: Paper 3] Figure 7] | Figure 7 |
| #63 | 5.7.5 Target behaviours | Adapted from [REF NEEDED: Paper 3] Table 12. | Table 12. |
| #64 | 5.8 Failure analysis | The deployed policy fails in 135 of the 1,000 test episodes, and the failures are not spread evenly [REF NE... | Paper 3 |
| #65 | 5.9 Runtime safety layer | Rule 8(e) also calls for taking all way off where needed, but the policy cannot reverse its propeller (Sect... | Paper 3 |
| #67 | 5.9.2 Perception and the predictive filter | Adapted from [REF NEEDED: Paper 3] Algorithm 3. | Algorithm 3. |
| #68 | 5.9.4 Evaluation and results | Adapted from [REF NEEDED: Paper 3] Table 13. | Table 13. |
| #71 | 5.10 Development record | Four steps behind them are recorded here, because each changed what is reported or how [REF NEEDED: Paper 3]. | Paper 3 |
| #72 | Chapter summary | The formulation meets the COLREGs through an encounter assessment that classifies each encounter from perce... | Paper 3 |
| #73 | 6.1 The deployment bridge | This section describes how the deployed policy, SAC seed 0 at its best validation-set checkpoint, is run on... | Paper 3 |
| #74 | 6.1.1 The system and the link | The deployed policy runs on two computers joined by a wireless link [REF NEEDED: Paper 3]. | Paper 3 |
| #78 | 6.1.2 The observation adapter | The central design choice of the bridge is that it does not reimplement perception [REF NEEDED: Paper 3]. | Paper 3 |
| #79 | 6.1.3 Pose, ego motion and stale frames | Every branch of the observation is computed at the estimated pose (Section 6.1.2), so a convention error be... | Paper 3 |
| #80 | 6.1.4 Command mapping and stops | Table 6.1 sets out the chain from the policy's action to the line the vessel receives [REF NEEDED: Paper 3]. | Paper 3 |
| #81 | 6.1.5 The safety layer on the bridge | The runtime safety layer of Section 5.9 runs on the bridge with the settings reported there [REF NEEDED: Pa... | Paper 3 |
| #82 | 6.1.6 Logging on one clock, and offline replay | Every decision must be reconstructable afterwards, from one time base [REF NEEDED: Paper 3]. | Paper 3 |
| #83 | 6.1.7 Verification on the bench and in the lab | Table 6.2 collects the checks [REF NEEDED: Paper 3]. | Paper 3 |
| #84 | Appendix F. Classical comparators and safety-lay | Adapted from [REF NEEDED: Paper 3] Table 7. | Table 7. |

## 9. Proposed `REFERENCES.md` entries (not added)

`REFERENCES.md` was not edited. For the session that keeps it:
- **Update note:**
  - `{Yasukawa, 2015}`: replace "The abstract gives no expansion of MMG" with "The abstract
    (OpenAlex record) expands MMG as Maneuvering Modeling Group (checked 2026-12-23)".
- **New, verified:**
  - `{Wabersich, 2021}`: Wabersich, K.P.; Zeilinger, M.N. A predictive safety filter for
    learning-based control of constrained nonlinear dynamical systems. *Automatica* 2021, 129, 109597.
    https://doi.org/10.1016/j.automatica.2021.109597. Checked 2026-12-23 against the arXiv 1812.05506
    full text (terminal safe set, Assumption 4.2, Eq. (5f)); published text not read.
  - `{Bastani, 2021}`: Bastani, O. Safe reinforcement learning with nonlinear dynamics via model
    predictive shielding. In *Proceedings of the 2021 American Control Conference (ACC)*, 2021;
    pp. 3488-3494. https://doi.org/10.23919/ACC50511.2021.9483182. Checked 2026-12-23 against the
    arXiv 1905.10691 full text (recoverable states, invariant set); published text not read.
  - `{Macenski, 2022}`: Macenski, S.; Foote, T.; Gerkey, B.; Lalancette, C.; Woodall, W. Robot
    Operating System 2: design, architecture, and uses in the wild. *Science Robotics* 2022, 7(66),
    eabm6074. https://doi.org/10.1126/scirobotics.abm6074. Abstract checked 2026-12-23.
  - `{Macenski, 2021}`: Macenski, S.; Jambrecic, I. SLAM Toolbox: SLAM for the dynamic world.
    *Journal of Open Source Software* 2021, 6(61), 2783. https://doi.org/10.21105/joss.02783.
    Abstract checked 2026-12-23.
- **New, abstract only (PDF advisable):**
  - `{McNemar, 1947}`: McNemar, Q. Note on the sampling error of the difference between correlated
    proportions or percentages. *Psychometrika* 1947, 12(2), 153-157.
    https://doi.org/10.1007/BF02295996.
  - `{Fagerland, 2013}`: Fagerland, M.W.; Lydersen, S.; Laake, P. The McNemar test for binary
    matched-pairs data: mid-p and asymptotic are better than exact conditional. *BMC Medical
    Research Methodology* 2013, 13, 91. https://doi.org/10.1186/1471-2288-13-91 (open access).
- **Candidates, not yet citable:**
  - Moore and Stouch, `robot_localization` (#77): the package is to be confirmed first.
  - Kaelbling, Littman and Cassandra (1998), POMDP (#17): optional; to be read first.

## 10. Summary

**Outcomes over the 84 markers:**

| Outcome | Count | Markers |
|---|---|---|
| found | 6 | #1 MMG (abstract); #41 Pardo; #59 McNemar (abstract; PDF advisable); #69 Wabersich (arXiv full text); #75 ROS 2; #76 slam_toolbox |
| found, reword | 2 | #49 ship domain (two Thyri abstracts; Szłapczyński optional); #70 Bastani |
| needs PDF | 5 | #2, #11 S-44 6.2.0; #9 Breivik 2004 (timing clause); #10 Fossen 2003; #66 COLREGs Rule 8(e) |
| candidate | 1 | #77 EKF package (`robot_localization` likely; confirm on the vessel) |
| none found | 1 | #13 Froude scaling |
| not literature | 4 | #4, #6, #8 decision T3; #7 reason for the platform change |
| own work (Paper 3) | 65 | Section 8 |

**PDFs needed, most valuable first:**
1. **Official COLREGs text, Rules 8, 9 and 13-17** (IMO Consolidated Edition, USCG *Navigation
   Rules* or MCA MSN 1781): #66, plus every quoted rule in Chapters 3 and 5.
2. **IHO S-44 Edition 6.2.0** (free, iho.int): #2 and #11.
3. **Breivik and Fossen (2004)**, doi:10.1109/OCEANS.2004.1406507: #9, the timing clause.
4. **Fossen, Breivik and Skjetne (2003)**, doi:10.1016/S1474-6670(17)37809-6: #10.
5. **McNemar (1947)**, doi:10.1007/BF02295996: #59, to confirm at full text.
6. **A Froude-scaling source of the user's choice** (a naval-architecture text with its page), or
   the open-access Yasukawa and Yoshimura (2015) PDF to check whether it states Froude similarity:
   #13.
7. **Szłapczyński and Szłapczyńska (2017)**, doi:10.1016/j.oceaneng.2017.09.020: #49, optional.
8. **Moore and Stouch**, doi:10.1007/978-3-319-08338-4_25: #77, optional, after the package is
   confirmed.
9. **Published versions of Wabersich (Automatica 2021) and Bastani (ACC 2021)**: low priority; the
   arXiv texts were read.

**Applied on 2026-12-24** (master AW21, Paper 3 Z25): the settled markers are replaced by keys; S-44 Edition 6.2.0 was read in full text and is the edition cited. Items still open are in the AW21 entry of `WORD_MASTER_LOG.md`.
