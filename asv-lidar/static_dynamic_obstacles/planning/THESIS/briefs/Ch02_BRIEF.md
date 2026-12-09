# Chapter 2 brief: Literature review (2026-12-09)

**Chat:** `Ch02 Literature review`. **Budget:** 7,500 words. **Draft file:**
`D\Ch02_literature-review_vK.md`. No earlier literature draft exists; the chapter is written from
the sources below.

## 1. Files to read

In this order, before drafting:

1. `P\THESIS\REFERENCES.md`: the thesis's citable sources with their citation keys: the 103
   sources of Papers 1-3 (section 1), the reading list (section 2) and thesis-only sources
   (section 3).
2. `P\THESIS\briefs\Ch02_sources\P3_Section1_rev23Nov.md`: Paper 3's introduction and literature
   review, with citation keys. The main source for Sections 2.2-2.6.
3. `P\THESIS\briefs\Ch02_sources\P2_Introduction.md`: Paper 2's introduction, with citation keys.
   The main source for path following, static obstacles, onboard range sensing and transfer.
4. `P\PAPER\READING_LIST.md`: what each method source is used for in the project.
5. Project knowledge: the Paper 1 PDF (Section I, Introduction) for the development context of
   the first study.

## 2. Rules for this chapter

These add to the project instructions.

- **Thesis-only material.** The thesis covers topics that Papers 1-3 do not, for example
  coverage path planning (2.1) and artificial potential fields (2.2). These are expected, not
  gaps: their sources are in `REFERENCES.md` section 3, which grows as chapters need them.
- **What a source says.** The chat cannot open the cited papers. A cited study is described only
  as Papers 1-3 (the two source files and the Paper 1 PDF), the reading list, or the notes in
  `REFERENCES.md` section 3 describe it, or, for a thesis-only source, as its abstract describes
  it. A statement that goes beyond these is marked `[CHECK: verify in <key>]`.
- **New sources.** Where a section needs a source that `REFERENCES.md` lacks, the chat may
  search for one (if web search is available) and write it in the draft as
  `[NEW REF: authors, year, title, venue, DOI]` at the point of use, never as a citation key.
  The repository session checks it against the publisher and adds it to section 3; the next
  version then uses the key. Without a search, write `[REF NEEDED: what]`.
- **Numbers from other studies.** Only those stated in the source files, for example the
  855 publications, 464 rule implementations and 29 error types of {Sánchez-González, 2026}, and
  the 48 approaches of {Burmeister, 2021}, of which two address Rule 9 even in part. No other
  numbers from the literature.
- **Citations.** Keys exactly as in `REFERENCES.md`, including the tag after a shared key, for
  example `{Meyer, 2020}[Taming]`. Sources marked "Not verified" or "Not yet added" are not
  cited.
- **No copying.** The source files are papers by the candidate, two of them published. The
  chapter is newly written, not pasted: restructured around the thesis questions, wider than
  any one paper, and with Australian/British spelling. Paper 2 (MDPI, CC BY) may be reused with
  citation, but reused text is still rewritten to fit the chapter.
- **The candidate's own work** appears only as prior work in this chapter: Paper 1 as
  `{Tran, 2026}[ICMCR]`, Paper 2 as `{Tran, 2026}[Drones]`, in one or two sentences each
  (Sections 2.3 and 2.5). Paper 3 is not cited in Chapter 2: its content is the thesis itself.
  No result of this thesis appears in this chapter.
- **Terms.** COLREGs-aware, never COLREGs-compliant, for this work; a cited study's own claim of
  compliance is reported as that study's claim ("described by its authors as
  COLREGs-compliant"). "Own vessel" (not "ego"). "Narrow channel" for Rule 9's term; channel
  width is a geometric quantity here, never a legal criterion for Rule 9.
- **Comparative judgements** about other work stay as measured as in the sources: "the reviewed
  studies", "among the studies reviewed here", never "no study has".

## 3. Structure and budgets

| Section | Words | Main sources |
|---|---|---|
| Chapter introduction | 200 | `THESIS_PLAN.md` section 3 (Chapter 2 outline) |
| 2.1 Survey missions and coverage path planning | 500 | `REFERENCES.md` section 3 (thesis-only) |
| 2.2 Classical guidance and collision avoidance | 1,500 | P3 Section 1.2.1; P2 Introduction paragraph 3 |
| 2.3 Deep reinforcement learning for ASV navigation | 2,100 | P3 Section 1.2.2; P2 Introduction paragraphs 4-6; Paper 1 Section I |
| 2.4 COLREGs in restricted waters | 1,200 | P3 Sections 1.1, 1.2.1 (last paragraph), 1.2.3, 1.2.5 |
| 2.5 Simulation-to-real transfer for learned marine control | 1,200 | P3 Section 1.2.4; P2 Introduction paragraphs 7-8 |
| 2.6 Gap analysis and research questions | 600 | P3 Section 1.2.5; `THESIS_PLAN.md` sections 2 and 4 |
| Chapter summary | 200 | Link to Chapter 3 |
| **Total** | **7,500** | |

### Chapter introduction

What the chapter covers and in what order, and that it ends with the gaps behind RQ1-RQ4. One
sentence on scope: the review covers the local layer that follows a survey leg, not survey
planning or sonar processing.

### 2.1 Survey missions and coverage path planning (brief)

- Why autonomous survey in ports, rivers and channels: {Negenborn, 2023}, {Devaraju, 2018}.
- Coverage path planning decomposes a survey area into straight legs (boustrophedon or lawnmower
  patterns): survey {Galceran, 2013}; boustrophedon cellular decomposition {Choset, 2000};
  coverage planning for a USV bathymetric survey with lake trials {Zhao, 2024}. The local layer
  follows each leg and handles obstacles and traffic. This is the frame of the thesis, not a
  research question (`THESIS_PLAN.md` section 2).
- Thesis-only section. Keep it to the frame; do not review coverage algorithms in depth.

### 2.2 Classical guidance and collision avoidance

Order: guidance, then reactive avoidance, then optimisation-based, then the limitations that
motivate learning.

- **Path following and LOS guidance:** {Fossen, 2003}, {Breivik, 2004}, {Fossen, 2021},
  {Fossen, 2002}. LOS needs a controller that can realise the commanded course and speed
  (P2 Introduction).
- **Velocity obstacles:** {Fiorini, 1998}; COLREGs constraints {Kuwata, 2014}; relaxed
  assumptions {Huang, 2019}; encounter-specific VO for confined water {Thyri, 2022}[ES-VO].
- **Dynamic window approach:** {Fox, 1997}; maritime variants {Guan, 2023}, {Xu, 2024}.
- **Artificial potential fields** (thesis-only): the original method {Khatib, 1986}; its inherent
  limitations for navigation, including local minima {Koren, 1991}; a light reactive comparator
  for learned planners ({Waltz, 2025} uses one). A maritime COLREGs-constrained APF source is not yet
  verified: `[NEW REF]` or `[REF NEEDED]`. {Li, 2021} combines APF with DRL and belongs in 2.3.
- **Model predictive control and sampling-based planning:** {Johansen, 2016}, {Eriksen, 2019},
  {Thyri, 2022}[MPC], {Han, 2024}, {He, 2025}; with LiDAR {Gonzalez-Garcia, 2022}; grounding-aware
  RRT {Enevoldsen, 2021}.
- **Onboard range sensing with classical control:** {Villa, 2020}, {Kim, 2022}.
- **Reviews** for broader coverage: {Huang, 2020}, {Vagale, 2021}, {Öztürk, 2022}, {Hu, 2022}.
- **Limitations** (P3 Section 1.2.1, second paragraph): tuning of weights, margins and thresholds
  per vessel and geometry; dependence on prediction models and extracted obstacle geometry;
  short horizons and local minima; and the error-prone implementation of the rules
  ({Sánchez-González, 2026}).
- End with why classical methods remain the reference for a learned controller: the thesis uses
  an encounter-specific VO and LOS guidance with a DWA layer as comparators (named here, described
  in Chapter 3).

### 2.3 Deep reinforcement learning for ASV navigation

- **Foundations, briefly** (one paragraph, no derivations; Chapter 3 holds the method):
  {Sutton, 2018}; value-based to actor-critic {Mnih, 2013}, {Mnih, 2016}, {Sutton, 1999};
  PPO {Schulman, 2017} with GAE {Schulman, 2016}; SAC {Haarnoja, 2018}[SAC],
  {Haarnoja, 2018}[SAC applications]; TQC {Kuznetsov, 2020}; recurrence {Hochreiter, 1997};
  implementation {Raffin, 2021}. Overview: {Terven, 2025}.
- **Path following:** {Woo, 2019}, {Zhao, 2021}, {Deraj, 2023}, {Qu, 2023}, {Paulig, 2024}.
- **Path following with obstacle avoidance:** {Meyer, 2020}[Taming] (path-relative observation
  with rangefinder sensing, PPO), {Cheng, 2018}, {Woo, 2020}, {Teitgen, 2023}, {Li, 2021},
  {Hao, 2023}; sensor-level and mapless navigation {Wu, 2025}[risk-aware], {Lin, 2025}; from
  ground robots with LiDAR {Choi, 2019}, {Liu, 2024}, {Arce, 2023}.
- **COLREGs-aware learning:** {Zhao, 2019}, {Meyer, 2020}[COLREG], {Sawada, 2021}, {Chun, 2024},
  {Heiberg, 2022} (risk-based rewards), then the post-2023 work: {Waltz, 2023}, {Zheng, 2023},
  {Lou, 2024}, {Yang, 2024}, {Sonntag, 2025}, {Wang, 2024}, {Hart, 2024}, {Zhang, 2022}.
  Reviews: {Qiao, 2023}, {Wu, 2025}[survey].
- **Reward design** shifts behaviour substantially: {Krautwig, 2025}. Shaping theory:
  {Ng, 1999}. Curricula: {Bengio, 2009}.
- **Engineered information versus learned response** (P3 Section 1.2.2, last paragraph): an
  encounter classifier or risk estimate supplies part of the decision context, and learning
  decides the response ({Hart, 2024}, {Zhang, 2022}). This sets up how the thesis states which
  part is engineered and which is learned.
- **Prior work of the candidate:** {Tran, 2026}[ICMCR] compared PPO and SAC for path following
  and static obstacles in mostly open water; {Tran, 2026}[Drones] added feasibility-inspired
  pooling of the range scan, joint rudder and propulsion, and basin trials. One or two sentences
  each, from the Paper 2 Introduction (paragraph 10) and the Paper 1 abstract.
- **Evaluation practice:** seeds, hyperparameters and statistical uncertainty {Agarwal, 2021},
  {Patterson, 2024}; algorithm comparisons {Larsen, 2021}, {Slawik, 2024}, {Lin, 2025}.

### 2.4 COLREGs in restricted waters

- **The rules as written for human mariners** {International Maritime Organization, 1972}: name
  only the situations the thesis treats: narrow channels (Rule 9), head-on (Rule 14), crossing
  with give-way and stand-on roles (Rules 15-17) and overtaking (Rule 13).
  Do not list other rules or rule subsections; Chapter 5 states the rules as the reward encodes
  them.
- **Turning the rules into algorithms** needs interpretive choices of angles, distances and
  timing, a recurring source of error: {García Maza, 2022}, {Hagen, 2023},
  {Sánchez-González, 2026}.
- **Rule 9 and confined water** are under-studied: {Burmeister, 2021} (two of 48 approaches);
  {Hansen, 2022} (assessing whether Rule 9 applies from manoeuvrability); classical planners for
  confined water {Thyri, 2022}[MPC], {He, 2025}; field navigation in a canal {Kim, 2024}; learning
  on rivers and inland waterways {Paulig, 2024}, {Waltz, 2025}; restricted-water PPO {Hao, 2024}.
- **Ship domains** and why confined water compresses them: {Goodwin, 1975},
  {Szlapczynski, 2017}.
- **Formal specification against reward-based encouragement:** {Krasowski, 2024}, {Vain, 2025}.
  A reward can encourage a response but does not establish that every trajectory satisfies a
  rule; this distinction carries into Chapter 6 (runtime safety layer).
- **The open question** (P3 Section 1.2.3, last paragraph): how available lateral clearance
  changes the feasible response, and when slowing or holding astern helps and when it does not.
  State it as a question; the thesis's answer belongs to Chapter 5.

### 2.5 Simulation-to-real transfer for learned marine control

- **Vessel models and identification:** {Fossen, 2021}, {Yasukawa, 2015} (MMG form),
  {Skjetne, 2004} (identification of a model-scale vessel from experiments).
- **Randomisation:** {Tobin, 2017}, {Peng, 2018}; in marine path following on a small vessel in a
  basin {Slawik, 2024}; cross-domain training {Lambert, 2021}; mapless sim-to-real
  {Wang, 2022}; a learned tracking controller in natural waters {Wang, 2023}.
- **Onboard perception on the water:** tracking depends on the environment {Helgesen, 2022};
  field-tested LiDAR/radar/camera pipelines feeding COLREGs manoeuvres {Han, 2020}; field
  verification of collision avoidance {Kufoalor, 2020}, {Eriksen, 2019}; target tracking methods
  {Kalman, 1960}, {Bar-Shalom, 2001} (one sentence; detail in Chapter 3).
- **Physical trials of learned policies:** {Slawik, 2024}, {Wang, 2025} (SAC on rudder and
  propeller speed, model-scale vessel), {Tran, 2026}[Drones] (static obstacles in the basin);
  classical confined-water validation {He, 2025}.
- **What remains open:** static-obstacle trials do not establish encounter behaviour with a
  moving vessel, and simulation with synthetic range data does not replace physical encounter
  trials (P3 Section 1.2.4, last paragraph). Phrase as "among the reviewed studies".

### 2.6 Gap analysis and research questions

- One paragraph per gap, each ending with the research question it motivates, worded exactly as
  in `THESIS_PLAN.md` section 2:
  - **RQ1:** one learned policy for leg following, static obstacles and boundary keeping in
    confined water from onboard range sensing, own-vessel state and path geometry (2.2, 2.3).
  - **RQ2:** encounter-consistent behaviour among static obstacles in basins and channels, and
    comparison with classical methods and other learners on one fixed formulation (2.3, 2.4).
  - **RQ3:** what an engineered runtime safety layer adds to a learned policy, and at what cost;
    the formal-enforcement work of 2.4 against reward-only encouragement.
  - **RQ4:** transfer to a physical vessel and the source of the simulation-to-field gap,
    dynamics or perception (2.5).
- Base the gaps on P3 Section 1.2.5 (last paragraph). Its clause "physical encounter trials of
  learned COLREGs-aware policies remain rare" carries a `[VERIFY]` marker in Paper 3: keep it as
  "rare among the reviewed studies" with `[CHECK: physical encounter trials]`.
- Claims stay within `THESIS_PLAN.md` section 4.
- Optional **Table 2.1**, closest prior work against the thesis's problem elements: columns for
  confined water or Rule 9, onboard range sensing, COLREGs-aware encounters, static obstacles,
  learned control of rudder and propulsion, physical trials. Rows: {Meyer, 2020}[Taming],
  {Meyer, 2020}[COLREG], {Heiberg, 2022}, {Waltz, 2023}, {Waltz, 2025}, {Hao, 2024}, {Lin, 2025},
  {Wu, 2025}[risk-aware], {Slawik, 2024}, {Wang, 2025}, {Tran, 2026}[Drones]. Fill a cell only
  where a source file states it; otherwise `[CHECK]`. Mark the table as
  `[Table: closest prior work, sources: Ch02_sources]`; it is checked cell by cell before use.

### Chapter summary

Three to five sentences: what the review established, the four gaps, and that Chapter 3 sets
out the vessel, simulation and learning setup used to address them.

## 4. Drafting order

1. 2.2, then 2.3: the bulk of the sources, and the sections the other three build on.
2. 2.4, then 2.5.
3. 2.6, which depends on all four.
4. 2.1, the chapter introduction and the summary last.

One section per request. Prompt for the first: "Read the Chapter 2 brief and draft Section 2.2."

## 5. Open items for the candidate

- Thesis-only sources: five are in `REFERENCES.md` section 3 (coverage path planning and
  artificial potential fields, checked 2026-12-09). Further sources the candidate prefers, from
  the EndNote library or elsewhere, go to the repository session, which checks them and adds
  them to section 3.
- Decision T2 (citation style) stays open; the temporary citations work with either.
