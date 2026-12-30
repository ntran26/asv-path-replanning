# Paper 3 references: purpose, full text and checks

**Source of truth.** The accepted view of `Paper3_condensed_Z_tracked.docx` (block Z up to Z38,
28 December 2026; folder `PhD/3 Second Journal Paper - Dynamic Obstacle/Revision/`): 82
references, numbered in order of first citation (MDPI style), the same list and order as blocks S
and X; entry [14] changed edition (6.2.0,
2024), and [66] and [80] gained their missing details. Text extracted 30 December 2026 with
insertions accepted and deletions dropped. Numbers below are the paper's numbers. The review of
draft Z32 is `PAPER3_REFERENCES_REVIEW_Z32.md`.

**Fields.** Each entry gives the title, authors, venue and year, a link, the purpose (the point the
paper takes from the source, from the sentences that cite it, with section numbers), whether the
full text is in the folder `PhD/3 Second Journal Paper - Dynamic Obstacle/Reference/` (listed by
name only), and whether the claims were checked against that full text.

**Links.** DOIs come from the reference entries unless marked "found". Every DOI given in an entry
resolved on Crossref to the entry's title (11 December 2026). A "found" DOI was taken from the
Crossref or arXiv record of the same title, authors, venue and pages; it is not yet in the paper's
entry. "None found" means no DOI exists in Crossref for that item; a stable link is given instead.

**Claim checked.** "Yes" means each claim the paper takes from the source was found in the held
full text; "partly" means some claims were found and others were not or differ; "no" means not
checked against a full text.

**File names in the Reference folder.** Every PDF of a cited work is named
`[n] Paper title.pdf`, where n is its current in-text citation number and the title is the
reference entry's title, with characters Windows forbids (: ? / \ * " < > |) replaced by " - " or
dropped, and en or em dashes written as hyphens. A file that holds another version of a cited work
is marked, for example `[22] (conference version) ...`. The COLREGs summary page held for [6] is
`[6] COLREGs - IMO summary page.pdf`. Uncited PDFs keep their names. Whenever the paper's numbering
changes, the files are renamed to the new numbers in the same step as the numbering update here.
Each entry's "Full text held" field gives the current file name.

---

## Full text needed

The cited version is missing from the Reference folder for 35 of the 82 references. They fall in
two categories (30 December 2026). "Settled by" names what the abstract or title confirms; an
abstract is weaker evidence than the full text, and those entries stay marked "no" below. "Free"
follows the open-access record in OpenAlex or a repository page and may be an accepted manuscript;
the outcome of the downloads is given below. Nothing is downloaded without approval.

### Priority: a claim cannot be confirmed without the full text

None open. [6] and [19] were added on 30 December 2026. One choice remains: [79]
(*Handbook of Marine Craft Hydrodynamics and Motion Control, 2nd ed.*) is held as the first edition, which supports the sentence; the second edition
(https://doi.org/10.1002/9781119575016) is needed only if the entry keeps citing it (finding 14).

### Secondary: not needed to proceed, but not yet in the folder

**Free to read, to be saved by hand** (15). The automated download was refused, or the site could not
be reached, on 30 December 2026:

| Reference | Full title | Settled by the abstract | Link |
|---|---|---|---|
| [3] Paulig and Okhrin 2024 | Robust path following on rivers using bootstrapped reinforcement learning | high flow velocities, shallow banks | https://doi.org/10.1016/j.oceaneng.2024.117207 |
| [7] García Maza and Poo Argüelles 2022 | COLREGs and their application in collision avoidance algorithms: A critical analysis | published algorithms inconsistent with the rules | https://doi.org/10.1016/j.oceaneng.2022.112029 |
| [8] Hagen et al. 2023 | Safety and COLREG evaluation for marine collision avoidance algorithms | the authors' interpretation enters through the values of parameters and weights | https://doi.org/10.1016/j.oceaneng.2023.115991 |
| [14] IHO S-44, Edition 6.2.0 | IHO Standards for Hydrographic Surveys, S-44, Edition 6.2.0 | read in full on 24 December 2026 (log, Z25); only the file is missing, Edition 6.0.0 is held | https://iho.int/en/standards-and-specifications |
| [26] Xu et al. 2024 | Hybrid path planning method for USV using bidirectional A∗ and improved DWA considering the manoeuvrability and COLREGs | A* with a DWA cost function | https://doi.org/10.1016/j.oceaneng.2024.117210 |
| [27] Johansen et al. 2016 | Ship collision avoidance and COLREGS compliance using simulation-based control behavior selection with predictive hazard assessment | finite set of control behaviors evaluated by simulated prediction | https://eprints.qut.edu.au/95578/1/colregs.pdf |
| [28] Eriksen et al. 2019 | The branching-course model predictive control algorithm for maritime collision avoidance | full-scale experiments in the Trondheimsfjord | https://doi.org/10.1002/rob.21900 |
| [29] Han et al. 2024 | COLREGs-adaptive trajectory planning and decision-making in maritime autonomous surface ships | virtual obstacles and navigation corridors as constraints | https://research.aalto.fi/files/179291761/ENG_Han_et_al_COLREGs_Adaptive_Trajectory_Planning_and_Decision-Making_Ocean_Engineering.pdf |
| [30] Sonntag et al. 2025 | A COLREGs compliance reinforcement learning approach for USV manoeuvring in track-following and collision avoidance problems | hand-coded behaviors carry a bias that can violate the COLREGs; static and moving obstacles | https://doi.org/10.1016/j.oceaneng.2024.119907 |
| [37] Deraj et al. 2023 | Deep reinforcement learning based controller for ship navigation | path following of a ship with deep Q-learning | https://hdl.handle.net/11250/4796706 |
| [43] Heiberg et al. 2022 | Risk-based implementation of COLREGs for autonomous surface vehicles using deep reinforcement learning | COLREGs in DRL through collision risk theory | https://doi.org/10.1016/j.neunet.2022.04.008 |
| [51] Hart et al. 2024 | Two-step dynamic obstacle avoidance | supervised risk estimate halves the collisions, for different RL agents | https://doi.org/10.1016/j.knosys.2024.112402 |
| [52] Zhang et al. 2022 | Model-reference reinforcement learning for collision-free tracking control of autonomous surface vehicles | RL added to a conventional baseline controller | https://research.manchester.ac.uk/en/publications/89aa1267-65b7-4470-9951-c9bc14c8d15c |
| [57] Kufoalor et al. 2020 | Autonomous maritime collision avoidance: Field verification of autonomous surface vehicle behavior in challenging scenarios | MPC sea trials in the North Sea | https://doi.org/10.1002/rob.21919 |
| [71] de Boer et al. 2005 | A tutorial on the cross-entropy method | title only (cross-entropy method) | https://research.utwente.nl/en/publications/750fabed-bacb-467c-8faf-d98b87f77436 |

**Paywalled** (19):

| Reference | Full title | Settled by the abstract | Link |
|---|---|---|---|
| [1] Negenborn et al. 2023 | Autonomous ships are on the horizon: Here's what we need to know | title only | https://doi.org/10.1038/d41586-023-00557-5 |
| [12] Wu et al. 2025 | Risk-aware deep reinforcement learning for mapless navigation of unmanned surface vehicles in uncertain and congested environments | navigation from real-time LiDAR without a prior map | https://doi.org/10.1016/j.oceaneng.2025.120446 |
| [22] Kuwata et al. 2014 | Safe maritime autonomous navigation with COLREGS, using velocity obstacles | COLREGs encoded in velocity obstacles; the 2011 conference version is held | https://doi.org/10.1109/JOE.2013.2254214 |
| [24] Fox et al. 1997 | The dynamic window approach to collision avoidance | the origin of the dynamic window approach | https://doi.org/10.1109/100.580977 |
| [25] Guan and Wang 2023 | Autonomous collision avoidance of unmanned surface vehicles based on improved A-star and dynamic window approach algorithms | deep Q-network trains the DWA weights; velocities filtered by the COLREGs | https://doi.org/10.1109/MITS.2022.3229109 |
| [35] Woo et al. 2019 | Deep reinforcement learning-based controller for path following of an unmanned surface vehicle | DRL path following | https://doi.org/10.1016/j.oceaneng.2019.04.099 |
| [36] Zhao et al. 2021 | Path following optimization for an underactuated USV using smoothly-convergent deep reinforcement learning | DRL path following | https://doi.org/10.1109/TITS.2020.2989352 |
| [40] Zhao and Roh 2019 | COLREGs-compliant multiship collision avoidance based on deep reinforcement learning | multiship avoidance with DRL (title) | https://doi.org/10.1016/j.oceaneng.2019.106436 |
| [46] Lou et al. 2024 | A balanced collision avoidance algorithm for USVs in complex environment: A deep reinforcement learning approach | two-level incentive reward | https://doi.org/10.1109/TITS.2024.3478319 |
| [47] Yang et al. 2024 | A human-like collision avoidance method for USVs based on deep reinforcement learning and velocity obstacle | title only (DRL and velocity obstacle) | https://doi.org/10.1016/j.eswa.2024.124388 |
| [54] Kim et al. 2024 | Field experiment of autonomous ship navigation in canal and surrounding nearshore environments | field experiment in a canal | https://doi.org/10.1002/rob.22262 |
| [58] Villa et al. 2020 | Path-following with LiDAR-based obstacle avoidance of an unmanned surface vehicle in harbor conditions | LiDAR obstacle avoidance, simulation and field test | https://doi.org/10.1109/TMECH.2020.2997970 |
| [66] Tobin et al. 2017 (IROS version) | Domain randomization for transferring deep neural networks from simulation to the real world | the arXiv preprint is held and supports the sentence | https://doi.org/10.1109/IROS.2017.8202133 |
| [67] Hart et al. 1968 | A formal basis for the heuristic determination of minimum cost paths | the origin of A* | https://doi.org/10.1109/TSSC.1968.300136 |
| [68] Borges and Aldon 2004 | Line extraction in 2D range images for mobile robotics | adaptive breakpoint threshold set from the range | https://doi.org/10.1023/B:JINT.0000038945.55712.65 |
| [69] Kalman 1960 | A new approach to linear filtering and prediction problems | the origin of the Kalman filter | https://doi.org/10.1115/1.3662552 |
| [70] Bar-Shalom et al. 2001 | Estimation with Applications to Tracking and Navigation | textbook on tracking; the motion model itself is not named in the publisher text | https://doi.org/10.1002/0471221279 |
| [74] Hochreiter and Schmidhuber 1997 | Long short-term memory | the origin of LSTM | https://doi.org/10.1162/neco.1997.9.8.1735 |
| [81] Fiorini and Shiller 1998 | Motion planning in dynamic environments using velocity obstacles | definition of the velocity obstacle for a target at a given velocity | https://doi.org/10.1177/027836499801700706 |

### Held

[2], [4], [5], [6], [9], [10], [11], [13], [15], [16], [17], [18], [19], [20], [21], [23], [31],
[32], [33], [34], [38], [39], [41], [42], [44], [45], [48], [49], [50], [53], [55], [56], [59],
[60], [61], [62], [63], [64], [65], [72], [73], [75], [76], [77], [78], [80], [82] (47 references;
[6] as the US Coast Guard print of the International Rules, [23], [32] and [48] as accepted
manuscripts, [75] as the arXiv version). [14], [22], [66] and [79] are held only in another form
(preprint, earlier edition or conference version).

---

## Findings from the full-text checks (11 December 2026)

1. **[18] Burmeister and Constapel, Section 1.2.2.** The paper states that of 48 approaches "only
   two addressed the narrow-channel rule, even in part". In the review's Table 1 the Rule 9 column
   marks four of the 48: two addressed (Kufoalor et al. 2020; Mei and Arshad 2017) and two partly
   addressed (Fang et al. 2018; Meyer et al. 2020). The review's text labels narrow channels "R10"
   and traffic separation schemes "R9", the reverse of the COLREGs; its Rule 10 column marks one
   approach (Kufoalor et al. 2020), which matches its statement that only that approach covered
   traffic separation schemes. Under either reading the count "two, even in part" does not match:
   the table supports "two fully and two more in part" (four at least in part). The count 48 is
   correct (48 publications, including four theses, from about 150 screened). **Resolved in the
   drafts after block S:** block X reads "only four addressed the narrow-channel rule, two of them
   only in part", which matches Table 1.
2. **[14] IHO S-44 Ed. 6.0.0, Section 1.1.** The paper calls Order 1a and the Special Order the
   standard's "most demanding orders". Edition 6.0.0 introduced a more stringent Exclusive Order
   (its section 1.6), an extension of the Special Order restricted to harbors, berthing areas and
   critical areas of fairways and channels; Order 1a is the third of four orders. The area
   statements hold: Order 1a examples are coastal waters, harbors, berthing areas, fairways and
   channels (section 1.4); Special Order examples are berthing areas, harbors and critical areas of
   fairways and shipping channels (section 1.5). The opening clause "restricted water carries the
   strictest survey requirements" is supported by the Exclusive Order's scope. **Resolved in the
   drafts after block S:** block X places "harbors, berthing areas, and critical areas of fairways
   and shipping channels" among the areas surveyed to "its two most demanding orders, the Exclusive
   Order and the Special Order", which matches sections 1.5–1.6. The edition marker stays open.
3. **[6] COLREGs, Section 2.2.1.** Against the IMO summary page: Rule 9(b) wording and the 20 m
   length are supported; "not impeding is a duty to act early, so as to leave sufficient sea room"
   is supported (the page summarizes Rule 8(f) as amended in 1987); "the vessel whose passage is
   not to be impeded keeps its own duties" is not on the summary page. The [CHECK] marker stays.
   Hansen et al. [53] quote Rule 9(a), 9(b) and 9(d) in full, which agrees with the summary page.
4. **[22] Kuwata et al.** The held PDF is the IROS 2011 paper "Safe Maritime Navigation with COLREGS
   Using Velocity Obstacles", not the cited 2014 journal article. It supports "added COLREGs
   constraints" to velocity obstacles and states that VO assumes constant velocities.
5. **[44] Waltz and Okhrin.** The encounter bands of the paper's Table 2 match the source's Table 1
   with the stated changes (head-on widened from ±5° and 175°–185°; port crossing trimmed at 350°
   and 170°; an overtaking speed margin added). The source's Table 1 caption says its
   classification follows Xu et al. (2020). Attribution note only.
6. **[23] Huang et al. 2019, Section 1.2.1.** Cited both for relaxing the constant-velocity
   assumption and for a guarantee resting on constant target velocity and two-ship encounters.
   **Settled by the abstract (30 December 2026):** it names constant target
   velocity, two-ship scenarios and simplified dynamics as the strong assumptions of most studies,
   which the source sets out to relax. Both citations are consistent with it.
7. **[80] Fossen, Breivik and Skjetne 2003.** The Crossref record (IFAC Proceedings Volumes 36(21))
   gives pages 211–216, as in the entry. This answers the page question of the Word comment of
   22 October 2026; the publisher-location comment on [79] remains. Block X's status list keeps
   only the [79] item.
8. **[61] Wang et al. 2025, Section 1.2.3.** The paper states that "a soft actor–critic policy
   commanding rudder and propeller speed was tested on a model-scale vessel". In the source the
   pool tests (its Section 5.3.2) used the SAC path-following policy, which commands the rudder
   only, with the propeller held at a fixed setting (PWM 80), on a 1:300 VLCC model (1.11 m, 10 kg)
   among obstacles marked by guiding points. The collision-avoidance policy, which commands rudder
   and propeller speed, was evaluated in simulation only. The source supports "a SAC path-following
   policy was tested on a model-scale vessel in a pool", not the rudder-and-propeller part.
   **Resolved in the drafts after block S:** block X reads "a soft actor-critic path-following
   policy commanding the rudder was tested on a 1:300 model-scale tanker in a pool", which matches.
9. **[64] Patterson et al. 2024, Sections 1.2.3 and 3.4.3.** Supported as cited. The source also
   states that in almost all cases 5 runs are insufficient for strong claims, which bears on how
   firmly the three-seed learner comparisons are worded.

10. **[66] Tobin et al. 2017, Section 2.1.2.** The paper cites it for "the dynamics are randomized
    in every training episode". The source randomizes the rendering of simulated camera images
    (textures, lighting, camera pose, distractor objects) to train an object detector; it does not
    randomize dynamics, and it credits dynamics ensembles to Mordatch and collaborators. It
    supports [66] as the origin of the term domain randomization, not of randomized dynamics. A
    source for dynamics randomization in RL control is Peng, X.B.; Andrychowicz, M.; Zaremba, W.;
    Abbeel, P. Sim-to-real transfer of robotic control with dynamics randomization. In Proceedings
    of the IEEE International Conference on Robotics and Automation (ICRA), 2018; pp. 3803–3810,
    https://doi.org/10.1109/ICRA.2018.8460528 (Crossref record checked; full text not held). [60]
    already supports the transfer benefit for a model-scale vessel. **Resolved in block Z (Z3):**
    the sentence now reads "a use of domain randomization [66] that has improved the transfer …
    [60]", so [66] is cited for the method, which the preprint supports.

11. **[33] Vain et al. 2025, Section 1.2.1.** The paper states that "constraint programming has
    verified the safety of decision logic under the COLREGs". The full text (30 December 2026) does
    not say this. It formalizes Rules 14, 15 and 17 as constraint logic programs and finds the
    conditions under which autonomous vessels could deadlock, or take infeasible or dangerous paths
    (its abstract and Section X). Possible wording: "and constraint programming has exposed
    conditions under which decisions based on the COLREGs can still end in deadlock or a dangerous
    approach [33]". Open.

12. **[45] Zheng et al. 2023, Section 1.2.2.** The paper cites it for "recurrent learning under
    partial observability [44,45]". The source models partial observability, but its network is
    convolutional: local images, a CNN and PPO (its Section 3.1). No recurrent layer is described.
    Possible wording: "learning under partial observability [44,45]". Open.

13. **[80] Fossen et al. 2003, Section 3.3.** The paper cites it for LOS guidance "with a fixed
    look-ahead". The source aims at the point where a circle of n ship lengths around the ship
    meets the path (its Eq. (3)). The radius is fixed; the look-ahead along the path is not, as it
    shortens with the cross-track error. It supports LOS guidance in general. Possible change: cite
    [79] alone after "fixed look-ahead" and [80] after "line-of-sight (LOS) guidance". The order of
    first citation then becomes [80], [79], so the two numbers would swap. Open.

14. **[79] Fossen, edition.** The entry cites the second edition (2021); the held copy is the first
    (2011, John Wiley & Sons, Chichester, UK; https://doi.org/10.1002/9781119994138). Section 10.3.2
    of the first edition covers lookahead-based steering, which steers toward a point a lookahead
    distance ahead of the projection on the path. Either the entry changes to the first edition,
    which also settles the publisher location, or the second edition is checked. Open.

15. **[17] Huang et al. 2020, Section 1.2.1.** The source states that the dynamic window approach is
    susceptible to local minima and that the solution of nonlinear MPC is a local minimum. It does
    not tie this to a short horizon or to close boundaries. Possible wording: "or a local search
    that can stall in local minima [17]". [19] was checked
    as well (30 December 2026): it describes local minima only for artificial potential fields, which
    can trap a vessel near obstacles, and does not tie them to a short horizon either. Open.

16. **[59] Kim et al. 2022, Section 1.2.3.** The paper says LiDAR-based static-obstacle avoidance
    "has been field-tested [58,59]". The source tested a real catamaran ASV with GPS and a 2D LiDAR,
    but its Figure 15 shows an outdoor pool with walls, not open water. The paper calls its own
    comparable trials basin tests in the same paragraph. Possible wording: "has been tested on the
    water [58,59]". Open.

17. **[6] COLREGs, Section 2.2.1** (30 December 2026). The marker [CHECK — official COLREGs text]
    can be removed. Rule 8(f)(iii): a vessel whose passage is not to be impeded "remains fully
    obliged to comply" with the steering rules when the two vessels approach so as to involve risk of
    collision. Rule 9(b) and 9(d), the early action of Rule 8(f)(i), slackening speed (Rule 8(e)), the
    precedence of Rule 13, and Rules 14(a), 15(a), 16 and 17(a)(i) agree with Section 2.2.1 and
    Table 3. Checked against the International text of the US Coast Guard handbook, which lists the
    IMO amendments up to A.1085(28), 2013. To be applied in the draft.

---

## Entries

### 1. Negenborn et al. 2023
- **Title:** Autonomous ships are on the horizon: Here's what we need to know
- **Authors:** Negenborn, R.R.; Goerlandt, F.; Johansen, T.A.; Slaets, P.; Valdez Banda, O.A.; Vanelslander, T.; Ventikos, N.P.
- **Venue and year:** Nature 615, 30–33; 2023
- **Link:** https://doi.org/10.1038/d41586-023-00557-5 (found)
- **Purpose:** Section 1.1: ASVs are approaching routine operation, much of it in restricted waterways.
- **Full text held:** no
- **Claim checked against the full text:** no

### 2. Thyri and Breivik 2022 (MIC)
- **Title:** Collision avoidance for ASVs through trajectory planning: MPC with COLREGs-compliant nonlinear constraints
- **Authors:** Thyri, E.H.; Breivik, M.
- **Venue and year:** Model. Identif. Control 43, 55–77; 2022
- **Link:** https://doi.org/10.4173/mic.2022.2.2
- **Purpose:** Section 1.1: restricted-water planning treats maneuvering space as part of the problem (with [3]–[5]). Section 1.2.1: MPC example, restricted-water planning with target-ship domains. Section 2.2.2: other methods likewise set the distance to the target by the room available (with [34]; since Z25, which dropped the ship-domain review).
- **Full text held:** yes (`[2] Collision avoidance for ASVs through trajectory planning - MPC with COLREGs-compliant nonlinear constraints.pdf`; downloaded from the journal site 2026-12-11)
- **Claim checked against the full text:** yes. NMPC trajectory planning for restricted waters with target-ship domains assigned per encounter (abstract, its Section 3.2); the minimum distance to the target scales with an estimate of the available free space, so the domain contracts where room is limited (its Eqs. for l and r_free), and in its narrow-area simulation the own ship splits the available space between the target and land. This supports the Section 2.2.2 sentence of draft Z32: the domain size l grows with r_free, the available space between the target and static obstacles on the passing side, and saturates in unrestricted waters (its Eq. 8 and the text after it).

### 3. Paulig and Okhrin 2024
- **Title:** Robust path following on rivers using bootstrapped reinforcement learning
- **Authors:** Paulig, N.; Okhrin, O.
- **Venue and year:** Ocean Eng. 298, 117207; 2024
- **Link:** https://doi.org/10.1016/j.oceaneng.2024.117207
- **Purpose:** Section 1.1: restricted-water and inland navigation research (with [2], [4], [5]). Section 1.2.2: learning methods for river path following with strong flows and shallow banks.
- **Full text held:** no
- **Claim checked against the full text:** no

### 4. Waltz, Paulig and Okhrin 2025
- **Title:** 2-level reinforcement learning for ships on inland waterways: Path planning and following
- **Authors:** Waltz, M.; Paulig, N.; Okhrin, O.
- **Venue and year:** Expert Syst. Appl. 274, 126933; 2025
- **Link:** https://doi.org/10.1016/j.eswa.2025.126933
- **Purpose:** Section 1.1: inland-waterway navigation research (with [2], [3], [5]). Section 1.2.1: artificial potential fields as a common comparator for learned planners. Section 1.2.2: closest prior work; an RL planner for traffic, waterway geometry and the local traffic regulation, separate from a path-following controller; validation scenarios from AIS data; larger passing distances than an APF planner.
- **Full text held:** yes (`[4] 2-level reinforcement learning for ships on inland waterways - Path planning and following.pdf`)
- **Claim checked against the full text:** yes. Two DRL agents (local path planning, path following); planner considers target ships, traffic rules (German SeeSchStrO overtaking rules) and waterway geometry; APF baseline, minimum distance 65 % larger on average; the complete architecture validated on real AIS trajectories of the lower Elbe (the planner's own scenarios were synthetic). This also answers the Word comment of 28 September 2026 on the journal version.

### 5. He et al. 2025
- **Title:** COLREGs-compliant model predictive collision avoidance for autonomous ships in restricted environments
- **Authors:** He, H.; Villagómez, J.; Van Zwijnsvoorde, T.; Lataire, E.; Delefortrie, G.
- **Venue and year:** Ocean Eng. 338, 121966; 2025
- **Link:** https://doi.org/10.1016/j.oceaneng.2025.121966
- **Purpose:** Section 1.1: restricted-water research (with [2]–[4]). Section 1.2.1: MPC with COLREGs track constraints tested in a towing tank.
- **Full text held:** yes (`[5] COLREGs-compliant model predictive collision avoidance for autonomous ships in restricted environments.pdf`)
- **Claim checked against the full text:** yes (2026-12-30). MPC with track constraints governed by the COLREGs; free-running tests in the Towing Tank for Manoeuvres in Confined Water, with moving obstacles simulated in the controller.

### 6. IMO, COLREGs 1972
- **Title:** Convention on the International Regulations for Preventing Collisions at Sea, 1972 (COLREGs), as amended
- **Authors:** International Maritime Organization
- **Venue and year:** IMO, London; 1972, as amended
- **Link:** none found (no DOI); IMO summary page https://www.imo.org/en/About/Conventions/Pages/COLREG.aspx
- **Purpose:** Section 1.1: behavior consistent with the COLREGs is required; Rule 9(d), a vessel shall not cross a narrow channel if that impedes a vessel that can navigate safely only within it. Section 2.2.1: Rules 13–15 (overtaking, head-on, crossing), Rules 8 and 16 (give-way action, including slowing down), Rule 17 (stand-on when overtaken); Rule 9(b), a vessel under 20 m shall not impede a vessel confined to the channel, the basis of the crossing convention; not impeding as a duty of early action leaving sufficient sea room; the vessel not to be impeded keeps its own duties ([CHECK — official COLREGs text]).
- **Full text held:** yes (`[6] (US Coast Guard print) Convention on the International Regulations for Preventing Collisions at Sea, 1972 (COLREGs).pdf`, International text only; also `[6] COLREGs - IMO summary page.pdf`)
- **Claim checked against the full text:** yes (2026-12-30). Rules 8(e), 8(f), 9(b), 9(d) and 13–17 agree with the draft (findings, item 17).

### 7. García Maza and Poo Argüelles 2022
- **Title:** COLREGs and their application in collision avoidance algorithms: A critical analysis
- **Authors:** García Maza, J.A.; Poo Argüelles, R.
- **Venue and year:** Ocean Eng. 261, 112029; 2022
- **Link:** https://doi.org/10.1016/j.oceaneng.2022.112029
- **Purpose:** Section 1.1: expressing the rules algorithmically needs interpretive choices that are a recurring source of error (with [8], [9]).
- **Full text held:** no
- **Claim checked against the full text:** no

### 8. Hagen et al. 2023
- **Title:** Safety and COLREG evaluation for marine collision avoidance algorithms
- **Authors:** Hagen, I.B.; Vassbotn, O.; Skogvold, M.; Johansen, T.A.; Brekke, E.F.
- **Venue and year:** Ocean Eng. 288, 115991; 2023
- **Link:** https://doi.org/10.1016/j.oceaneng.2023.115991
- **Purpose:** Section 1.1: interpretive choices as a source of error (with [7], [9]). Section 1.2.3: automatic evaluation encodes the evaluator's rule interpretation in its parameters. Section 2.2.1: the implemented rules state the formulation's interpretation, not a claim of compliance.
- **Full text held:** no
- **Claim checked against the full text:** no

### 9. Sánchez-González et al. 2026
- **Title:** Reliability of maritime collision avoidance systems algorithms in the implementation of COLREGs
- **Authors:** Sánchez-González, A.; Rodrigues-Tomé, S.R.; Cardoso-Mestre, D.; García-Maza, J.A.
- **Venue and year:** Reliab. Eng. Syst. Saf. 267, 111840; 2026
- **Link:** https://doi.org/10.1016/j.ress.2025.111840
- **Purpose:** Section 1.1: interpretive choices as a source of error. Section 1.2.1: of 855 publications reviewed, 464 attempted to implement the rules, none achieved full compliance with the key operational rules, 29 recurring errors identified. Section 1.2.3: the prevalence of implementation errors argues for stating the implemented interpretation and claiming no legal compliance.
- **Full text held:** yes (`[9] Reliability of maritime collision avoidance systems algorithms in the implementation of COLREGs.pdf`)
- **Claim checked against the full text:** yes (2026-12-30). 855 articles in the corpus, 464 systems that engage with the COLREGs, none fully compliant with the 12 key operational rules, 29 recurrent errors (its Table 15).

### 10. Helgesen et al. 2022
- **Title:** Heterogeneous multi-sensor tracking for an autonomous surface vehicle in a littoral environment
- **Authors:** Helgesen, Ø.K.; Vasstein, K.; Brekke, E.F.; Stahl, A.
- **Venue and year:** Ocean Eng. 252, 111168; 2022
- **Link:** https://doi.org/10.1016/j.oceaneng.2022.111168
- **Purpose:** Sections 1.1 and 1.2.3: detection and tracking performance depends strongly on the environment.
- **Full text held:** yes (`[10] Heterogeneous multi-sensor tracking for an autonomous surface vehicle in a littoral environment.pdf`)
- **Claim checked against the full text:** yes. Two environments (open harbor area, urban channel) show distinct, environment-specific detection and tracking issues (abstract and conclusion).

### 11. Lin et al. 2025
- **Title:** Distributional reinforcement learning based integrated decision making and control for autonomous surface vehicles
- **Authors:** Lin, X.; Szenher, P.; Huang, Y.; Englot, B.
- **Venue and year:** IEEE Robot. Autom. Lett. 10, 1194–1201; 2025
- **Link:** https://doi.org/10.1109/LRA.2024.3518839
- **Purpose:** Section 1.1: perception and control can be integrated (with [12]). Section 1.2.3: policy trained on noise-perturbed object states and transferred to a simulator that segments LiDAR point clouds; also one of the learner comparisons ([11], [51], [60], [62]).
- **Full text held:** yes (`[11] Distributional reinforcement learning based integrated decision making and control for autonomous surface vehicles.pdf`)
- **Claim checked against the full text:** yes (2026-12-30). Training receives object states directly, with Gaussian noise on position and velocity and von Mises noise on radius (its Eqs. (13)–(15)); evaluation in Gazebo (VRX) segments LiDAR point clouds.

### 12. Wu et al. 2025
- **Title:** Risk-aware deep reinforcement learning for mapless navigation of unmanned surface vehicles in uncertain and congested environments
- **Authors:** Wu, X.; Wei, C.; Guan, D.; Ji, Z.
- **Venue and year:** Ocean Eng. 322, 120446; 2025
- **Link:** https://doi.org/10.1016/j.oceaneng.2025.120446
- **Purpose:** Section 1.1: perception and control can be integrated (with [11]). Section 1.2.3: mapless navigation from real-time LiDAR.
- **Full text held:** no
- **Claim checked against the full text:** no

### 13. Tran et al. 2026 (Paper 2)
- **Title:** Deep reinforcement learning control for path following and static obstacle avoidance for autonomous surface vessels
- **Authors:** Tran, N.H.; Nguyen, H.D.; King, P.; Tran, M.
- **Venue and year:** Drones 10, 680; 2026
- **Link:** https://doi.org/10.3390/drones10090680
- **Purpose:** Section 1.1: the basin of the previous static-obstacle study; this paper is the next step (restricted water without traffic there, with traffic here). Section 1.2.3: LiDAR-based static-obstacle avoidance tested in a basin. Section 1.3: SAC as the learner of the earlier studies (with [65]). Section 2.1.2: the Bluefin ASV; mass 64.55 kg and the added masses (Table 1). Section 2.1.1: the same effective horizon, about 10 s. Section 2.1.3: the 10 × 25 m basin. Section 2.3.1: feasibility pooling as stated there; that study's safe width was the breadth alone. Section 2.3.2: the cross-track sign convention, reversed here. Section 3.1: SAC 92.4 % against PPO 90.5 % on 500 episodes; three seeds per learner, as in that study. Section 3.4.1: layouts L1–L3 are that study's basin layouts. Section 4.1: SAC succeeded more often than PPO (with [65]). Section 5.1: the vessel, its 2D LiDAR and the basin; the 19 field logs replayed in shadow mode. Section 5.2: simulation and field compared in that study's manner.
- **Full text held:** yes (`[13] Deep reinforcement learning control for path following and static obstacle avoidance for autonomous surface vessels.pdf`; copied 2026-12-30)
- **Claim checked against the full text:** partly (2026-12-27, the sentences changed since block W, and the L1–L3 layouts). Effective horizon: γ = 0.99 at the 10 Hz control period (its Table 2 and Section 3.1), 1/(1 − γ) = 100 steps = 10 s, against 0.951 at 0.5 s here, about 10.2 s. Three seeds for SAC and for PPO (its Section 3.3, Tables 4 and 5). Safe width: "Safety-adjusted vessel width" 0.50 (its Table 2) equals the breadth, 0.50 m (its Table 6). Layouts: three fixed three-obstacle layouts in the field trials (its Figure 7). Also checked on 2026-12-30: mass 64.55 kg and added masses 3.66 and 62.74 kg, which give m11 = 68.21 and m22 = 127.29 kg here; the cross-track sign (its Eq. 14, positive to port); SAC 92.4 % against PPO 90.5 %; simulated and field trajectories overlaid (its Figure 8). The count of 19 field logs is the project's own record, not a statement of the source.

### 14. IHO S-44 Ed. 6.2.0 (2024)
- **Title:** IHO Standards for Hydrographic Surveys, S-44, Edition 6.2.0
- **Authors:** International Hydrographic Organization
- **Venue and year:** IHO, Monaco; 2024 (dated October 2024; adoption announced in IHO Circular Letter 21/2025)
- **Link:** none found (no DOI); IHO standards page https://iho.int/en/standards-and-specifications
- **Purpose:** Section 1.1: harbors, berthing areas, and critical areas of fairways and shipping channels are among the areas surveyed to the standard's two most demanding orders, the Exclusive Order and the Special Order.
- **Full text held:** yes, Edition 6.0.0 (`[14] IHO Standards for Hydrographic Surveys, S-44, Edition 6.0.0.pdf`); Edition 6.2.0 not held
- **Claim checked against the full text:** yes for Ed. 6.0.0 (block X wording; sections 1.5–1.6; findings, item 2); Edition 6.2.0 (October 2024) read on 2026-12-24, Sections 1.5 and 1.6 name the same areas; it is the edition now cited.

### 15. Schmidt 2020
- **Title:** Hydrographic survey with autonomous surface vehicles
- **Authors:** Schmidt, V.
- **Venue and year:** Int. Hydrogr. Rev., November 2020, 189–201
- **Link:** none found (no DOI in Crossref); International Hydrographic Review https://ihr.iho.int/
- **Purpose:** Section 1.1: hydrographic offices increasingly use uncrewed surface vessels for systematic seafloor survey, in settings ranging to harbor areas where other vessels are sure to be met. Section 6.2: an uncrewed survey vessel can follow the spirit of the rules rather than the letter written for human operators, which supports "COLREGs-aware".
- **Full text held:** yes (`[15] Hydrographic survey with autonomous surface vehicles.pdf`)
- **Claim checked against the full text:** yes. Hydrographic offices turning to ASVs for systematic seafloor surveys; environments range from harbor areas where other vessels are sure to be encountered; "follow the spirit of COLREGS" and no ASV can comply with the rules as envisioned for human operators. Pages 189–201 confirmed from the PDF.

### 16. Specht and Śliwińska 2024
- **Title:** Hydrographic inspection using a USV of a harbour bottom deepened by the periodic actuation of SAR vessel propellers
- **Authors:** Specht, C.; Śliwińska, D.
- **Venue and year:** Remote Sens. 16, 2522; 2024
- **Link:** https://doi.org/10.3390/rs16142522
- **Purpose:** Section 1.1: a USV surveyed a marina harbor basin at the harbor master's request.
- **Full text held:** yes (`[16] Hydrographic inspection using a USV of a harbour bottom deepened by the periodic actuation of SAR vessel propellers.pdf`)
- **Claim checked against the full text:** yes. Control survey at the request of the Harbour Master's Office, in the National Sailing Centre yacht marina, Gdańsk.

### 17. Huang et al. 2020
- **Title:** Ship collision avoidance methods: State-of-the-art
- **Authors:** Huang, Y.; Chen, L.; Chen, P.; Negenborn, R.R.; van Gelder, P.H.A.J.M.
- **Venue and year:** Saf. Sci. 121, 451–473; 2020
- **Link:** https://doi.org/10.1016/j.ssci.2019.09.018 (found)
- **Purpose:** Section 1.2.1: survey coverage (with [18]–[21]); short-horizon methods can stall in local minima near close boundaries (with [19]).
- **Full text held:** yes (`[17] Ship collision avoidance methods - State-of-the-art.pdf`)
- **Claim checked against the full text:** partly (2026-12-30). Local minima supported for the dynamic window approach and nonlinear MPC; not tied to a short horizon or close boundaries (findings, item 15).

### 18. Burmeister and Constapel 2021
- **Title:** Autonomous collision avoidance at sea: A survey
- **Authors:** Burmeister, H.-C.; Constapel, M.
- **Venue and year:** Front. Robot. AI 8, 739013; 2021
- **Link:** https://doi.org/10.3389/frobt.2021.739013
- **Purpose:** Section 1.2.1: survey coverage; incomplete rule coverage and narrow channels remain open issues. Section 1.2.2: of 48 approaches reviewed, only four addressed the narrow-channel rule, two of them only in part.
- **Full text held:** yes (`[18] Autonomous collision avoidance at sea - A survey.pdf`)
- **Claim checked against the full text:** yes (block X wording). The 48 approaches, the lacking Part B coverage, the seldom-addressed narrow channels and the count of four, two in part (Table 1, Rule 9 column) are supported (findings, item 1).

### 19. Öztürk, Akdağ and Ayabakan 2022
- **Title:** A review of path planning algorithms in maritime autonomous surface ships: Navigation safety perspective
- **Authors:** Öztürk, Ü.; Akdağ, M.; Ayabakan, T.
- **Venue and year:** Ocean Eng. 251, 111010; 2022
- **Link:** https://doi.org/10.1016/j.oceaneng.2022.111010 (found)
- **Purpose:** Section 1.2.1: survey coverage; short-horizon methods can stall in local minima near close boundaries (with [17]).
- **Full text held:** yes (`[19] Review of path planning algorithms in maritime autonomous surface ships - Navigation safety perspective.pdf`; the leading "A" is dropped)
- **Claim checked against the full text:** partly (2026-12-30). Survey coverage supported; local minima only for artificial potential fields, not tied to a short horizon (findings, item 15).

### 20. Qiao et al. 2023
- **Title:** Survey of deep learning for autonomous surface vehicles in marine environments
- **Authors:** Qiao, Y.; Yin, J.; Wang, W.; Duarte, F.; Yang, J.; Ratti, C.
- **Venue and year:** IEEE Trans. Intell. Transp. Syst. 24, 3678–3701; 2023
- **Link:** https://doi.org/10.1109/TITS.2023.3235911
- **Purpose:** Section 1.2.1: survey coverage of learning-based navigation (with [17]–[19], [21]).
- **Full text held:** yes (`[20] Survey of deep learning for autonomous surface vehicles in marine environments.pdf`; copied 2026-12-30)
- **Claim checked against the full text:** yes (2026-12-30). A survey of deep learning for ASVs that covers DRL-based path planning and collision avoidance.

### 21. Wu et al. 2025 (LLM survey)
- **Title:** Towards LLM enhanced decision: A survey on reinforcement learning based ship collision avoidance
- **Authors:** Wu, Y.; Liu, J.; Li, X.; Xiao, J.; Zhang, T.; Xu, H.; Zhang, L.
- **Venue and year:** J. Mar. Sci. Eng. 13, 2275; 2025
- **Link:** https://doi.org/10.3390/jmse13122275
- **Purpose:** Section 1.2.1: survey coverage of RL-based collision avoidance (with [17]–[20]).
- **Full text held:** yes (`[21] Towards LLM enhanced decision - A survey on reinforcement learning based ship collision avoidance.pdf`; MDPI, downloaded 2026-12-16)
- **Claim checked against the full text:** yes. A survey of reinforcement-learning-based ship collision avoidance (title and abstract; cited for coverage only).

### 22. Kuwata et al. 2014
- **Title:** Safe maritime autonomous navigation with COLREGS, using velocity obstacles
- **Authors:** Kuwata, Y.; Wolf, M.T.; Zarzhitsky, D.; Huntsberger, T.L.
- **Venue and year:** IEEE J. Ocean. Eng. 39, 110–119; 2014
- **Link:** https://doi.org/10.1109/JOE.2013.2254214
- **Purpose:** Section 1.2.1: velocity obstacles with COLREGs constraints. Section 3.4.2: the reactive target of the decoupled test episodes avoids the own ship by this COLREGs-aware VO rule, applied from its own side. Section 4.3: same rule restated for the reactive target.
- **Full text held:** no (the folder holds the IROS 2011 precursor, `[22] (conference version) Safe maritime navigation with COLREGS using velocity obstacles.pdf`)
- **Claim checked against the full text:** partly, against the IROS 2011 precursor only: COLREGs constraints expressed in velocity space beside conventional VOs; VO assumes constant velocities. The 2014 article not checked.

### 23. Huang, Chen and van Gelder 2019
- **Title:** Generalized velocity obstacle algorithm for preventing ship collisions at sea
- **Authors:** Huang, Y.; Chen, L.; van Gelder, P.H.A.J.M.
- **Venue and year:** Ocean Eng. 173, 142–156; 2019
- **Link:** https://doi.org/10.1016/j.oceaneng.2018.12.053
- **Purpose:** Section 1.2.1: later VO work relaxed the constant-velocity and simplified-dynamics assumptions; guarantees rest on prediction assumptions such as constant target velocity and two-ship encounters (the two uses pull in opposite directions; findings, item 6).
- **Full text held:** accepted manuscript (`[23] (accepted manuscript) Generalized velocity obstacle algorithm for preventing ship collisions at sea.pdf`)
- **Claim checked against the full text:** yes (2026-12-30). The source relaxes constant target velocity, two-ship encounters and simplified dynamics (findings, item 6).

### 24. Fox, Burgard and Thrun 1997
- **Title:** The dynamic window approach to collision avoidance
- **Authors:** Fox, D.; Burgard, W.; Thrun, S.
- **Venue and year:** IEEE Robot. Autom. Mag. 4, 23–33; 1997
- **Link:** https://doi.org/10.1109/100.580977 (found)
- **Purpose:** Section 1.2.1: DWA scores the commands reachable within short-term acceleration limits. Sections 1.3 and 3.3: the dynamic-window layer of the LOS-DWA comparator.
- **Full text held:** no
- **Claim checked against the full text:** no

### 25. Guan and Wang 2023
- **Title:** Autonomous collision avoidance of unmanned surface vehicles based on improved A-star and dynamic window approach algorithms
- **Authors:** Guan, W.; Wang, K.
- **Venue and year:** IEEE Intell. Transp. Syst. Mag. 15, 36–50; 2023
- **Link:** https://doi.org/10.1109/MITS.2022.3229109
- **Purpose:** Section 1.2.1: maritime DWA variant with COLREGs filtering and a global planner (with [26]); deep Q-learning used to set the weights of a COLREGs-filtered DWA, an example of per-vessel tuning.
- **Full text held:** no
- **Claim checked against the full text:** no

### 26. Xu et al. 2024
- **Title:** Hybrid path planning method for USV using bidirectional A∗ and improved DWA considering the manoeuvrability and COLREGs
- **Authors:** Xu, D.; Yang, J.; Zhou, X.; Xu, H.
- **Venue and year:** Ocean Eng. 298, 117210; 2024
- **Link:** https://doi.org/10.1016/j.oceaneng.2024.117210
- **Purpose:** Section 1.2.1: maritime DWA variant with COLREGs-dependent costs and a global planner (with [25]).
- **Full text held:** no
- **Claim checked against the full text:** no

### 27. Johansen, Perez and Cristofaro 2016
- **Title:** Ship collision avoidance and COLREGS compliance using simulation-based control behavior selection with predictive hazard assessment
- **Authors:** Johansen, T.A.; Perez, T.; Cristofaro, A.
- **Venue and year:** IEEE Trans. Intell. Transp. Syst. 17, 3407–3422; 2016
- **Link:** https://doi.org/10.1109/TITS.2016.2551780
- **Purpose:** Section 1.2.1: MPC in scenario-based behavior selection.
- **Full text held:** no
- **Claim checked against the full text:** no

### 28. Eriksen et al. 2019
- **Title:** The branching-course model predictive control algorithm for maritime collision avoidance
- **Authors:** Eriksen, B.-O.H.; Breivik, M.; Wilthil, E.F.; Flåten, A.L.; Brekke, E.F.
- **Venue and year:** J. Field Robot. 36, 1222–1249; 2019
- **Link:** https://doi.org/10.1002/rob.21900 (found)
- **Purpose:** Section 1.2.1: branching-course MPC verified at sea. Section 1.2.3: MPC avoidance verified at sea (with [57]).
- **Full text held:** no
- **Claim checked against the full text:** no

### 29. Han et al. 2024
- **Title:** COLREGs-adaptive trajectory planning and decision-making in maritime autonomous surface ships
- **Authors:** Han, Z.; Wu, D.; Zhang, J.; Huang, T.; Han, Q.-L.; Zhang, M.
- **Venue and year:** Ocean Eng. 312, 119308; 2024
- **Link:** https://doi.org/10.1016/j.oceaneng.2024.119308
- **Purpose:** Section 1.2.1: MPC with navigation corridors and virtual obstacles.
- **Full text held:** no
- **Claim checked against the full text:** no

### 30. Sonntag et al. 2025
- **Title:** A COLREGs compliance reinforcement learning approach for USV manoeuvring in track-following and collision avoidance problems
- **Authors:** Sonntag, V.; Perrusquía, A.; Tsourdos, A.; Guo, W.
- **Venue and year:** Ocean Eng. 316, 119907; 2025
- **Link:** https://doi.org/10.1016/j.oceaneng.2024.119907
- **Purpose:** Section 1.2.1: hand-coded maneuver logic can embed designer bias that itself violates the rules. Section 1.2.2: RL track following with avoidance of static and moving obstacles.
- **Full text held:** no
- **Claim checked against the full text:** no

### 31. Gonzalez-Garcia et al. 2022
- **Title:** Path-following and LiDAR-based obstacle avoidance via NMPC for an autonomous surface vehicle
- **Authors:** Gonzalez-Garcia, A.; Collado-Gonzalez, I.; Cuan-Urquizo, R.; Sotelo, C.; Sotelo, D.; Castañeda, H.
- **Venue and year:** Ocean Eng. 266, 112900; 2022
- **Link:** https://doi.org/10.1016/j.oceaneng.2022.112900
- **Purpose:** Section 1.2.1: classical guarantees rest on an accurate model and explicitly extracted obstacle geometry.
- **Full text held:** yes (`[31] Path-following and LiDAR-based obstacle avoidance via NMPC for an autonomous surface vehicle.pdf`)
- **Claim checked against the full text:** yes for the obstacle geometry (2026-12-30): LiDAR cells are clustered into objects with a center and radius, used as circular constraints. The method predicts with a nonlinear vessel model; that an accurate model is a condition is the paper's reading, and the source reports success despite model uncertainty.

### 32. Krasowski and Althoff 2024
- **Title:** Provable traffic rule compliance in safe reinforcement learning on the open sea
- **Authors:** Krasowski, H.; Althoff, M.
- **Venue and year:** IEEE Trans. Intell. Veh. 9, 7617–7634; 2024
- **Link:** https://doi.org/10.1109/TIV.2024.3400597
- **Purpose:** Section 1.2.1: formal enforcement; an RL agent restricted to actions verified against temporal-logic traffic rules.
- **Full text held:** accepted version (`[32] (accepted version) Provable traffic rule compliance in safe reinforcement learning on the open sea.pdf`)
- **Claim checked against the full text:** yes (2026-12-30). Traffic rules formalized in temporal logic; the agent is restricted to verified actions.

### 33. Vain et al. 2025
- **Title:** Constraint programming-based verification of COLREG safety
- **Authors:** Vain, J.; Tsiopoulos, L.; Waldén, M.; Benterki, A.S.
- **Venue and year:** IEEE J. Ocean. Eng. 50, 2797–2821; 2025
- **Link:** https://doi.org/10.1109/JOE.2025.3592285
- **Purpose:** Section 1.2.1: constraint programming has verified the COLREG safety of decision logic.
- **Full text held:** yes (`[33] Constraint programming-based verification of COLREG safety.pdf`)
- **Claim checked against the full text:** yes, not supported as written (2026-12-30) (findings, item 11).

### 34. Thyri and Breivik 2022 (IFAC)
- **Title:** Partly COLREGs-compliant collision avoidance for ASVs using encounter-specific velocity obstacles
- **Authors:** Thyri, E.H.; Breivik, M.
- **Venue and year:** IFAC-PapersOnLine 55, 37–43; 2022
- **Link:** https://doi.org/10.1016/j.ifacol.2022.10.406
- **Purpose:** Section 1.2.1: encounter-specific VO method designed for confined waters, one of the two classical references. Section 1.3: the VO comparator. Section 2.2.2: other methods likewise set the distance to the target by the room available (with [2]). Section 3.3: the comparator is this study's interpretation of the method, not its implementation.
- **Full text held:** yes (`[34] Partly COLREGs-compliant collision avoidance for ASVs using encounter-specific velocity obstacles.pdf`)
- **Claim checked against the full text:** yes. A VO for reactive collision-free maneuvering in restricted areas with unstructured traffic, enforcing part of the COLREGs (the source's "partly COLREGs-compliant"), built on an extended domain around the dynamic obstacle. Section 2.2.2 (draft Z32): its domain radius r_B is a function of the free distance r_free, the space available to maneuver on the passing side, because an acceptable DCPA depends on that space.

### 35. Woo, Yu and Kim 2019
- **Title:** Deep reinforcement learning-based controller for path following of an unmanned surface vehicle
- **Authors:** Woo, J.; Yu, C.; Kim, N.
- **Venue and year:** Ocean Eng. 183, 155–166; 2019
- **Link:** https://doi.org/10.1016/j.oceaneng.2019.04.099
- **Purpose:** Section 1.2.2: DRL applied to ASV path following (with [36], [37]).
- **Full text held:** no
- **Claim checked against the full text:** no

### 36. Zhao et al. 2021
- **Title:** Path following optimization for an underactuated USV using smoothly-convergent deep reinforcement learning
- **Authors:** Zhao, Y.; Qi, X.; Ma, Y.; Li, Z.; Malekian, R.; Sotelo, M.A.
- **Venue and year:** IEEE Trans. Intell. Transp. Syst. 22, 6208–6220; 2021
- **Link:** https://doi.org/10.1109/TITS.2020.2989352 (found)
- **Purpose:** Section 1.2.2: DRL applied to ASV path following (with [35], [37]).
- **Full text held:** no
- **Claim checked against the full text:** no

### 37. Deraj et al. 2023
- **Title:** Deep reinforcement learning based controller for ship navigation
- **Authors:** Deraj, R.; Kumar, R.S.; Alam, M.S.; Somayajula, A.
- **Venue and year:** Ocean Eng. 273, 113937; 2023
- **Link:** https://doi.org/10.1016/j.oceaneng.2023.113937 (found)
- **Purpose:** Section 1.2.2: DRL applied to ship path following (with [35], [36]).
- **Full text held:** no
- **Claim checked against the full text:** no

### 38. Meyer et al. 2020 (Taming)
- **Title:** Taming an autonomous surface vehicle for path following and collision avoidance using deep reinforcement learning
- **Authors:** Meyer, E.; Robinson, H.; Rasheed, A.; San, O.
- **Venue and year:** IEEE Access 8, 41466–41481; 2020
- **Link:** https://doi.org/10.1109/ACCESS.2020.2976586
- **Purpose:** Section 1.2.2: path following combined with avoidance of nonmoving obstacles, PPO, range-based observations. Section 2.3.1: the feasibility pooling of the range-sensor sectors, as stated in [13], with four changes.
- **Full text held:** yes (`[38] Taming an autonomous surface vehicle for path following and collision avoidance using deep reinforcement learning.pdf`)
- **Claim checked against the full text:** yes. PPO; scope limited to non-moving circular obstacles; rangefinder sectors summarized by feasibility pooling (Algorithm 3).

### 39. Meyer et al. 2020 (COLREG)
- **Title:** COLREG-compliant collision avoidance for unmanned surface vehicle using deep reinforcement learning
- **Authors:** Meyer, E.; Heiberg, A.; Rasheed, A.; San, O.
- **Venue and year:** IEEE Access 8, 165344–165364; 2020
- **Link:** https://doi.org/10.1109/ACCESS.2020.3022600
- **Purpose:** Section 1.2.2: the path-following and avoidance problem extended to COLREGs-oriented encounters.
- **Full text held:** yes (`[39] COLREG-compliant collision avoidance for unmanned surface vehicle using deep reinforcement learning.pdf`)
- **Claim checked against the full text:** yes. PPO agent for path following with collision avoidance among other vessels in a COLREGs-oriented manner, evaluated on Trondheim Fjord terrain and AIS data.

### 40. Zhao and Roh 2019
- **Title:** COLREGs-compliant multiship collision avoidance based on deep reinforcement learning
- **Authors:** Zhao, L.; Roh, M.-I.
- **Venue and year:** Ocean Eng. 191, 106436; 2019
- **Link:** https://doi.org/10.1016/j.oceaneng.2019.106436
- **Purpose:** Section 1.2.2: multiship avoidance with DRL.
- **Full text held:** no
- **Claim checked against the full text:** no

### 41. Sawada, Sato and Majima 2021
- **Title:** Automatic ship collision avoidance using deep reinforcement learning with LSTM in continuous action spaces
- **Authors:** Sawada, R.; Sato, K.; Majima, T.
- **Venue and year:** J. Mar. Sci. Technol. 26, 509–524; 2021
- **Link:** https://doi.org/10.1007/s00773-020-00755-0
- **Purpose:** Section 1.2.2: recurrent policies evaluated on the Imazu scenarios.
- **Full text held:** yes (`[41] Automatic ship collision avoidance using deep reinforcement learning with LSTM in continuous action spaces.pdf`)
- **Claim checked against the full text:** yes (2026-12-30). LSTM policy trained on the Imazu problem.

### 42. Chun et al. 2024
- **Title:** Method for collision avoidance based on deep reinforcement learning with path-speed control for an autonomous ship
- **Authors:** Chun, D.-H.; Roh, M.-I.; Lee, H.-W.; Yu, D.
- **Venue and year:** Int. J. Nav. Archit. Ocean Eng. 16, 100579; 2024
- **Link:** https://doi.org/10.1016/j.ijnaoe.2023.100579
- **Purpose:** Section 1.2.2: joint path and speed control.
- **Full text held:** yes (`[42] Method for collision avoidance based on deep reinforcement learning with path-speed control for an autonomous ship.pdf`; copied 2026-12-30)
- **Claim checked against the full text:** yes (2026-12-30). The method controls path and speed together, through rudder angle and propeller speed.

### 43. Heiberg et al. 2022
- **Title:** Risk-based implementation of COLREGs for autonomous surface vehicles using deep reinforcement learning
- **Authors:** Heiberg, A.; Larsen, T.N.; Meyer, E.; Rasheed, A.; San, O.; Varagnolo, D.
- **Venue and year:** Neural Netw. 152, 17–33; 2022
- **Link:** https://doi.org/10.1016/j.neunet.2022.04.008
- **Purpose:** Section 1.2.2: a risk-based COLREGs reward.
- **Full text held:** no
- **Claim checked against the full text:** no

### 44. Waltz and Okhrin 2023
- **Title:** Spatial–temporal recurrent reinforcement learning for autonomous ships
- **Authors:** Waltz, M.; Okhrin, O.
- **Venue and year:** Neural Netw. 165, 634–653; 2023
- **Link:** https://doi.org/10.1016/j.neunet.2023.06.015
- **Purpose:** Section 1.2.2: recurrent learning under partial observability. Section 2.2.2: the encounter class bands (Table 2), with the crossing sides merged, the head-on band widened and a being-overtaken class added; the CRI (Eqs. 12a–12b); the head-on band widened from ±5° and 175–185°, and the two crossing sides one class with the side kept for the turn sense. Section 2.2.4 (Table 2): the crossing bands, trimmed at the widened head-on band.
- **Full text held:** yes (`[44] Spatial-temporal recurrent reinforcement learning for autonomous ships.pdf`)
- **Claim checked against the full text:** yes for the bands and for partial observability (source Table 1; findings, item 5); partly for the CRI: the structure matches (maximum of a CPA term and a Euclidean-distance term, DCPA measured to an asymmetric ship domain, a bow-crossing factor), but the paper's Eqs. 12a–12b were not compared term by term, because the equations are not in the extracted text.

### 45. Zheng et al. 2023
- **Title:** A partially observable multi-ship collision avoidance decision-making model based on deep reinforcement learning
- **Authors:** Zheng, K.; Zhang, X.; Wang, C.; Zhang, M.; Cui, H.
- **Venue and year:** Ocean Coast. Manag. 242, 106689; 2023
- **Link:** https://doi.org/10.1016/j.ocecoaman.2023.106689 (found)
- **Purpose:** Section 1.2.2: recurrent learning under partial observability (with [44]).
- **Full text held:** yes (`[45] A partially observable multi-ship collision avoidance decision-making model based on deep reinforcement learning.pdf`)
- **Claim checked against the full text:** yes, "recurrent" not supported (2026-12-30) (findings, item 12).

### 46. Lou et al. 2024
- **Title:** A balanced collision avoidance algorithm for USVs in complex environment: A deep reinforcement learning approach
- **Authors:** Lou, M.; Yang, X.; Hu, J.; Zhu, Z.; Shen, H.; Xiang, Z.; Zhang, B.
- **Venue and year:** IEEE Trans. Intell. Transp. Syst. 25, 21404–21415; 2024
- **Link:** https://doi.org/10.1109/TITS.2024.3478319 (found)
- **Purpose:** Section 1.2.2: a two-level incentive reward.
- **Full text held:** no
- **Claim checked against the full text:** no

### 47. Yang et al. 2024
- **Title:** A human-like collision avoidance method for USVs based on deep reinforcement learning and velocity obstacle
- **Authors:** Yang, X.; Lou, M.; Hu, J.; Ye, H.; Zhu, Z.; Shen, H.; Xiang, Z.; Zhang, B.
- **Venue and year:** Expert Syst. Appl. 254, 124388; 2024
- **Link:** https://doi.org/10.1016/j.eswa.2024.124388
- **Purpose:** Section 1.2.2: DRL combined with velocity obstacles.
- **Full text held:** no
- **Claim checked against the full text:** no

### 48. Wang et al. 2024
- **Title:** COLERGs-constrained safe reinforcement learning for realising MASS's risk-informed collision avoidance decision making (the misspelling is in the published title)
- **Authors:** Wang, C.; Zhang, X.; Gao, H.; Bashir, M.; Li, H.; Yang, Z.
- **Venue and year:** Knowl.-Based Syst. 300, 112205; 2024
- **Link:** https://doi.org/10.1016/j.knosys.2024.112205
- **Purpose:** Section 1.2.2: a hierarchical safe agent with a risk critic.
- **Full text held:** accepted manuscript (`[48] (accepted) COLERGs-constrained safe reinforcement learning for realising MASS's risk-informed collision avoidance decision making.pdf`)
- **Claim checked against the full text:** yes (2026-12-30). Safe hierarchical reinforcement learning with a risk critic.

### 49. Teitgen et al. 2023
- **Title:** Dynamic trajectory planning for ships in dense environment using collision grid with deep reinforcement learning
- **Authors:** Teitgen, R.; Monsuez, B.; Kukla, R.; Pasquier, R.; Foinet, G.
- **Venue and year:** Ocean Eng. 281, 114807; 2023
- **Link:** https://doi.org/10.1016/j.oceaneng.2023.114807
- **Purpose:** Section 1.2.2: collision-grid representations for dense traffic.
- **Full text held:** yes (`[49] Dynamic trajectory planning for ships in dense environment using collision grid with deep reinforcement learning.pdf`; copied 2026-12-30)
- **Claim checked against the full text:** yes (2026-12-30). A collision grid built from the agent's observations represents areas of high traffic (its Section 3).

### 50. Krautwig et al. 2025
- **Title:** Navigating the trade-offs: A quantitative analysis of reinforcement learning reward functions for autonomous maritime collision avoidance
- **Authors:** Krautwig, B.; Wans, D.; Li, L.; Temmen, T.; Koch, L.; Eisenbarth, M.; Andert, J.
- **Venue and year:** J. Mar. Sci. Eng. 13, 2233; 2025
- **Link:** https://doi.org/10.3390/jmse13122233
- **Purpose:** Section 1.2.2: reward parameterization alone shifts the safety–efficiency trade-off.
- **Full text held:** yes (`[50] Navigating the trade-offs - A quantitative analysis of RL reward functions for autonomous maritime collision avoidance.pdf`; "RL" shortens the title to stay within the Windows path limit)
- **Claim checked against the full text:** yes (2026-12-30). Agents trained with different reward parameters trade speed against obstacle distance.

### 51. Hart, Waltz and Okhrin 2024
- **Title:** Two-step dynamic obstacle avoidance
- **Authors:** Hart, F.; Waltz, M.; Okhrin, O.
- **Venue and year:** Knowl.-Based Syst. 302, 112402; 2024
- **Link:** https://doi.org/10.1016/j.knosys.2024.112402
- **Purpose:** Section 1.2.2: a supervised risk estimate supplied to the agent roughly halved collisions across learning algorithms. Section 1.2.3: one of the learner comparisons that are sensitive to hyperparameters, implementation and seeds.
- **Full text held:** no
- **Claim checked against the full text:** no

### 52. Zhang, Pan and Reppa 2022
- **Title:** Model-reference reinforcement learning for collision-free tracking control of autonomous surface vehicles
- **Authors:** Zhang, Q.; Pan, W.; Reppa, V.
- **Venue and year:** IEEE Trans. Intell. Transp. Syst. 23, 8770–8781; 2022
- **Link:** https://doi.org/10.1109/TITS.2021.3086033 (found)
- **Purpose:** Section 1.2.2: model-reference designs learn only a correction to a conventional controller.
- **Full text held:** no
- **Claim checked against the full text:** no

### 53. Hansen et al. 2022
- **Title:** Autonomous navigation in confined waters—A COLREGs Rule 9 compliant framework
- **Authors:** Hansen, P.N.; Enevoldsen, T.T.; Papageorgiou, D.; Blanke, M.
- **Venue and year:** IFAC-PapersOnLine 55, 222–228; 2022
- **Link:** https://doi.org/10.1016/j.ifacol.2022.10.435
- **Purpose:** Section 1.2.2: whether the narrow-channel rule applies was assessed from vessel maneuverability.
- **Full text held:** yes (`[53] Autonomous navigation in confined waters - A COLREGs Rule 9 compliant framework.pdf`)
- **Claim checked against the full text:** yes. A framework that assesses the target vessel's maneuverability to interpret and apply Rule 9, demonstrated on a harbor ferry crossing in Aalborg. The paper also quotes Rule 9(a), 9(b) and 9(d).

### 54. Kim et al. 2024
- **Title:** Field experiment of autonomous ship navigation in canal and surrounding nearshore environments
- **Authors:** Kim, J.; Lee, C.; Chung, D.; Cho, Y.; Kim, J.; Jang, W.; Park, S.
- **Venue and year:** J. Field Robot. 41, 470–489; 2024 (online 2023)
- **Link:** https://doi.org/10.1002/rob.22262 (found)
- **Purpose:** Section 1.2.2: autonomous navigation demonstrated in a canal.
- **Full text held:** no
- **Claim checked against the full text:** no

### 55. Hao et al. 2024
- **Title:** USV collision avoidance decision-making based on the improved PPO algorithm in restricted waters
- **Authors:** Hao, S.; Guan, W.; Cui, Z.; Lu, J.
- **Venue and year:** J. Mar. Sci. Eng. 12, 1428; 2024
- **Link:** https://doi.org/10.3390/jmse12081428
- **Purpose:** Section 1.2.2: learning methods for restricted operating areas with ship domains.
- **Full text held:** yes (`[55] USV collision avoidance decision-making based on the improved PPO algorithm in restricted waters.pdf`)
- **Claim checked against the full text:** yes (2026-12-30). PPO in restricted waters with a ship-domain model and an action-area model (its Section 2).

### 56. Han et al. 2020
- **Title:** Autonomous collision detection and avoidance for ARAGON USV: Development and field tests
- **Authors:** Han, J.; Cho, Y.; Kim, J.; Kim, J.; Son, N.-S.; Kim, S.Y.
- **Venue and year:** J. Field Robot. 37, 987–1002; 2020
- **Link:** https://doi.org/10.1002/rob.21935
- **Purpose:** Section 1.2.3: fused radar, LiDAR and camera tracks drove COLREGs-based maneuvers in field tests.
- **Full text held:** yes (`[56] Autonomous collision detection and avoidance for ARAGON USV - Development and field tests.pdf`)
- **Claim checked against the full text:** yes. Radar, lidar and cameras; central-level fusion tracker; maneuvers in accordance with the COLREGs; field experiments.

### 57. Kufoalor et al. 2020
- **Title:** Autonomous maritime collision avoidance: Field verification of autonomous surface vehicle behavior in challenging scenarios
- **Authors:** Kufoalor, D.K.M.; Johansen, T.A.; Brekke, E.F.; Hepsø, A.; Trnka, K.
- **Venue and year:** J. Field Robot. 37, 387–403; 2020
- **Link:** https://doi.org/10.1002/rob.21919
- **Purpose:** Section 1.2.3: MPC avoidance verified at sea (with [28]).
- **Full text held:** no
- **Claim checked against the full text:** no

### 58. Villa, Aaltonen and Koskinen 2020
- **Title:** Path-following with LiDAR-based obstacle avoidance of an unmanned surface vehicle in harbor conditions
- **Authors:** Villa, J.; Aaltonen, J.; Koskinen, K.T.
- **Venue and year:** IEEE/ASME Trans. Mechatron. 25, 1812–1820; 2020
- **Link:** https://doi.org/10.1109/TMECH.2020.2997970
- **Purpose:** Section 1.2.3: LiDAR-based static-obstacle avoidance field-tested (with [59]).
- **Full text held:** no
- **Claim checked against the full text:** no

### 59. Kim et al. 2022
- **Title:** A numerical and experimental study on the obstacle collision avoidance system using a 2D LiDAR sensor for an autonomous surface vehicle
- **Authors:** Kim, J.-S.; Lee, D.-H.; Kim, D.-W.; Park, H.; Paik, K.-J.; Kim, S.
- **Venue and year:** Ocean Eng. 257, 111508; 2022
- **Link:** https://doi.org/10.1016/j.oceaneng.2022.111508
- **Purpose:** Section 1.2.3: LiDAR-based static-obstacle avoidance field-tested (with [58]).
- **Full text held:** yes (`[59] Numerical and experimental study on the obstacle collision avoidance system using a 2D LiDAR sensor for an autonomous surface vehicle.pdf`; the leading "A" is dropped to stay within the Windows path limit)
- **Claim checked against the full text:** yes (2026-12-30). Static obstacles and a wall avoided by a real ASV with a 2D LiDAR, in an outdoor walled pool rather than open water (findings, item 16).

### 60. Slawik et al. 2024
- **Title:** Deep reinforcement learning for path-following control of an autonomous surface vehicle using domain randomization
- **Authors:** Slawik, T.; Wehbe, B.; Christensen, L.; Kirchner, F.
- **Venue and year:** IFAC-PapersOnLine 58, 21–26; 2024
- **Link:** https://doi.org/10.1016/j.ifacol.2024.10.027
- **Purpose:** Section 1.2.3: domain randomization improved a path-following policy on a small vessel in a basin; one of the learner comparisons. Section 2.1.2: randomization has improved transfer of learned path following to a small vessel in a basin, which supports randomizing the dynamics every episode.
- **Full text held:** yes (`[60] Deep reinforcement learning for path-following control of an autonomous surface vehicle using domain randomization.pdf`; copied 2026-12-30)
- **Claim checked against the full text:** yes, with one wording point (2026-12-27). The vessel is the "small-scale ASV" Niriis (1.35 m, 10.5 kg) in a 23 m × 19 m test basin, which matches Section 1.2.3; Section 2.1.2 called it "model-scale", which the source does not; corrected in Z33 to "a small vessel in a basin". Domain randomization (Gaussian noise of 5 % and 10 % on the model parameters) reduced the real-hardware tracking error substantially for DDPG and PPO and only slightly for SAC (its Section 5.2 and Conclusion).

### 61. Wang et al. 2025 (JMSE)
- **Title:** Autonomous navigation control and collision avoidance decision-making of an under-actuated ASV based on deep reinforcement learning
- **Authors:** Wang, Y.; Li, Z.; Wang, L.; Wang, X.
- **Venue and year:** J. Mar. Sci. Eng. 13, 2108; 2025
- **Link:** https://doi.org/10.3390/jmse13112108
- **Purpose:** Section 1.2.3: a SAC path-following policy commanding the rudder was tested on a 1:300 model-scale tanker in a pool.
- **Full text held:** yes (`[61] Autonomous navigation control and collision avoidance decision-making of an under-actuated ASV based on deep reinforcement learning.pdf`; downloaded from MDPI 2026-12-11)
- **Claim checked against the full text:** yes (block X wording): SAC path-following policy, rudder only with a fixed propeller setting, on a 1:300 VLCC model in a pool (findings, item 8).

### 62. Larsen et al. 2021
- **Title:** Comparing deep reinforcement learning algorithms' ability to safely navigate challenging waters
- **Authors:** Larsen, T.N.; Teigen, H.Ø.; Laache, T.; Varagnolo, D.; Rasheed, A.
- **Venue and year:** Front. Robot. AI 8, 738113; 2021
- **Link:** https://doi.org/10.3389/frobt.2021.738113
- **Purpose:** Section 1.2.3: one of the learner comparisons that are sensitive to hyperparameters, implementation and seeds.
- **Full text held:** yes (`[62] Comparing deep reinforcement learning algorithms' ability to safely navigate challenging waters.pdf`)
- **Claim checked against the full text:** partly (2026-12-30). A comparison of learners, as cited; it does not study sensitivity to hyperparameters or seeds, only noting that inadequate tuning is possible. [64] covers hyperparameters.

### 63. Agarwal et al. 2021
- **Title:** Deep reinforcement learning at the edge of the statistical precipice
- **Authors:** Agarwal, R.; Schwarzer, M.; Castro, P.S.; Courville, A.; Bellemare, M.G.
- **Venue and year:** Adv. Neural Inf. Process. Syst. 34, 29304–29320; 2021
- **Link:** none found for the proceedings; https://papers.nips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html; arXiv version https://doi.org/10.48550/arXiv.2108.13264 (found)
- **Purpose:** Section 1.2.3: few runs call for explicit treatment of statistical uncertainty (with [64]). Section 3.4.3: three-seed means with the seed range; continuous metrics as interquartile means.
- **Full text held:** yes (`[63] Deep reinforcement learning at the edge of the statistical precipice.pdf`; downloaded from NeurIPS proceedings 2026-12-11)
- **Claim checked against the full text:** yes. A small number of runs with high variability leads to substantial statistical uncertainty; 3–10 runs are prevalent; the interquartile mean is recommended as an aggregate. The source also recommends interval estimates (stratified bootstrap confidence intervals), where the paper reports the seed range.

### 64. Patterson et al. 2024
- **Title:** Empirical design in reinforcement learning
- **Authors:** Patterson, A.; Neumann, S.; White, M.; White, A.
- **Venue and year:** J. Mach. Learn. Res. 25, 1–63; 2024
- **Link:** none found for the journal; https://jmlr.org/papers/v25/23-0183.html; arXiv version https://doi.org/10.48550/arXiv.2304.01315 (found)
- **Purpose:** Sections 1.2.3 and 3.4.3: comparisons based on a few runs require an explicit statement of their uncertainty (with [63]).
- **Full text held:** yes (`[64] Empirical design in reinforcement learning.pdf`; downloaded from JMLR 2026-12-11)
- **Claim checked against the full text:** yes. Confidence and tolerance intervals for the uncertainty of few runs; the IQM as a way to use fewer runs, with caution; 5 runs insufficient for strong claims in almost all cases (findings, item 9).

### 65. Tran et al. 2026 (Paper 1)
- **Title:** Autonomous surface vessels path following and static obstacle collision avoidance using deep reinforcement learning
- **Authors:** Tran, N.H.; Nguyen, H.D.; King, P.; Tran, M.
- **Venue and year:** Proc. 2026 4th Int. Conf. Mechatronics, Control and Robotics (ICMCR), Tokyo, 81–87; 2026
- **Link:** https://doi.org/10.1109/ICMCR69541.2026.11533898
- **Purpose:** Section 1.3: SAC as the learner of the earlier studies (with [13]). Section 3.1: with raw LiDAR beams and rudder-only control, SAC completed 90.0–95.5 % of 1,000 randomized static-obstacle episodes against 49.4–67.4 % for PPO across five reward weightings. Section 4.1: SAC succeeded more often than PPO in the earlier studies.
- **Full text held:** yes (`[65] Autonomous surface vessels path following and static obstacle collision avoidance using deep reinforcement learning.pdf`)
- **Claim checked against the full text:** yes (2026-12-30). Its Table III gives SAC 95.4, 90.0, 95.5, 93.0 and 91.8 % and PPO 56.9, 49.4, 67.4, 50.6 and 65.3 % over 1,000 episodes at five weightings (0.5–0.9); per-beam LiDAR observation; rudder action at constant speed. Pages 81–87 match the entry.

### 66. Tobin et al. 2017
- **Title:** Domain randomization for transferring deep neural networks from simulation to the real world
- **Authors:** Tobin, J.; Fong, R.; Ray, A.; Schneider, J.; Zaremba, W.; Abbeel, P.
- **Venue and year:** Proc. IEEE/RSJ IROS, 23–30; 2017
- **Link:** https://doi.org/10.1109/IROS.2017.8202133 (found)
- **Purpose:** Section 2.1.2: domain randomization as a method, of which the per-episode randomization of the dynamics is a use (since Z3).
- **Full text held:** preprint only (`[66] (preprint) Domain randomization for transferring deep neural networks from simulation to the real world.pdf`; arXiv:1703.06907v1, downloaded 2026-12-16); the IROS version not held
- **Claim checked against the full text:** yes, against the preprint, for the Z3 wording: it introduces domain randomization as randomizing the simulator to expose the model to a wide range of environments at training time, and notes it could apply to any component of the reality gap. Its own experiments randomize rendered images, not dynamics (findings, item 10).

### 67. Hart, Nilsson and Raphael 1968
- **Title:** A formal basis for the heuristic determination of minimum cost paths
- **Authors:** Hart, P.E.; Nilsson, N.J.; Raphael, B.
- **Venue and year:** IEEE Trans. Syst. Sci. Cybern. 4, 100–107; 1968
- **Link:** https://doi.org/10.1109/TSSC.1968.300136 (found)
- **Purpose:** Section 2.1.4: every layout admits a static route found by A* search.
- **Full text held:** no
- **Claim checked against the full text:** no

### 68. Borges and Aldon 2004
- **Title:** Line extraction in 2D range images for mobile robotics
- **Authors:** Borges, G.A.; Aldon, M.-J.
- **Venue and year:** J. Intell. Robot. Syst. 40, 267–297; 2004
- **Link:** https://doi.org/10.1023/B:JINT.0000038945.55712.65 (found)
- **Purpose:** Section 2.3.1: scan returns segmented by adaptive breakpoint detection.
- **Full text held:** no
- **Claim checked against the full text:** no

### 69. Kalman 1960
- **Title:** A new approach to linear filtering and prediction problems
- **Authors:** Kalman, R.E.
- **Venue and year:** J. Basic Eng. 82, 35–45; 1960
- **Link:** https://doi.org/10.1115/1.3662552 (found)
- **Purpose:** Section 2.3.1: tracks filtered by a constant-velocity Kalman filter (with [70]).
- **Full text held:** no
- **Claim checked against the full text:** no

### 70. Bar-Shalom, Li and Kirubarajan 2001
- **Title:** Estimation with Applications to Tracking and Navigation
- **Authors:** Bar-Shalom, Y.; Li, X.R.; Kirubarajan, T.
- **Venue and year:** Wiley, New York; 2001
- **Link:** https://doi.org/10.1002/0471221279 (found; Crossref dates the online edition 2002)
- **Purpose:** Section 2.3.1: constant-velocity Kalman filter with piecewise-constant white acceleration (with [69]).
- **Full text held:** no
- **Claim checked against the full text:** no

### 71. de Boer et al. 2005
- **Title:** A tutorial on the cross-entropy method
- **Authors:** de Boer, P.-T.; Kroese, D.P.; Mannor, S.; Rubinstein, R.Y.
- **Venue and year:** Ann. Oper. Res. 134, 19–67; 2005
- **Link:** https://doi.org/10.1007/s10479-005-5724-z (found)
- **Purpose:** Section 2.3.4: the safety filter's fallback plan found by cross-entropy search (3 rounds × 64 sequences, 8 elites; the settings are the paper's own).
- **Full text held:** no
- **Claim checked against the full text:** no

### 72. Haarnoja et al. 2018 (SAC)
- **Title:** Soft actor–critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor
- **Authors:** Haarnoja, T.; Zhou, A.; Abbeel, P.; Levine, S.
- **Venue and year:** Proc. 35th ICML, PMLR 80, 1861–1870; 2018
- **Link:** none found for the proceedings; https://proceedings.mlr.press/v80/haarnoja18b.html; arXiv version https://doi.org/10.48550/arXiv.1801.01290 (found)
- **Purpose:** Section 3.1: the deployed policy is trained with SAC, an off-policy maximum-entropy actor–critic method; SAC row of the learner-settings table.
- **Full text held:** yes (`[72] Soft actor-critic - Off-policy maximum entropy deep reinforcement learning with a stochastic actor.pdf`; PMLR, downloaded 2026-12-16)
- **Claim checked against the full text:** yes. An off-policy maximum-entropy actor-critic method with a stochastic actor.

### 73. Schulman et al. 2017 (PPO)
- **Title:** Proximal policy optimization algorithms
- **Authors:** Schulman, J.; Wolski, F.; Dhariwal, P.; Radford, A.; Klimov, O.
- **Venue and year:** arXiv:1707.06347; 2017
- **Link:** https://doi.org/10.48550/arXiv.1707.06347 (found; arXiv DOI)
- **Purpose:** Section 3.1: PPO baseline; PPO row of the learner-settings table.
- **Full text held:** yes (`[73] Proximal policy optimization algorithms.pdf`; arXiv, downloaded 2026-12-16)
- **Claim checked against the full text:** yes (cited as the source of the method only).

### 74. Hochreiter and Schmidhuber 1997
- **Title:** Long short-term memory
- **Authors:** Hochreiter, S.; Schmidhuber, J.
- **Venue and year:** Neural Comput. 9, 1735–1780; 1997
- **Link:** https://doi.org/10.1162/neco.1997.9.8.1735 (found)
- **Purpose:** Section 3.1: recurrent PPO with LSTM; recurrent-PPO row of the learner-settings table.
- **Full text held:** no
- **Claim checked against the full text:** no

### 75. Kuznetsov et al. 2020 (TQC)
- **Title:** Controlling overestimation bias with truncated mixture of continuous distributional quantile critics
- **Authors:** Kuznetsov, A.; Shvechikov, P.; Grishin, A.; Vetrov, D.
- **Venue and year:** Proc. 37th ICML, PMLR 119, 5556–5566; 2020
- **Link:** none found for the proceedings; https://proceedings.mlr.press/v119/kuznetsov20a.html; arXiv version https://doi.org/10.48550/arXiv.2005.04269 (found)
- **Purpose:** Section 3.1: TQC baseline; TQC row of the learner-settings table.
- **Full text held:** yes (`[75] Controlling overestimation bias with truncated mixture of continuous distributional quantile critics.pdf`; arXiv:2005.04269v1, not the PMLR version)
- **Claim checked against the full text:** yes (cited as the source of the method only).

### 76. Raffin et al. 2021
- **Title:** Stable-Baselines3: Reliable reinforcement learning implementations
- **Authors:** Raffin, A.; Hill, A.; Gleave, A.; Kanervisto, A.; Ernestus, M.; Dormann, N.
- **Venue and year:** J. Mach. Learn. Res. 22, 1–8; 2021
- **Link:** none found; https://jmlr.org/papers/v22/20-1364.html
- **Purpose:** Section 3.1: all learners from Stable-Baselines3 2.3.2 and sb3-contrib 2.3.0, with the library defaults except Table 6 (the version numbers are the paper's own).
- **Full text held:** yes (`[76] Stable-Baselines3 - Reliable reinforcement learning implementations.pdf`; JMLR, downloaded 2026-12-16)
- **Claim checked against the full text:** yes (cited as the source of the library; the version numbers 2.3.2 and sb3-contrib 2.3.0 are the paper's own).

### 77. Schulman et al. 2016 (GAE)
- **Title:** High-dimensional continuous control using generalized advantage estimation
- **Authors:** Schulman, J.; Moritz, P.; Levine, S.; Jordan, M.I.; Abbeel, P.
- **Venue and year:** Proc. 4th ICLR, San Juan; 2016
- **Link:** none found for the proceedings; arXiv version https://doi.org/10.48550/arXiv.1506.02438 (found)
- **Purpose:** Section 3.1 (learner-settings table, Table 6): generalized advantage estimation with a smoothing factor of 0.95 for PPO.
- **Full text held:** yes (`[77] High-dimensional continuous control using generalized advantage estimation.pdf`; arXiv:1506.02438v6, the ICLR 2016 paper, downloaded 2026-12-16)
- **Claim checked against the full text:** yes. Generalized advantage estimation with its smoothing parameter λ (the paper's 0.95 is its own setting).

### 78. Haarnoja et al. 2018 (SAC applications)
- **Title:** Soft actor–critic algorithms and applications
- **Authors:** Haarnoja, T.; Zhou, A.; Hartikainen, K.; Tucker, G.; Ha, S.; Tan, J.; Kumar, V.; Zhu, H.; Gupta, A.; Abbeel, P.; Levine, S.
- **Venue and year:** arXiv:1812.05905; 2018
- **Link:** https://doi.org/10.48550/arXiv.1812.05905 (found; arXiv DOI)
- **Purpose:** Section 3.1 (learner-settings table, Table 6): automatic entropy temperature with target entropy −2, the negative dimension of the action, as in the library default.
- **Full text held:** yes (`[78] Soft actor-critic algorithms and applications.pdf`; downloaded from arXiv 2026-12-11)
- **Claim checked against the full text:** yes. Hyperparameter table: target entropy −dim(A); the other SAC settings in the paper's table (learning rate 3 × 10⁻⁴, buffer 10⁶, batch 256, target smoothing 0.005) also match it.

### 79. Fossen 2021
- **Title:** Handbook of Marine Craft Hydrodynamics and Motion Control, 2nd ed.
- **Authors:** Fossen, T.I.
- **Venue and year:** Wiley, Chichester; 2021
- **Link:** https://doi.org/10.1002/9781119575016 (found)
- **Purpose:** Section 3.3: both classical comparators follow the path by LOS guidance with a fixed look-ahead (with [80]).
- **Full text held:** first edition (2011) only (`[79] (1st edition, 2011) Handbook of marine craft hydrodynamics and motion control.pdf`)
- **Claim checked against the full text:** yes, against the first edition (2026-12-30): lookahead-based steering, its Section 10.3.2 (findings, item 14).

### 80. Fossen, Breivik and Skjetne 2003
- **Title:** Line-of-sight path following of underactuated marine craft
- **Authors:** Fossen, T.I.; Breivik, M.; Skjetne, R.
- **Venue and year:** IFAC Proc. Vol. 36(21), 211–216; 2003
- **Link:** https://doi.org/10.1016/S1474-6670(17)37809-6 (found)
- **Purpose:** Section 3.3: LOS guidance with a fixed look-ahead distance (with [79]).
- **Full text held:** yes (`[80] Line-of-sight path following of underactuated marine craft.pdf`)
- **Claim checked against the full text:** partly (2026-12-30). LOS guidance supported; the source uses a circle of fixed radius, not a fixed look-ahead (findings, item 13). Pages 211–216 agree with the Crossref record.

### 81. Fiorini and Shiller 1998
- **Title:** Motion planning in dynamic environments using velocity obstacles
- **Authors:** Fiorini, P.; Shiller, Z.
- **Venue and year:** Int. J. Robot. Res. 17, 760–772; 1998
- **Link:** https://doi.org/10.1177/027836499801700706 (found)
- **Purpose:** Section 3.3: in the VO comparator, a candidate that brings the hull within 0.20 m of the constant-velocity target, or too close to a scan point or the boundary, is a velocity obstacle.
- **Full text held:** no
- **Claim checked against the full text:** no

### 82. IMO MSC.1/Circ.1638 (2021)
- **Title:** Outcome of the Regulatory Scoping Exercise for the Use of Maritime Autonomous Surface Ships (MASS)
- **Authors:** International Maritime Organization
- **Venue and year:** MSC.1/Circ.1638, IMO, London; 3 June 2021
- **Link:** none found (no DOI)
- **Purpose:** Section 6.2: how the COLREGs apply to uncrewed ships is still being settled; the scoping exercise keeps the COLREGs in their current form as the reference point and lists gaps including lights, shapes and sound signals, and the role of the master.
- **Full text held:** yes (`[82] Outcome of the Regulatory Scoping Exercise for the Use of Maritime Autonomous Surface Ships (MASS).pdf`)
- **Claim checked against the full text:** yes. Annex, page 87 (COLREG 1972): "COLREG in its current form is still the reference point" (Degrees Three and Four); gaps listed as terminology, lights, shapes and sound signals, role of master, responsibility of the remote operator, distress signals.

---

## PDFs in the Reference folder not cited in Paper 3

- `Optimizing Multi-Vessel Collision Avoidance Decision Making for Autonomous Surface Vessels A COLREGs-Compliant Deep Reinforcement Learning Approach.pdf` (Xie et al., J. Mar. Sci. Eng.). Not among the 82 references.

---

## Change notes

- **2026-12-11.** List created from block S (82 references). Claims checked against the 16 held
  PDFs (the 17th PDF in the folder is not cited); every entry DOI verified on Crossref; of the 33
  entries without a DOI, 21 DOIs found on Crossref, 2 arXiv DOIs for the arXiv-only entries [73]
  and [78], and 10 with none found ([63], [64], [72], [75] and [77] have an arXiv DOI for their
  preprint).
- **2026-12-11 (file naming).** Naming rule `[n] Paper title.pdf` adopted for the Reference folder
  (decision relayed 2026-12-11). Five open-access PDFs added ([2] journal site, [61] MDPI, [63]
  NeurIPS proceedings, [64] JMLR, [78] arXiv), each checked by its page-1 title, and their claims
  checked (findings, items 8 and 9). The 16 cited PDFs already held were renamed; the uncited Xie
  et al. PDF was left as it was. Old names: `2-level reinforcement learning for ships on inland
  waterways Path planning and following.pdf` [4]; `IMO_COLREGs_summary_page.pdf` [6];
  `Heterogeneous multi-sensor tracking for an autonomous surface vehicle in a littoral
  environment.pdf` [10]; `IHO_2020_S-44_Ed6.0.0.pdf` [14];
  `Schmidt_2020_IHR_ASV_hydrographic_survey.pdf` [15];
  `Specht_Sliwinska_2024_RemoteSens_USV_harbour.pdf` [16];
  `Burmeister_Constapel_2021_FrontRobotAI_survey.pdf` [18];
  `Safe_maritime_navigation_with_COLREGS_using_velocity_obstacles.pdf` [22, conference version];
  `Partly COLREGs-compliant collision avoidance for ASVs using encounter-specific velocity
  obstacles.pdf` [34]; `Taming_an_Autonomous_Surface_Vehicle_for_Path_Following_and_Collision_Avoidance_Using_Deep_Reinforcement_Learning.pdf`
  [38]; `COLREG-Compliant_Collision_Avoidance_for_Unmanned_Surface_Vehicle_Using_Deep_Reinforcement_Learning.pdf`
  [39]; `Spatial–temporal recurrent reinforcement learning for autonomous ships.pdf` [44];
  `Autonomous navigation in confined waters—A COLREGs Rule 9 compliant framework.pdf` [53];
  `Autonomous collision detection and avoidance for ARAGON USV Development and field tests.pdf`
  [56]; `[TQC Paper] Controlling Overestimation Bias with Truncated Mixture of Continuous
  Distributional Quantile Critics.pdf` [75]; `IMO_2021_MSC.1-Circ.1638_MASS_scoping.pdf` [82].
- **2026-12-16 (block X).** Source of truth moved to block X; the reference list and its order are
  unchanged from block S, so no file was renamed. Purposes updated for [13] (the inflated hull no
  longer cites it), [14], [18], [44], [61], [76]–[78] (the learner-settings table is now Table 6);
  findings 1, 2 and 8 resolved in the draft; Group C added to "Full text needed" for the 21
  references cited for a general statement or a named method, with open access marked from the
  Crossref license records.
- **2026-12-16 (Group C downloads).** Downloaded and checked by page-1 title: [21] (MDPI), [66]
  (arXiv preprint), [72] (PMLR), [73] (arXiv), [76] (JMLR), [77] (arXiv). [7], [42] and [43] are
  open access, but ScienceDirect refused the automated download (HTTP 403); they stay in Group C.
  New finding 10 ([66] randomizes rendered images, not dynamics).
- **2026-12-27 (draft Z32).** Source of truth moved to block Z up to Z32. The reference list and
  its order are unchanged, so no file was renamed; only entry [14] changed (Edition 6.2.0, 2024).
  Purposes updated for [2], [13], [14], [34], [60], [66], [79] and [80]. Finding 10 resolved by
  Z3. Checked: [13] against the published Paper 2 PDF (outside the Reference folder) and [60]
  against the copy in the repository's `References/` folder. Copies of [20], [42], [49] and [60],
  and Breivik and Fossen (2004), are in that folder, which is outside the Reference folder. Review
  findings in `PAPER3_REFERENCES_REVIEW_Z32.md`.
- **2026-12-30 (draft Z38).** Source of truth moved to Z38; the list and its order are unchanged,
  so no file was renamed. [13], [20], [42], [49] and [60] copied into the Reference folder from
  this machine and checked. [55] and [65] checked against copies outside the folder. "Full text
  needed" rebuilt from groups A–C into two categories, Priority and Secondary, after reading the
  available abstracts of the missing references. Finding 6 settled by the abstract of [23]; new
  finding 11 on [33].
- **2026-12-30 (Priority files).** Nine files moved into the Reference folder under the naming rule
  and checked: [9], [11] (preprint), [17], [31], [33], [45], [59], [79] (first edition), [80]. [9]
  and [11] support their sentences. Finding 11 rewritten from the full text; findings 12–16 added.
  Full titles added to the tables of missing references.
- **2026-12-30 (free downloads).** [6] and [19] moved into the Reference folder; [55] and [65] copied;
  [5], [23], [32], [41], [48], [50] and [62] downloaded and checked. Fifteen free papers have to be
  saved by hand. Finding 15 extended with [19]; finding 17 added, which closes the COLREGs check.
- **2026-12-30 ([11]).** The preprint was replaced by the published version (IEEE Robot. Autom. Lett.
  10(2), from p. 1194; same DOI as the entry). The passages behind the claim are unchanged.
- **2026-12-30 ([5]).** The accepted manuscript was replaced by the published version (Ocean Eng. 338,
  121966). The passages behind the claim are unchanged. Its title page names the second author José
  Villagómez Rosales; the paper's entry has "Villagómez, J."
- **2026-12-30 (versions).** Title pages of all held files scanned: [75] is the arXiv version, not the
  PMLR version, and is now marked so.
