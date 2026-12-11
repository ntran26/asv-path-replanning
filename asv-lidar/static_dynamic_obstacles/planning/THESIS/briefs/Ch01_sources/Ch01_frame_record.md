# Chapter 1 sources: the original proposal and the scope changes

Condensed on 2026-12-11 from two documents the chats cannot read (Word files outside the
planning folder):
- the Confirmation of Candidature report, `PhD/Confirmation of Candidature/CoC_Report_NamTran_675973.docx`
  ("CoC"), dated 23 September 2024;
- the Year 3 annual review report, `PhD/Annual Review of Progress/Nam_Tran_Year3_Report.docx`
  ("Year 3 report"), November 2026, used for the scope changes only (`CHAPTER_SOURCES.md`).

Neither document is cited in the thesis. Chapter 1 states the original aims and the changes as
facts of the candidature, with the dates below.

## 1. The proposal at Confirmation of Candidature (CoC, 23 September 2024)

**Title.** "Machine Learning based in-situ path coverage replanning and control algorithm for an
ASV to carry out surface/bathymetric survey missions using sonar and navigation sensors".

**Overall aim.** To enhance the operational efficiency and safety of ASVs in surface survey
missions through the development and deployment of a machine-learning-based path replanning
and control algorithm.

**Governing question (CoC wording).** How deep reinforcement learning can be applied to develop
a reliable and adaptable navigation system for ASVs, ensuring safe and efficient
("COLREGs-Compliant") path replanning and obstacle avoidance in a dynamic and unpredictable
real-world maritime environment.

**Research questions (CoC, paraphrased).**

| CoC | Question | In this thesis |
|---|---|---|
| RQ1 | How DRL can let the ASV replan paths in 2D simulation to avoid static and dynamic obstacles while covering a designated survey area efficiently | RQ1 and RQ2: one leg at a time; coverage of the area is left to the coverage planner (Section 1.2); coverage completeness is not claimed (`THESIS_PLAN.md` §4) |
| RQ2 | How the DRL model can adapt to environmental disturbance (wind, waves, current) and be integrated with a vessel's control system for field deployment | Integration with the vessel: Section 6.1. Disturbance: out of scope, because the trials run in a calm indoor basin |
| RQ3 | Practical implications and performance of deploying the DRL model in a field experiment, compared with simulation | RQ4 |

**Planned method (CoC).**
- First phase: a simple 2D environment with a path, a goal, and random static and moving obstacles;
  DQN and PPO. Partly done at CoC: path following and static-obstacle avoidance.
- Second phase: a MOOS-IvP environment with the vessel's dynamic model, control system, simulated
  sensors and disturbances (wind, waves); static obstacles; then field tests with static
  obstacles.
- Final phase: the MOOS-IvP environment with dynamic obstacles and COLREGs; field tests.
- Platform: a WAM-V 16 ASV with LiDAR, GPS and INS for navigation and obstacle detection; field
  tests "in the sea environment".
- The sonar (bathymetric survey) payload appears in the title; the planned work concerns the
  vessel's navigation, not the survey data.

## 2. Changes recorded at the Year 3 review (November 2026)

The Year 3 report lists four changes to the plan of the Year 2 review, described as changes of
method, platform and thesis organisation, not of direction. The project still develops learned
navigation from onboard LiDAR, with path following, collision avoidance, COLREGs-aware
behaviour and validation on a real vessel.

1. **Simulator.** The Gazebo simulator planned at Year 2 was replaced by a Python simulator,
   built on the groundwork of Year 2. The trials moved from open water to an indoor basin, so a
   more detailed simulator was unnecessary. The CoC planned MOOS-IvP; the Year 2 plan listed a Gazebo environment
   with static obstacles, marked discontinued in the Year 3 milestone table.
2. **Platform.** The full-scale WAM-V with radar was replaced by the model-scale Bluefin with a
   2D LiDAR, the back-up option named at Year 2. Radar data were collected and analysed in
   October 2025.
3. **One formulation.** Static and dynamic obstacle avoidance were merged into one formulation.
4. **Thesis organisation.** Superseded by `THESIS_PLAN.md` (seven chapters since 2026-12-11);
   not stated in the thesis.

## 3. Publications (Year 3 report and `REFERENCES.md`)

| Paper | Citation key | Status | Thesis chapters |
|---|---|---|---|
| Paper 1: "Autonomous surface vessels path following and static obstacle collision avoidance using deep reinforcement learning", ICMCR 2026 (doi 10.1109/ICMCR69541.2026.11533898) | `{Tran, 2026}[ICMCR]` | Published | Development history (Chapter 4, Section 4.8) |
| Paper 2: "Deep reinforcement learning control for path following and static obstacle avoidance for autonomous surface vessels", Drones 2026, 10, 680 (doi 10.3390/drones10090680) | `{Tran, 2026}[Drones]` | Published | Carried-over components (Chapters 3 and 4); first basin trials |
| Paper 3: COLREGs-aware collision avoidance in confined waters (working title) | none yet: [REF NEEDED: Paper 3] | In preparation; not yet submitted | Main source of Chapters 3-5 and Section 6.1 |

The publication section of Chapter 1 is drafted in the February round, with Paper 3's status at
that time.

## 4. Scope of the thesis as carried out (for Section 1.3)

- One model-scale vessel, the Bluefin: length 1.725 m, one propeller and a stern rudder
  (`THESIS_FACTS.md` §2).
- One onboard range sensor, a 360° 2D LiDAR; the pose from the vessel's localisation (Section
  6.1.3); the navigable boundary from a map.
- One moving target and up to three static obstacles.
- The 25 m × 10 m indoor basin in calm water (field and simulation), and channels of 7.5-10 m
  nominal width (simulation only).
- Four learners (PPO, recurrent PPO, SAC, TQC), three seeds each, and two classical comparators.
- Out of scope:
  - the survey payload and survey data quality;
  - multi-vessel encounters;
  - wind, waves and current;
  - sensors other than the 2D LiDAR;
  - coverage completeness, unless decision T3 adds the optional study.
