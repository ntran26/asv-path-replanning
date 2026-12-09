# Chapter 2, v2 corrections (Section 2.3), 2026-12-09

Fact check of `Ch02_literature-review_v2.md`: corrections K1-K8 to Section 2.2 and the new
Section 2.3, checked against the Paper 1 text, the Chapter 2 sources, `REFERENCES.md`,
`THESIS_FACTS.md` and the repository. Apply the corrections below exactly and save v3. Line
numbers refer to v2. Everything not listed here was checked and stands.

Section 2.2: K1-K8 are applied as written. No further change.

`FORMAT_AND_STYLE.md` section 3 now sets the tone and narrative after Paper 2. Section 2.3
already reads that way (setting, problem, what each study did, stated gaps); keep that tone for
Sections 2.4-2.6.

## Corrections

**L1. History of the methods (line 207-211).** Policy gradients with function approximation
(1999) precede DQN (2013), so "developed from DQN, through policy-gradient methods" reverses the
order; "now dominate continuous control" has no source.
- Replace: "The field developed from value-based learning with deep Q-networks (DQN)
  {Mnih, 2013}, through policy-gradient methods with function approximation {Sutton, 1999} and
  asynchronous training {Mnih, 2016}, to the actor-critic algorithms that now dominate
  continuous control."
- With: "It draws on value-based learning, with deep Q-networks (DQN) {Mnih, 2013}, and on
  policy-gradient methods with function approximation {Sutton, 1999}; asynchronous methods
  {Mnih, 2016} and the actor-critic algorithms below build on both."

**L2. Where the learners come from (line 226-228).** Only PPO and SAC are in Stable-Baselines3;
recurrent PPO and TQC come from its contributed package, SB3-Contrib (`src/train_formulation.py`,
`requirements.txt`; now in `THESIS_FACTS.md` section 3).
- Replace: "are drawn from these families and run from the Stable-Baselines3 implementations
  {Raffin, 2021}; Chapter 3 describes them."
- With: "are drawn from these families and run from Stable-Baselines3 {Raffin, 2021} and, for
  recurrent PPO and TQC, its contributed package SB3-Contrib; Chapter 3 describes them."

**L3. What learned path following shows (line 243-244).** No source states that a learned
policy can take the place of the guidance law and heading controller. Paper 3 states that DRL
couples guidance and control in one policy, and cites these studies for it.
- Replace: "These studies show that a learned policy can take the place of the guidance law and
  heading controller of Section 2.2.1."
- With: "In these studies one learned policy couples guidance and control {Woo, 2019}
  {Zhao, 2021}{Deraj, 2023}, the two roles that the guidance law and heading controller of
  Section 2.2.1 fill separately."

**L4. The static-hazard gap (line 286-288).** Paper 2 contrasts the static-hazard problem with
work on dynamic obstacles and COLREGs, not with open-water encounters, and says avoidance
"can" increase the risk of boundary contact.
- Replace: "Within the marine work, studies that isolate the static-hazard problem in
  constrained water, where avoiding an obstacle immediately reduces the clearance to a
  boundary, remain fewer than those addressing open-water encounters."
- With: "Within the marine work, fewer studies isolate and evaluate the static-hazard problem in
  constrained water, where avoiding an obstacle can immediately increase the risk of boundary
  contact, than address dynamic obstacles and COLREGs encounters."

**L5. Reward shaping (line 335-339).** Ng et al.'s invariance holds for a term of the
potential-based form, with the discount factor in it. The project's progress term is a clipped
difference without the discount factor (`FORMULATION_EQUATIONS.md`, Eq. 16), so how far it meets
the condition belongs in Chapter 5, with those qualifications, not in the review as an example.
- Replace: "Reward-shaping theory identifies transformations of the reward under which the
  optimal policy is unchanged {Ng, 1999}: a shaping term of that form, such as a progress term
  that telescopes along the trajectory, guides learning without changing what is optimal,
  whereas other added terms change the task itself."
- With: "Reward-shaping theory identifies the transformations of the reward under which the
  optimal policy is unchanged {Ng, 1999}: an added term of that form guides learning without
  changing what is optimal, whereas other added terms can change the task itself."

**L6. Curriculum learning: marker resolved (line 339-341).** Checked in the abstract
(`REFERENCES.md`, {Bengio, 2009}): the paper orders training examples, not tasks, by gradually
increasing complexity, and reports improved generalisation.
- Replace: "Curriculum learning {Bengio, 2009}, which orders training from simpler to harder
  tasks [CHECK: verify in {Bengio, 2009}], is a further way to guide learning without altering
  the final objective."
- With: "Curriculum learning, which presents training examples in a meaningful order of
  gradually increasing complexity, is a further way to guide learning; its authors report
  improved generalisation from a suitable curriculum {Bengio, 2009}."

## Facts used and markers

- Update rows 6, 12, 41 and 42 of "Facts used (Section 2.3)" to L1, L2, L5 and L6, and add the
  P3 Section 1.2.2 source to row 13 or 14 for L3.
- Remove the Bengio item from "Open markers (Section 2.3)". The two Section 2.2 [CHECK]s
  (Breivik 2004, Fossen 2003) stay.

## Checked and correct

Paper 1 (Section I and abstract): the RL definition, model-free learning {Terven, 2025}, PPO
and SAC descriptions; Woo and Kim (multiple static and dynamic obstacles, long training on the
grid); Teitgen et al. (area astern, no accurate coordinates); Li et al. (DQN with APF, no ship
kinematics model); Hao et al. 2023 (APF-initialised Q-table, simplified grid model); the
author's first study (3-DOF model, simulated LiDAR, continuous rudder, SAC over PPO, weighting
coefficient). Paper 2 Introduction: Woo et al. 2019, Qu et al., the vessel-specific reasons
avoidance is harder, Cheng and Zhang, Meyer et al. (Taming) and its limits, the grid growing
with the workspace, Hao et al. 2024 (GRU), Slawik et al., the second study's changes. Paper 3
Section 1.2: Zhao and Roh, Meyer et al. (COLREG, with rangefinders per Paper 1 ref. 15),
Sawada, Chun, Heiberg, Waltz and Okhrin, Zheng, Lou, Yang, Sonntag, Wang, Krautwig, Hart,
Zhang, Wu (risk-aware), Lin, Larsen, Agarwal and Patterson, Paulig and Okhrin, and the
evaluation gap. Titles in `REFERENCES.md`: Zhao 2021, Deraj, Kuznetsov, Choi, Liu, Arce.
Repository: four learners, three seeds, validation and held-out test sets, LSTM in recurrent
PPO (`configs/baseline_v1.json`), the encounter classifier supplying context. Authors' own
compliance claims are reported as theirs. Length: 2,003 words against 2,100.
