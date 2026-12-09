# Chapter 3, v5 corrections (Sections 3.8-3.10), 2026-12-09

Fact check of `Ch03_vessel-simulation-learning_v5.md`, Sections 3.8-3.10. v3 and v4 were drafts of
the same task; v5 is the version checked, and v3 is superseded. S1-S4 were checked as applied.
Checked against:
- the brief and its sources (Paper 3 Sections 2.3.5, 3.1-3.2 and Tables 8-9; Appendix B);
- `THESIS_FACTS.md`, `MASTER_ARTIFACT_FACTS.md` section 3, `CURRICULUM_AND_DATA_BRIEF.md`
  sections 4-5, `REFERENCES.md` ("Paper 3 numbering");
- the training code and records (`src/train_formulation.py`, `src/formulation_v3.py`,
  `src/constants.py`, `configs/baseline_v3.json`, the run records of the baseline seeds);
- the published Paper 1 and Paper 2 PDFs.

Apply the corrections exactly and save v6. Line numbers refer to v5. Then draft Section 3.11.

**What checked out.**
- Every cell of Table 3.3 against Paper 3 Table 9 and the training code: learning rates,
  rollout, minibatch, epochs, GAE factor, clipping range, KL target, buffer, batch, smoothing
  coefficient, warm-up, entropy target, LSTM layers (one each for actor and critic, not shared),
  TQC critics and quantiles.
- The citation keys, including the renumbered [74] and [75] ({Schulman, 2016};
  {Haarnoja, 2018}[SAC applications]).
- The network sizes: 42 = 27 + 7 + 3 + 3 + 2; 28 = 16 target + 12 context; 160 concatenated
  features.
- The Paper 1 figures (Table III: SAC 90.0-95.5 %, PPO 49.4-67.4 %, five weightings, 1,000
  episodes) and the Paper 2 figures (92.4 % against 90.5 %, 500 episodes).
- The stage boundaries (6.4, 14.4, 25.6, 40, 60 and 80 % of 2.5 M; `src/formulation_v3.py`),
  Table 3.4 against Paper 3 Table 8, the 15 % slow starts (`low_speed_start_frac` 0.15 in the
  configuration) and the CPA guard by stage.
- The Paper 2 propulsion curriculum as published: fixed speed for 700,000 steps, then three
  stages widening the residual band to 25-75 % of the maximum command, advanced by restarting
  training (Paper 2 Section 2.4.3, Table 2, Section 3.3.1).
- The selection rule and its wording: the test set chose the family; the field trials are the
  independent evaluation; no SAC-over-TQC ranking; no test-set number in the chapter.
- The run histories: TQC seed 2 was resumed from 750,000 steps with its replay buffer restored
  (run record of `tqc_formulation_seed2_bl3`).

## Corrections

**T1. Paper 1 was not on this vessel (line 355).** Paper 1 simulated a generic vessel model of
500 kg (Paper 1, Table I), not the Bluefin; only Paper 2 used the Bluefin.
- Replace: "SAC was the learner of both earlier studies on this vessel, where it outperformed PPO:
  with raw LiDAR beams and rudder-only control it completed 90.0–95.5 % of 1,000 static-obstacle
  episodes against 49.4–67.4 % for PPO over five reward weightings {Tran, 2026}[ICMCR], and with
  the joint action its three seeds reached 92.4 % of 500 episodes against 90.5 % for PPO
  {Tran, 2026}[Drones]."
- With: "SAC was the learner of both earlier studies, where it outperformed PPO. In the first, on
  a simulated vessel model of 500 kg with raw LiDAR beams and rudder-only control, it completed
  90.0–95.5 % of 1,000 static-obstacle episodes against 49.4–67.4 % for PPO over five reward
  weightings {Tran, 2026}[ICMCR]; in the second, on the Bluefin with the joint action, its three
  seeds reached 92.4 % of 500 episodes against 90.5 % for PPO {Tran, 2026}[Drones]."
- In "Facts used (3.8)", row 383, add: "first study on a simulated 500 kg vessel model, not the
  Bluefin: P1 Table I (checked 2026-12-09)".

**T2. Library defaults and the papers (line 357).** The library defaults for PPO's rollout and
minibatch, 2,048 steps and 64, are those of the PPO paper; the longer rollouts and smaller
minibatches differ from the settings used here, not from the defaults. TQC is the example where
the library differs from the paper. The KL clause also lacks a verb.
- Replace: "The defaults are those of the libraries, not of the original papers: the PPO paper,
  for example, used longer rollouts and smaller minibatches. PPO's rollout length, minibatch size
  and KL limit differ from the library defaults for another reason. They were set while the
  formulation was being developed with PPO, the KL limit after ten passes over one rollout were
  found to overfit it, and they were kept rather than retuned for the comparison; recurrent PPO
  inherits them."
- With: "The defaults are those of the libraries, not of the original papers: TQC, for example,
  keeps the library's two critics, where its paper used five. PPO's rollout length, minibatch
  size and KL limit differ from the library defaults for another reason. They were set while the
  formulation was being developed with PPO, the KL limit once ten passes over one rollout were
  found to overfit it, and they were kept rather than retuned for the comparison; recurrent PPO
  inherits them."
- In "Facts used (3.8)", row 388, replace "(PPO paper 2,048-step rollouts and minibatch 64)" with
  "(TQC paper five critics, library two; PPO library defaults 2,048-step rollouts and minibatch 64,
  as in its paper)".

**T3. Propulsion range in every stage: marker resolved (line 404).** The final formulation
trains and evaluates every run at propulsion stage 4, 0 to 12 RPM, from the first step:
- `src/train_formulation.py` sets `PROPULSION_STAGE = 4` and applies it to every training and
  evaluation simulator;
- stage 4 is the band 0 to twice the cruise setting, that is n = clip(6 + 6a, 0, 12)
  (`src/constants.py`, `RPM_STAGES`), as in Eq. (3.8);
- the run records of the baseline seeds hold `propulsion_stage: 4`.

Changes:
- Delete " [CHECK: confirm from the frozen configuration; `configs/baseline_v3.json` sets
  `propulsion_stage: 4` for the whole run]" (keep the full stop after "the cruise setting").
- In "Facts used (3.9)", replace row 432 with: "Same range in every stage, from the first step:
  `configs/baseline_v3.json` (`propulsion_stage: 4`); `src/train_formulation.py`
  (`PROPULSION_STAGE = 4`, every training and evaluation simulator); `src/constants.py`
  (`RPM_STAGES`, stage 4 = 0-12 RPM); run records of the baseline seeds (checked 2026-12-09)."

**T4. When the final-model test was decided (line 446).** Paper 3 Section 3.2 says "as decided
beforehand"; the draft's "before any final model had been run" is more specific than the source.
- Replace: "as decided before any final model had been run,"
- With: "as decided beforehand,"

## Not changed

- "The deployed policy's test-set results are not an independent estimate of its performance"
  (line 448) follows from the selection rule and matches `THESIS_FACTS.md` section 9. It stays.
- "Appendix D" for the settings and the run histories (line 450): the plan lists Appendix D as
  learner hyperparameters and curriculum schedule; the run histories fit there.
- The KL early stop (line 351): Stable-Baselines3 stops the epochs when the approximate KL
  divergence exceeds 1.5 times the target. "A set KL divergence" is general enough and stays.
- The header's note on v3 and v4 is removed in v6; the header lists `Ch03_v5_corrections.md`
  (T1-T4).
- Word counts are within budget: 747, 483 and 453 against 800, 500 and 500.

## For Section 3.11

- Citations from Paper 3 Sections 3.3-3.4 map as follows (rev. 9 Dec numbering):
  - LOS guidance [76,77]: {Fossen, 2021}{Fossen, 2003};
  - DWA [21]: {Fox, 1997};
  - the encounter-specific VO [31]: {Thyri, 2022}[ES-VO];
  - velocity obstacles [78]: {Fiorini, 1998};
  - the reactive target's VO rule [19]: {Kuwata, 2014};
  - uncertainty and interquartile means [60,61]: {Agarwal, 2021}{Patterson, 2024}.
- No Additional Material citation in text or captions, including for the comparators and the
  seed ranges (S3). The seed blocks come from Appendix E (`P3_AppendicesB_E_rev23Nov.md`).
- The composition of the validation and test sets is stated; no test-set result is. The test
  set's digest appears once.
- The reactive and noncompliant targets, the snapshots against track-based rule conditions, and
  the reporting of three-seed means with the seed range follow Paper 3 Sections 3.4.2-3.4.3.

## For the candidate

- Paper 3 Section 3.1 calls SAC "the learner of the authors' earlier studies on the same vessel
  [13]". Paper 1 did not use the Bluefin; "earlier studies, the second on the same vessel" would
  match T1.
