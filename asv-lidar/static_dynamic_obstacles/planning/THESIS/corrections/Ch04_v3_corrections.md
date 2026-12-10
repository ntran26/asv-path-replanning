# Chapter 4 v3 corrections (Sections 4.7-4.8), checked 2026-12-10

Draft: `D\Ch04_path-following-static_v3.md`. Labels Y1-Y2. Line numbers refer to v3. X1-X3 were applied correctly to Section 4.5.

## What checked out

- Set-up: the deployed policy (SAC seed 0, best validation-set checkpoint), LOS-DWA and the encounter-specific VO on the test set, safety layer off; counts; IQM; RMS cross-track error per episode; no other learner, with the reason.
- 4.7.1: composition (30 coupled, three panels, 27 motifs of Section 3.6 and L1-L3, width 9.20-9.48 m, 22 straight and 8 slanted); goals 28/21/26; collisions all with panels (2/9/4); clearances 0.49 m (0.52 m goal only) and 0.86 m; path-length ratio 1.014; RMS 2.15/0.66/0.59 m; speed 0.749/0.514/0.534 m/s.
- Table 4.2: every value matches `Ch04_static_results.md` §1-2.
- 4.7.2: whole-test-set speed 0.749 m/s against 0.558 m/s and 0.495 m/s; 26.2/36.5/35.2 s; RMS 1.42/0.51/0.45 m and the caveat on collisions; the 27 no-panel episodes (0 at the first step, 1-3 m, median 1.20 m, IQM 1.34 against 0.11 m, +0.15 m, 52 % to port); the width normalisation stated as an intended choice, its recorded purpose, its consequence (0.48 of the half-width, about ±2.2 m) and the use of the basin as an effect; 1.2 × 0.558 = 0.67 m/s, and at 0.749 m/s the over-speed gate is about 0.72, so part of the credit is forgone; Chapter 9 limitation.
- 4.7.3: 75 episodes, panels 27/22/13/13, 48 slanted; 71 (0.947)/73/70; 3 boundary and 1 obstacle; 57 engaged as overtaking; all four failures among them; 18 unengaged all reached the goal; 4.08 m median and 0.18 m; the two no-panel failures are boundary collisions after an engagement; pointed to Chapter 5.
- 4.7.4: reward check as P3 Section 2.3.6 (9.16/2.70, 3.32/1.82, 2.06 of 11.0 per active step, 97.3 % and 43.5 %, 1.45 against 1.37, +26.2 and −361.1); coupled episodes all hold three panels (motifs and L1-L3, Chapter 3 Section 3.5).
- 4.7.5: a frame only, no value stated.
- 4.8: Paper 1 (500 kg model, mostly open water, rudder-only, raw beams over 270° with global position, heading and yaw rate, distance to path and heading to the goal; grid map rejected; SAC; its conclusion on rudder-only control); Paper 2 from its published text only (25 pooled sectors and why, path-relative frame, joint action, its Eq. 13 observation, walls only in the scan); the final version's changes; one sentence on the rebuilt reward with no Paper 2 numbers.

## Corrections

### Y1. Section 4.7.1: the times cover all episodes, collisions included (line 272)

Replace:

> and finished in 26.9 s against 35.1 s and 35.7 s.

With:

> and its episodes ended sooner, at 26.9 s against 35.1 s and 35.7 s (IQM over all 30 episodes, collisions included; 27.0 s over the policy's 28 goal episodes).

`Ch04_static_results.md` §1 gives these times as IQM over all episodes, so they include the collision episodes (nine for LOS-DWA), which "finished" misstates. The goal-only figure exists only for the policy. In Table 4.2, rename both "Completion time (s)" rows to "Episode time (s)"; the caption already says IQM over all episodes.

### Y2. Section 4.7.2: the saturation figure is for the whole test set (line 295)

Replace:

> Its rudder was also saturated far less often, with a saturation fraction of 0.050 against 0.279 for LOS-DWA.

With:

> Over the whole test set its rudder was also saturated far less often, with a saturation fraction of 0.050 against 0.279 for LOS-DWA.

The sentence follows the 27 no-panel episodes, but the figure is from `Ch04_static_results.md` §3 (whole test set).

## Not changed

- "The reason lies in the reward" (4.7.2): kept. The paragraph that follows states the width normalisation as an intended choice and the looser line keeping as its consequence, which is what the formulation records support.
- Section 4.8 at 492 words against 700: complete as it stands; no padding needed.
- Section 4.7.5 stays a frame until the Run 1 results file is placed in `Ch04_sources/`.

## Instruction

Apply Y1-Y2 to v3 and save as `D\Ch04_path-following-static_v4.md`. Then draft the chapter introduction and the chapter summary from the brief in the same file; the summary states what waits on Run 1.
