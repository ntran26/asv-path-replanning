# Chapter 4 v2 corrections (Sections 4.5-4.6), checked 2026-12-10

Draft: `D\Ch04_path-following-static_v2.md`. Labels X1-X3. Line numbers refer to v2. W1-W7 were applied correctly to Sections 4.1-4.4.

## What checked out

- Eq. (4.7) and the weights: P3 Eq. (23) and Table 6 (3.0, 1.5, 0.25, 0.5, 11.0, 15.0, 12.5, 9.0; terminal +100, −300, 0).
- The bounded-term rule and the hierarchy, worded as P3 Section 2.3.3; 300 > 9 × 20 = 180 over 20 decisions (10 s).
- Eq. (4.8): h_side in place of W_loc/2 is the same quantity (`src/env.py` `local_channel_width` = 2 × `half_width_on_side`); 0.7/0.3 quality, course blend 0.25/0.75, speed gate, over-speed gate from 1.2 to 1.7 U_ref (`src/reward/terms.py`); the recorded purpose of the normalisation stated as the facts file records it, consequence left to 4.7.
- R-5 and R-2 named in one sentence and pointed to Chapter 5; κ_ex = 0 only under R-5.
- Eq. (4.9): N_ref = 20/(0.558 × 0.5) = 71.7; one step at U_ref on a 20 m leg earns 1.
- Eq. (4.10), η_t = 0.25 for four steps after engagement.
- Eqs. (4.11)-(4.12): hinge from 0.35 m; exponential with 0.6 m, −1 at contact, zero beyond 2.0 m; nearest static obstacle within ±135°.
- Ground truth only in the reward; the COLREGs group reads the perceived encounter (Table 4.1).
- Figure 4 numbers: −15, −12.5, −11, bounds −9 and −3, +1.25, 0.48 and 0.31, −0.70 at 90° (3 × −0.15 − 0.25).
- No Paper 2 reward content, as the brief requires.
- Section 4.6: goal conditions (0.5 m; 1.25 m along, |e_y| ≤ 1.60 m, overshoot ≤ 1.60 m; `src/constants.py`), collision with the 0.15 m margin checked every 0.1 s physics step, −300, truncation at 180 decisions without terminal reward and with bootstrapping (P3 Section 2.1.1).
- The time-limit reasoning and the [NEW REF] Pardo et al. (2018), ICML, PMLR 80, pp. 4045-4054: correct entry; add it to `REFERENCES.md` when the chapter is imported.

## Corrections

### X1. Section 4.5: the progress sum is constant only below the clip (line 186)

Replace:

> A step at the reference speed along a 20 m leg earns exactly 1. Over a completed leg the term sums to the same constant whatever the speed, so slowing down costs no progress reward, while moving backwards along the path is charged.

With:

> A step at the reference speed along a 20 m leg earns exactly 1, the clip; more generally a step reaches the clip at $U_\mathrm{ref} L_\mathrm{path}/L_\mathrm{ref}$. Below that speed the term sums to the same constant, $N_\mathrm{ref}$, over a completed leg, so slowing down costs no progress reward, while moving backwards along the path is charged.

The sum telescopes to N_ref only while no step is clipped (`src/reward/terms.py`, `r_prog`; Eq. 4.9). On a basin leg of 20.0-20.6 m the clip is reached at about 0.56-0.57 m/s, and on a 25 m channel leg at about 0.70 m/s; faster steps earn 1 each, so the total then falls with speed. Paper 3's claim is the slowing one, which stands. The realised per-step value of progress, 1.45 of its weight of 1.5 with the deployed policy (Section 4.7), is consistent with this. In the Facts used of 4.5, add: "Sum constant only below the clip speed U_ref L_path / L_ref: derived from Eq. (4.9); `src/reward/terms.py` (`r_prog`)." Whether to state the consequence for the faster deployed policy is for Section 4.7, not here.

### X2. Section 4.5: when the path-following term is zero (line 180)

Replace:

> and at or above the reference speed $U_\mathrm{eff}$.

With:

> and at a speed between $U_\mathrm{eff}$ and 1.2 $U_\mathrm{ref}$.

Above 1.2 U_ref the over-speed gate is below 1, so the term is negative again (Eq. 4.8c, which the paragraph states two sentences earlier).

### X3. Section 4.5: an offset is charged, only less than the step earns (line 202)

Replace:

> which leaves the policy room to pass a panel without being charged for it.

With:

> so the policy can pass a panel at a moderate offset without the step reward turning negative.

Every offset is charged by r_pf; what Figure 4b shows is that the sum of path following, progress and time stays positive out to 0.48 of the half-width. Still stated as an effect, as the brief requires.

## Not changed

- Section 4.1 at 699 words against 600: acceptable now that W3-W5 added content; trim in the final pass if the chapter runs over.
- Section 4.5 at 915 words against 1,200: no padding needed.
- "The observation holds no notion of the time remaining" (4.6): right; the engagement age is not a time-to-limit feature.

## Instruction

Apply X1-X3 to v2, update the Facts used of 4.5 as X1 says, and save as `D\Ch04_path-following-static_v3.md`. Then draft Sections 4.7-4.8 from the brief in the same file, with Run 1 as a frame (`[PENDING: Run 1]`).
