# Chapter 6 draft v1: corrections (2026-12-11)

Checked: `D\Ch06_runtime-safety-layer_v1.md` (Sections 6.1-6.4) against Paper 3 rev. R
(`briefs/Ch06_sources/P3_revR_safety_2.3.4_4.4.md`), the condensed record
(`briefs/Ch06_sources/Ch06_safety_record.md`), `planning_records/SAFETY_ESTOP_PROTOCOL.md`,
the Paper 3 code (`src/env.py`, `src/constants.py`, `src/safety_v2.py`, `src/safety_estop.py`),
Chapter 3 v11 and Chapter 5 v5. Corrections are numbered AM1-AM5.

## What checked out

- Every parameter in Sections 6.3-6.4, Algorithm 6.1 and Table 6.1 matches Paper 3 Table 7 and
  the record. This covers:
  - the hazard reach;
  - T_1 and T_h;
  - the gaps and run-out;
  - c_keep and the selection band;
  - the cross-entropy settings;
  - the stop's first commands, window, reverse-thrust models and contact geometry.
- The arithmetic holds:
  - up to 20 first commands: 1 + 15 + 1 + 3;
  - six recoveries: 3 + 3;
  - 112 continuations: 1 + 43 + 68 (the protocol lists the 43 and 68 tails);
  - delay plus lag: 0.730 + 0.895 = 1.625 s.
- The cross-references are right:
  - checkpoint selection, Section 3.10;
  - reverse thrust assumed, Section 3.3;
  - the tracker confirms after two hits, Section 3.6;
  - the classical comparators, Section 3.11;
  - S_stop and S_coast, Section 5.4;
  - R-2 gated by S_stop = 1, Section 5.6;
  - the executed previous action, Section 5.5;
  - the target has the own vessel's hull (`THESIS_FACTS.md` section 2).
- The one-layer rule is kept. No version labels, no other stop configuration and no design
  history appear.
- The wording is right: "reduces own-vessel collisions", no claim of success or guarantee,
  strikes reported apart.

## Corrections

**AM1. Section 6.1, the brake-to-zero conversion (resolves the [CHECK]).** The environment
turns full astern into zero propulsion once the vessel's estimated surge speed is at most
0.05 m/s (`src/env.py`, step: `ESTOP_STOP_SPEED = 0.05` in `src/constants.py`).

Replace:
> The environment then applies its command limits and its brake-to-zero conversion [CHECK: what the brake-to-zero conversion does; record §2, from `SAFETY_LAYER_COMPLETE_SUMMARY.md` §4] and records the command actually issued.

With:
> The environment then applies its command limits and its brake-to-zero conversion, which turns a full-astern command into zero propulsion once the estimated surge speed has fallen to 0.05 m/s, so that the vessel is brought to rest and not driven astern, and records the command actually issued.

**AM2. Section 6.3, the propulsion levels and the selection metric (resolves both [CHECK]s).**
The grid's throttles are −1, 0 and 1 on the normalised scale of Eq. (3.8), which at the final
curriculum stage are 0, 6 and 12 RPM. The metric is computed on that scale with full astern
set to −1.5 (`src/safety_v2.py`, `THROTTLES` and the selection step; `src/constants.py`, stage 4).

Replace:
> by three propulsion levels, the floor, cruise and the ceiling [CHECK: the floor and ceiling in RPM];

With:
> by three propulsion levels, the floor, cruise and the ceiling (0, 6 and 12 RPM);

Replace:
> with full astern counted as a propulsion command of −1.5 [CHECK: that the differences are taken on the normalised action scale of Eq. (3.8)].

With:
> with the differences taken on the normalised action scale of Eq. (3.8) and full astern counted as a propulsion command of −1.5, beyond the floor at −1.

**AM3. Section 6.4 and Table 6.1, what the committed stop issues.** After a commitment, the
layer requests full astern at every decision. The brake-to-zero conversion of AM1 then holds the
vessel still at zero propulsion (`src/safety_estop.py`, `_stop`; `src/env.py`, step).

Replace:
> The layer then issues full astern with the rudder centred at every remaining decision of the episode, whatever the policy proposes (Algorithm 6.1, line 1), and the vessel never resumes.

With:
> The layer then issues full astern with the rudder centred at every remaining decision of the episode, whatever the policy proposes (Algorithm 6.1, line 1); the brake-to-zero conversion of Section 6.1 turns it into zero propulsion once the vessel is still, and the vessel never resumes.

In Table 6.1, replace:
> | Stop: action | Full astern with the rudder centred for the rest of the episode |

With:
> | Stop: action | Full astern with the rudder centred for the rest of the episode, converted to zero propulsion once the vessel is still |

**AM4. Section 6.4, the window screen (resolves the [CHECK]; corrects an implied fact).**
`SAFETY_ESTOP_PROTOCOL.md` section 4 defines the two counts. The screen that selected 2.5 s
judged contact on the true hulls, without the 0.15 m inflation (`src/safety_estop.py` module
note: "true hulls, no margins"). The reported layer keeps that window but judges contact on the
collision hull. As drafted, the paragraph after "Contact" implies that the 9 caught contacts
were counted on the collision hull. This is a fact about how the window was chosen, not a
second configuration, so it stays within the one-layer rule. The condensed record has been
corrected to say so (section 4).

Replace:
> With contact judged against the boundary and the targets, the rule selected $T_{stop}$ = 2.5 s, which caught 9 contacts with no false alarm [CHECK: definition of a false alarm on the development traces].

With:
> A false alarm is a trace in which the filter alone reaches the goal and the stop would still fire; a caught contact is a trace in which the filter alone makes contact and the stop first fires at least one decision before the last. With contact judged against the boundary and the targets, the rule selected $T_{stop}$ = 2.5 s, which caught 9 contacts with no false alarm. The screen judged contact on the hulls without the 0.15 m inflation; the layer keeps its window and judges contact on the collision hull.

**AM5. Facts lists and open items.**
- Add these entries to the facts lists:
  - In 6.1: "Brake-to-zero conversion, full astern to zero propulsion at an estimated surge
    speed of at most 0.05 m/s: `src/env.py` (step); `src/constants.py` (`ESTOP_STOP_SPEED`)."
  - In 6.3: "Propulsion levels −1, 0, 1 on the normalised scale = 0, 6, 12 RPM at stage 4;
    metric on the normalised scale with full astern as −1.5: `src/safety_v2.py` (`THROTTLES`,
    selection); `src/constants.py` (`RPM_STAGES`)."
  - In 6.4: "Definitions of false alarm and caught contact; screen on hulls without margins:
    `SAFETY_ESTOP_PROTOCOL.md` section 4; `src/safety_estop.py` module note. Committed stop
    issued through the brake-to-zero conversion: `src/safety_estop.py` (`_stop`)."
- In "Open items in this version", delete four bullets: brake-to-zero conversion, propulsion
  levels, false alarm, and "Why the stop leaves out remembered static points".
  - The last is answered: the text states the exclusion without a reason, as drafted. A
    reason would describe another stop configuration, which the one-layer rule (decision
    2026-12-10) excludes.
- Keep the bullets on the COLREGs text, the permanence, Figure 6.1 and the word counts.
  - Permanence: no reason is recorded beyond the objective of 2026-10-10 (a collision that
    cannot be avoided may instead end in a stop). Leave the text as drafted.

## Not changed

- "Paper 3 groups them as hold; stop; turn, then stop; and turn, cruise, then stop" (6.4): kept.
  It is one sentence linking the 112 tails to Table 6.1's four groups.
- The purpose clause in 6.2 on static points near a track: kept as a reading. It is
  consistent with the shared comparator rule.
- Budgets: Sections 6.1-6.4 are 2,612 words against 3,550. The shortfall stays. Adding words
  waits for Figure 6.2 and the second group.

## Instruction

Apply AM1-AM5 and save as `D\Ch06_runtime-safety-layer_v2.md`. Set the header to "Draft v2,
11 December 2026" and add "Corrections applied: `Ch06_v1_corrections.md` (AM1-AM5)". Then
draft Sections 6.5-6.6, the chapter introduction and the chapter summary (`Ch06_BRIEF.md`
section 4, group 2), in the same file.
