# Chapter 5 draft v1: corrections (2026-12-10)

Checked: `D\Ch05_colregs-encounters_v1.md`, Sections 5.1-5.4, against Paper 3 rev. R Sections
2.2.1-2.2.4, `FORMULATION_EQUATIONS.md` section 4, the updated `Ch05_BRIEF.md`,
`P\RULE9_SIGNIFICANCE.md` sections 1 and 1a, and the encounter code where Paper 3 and the draft
disagree (`src/encounter.py`, `src/colregs/context.py`, `src/cpa_cri.py`, `src/env.py`,
`src/targets.py`, `src/constants.py`).

## What checked out

- Section 5.1: the two-vessel scope; the target that never gives way in training; the
  formulation's interpretation, not compliance {Hagen, 2023}; Rules 13, 14 (alteration only
  when not already clear), 15-16 and 17(a)(i) as encoded; the exclusions, Rule 17(b) by
  construction; the port turn for a crossing from port and the curriculum pairing.
- Section 5.2: the path-tangent reference and its reason; the class bands after Waltz and
  Okhrin with the three changes; overtaking first; hysteresis and persistence; Eq. (5.1) and the
  degenerate case; the semi-axes (2L = 3.14 m, L = 1.57 m, b = 1.25 m) and d_req = 2.5 m; the
  CRI with T_s and f_bow; DCPA centre to centre outside the CRI and the observation; Table 5.1;
  Algorithm 5.1 against Paper 3's Algorithm 1.
- Section 5.3: Eq. (5.5); what is held and why; clearing, re-engagement and release; the shared
  state for the observation and the reward.
- Section 5.4: Eqs. (5.6)-(5.10), d_clr = 1.7625 m; the two braking profiles and who reads
  which; the head-on stop that preserves the conflict; the responses; the reference widths as
  design reasoning, with no legal width and no width sweep.

## Corrections

### AE1. Section 5.1, Rule 8: the mapping of section 1a ([CHECK 1] resolved)

The rules cited are those embedded in the training baseline (`RULE9_SIGNIFICANCE.md` section 1a,
decision 2026-12-10), which also gives the mapping: 8(a) early action; 8(b) a large, readily
apparent alteration, resolved against path keeping by the reward; 8(d) keep clear until finally
past; 8(e) slow down when an alteration is not possible (`U_ref_eff` in the code).

Replace:

> - **Rule 8, action to avoid collision.** A give-way action must be large enough to count and must produce a pass at the required distance, $d_{req}$ = 2.5 m (Section 5.2), which encodes Rule 8(b) and 8(d); the reward charges action that is late or insufficient. Under Rule 8(e), slackening speed is a credited avoiding action where it would let the target pass clear (Section 5.4). Taking all way off is left to the runtime safety layer of Chapter 6, because the policy can stop the propeller but not reverse it (Section 3.2). Rule 8(a) enters only as timing pressure: the charge for insufficient action grows as the closest point of approach (CPA) nears.

With:

> - **Rule 8, action to avoid collision.** Action is to be taken early (8(a)): the charge for insufficient action grows as the closest point of approach (CPA) nears. It is to be large enough to be readily apparent (8(b)), which the reward weighs against path keeping, and to produce a pass at the required distance, $d_{req}$ = 2.5 m (Section 5.2). The own vessel keeps clear until the target is finally past (8(d)): the held encounter is not released until the vessels have passed and opened beyond $d_{req}$ (Section 5.3). Where an alteration is not possible, it slackens speed (8(e)), and the reward credits slowing where it would let the target pass clear (Section 5.4). Taking all way off is left to the runtime safety layer of Chapter 6, because the policy can stop the propeller but not reverse it (Section 3.2).

Facts used (5.1): replace the rule-scope row and the "Mapping of the sub-rules" row with:

> - Rule scope 8(a), (b), (d), (e); 9(a), (b), (d), (e); 13; 14 with an alteration only when the target is not already clear; 15 and 16 under the narrow-channel convention; 17(a)(i) with the hold penalty released in extremis; and the mapping of each sub-rule to the encoding: `RULE9_SIGNIFICANCE.md` §1a (decision 2026-12-10); `THESIS_FACTS.md` §3; `Ch05_BRIEF.md` §2. 8(d) to the release condition of Section 5.3, 8(e) to the slowdown credit of Section 5.4 (`U_ref_eff`): `src/reward/terms.py`; P3 rev. R Section 2.2.4.

### AE2. Section 5.1, Rule 9: the four sub-rules

Replace:

> - **Rule 9, narrow channels.** The own vessel keeps to the starboard side of the fairway, where the channel legs are stationed (Section 3.5), and does not impede; where room is lacking, the narrow-channel responses of Section 5.4 take precedence over the open-water alterations.

With:

> - **Rule 9, narrow channels.** The own vessel keeps its station on the starboard side of the fairway, where the channel legs are placed (9(a); Section 3.5). Being far below 20 m in length, it does not impede a vessel that can navigate only within the channel (9(b)), which anchors the crossing convention below. A target crossing the channel is treated as crossing it, not as a channel user, and so is not confined to the channel (9(d)). Overtaking within the channel follows the overtaking response of Section 5.4 (9(e)). Where room is lacking, the narrow-channel responses of Section 5.4 take precedence over the open-water alterations.

Add to Facts used (5.1):

> - 9(a) station: `src/corridor.py` (reference path offset to the Rule 9(a) station); 9(b) for the crossing class: `src/encounter.py` (class table and modification 1); 9(d) crossing targets not confined to the channel: `src/targets.py` (`UNCONFINED_CLASSES`); 9(e) with the overtaking class: `src/encounter.py` (class table); `RULE9_SIGNIFICANCE.md` §1a.

### AE3. Section 5.1, the crossing convention: the Rule 9(b) argument and "narrow" for this vessel

The brief (section 2, COLREGs wording) asks for the Rule 9(b) anchor with both qualifications,
stated without a rule number, and for "narrow" defined for the vessel. The basin's navigable
width is 10 m less an inset of 0.40 m on each side (`src/constants.py`,
`BASIN_NAV_INSET_M`), 9.2 m.

Replace:

> One convention departs from the open-water roles. In open water, the own vessel would give way to a crossing target from starboard and stand on for one from port. The formulation instead adopts a narrow-channel convention: the own vessel gives way to a crossing target from either side and passes astern of it, because it should not impede a vessel that can navigate safely only within the channel. The convention holds in the basin as well as in channels, since the required turn depends only on the class and the side; at 20 vessel breadths, the basin is itself narrow in the geometric sense used here (Section 3.5).

With:

> One convention departs from the open-water roles. In open water, the own vessel would give way to a crossing target from starboard and stand on for one from port. The formulation instead adopts a narrow-channel convention: the own vessel gives way to a crossing target from either side and passes astern of it. The convention is anchored in Rule 9(b), under which a vessel of less than 20 m in length shall not impede the passage of a vessel that can safely navigate only within a narrow channel or fairway {International Maritime Organization, 1972}; the vessel of this thesis is far below 20 m. Two qualifications go with it. Not impeding is a duty to act early and leave room for the other vessel, which the formulation implements as giving way. The other vessel keeps its own duties under the rules, and the formulation simplifies by placing the whole burden on the own vessel. Rule 9 gives no width for a narrow channel, so this thesis calls a channel narrow for the vessel when the vessel cannot reverse its course in it by a steady turn: about 10.5 m for the model (Section 3.4). Nearly all the channels of the test set, 6.85-10.58 m wide, are narrower, and so is the basin, whose navigable water is 9.2 m wide (Section 3.5). The convention therefore holds in the basin as well as in channels, and the required turn depends only on the class and the side.

Replace:

> The convention is adopted, not derived from the rules, and its effect is not measured, because no comparator keeps the open-water roles (Chapter 9).

With:

> The convention is an adopted reading of the rules, not one they prescribe, and its effect is not measured, because no comparator keeps the open-water roles (Chapter 9).

Facts used (5.1): replace the two convention rows (narrow-channel convention; convention in the basin) with:

> - Convention anchored in Rule 9(b) (vessel under 20 m not to impede a vessel that can safely navigate only within a narrow channel or fairway), with the two qualifications stated without a rule number: `Ch05_BRIEF.md` §2; `RULE9_SIGNIFICANCE.md` §1 point 3; `THESIS_FACTS.md` §3; Rule 9(b) wording checked against the IMO summary page (`REFERENCES.md` §3, Rule 9 sources).
> - "Narrow" for the vessel: unable to reverse course by a steady turn; diameter about 10.5 m; test-set channels 6.85-10.58 m: Chapter 3 draft v9 Section 3.4; `RULE9_SIGNIFICANCE.md` §1 point 4. Basin navigable width 9.2 m (10 m less 2 × 0.40 m): `src/constants.py` (`BASIN_NAV_INSET_M`); `RULE9_SIGNIFICANCE.md` §1 point 4.
> - Convention applies in the basin as well as in channels; σ set by class and side only: P3 rev. R Table 2 and Algorithm 1; `src/colregs/context.py` (`_TURN_SENSE`).

Update the Section 5.1 word count (budget now 1,100).

### AE4. Section 5.2: whose domain ([CHECK 2] resolved)

The code settles it: the domain is the own vessel's, centred on it and oriented by its heading.
`cpa_cri.distance_to_domain(p_os, heading_os, p_ts)` takes the target's bearing from the own
vessel's heading, and the domain margin of the reward and the intrusion metric do the same
(`src/env.py`). The classification, by contrast, uses the path tangent (`heading_cls` in
`src/colregs/context.py`). So α in Eq. (5.2) is measured from the heading, not from the path
tangent, and the wording "the target's domain" in Paper 3 and in Chapters 3 and 4 is wrong
(corrected in `Ch03_v9_corrections.md` and `Ch04_v8_corrections.md`).

Replace:

> Separation from the target is measured to an asymmetric domain rather than to the hull, with semi-axes

With:

> Separation from the target is measured to an asymmetric domain around the own vessel rather than to its hull, with semi-axes

Replace:

> The domain belongs to the own vessel, and the target's centre is kept outside it [CHECK 2].

With:

> The domain belongs to the own vessel, and the target's centre is kept outside it. It turns with the own vessel, so the bearing α in Eq. (5.2) is taken from the own vessel's heading, not from the path tangent used for the classification.

Facts used (5.2), the "Domain on the own vessel" row: replace "See [CHECK 2]." with "Bearing from the own heading: `src/cpa_cri.py` (`distance_to_domain`, `domain_scale`); `src/colregs/context.py` (`heading_os_deg` for the domain, `heading_cls` for the class); `src/env.py` (domain margin)." Remove [CHECK 2] from the open items.

### AE5. Section 5.4, overtaking ([CHECK 3] resolved)

The required turn sense is −1 for every overtaking encounter (`_TURN_SENSE` in
`src/colregs/context.py`: "pass to PORT of the target, then regain starboard"), and the reward
charges a turn against σ. Paper 3 Table 3's "pass on either side" in a wide channel does not
match the code. The draft's pass to port stands.

Replace:

> and if that pass is not feasible it holds astern of the target at its speed [CHECK 3].

With:

> and if that pass is not feasible it holds astern of the target at its speed. The formulation requires the pass to port in wide water too.

Add to Facts used (5.4): "Overtaking σ = −1 in every case, wide water included: `src/colregs/context.py` (`_TURN_SENSE`); P3 rev. R Table 2. Paper 3 Table 3 ("either side" in a wide channel) not followed." Remove [CHECK 3] from the open items.

### AE6. Section 5.4, the reference widths ([CHECK 4] resolved)

The widths are design reasoning and are kept as Paper 3 states them, but their wall margin is
measured from each vessel's track, whereas Eq. (5.8) measures c_wall from the hull side. The
text should say so, so that the two 0.65 m figures are not read as one convention.

Replace:

> The same geometry, with b = 1.25 m and 0.65 m from each vessel's track to the wall, gives reference widths

With:

> The same geometry, with b = 1.25 m and 0.65 m from each vessel's track to the wall (a simpler margin than the room test's, which Eq. (5.8) measures from the hull side), gives reference widths

Replace:

> and overtaking about W ≈ 4.26 m (8.5 breadths), the head-on width with a margin for pose drift while abreast [CHECK 4].

With:

> and overtaking about W ≈ 4.26 m (8.5 breadths), the head-on width with a margin for pose drift while abreast.

Remove [CHECK 4] from the open items.

## Not changed

- [NEW REF] for the ship-domain review stays until {Szlapczynski, 2017} is checked for
  compressed domains in confined water.
- Paper 3 Table 3 in prose: accepted; the table numbers of the brief stand.
- "The training channels, down to 3.5 m": a fact of the curriculum (Section 3.9), not a test
  result.

## Instruction

Apply AE1-AE6 to v1, update the header note and the open items, and save as
`D\Ch05_colregs-encounters_v2.md`. Then draft Sections 5.5-5.6 (group 2 of the brief) in the
same file.
