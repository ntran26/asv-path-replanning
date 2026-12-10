# Chapter 5 draft v2: corrections (2026-12-10)

Checked: `D\Ch05_colregs-encounters_v2.md`. AE1-AE6 are applied exactly to Sections 5.1-5.4.
The new Sections 5.5-5.6 were checked against Paper 3 rev. R Sections 2.3.1-2.3.3, Tables 4-6
and Algorithm 2 (`briefs/Ch05_sources/P3_revR_Sections2.2-2.3_3_4_6.md`), and against the code
where the sources leave a point open (`src/observation.py`, `src/colregs/context.py`,
`src/reward/terms.py`, `src/constants.py`).

## What checked out

- Section 5.5: the target reaching the policy twice; the tracker (breakpoint threshold, at
  least four points, 0.70 m gate = 2.5 × 0.558 m/s × 0.5 s, confirm after two hits, coasting
  up to 1.5 s, the 2 s free-space window); the bias towards under-detection and the 28-33 %
  figure; the 16 target features and their encodings (16 m scale, U_s = 1.116 m/s, DCPA clip
  12.8 domain half-breadths, TCPA clip 40 s); the presence bit and its reason; the 14
  encounter features; the coasting test in the observation against the full-astern stop in
  the reward (`R2_SLOWDOWN_TEST = "stop"`); the 42 + 28 split of the network inputs.
- Section 5.6, against `src/reward/terms.py` and `src/constants.py`:
  - weights 12.5 and 9.0 (2.50 and 1.80 × 5.0); in-group weights 0.55, 0.55, 0.40, 0.45, 0.50;
  - Eq. (5.13): deadbands 0.02 rad/s and 5°, scales 0.2 rad/s and 20°, weight max(ρ, ρ_pk)
    (`V_PORT_LATCHED_RHO = True`); the heading part is not gated on room
    (`V_PORT_HEADING_NEEDS_ADMISSIBLE = False`), as the draft has it;
  - Eq. (5.14): crossing and overtaking only, cone 67.5°;
  - Eq. (5.15): head-on, and overtaking only with A_port = 1;
  - Eq. (5.16): scales 0.05 rad/s and 0.10 m/s, the growing speed part to a cap of 3
    (`V_HOLD_GROWS = True`), zero in extremis;
  - Eq. (5.17): credit per 0.167 m/s and per 20°, the heading credit when the turn is feasible
    or slowing cannot clear, horizon 15 s;
  - Eq. (5.18): R-5 (overtaking without the port pass: max(U_TS, 0.20 m/s), existence cost
    suspended) and R-2 (give-way, turn not feasible, stop clears: 0.4 U_ref);
  - smoothness relaxed to 0.25 for 4 steps (2 s);
  - 9 × 20 = 180 < 300; the scripted-turn check (61 higher, either side).

## Corrections

### AH1. Section 5.5: the reference of the angle features ([CHECK 5] resolved)

`slot_features` in `src/observation.py` reads α and c from the encounter context, where
`cpa_products(p_os, v_os, heading_os_deg, ...)` computes them from the own vessel's heading
(`src/colregs/context.py`). The path tangent enters only the classification. The features
therefore share the domain's reference, not the classifier's.

Replace:

> - the relative bearing α and the heading-crossing angle c, each as its sine and cosine [CHECK 5];

With:

> - the relative bearing α and the heading-crossing angle c, both measured from the own vessel's heading, as for the domain, and not from the path tangent of the classification, each as its sine and cosine;

Add to Facts used (5.5): "α and c in the target features from the own heading: `src/observation.py` (`slot_features`, reading `ctx.alpha` and `ctx.ct`); `src/colregs/context.py` (`cpa_products` with `heading_os_deg`; `heading_cls` for the class only)." Remove [CHECK 5] from the open items.

### AH2. Table 5.2: the rule column ([CHECK 6] resolved)

The assignment is accepted, with two changes so that each row matches the mapping of
`RULE9_SIGNIFICANCE.md` §1a. The bow-crossing term charges the crossing ahead that Rule 15
asks the give-way vessel to avoid; under the convention it applies from either side. R-5 is
the overtaking case in a channel without room, so 9(e) belongs with 13 there, and R-2 is the
8(e) slowdown.

In the bow-crossing row, replace:

> | 15–16 (pass astern); 13 |

With:

> | 15, 16 (no crossing ahead, from either side); 13 |

In the speed-reference row, replace:

> | 8(e); 13 |

With:

> | 8(e) (R-2); 13, 9(e) (R-5) |

In the caption, replace:

> Rules as encoded [CHECK 6].

With:

> Rules as encoded (Section 5.1); the assignment of each term to a rule is this thesis's reading, since Paper 3 assigns none.

Facts used (5.6), last row: replace "See [CHECK 6]." with "Checked against the mapping of `RULE9_SIGNIFICANCE.md` §1a (`Ch05_v2_corrections.md` AH2)." Remove [CHECK 6] from the open items.

### AH3. Section 5.5, tracking paragraph: one pose per step

Replace:

> One estimate of the own pose per decision feeds every step,

With:

> One estimate of the own pose per decision feeds every computation of that step,

Remove the second of the two blank lines before "**Target features.**".

## Not changed

- Schmidt's "spirit of the COLREGs" in Section 5.1: optional in the brief and not needed;
  leave it out. The statement that no legal width is claimed is already made in Section 5.1
  ("Rule 9 gives no width for a narrow channel", AE3) and in Section 5.4.
- Paper 3 Figure 3 is not drawn in Section 5.5: accepted; the brief's figure numbers stand.
- [NEW REF] for the ship-domain review: still open.
- The 17(b) wording: Section 5.6 says the hold term is released in extremis and adds no
  stand-on manoeuvre, without citing 17(b), which stays out of scope (`RULE9_SIGNIFICANCE.md`
  §1a). Keep it so.

## Instruction

Apply AH1-AH3 to v2, update the header note, the open items and the word counts, and save as
`D\Ch05_colregs-encounters_v3.md`. Then draft Section 5.7 (group 3 of the brief, results) in
the same file.
