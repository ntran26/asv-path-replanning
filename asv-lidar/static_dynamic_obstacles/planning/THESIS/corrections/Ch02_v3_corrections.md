# Chapter 2, v3 corrections (Section 2.4), 2026-12-09

Fact check of `Ch02_literature-review_v3.md`: corrections L1-L6 to Section 2.3 and the new
Section 2.4, checked against Paper 3 Sections 1.1-1.2, `REFERENCES.md`, `THESIS_FACTS.md`,
`THESIS_PLAN.md` and the Goodwin record. Apply the corrections below exactly and save v4. Line
numbers refer to v3. Everything not listed here was checked and stands.

Section 2.3: L1-L6 are applied as written. No further change.

## Corrections

**M1. Ship domain: marker resolved, shape claim removed (line 498-502).** Checked on Cambridge
Core (`REFERENCES.md`, {Goodwin, 1975}): Goodwin defines the domain as the sea around a ship that
the navigator would like to keep free of other ships and fixed objects, and determined its
dimensions from radar-simulator studies and North Sea traffic surveys. No checked source states
that the shape differs fore, aft and abeam; the project's fore, aft and lateral constants belong
in Chapter 5, not in the review.
- Replace: "The safety margin that a vessel keeps from others is commonly expressed as a ship
  domain, a concept examined statistically by Goodwin {Goodwin, 1975} and since developed into
  a range of models and applications, which Szlapczynski and Szlapczynska {Szlapczynski, 2017}
  reviewed. A domain describes the water around a vessel that other vessels should keep out of
  [CHECK: verify definition in {Goodwin, 1975}], and its shape can differ fore, aft and abeam."
- With: "The safety margin that a vessel keeps from others is commonly expressed as a ship
  domain. Goodwin {Goodwin, 1975} described it as the sea around a ship that the navigator would
  like to keep free of other ships and fixed objects, and determined its dimensions from
  radar-simulator studies and traffic surveys in the North Sea. The concept has since been
  developed into a range of models and applications, which Szlapczynski and Szlapczynska
  {Szlapczynski, 2017} reviewed."

**M2. Confined water and the domain (line 503-505).** As written, the condition compares the
domain with the distance from the vessel to the nearest boundary, but the domain is kept clear
of other vessels; the constraint arises when a channel is too narrow for a passing vessel to stay
outside it. The sentence stays as design reasoning without a citation.
- Replace: "Confined water constrains the domain from outside: when the width between the vessel
  and the nearest boundary is smaller than the domain, the domain cannot be kept clear by any
  manoeuvre, and a formulation must either compress it or accept intrusions."
- With: "Confined water constrains the domain from outside: when a channel is too narrow for a
  passing vessel to stay outside the domain, no manoeuvre keeps the domain clear, and a
  formulation must either compress it or accept intrusions."

## Facts used and markers

- Update rows 17-20 of "Facts used (Section 2.4)": row 18 to the checked Goodwin record
  (`REFERENCES.md`, {Goodwin, 1975}); remove row 19; row 20 to M2, still design reasoning.
- Remove the Goodwin item from "Open markers (Section 2.4)". Keep the note that the confined-water
  sentence is design reasoning. The two Section 2.2 [CHECK]s (Breivik 2004, Fossen 2003) stay.

## Checked and correct

Paper 3 Section 1.1: Negenborn et al., the coupled requirements, the blocked course alteration,
the restricted-water citations, the interaction of encounter rules with timely action and
narrow-channel navigation, Rule 9 and the duty not to impede, interpretive choices as a source
of error, operational bounds not establishing Rule 9. Paper 3 Section 1.2: Hagen et al.,
Sánchez-González et al., Burmeister and Constapel (2 of 48; rule coverage and narrow channels),
Hansen et al. ("Rule 9 compliant" from its title), Kim et al. 2024, Paulig and Okhrin, Hao et
al. 2024, Waltz et al. 2025, Krasowski and Althoff, Vain et al., the reward-against-enforcement
distinction, and the open question on clearance, speed and holding astern. The four situations
named match the brief and `THESIS_FACTS.md` (COLREGs scope). Chapter 5 holds the ship domain
and Chapter 6 the safety layer (`THESIS_PLAN.md` section 3); the safety layer is never credited
to the policy. Length: 1,170 words against 1,200.
