# Chapter 3 draft v8: corrections (2026-12-10)

Scope: two targeted corrections to `D\Ch03_vessel-simulation-learning_v8.md`, not a full check
of v8. AA1 is the speed error found while checking Chapter 4; AA2 follows the decision of
2026-12-10 to state the significance of narrow channels and Rule 9 (`P\RULE9_SIGNIFICANCE.md`,
point 4).

## Corrections

### AA1. The deployed policy does not cruise at 0.558 m/s

The cruise setting, 6 RPM, gives the reference speed of 0.558 m/s; the deployed policy chooses
its own speed and travels faster. Its mean speed on the test set is 0.749 m/s (`THESIS_FACTS.md`
section 2; Paper 3 Section 4.1; Chapter 4 draft v7 Section 4.7.2). The Froude number in line 32
stays, because it is stated at the cruise speed.

Line 30. Replace:

> and the deployed policy cruises at about 0.56 m/s.

With:

> and the cruise setting gives a reference speed of 0.558 m/s, which the deployed policy exceeds: its mean speed on the test set is about 0.75 m/s (Section 4.7.2).

Line 57. Replace:

> - Cruise about 0.56 m/s: `THESIS_FACTS.md` §2.

With:

> - Reference speed 0.558 m/s at the cruise setting; deployed policy's mean speed on the test set 0.749 m/s: `THESIS_FACTS.md` §2; Chapter 4 draft v7 Section 4.7.2.

Line 178. Replace:

> The deployed policy cruises at 0.558 m/s, at 6 RPM, so manoeuvring at the operating speed is an extrapolation of the identified model.

With:

> The cruise setting is 6 RPM (0.558 m/s), and the deployed policy travels at about 0.75 m/s on the test set, below the 12 RPM of the identification logs, so manoeuvring at the operating speed is an extrapolation of the identified model.

Line 200. Replace:

> - Policy cruises at 0.558 m/s (6 RPM); extrapolation; tested on the vessel:

With:

> - Cruise setting 6 RPM (0.558 m/s); deployed policy about 0.75 m/s on the test set (`THESIS_FACTS.md` §2); extrapolation; tested on the vessel:

Line 549 (chapter summary). Replace:

> the deployed policy cruises at 6 RPM, so its manoeuvring rests on an extrapolation

With:

> the deployed policy operates below the 12 RPM of the identification logs, at about 0.75 m/s in simulation, so its manoeuvring rests on an extrapolation

### AA2. Section 3.4: the turning diameter as the operational meaning of "narrow"

Rule 9 gives no width, so the thesis defines "narrow" for this vessel: a channel is narrow when
the vessel cannot reverse its course in it by a steady turn. The diameter is 2 × 3.05 × 1.725 m
= 10.52 m, given as about 10.5 m (doubling the rounded 5.3 m would give 10.6 m). The test-set
channels are 6.85-10.58 m, so nearly all are narrower. The qualification matters: the radius is
a prior of the model, and the February turns suggest that the real vessel turns more tightly.

Line 209. Replace:

> and the fit settled at 3.05 L, or 5.3 m (Section 3.3).

With:

> and the fit settled at 3.05 L, or 5.3 m (Section 3.3). The model's steady turning diameter is therefore about 10.5 m. Because Rule 9 sets no width for a narrow channel, this diameter gives "narrow" its operational meaning in this thesis: a channel is narrow for the vessel when the vessel cannot reverse its course in it by a steady turn, and nearly all the channels of the test set, 6.85-10.58 m wide, are narrower than this diameter (Chapter 5). The meaning holds for the model on which the policy was trained; the vessel itself appears to turn more tightly, as the next paragraph shows.

After line 221 (facts used), add:

> - Steady turning diameter 2 × 3.05 × 1.725 m = 10.52 m; "narrow" defined operationally as unable to reverse course by a steady turn; Rule 9 gives no width; test-set channels 6.85-10.58 m: `RULE9_SIGNIFICANCE.md` §1, point 4; `THESIS_FACTS.md` §3; `Ch04_run1_static_eval.md` §1.

Update the word count of Section 3.4 (about 440).

## Instruction

Apply AA1-AA2 to v8, update the header note, and save as
`D\Ch03_vessel-simulation-learning_v9.md`. No other change.
