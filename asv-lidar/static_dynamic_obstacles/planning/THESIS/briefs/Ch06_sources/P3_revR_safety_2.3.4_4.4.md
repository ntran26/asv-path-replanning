# Paper 3 rev. R (9 Dec 2026): the runtime safety layer

Extracted verbatim from `briefs/Ch05_sources/P3_revR_Sections2.2-2.3_3_4_6.md` (Sections 2.3.4
and 4.4, with Algorithm 3, Table 7 and Table 13), and the two sentences of Section 6 that concern
the layer. Paper 3's [n] map to keys through `REFERENCES.md` ([68] = `{de Boer, 2005}`).

#### 2.3.4. Runtime safety layer

Taking all way off is assigned to an engineered runtime safety layer, separate from the policy and the only element that can reverse the propeller; the policy can only slacken speed. The layer aims to reduce the own ship's collisions and has two parts (Algorithm 3, Table 7). A predictive safety filter acts at every decision with a hazard in reach: it rolls out the policy's command and a bank of alternative first commands, each followed by recovery maneuvers, on the identified vessel model with its rudder delay and servo lag, keeps the policy's command when it passes with margin, and otherwise issues the passing command closest to it or a plan found by cross-entropy search [68]. A permanent emergency stop, full astern with the rudder centered, is committed only at a decision without a checked plan, when every tested sequence makes contact within a short window under both a weak and a strong model of reverse thrust.

The layer has its own perception from onboard estimates only, leaving the policy's observation unchanged: a motion observer on the identified model, static returns remembered until fresh rays pass through them, target hypotheses admitted on observed motion and kept for a bounded time when a track is lost, and partly seen hulls completed from their axis of motion. Its banks, horizons, and models are finite, so it gives no guarantee and is evaluated empirically (Section 4.4). It is off during training and in every result for the learned policy outside Section 4.4, and its interventions are never attributed to the policy; when it acts, the overridden commands are recorded as the executed action in the next observation. In the field trials it runs in shadow mode, deciding and logging at every decision step without commanding the vessel, and an operator stop is the physical safety (Section 5.1).

| Algorithm 3: Runtime safety layer |
|---|
| Require: aπ: the policy's command [aδ, an] 𝒮, H: the layer's own snapshot (Section 2.3.4) and the actuator history Π, stop: the stored plan, if any, and the stop flag Ensure: a, stop: the executed command and the stop flag Function: SafetyLayer(aπ, 𝒮, H, Π, stop) 1:if stop then return (0, full astern) 2:if no hazard is in reach then return aπ    ▷ Table 7 3:for each first command a1 ∈ 𝒜 and recovery r ∈ ℛ do    ▷ Table 7 4:roll out a1 for T1, then r to Th, on the identified model from H 5:pass(a1) ← hard gaps kept and terminal run-out clear for some r 6:clr(a1) ← smallest gap over the rollout 7:if pass(aπ) and clr(aπ) ≥ ckeep then return aπ 8:if some a1 passes then 9:a ← the nearest passing a1 to aπ with clr ≥ min(ckeep, clrbest − ctol) 10:Π ← plan of a; return a 11:Π ← CrossEntropySearch(𝒮, H)    ▷ Table 7 12:if Π passes then return its first command 13:for each a1 ∈ 𝒜′, continuation k ∈ 𝒦, and reverse-thrust model m do 14:tc(a1, k, m) ← time to contact within Tstop 15:if max tc ≤ Tstop then stop ← true; return (0, full astern) 16:return the next command of Π while it holds, else aπ |

Table 7. Parameters of the runtime safety layer.

| Quantity | Value |
|---|---|
| Hazard in reach | a track within 7 m; a static return within 7 m and not more than 1 m astern of the own ship's position; the boundary within 1.5 m |
| Filter rollout T1, Th | first command held 1 s, then the recovery to 8 s, on the identified model with its rudder delay and servo lag; target hulls moved at constant velocity |
| First commands 𝒜 | the policy's command; rudder {−1, −0.5, 0, 0.5, 1} × propulsion {floor, cruise, ceiling}; a command that rejoins the path; with a track within 7 m, full astern at rudder {−1, 0, 1} |
| Recoveries ℛ | hard port or hard starboard at cruise for 2 s, then the rudder centered; the rudder centered at the propulsion floor; with a track within 7 m, full astern at rudder {−1, 0, 1} |
| Hard gaps (hull inflated by its 0.15 m margin) | 0.05 m to static returns, 0.02 m to the map boundary, 0.10 m to target hulls |
| Terminal run-out | a hull still moving faster than 0.10 m/s at 8 s needs a clear run ahead of static returns of 2.0 m, or 3 s at its final speed if shorter |
| Policy kept ckeep | when its command passes with clearance ≥ 0.15 m |
| Selection ctol | nearest to the policy's command by rudder difference² + 2 × propulsion difference² (full astern counted as −1.5), among the commands with clearance ≥ min(0.15 m, best clearance − 0.20 m) |
| Search | cross-entropy method [68], 3 rounds × 64 sampled sequences, 8 elites |
| Stop: when tested | only at a decision without a checked plan |
| Stop: first commands 𝒜′ | the policy's command, the command the filter would issue, the grid of 𝒜, and the full-astern commands |
| Stop: window Tstop | 2.5 s (5 decisions) |
| Stop: continuations 𝒦 | hold the command; stop; turn, then stop; turn, cruise, then stop |
| Stop: reverse thrust | weak, 25 % efficiency with 0.75 s delay; strong, 50 % with no delay (sequences that brake) |
| Stop: contact | the hull inflated by 0.15 m, the geometry by which a collision is scored, leaving the map boundary or overlapping a target's hull on its constant-velocity track; remembered static returns are not part of the test |
| Stop: action | full astern with the rudder centered for the rest of the episode |


---

### 4.4. Runtime safety layer

The deployed policy runs the 1,000 test episodes with the layer off and with it on, and nothing else changes. After a stop, every target brakes in a straight line at 0.471 m/s² until it is at rest, a convention of this evaluation, and the episode ends as stopped once the own ship is still (at most 0.05 m/s and 1°/s) and every target has stopped; a target that still strikes the stopped own ship is counted apart, and that count depends on the braking convention. The layer was chosen on the validation set, but the test set had been used during its development, so its test-set figures are not a fully held-out estimate.

Table 13. Runtime safety layer on the test set (deployed policy; 1,000 episodes).

| Metric | Layer off | Layer on |
|---|---|---|
| Own-vessel collisions | 135 (0.135) | 70 (0.070) |
| — with a static obstacle / the boundary / the target | 70 / 12 / 53 | 45 / 17 / 8 |
| — decoupled / coupled | 46 / 89 | 18 / 52 |
| Goals | 865 | 868 |
| Stopped | — | 52 |
| Target strikes on the stopped own ship | — | 9 |
| Timeouts | 0 | 1 |
| Decisions with a changed command | — | 0.089 |
| Episodes with a changed command | — | 0.361 |

Every episode has exactly one outcome (868 + 70 + 9 + 52 + 1 = 1,000); the changed decisions include every decision held after a stop.

With the layer, own-vessel collisions fall from 135 to 70 (Table 13), mainly target and obstacle collisions, whereas boundary collisions rise. Paired by episode, of the 135 episodes that end in an own-vessel collision without the layer, 39 reach the goal with it, 32 end stopped, 3 end with the target striking the stopped own ship, and 61 still end in a collision; of the 865 goals, 829 remain goals, 20 become stops, 9 own-vessel collisions, 6 target strikes, and 1 a timeout. The layer's purpose is fewer collisions, not more goals. On the validation set (270 episodes), own-vessel collisions fall from 53 to 24 and goals rise from 217 to 222, with 23 stops, and the layer changes 13.5 % of the decisions, 4.6 % outside the episodes that end in a stop.

---

---

## From Section 6

Section 6.1: The runtime safety layer lowers own-vessel collisions from 135 to 70 while goals stay at 865–868 (Table 13), removing about half of the collisions without the policy's success depending on it.

Section 6.2: The safety layer's test-set figures are not fully held out, its finite banks and models give no guarantee, and its count of target strikes depends on the braking convention.
