# Chapter 3 draft v11: corrections (2026-12-11)

Checked: `D\Ch03_vessel-simulation-learning_v11.md`, against:
- the seven-chapter structure of 2026-12-11 (`Renumbering_2026-12-11.md`);
- Chapter 6 draft v4, Section 6.1 (`D\Ch06_field-validation_v4.md`);
- the Referencing manager's notes;
- `REFERENCES.md`.

Corrections are numbered AU1-AU5.

**The thesis now has seven chapters:**
- the runtime safety layer is Section 5.9 of Chapter 5;
- the deployment bridge is Section 6.1;
- the field chapter is Chapter 6;
- the discussion is Chapter 7.

## Corrections

**AU1. Chapter numbers.** Change only the numbers; the sentences around them stay.

| Line | Replace | With |
|---|---|---|
| 9 | "on which Chapters 4–8 run" | "on which Chapters 4–6 run" |
| 16 (facts) | "Chapters 4-8 run on Chapter 3" | "Chapters 4-6 run on Chapter 3" |
| 34 | "are described with the deployment bridge in Chapter 7." | "are described with the deployment bridge in Section 6.1." |
| 109 | "only the runtime safety layer of Chapter 6 can command astern" | "only the runtime safety layer of Section 5.9 can command astern" |
| 174 | "only the runtime safety layer uses it (Chapter 6)" | "only the runtime safety layer uses it (Section 5.9)" |
| 305 | "none of the same 1,085 frames was stale in replay (Chapter 7)" | "none of the same 1,085 frames was stale in replay (Section 6.1.3)" |
| 460 | "The runtime safety layer of Chapter 6 was off throughout training" | "The runtime safety layer of Section 5.9 was off throughout training" |
| 512 | "the runtime safety layer is off in every result outside Chapter 6" | "the runtime safety layer is off in every result outside Section 5.9" |
| 542 (facts) | "Safety layer off in every result outside Chapter 6" | "Safety layer off in every result outside Section 5.9" |

Every "Chapter 8" → "Chapter 6". This covers lines 178, 180, 203, 211, 226, 247, 350, 363, 468,
552 and 557; in a facts list the same change applies.

**AU2. The pose source (Section 3.1, line 28, and its facts list, line 51).**

The text gives the pose as a registration of the scan to a map on surveyed features, from P3
rev09Dec Section 5.1. Chapter 6 draft v4 Section 6.1.3 records something different:
- the vessel offers two pose sources, its SLAM pose and the filtered odometry of its extended
  Kalman filter;
- the source and the frame are chosen before the trials;
- the ROS pose is that of the hull's reference frame.

Replace:
> The vessel's pose is estimated by registering the scan to a map of the basin anchored on surveyed fixed features of the facility, so that the vessel and its navigable boundary are expressed in the same map frame [PENDING: S1, whether the localisation reports the hull reference point or the LiDAR position].

With:
> The vessel's pose is estimated onboard, either by simultaneous localisation and mapping (SLAM) against a map of the basin or as the filtered odometry of an extended Kalman filter; the source, and whether the frame is registered on surveyed fixed features of the facility or anchored at the start of the path, are chosen before the trials (Section 6.1.3). Either way, the vessel and its navigable boundary are expressed in one frame [PENDING: whether the vessel's hull reference point is the simulator's reference point (Section 6.1.3)].

The next sentence, "The earlier trials took the pose from laser odometry instead {Tran, 2026}[Drones].", stays.

In the facts list of 3.1, replace the bullet at line 51 ("- Pose by registering the scan to the map on surveyed fixed features; navigable polygon in the map frame: P3 rev09Dec Section 5.1.") with:
> - Pose from the vessel's SLAM (`/map_odom`) or the EKF's filtered odometry (`/odometry/filtered`); frame anchored at the path start or registered on the landmark survey; both chosen before the trials; the ROS pose is the hull's (`base_link`), and whether it is the simulator's reference point is open: Chapter 6 draft v4 Section 6.1.3; `briefs/Ch07_sources/Ch07_bridge_record.md` §1 and §3. This replaces the scan-to-map registration of P3 rev09Dec Section 5.1 (Chapter 6 draft v4, notes for the candidate). Navigable polygon in the map frame: P3 rev09Dec Section 5.1.

If SLAM is not yet expanded earlier in Chapter 3, keep the expansion as written above; if it is,
write "SLAM".

**AU3. Source of the stale-frame figure (Section 3.6, facts list, line 332).**

The figure 443 of 1,085 is cited to the brief only.

Replace:
> `Ch03_BRIEF.md` §2 (from `src/constants.py`).

With:
> `src/constants.py` (`MEASURED_POSE_STALE_PROB` = 0.408, "the old bridge: 443 of 1,085 frames", and `POSE_STALE_PROB` = 0.0 with its comment: synchronisation added afterwards, 0 of 1,085 stale in replay, 6 ms worst added latency); Chapter 6 draft v4 Section 6.1.3.

**AU4. The library default (Section 3.8, line 373).**

The target entropy of −2 is cited to Haarnoja, but "the library default" refers to
Stable-Baselines3, which is `{Raffin, 2021}` in `REFERENCES.md`.

Replace:
> towards a target entropy of −2, the negative of the action's dimension, which is the library default {Haarnoja, 2018}[SAC applications].

With:
> towards a target entropy of −2, the negative of the action's dimension {Haarnoja, 2018}[SAC applications], which is the library default {Raffin, 2021}.

Add to the facts list of 3.8:
> Target entropy −dim(a) as the Stable-Baselines3 default: `{Raffin, 2021}` (Referencing manager, 2026-12-10).

**AU5. Storn is no longer new (Section 3.3, line 167, and its facts list, line 191).**

`{Storn, 1997}` is now in `REFERENCES.md`.
- **Line 167:** replace "differential evolution {Storn, 1997} [NEW REF]" with "differential
  evolution {Storn, 1997}".
- **Line 191:**
  - Replace: "- {Storn, 1997} [NEW REF]: Storn, R.; Price, K. Differential evolution … Checked 2026-12-09."
  - With: "- `{Storn, 1997}`, in `REFERENCES.md`."
  - The rest of the bullet stays: "The fit uses this scheme (`bluefin/fit_model.py`: population
    64, F = 0.7, CR = 0.9): `Ch03_v1_corrections.md` R6."

## Not changed

- **"P3 rev. R Section 6.x" and "P3 rev09Dec Section 5.1"** are Paper 3's numbering and stay.
- **Eq. (3.3c).** In the Word build it runs into its number, because it is wider than the space
  between the centre and right tab stops. This is fixed at typesetting in Word, not in the draft.
- **`{Tran, 2026}[Drones]` and `{Tran, 2026}[ICMCR]` stay as written.** They are told apart when
  the EndNote library is built, for the whole thesis at once.

## Instruction

Apply AU1-AU5 to v11 and save as `D\Ch03_vessel-simulation-learning_v12.md`.
- Header: "Draft v12, 11 December 2026".
- Add `Ch03_v11_corrections.md` (AU1-AU5) to the list of corrections applied.
- Update the word count of Section 3.1 for AU2.
- No other change.
