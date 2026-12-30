# The heading corrected by the pool walls during the run (`--correct-heading`), 2026-12-30

On 2026-11-26 the heading of `/odometry/filtered` drifted by 3.3 / 10.7 / 20.7 deg in 60 s (median / 95 % / largest,
`../heading_check_20261126/RESULTS.md`). The option follows the pool walls in the scan from SPACE on and takes that drift out. It is off
by default; the heading source is chosen after the calibration sessions.

## What it does

- **Correction.** Once per decision: wall heading minus received heading, the median over the last six decisions. The walls give a heading up to
  90 deg; the value nearest to the present correction is taken.
- **Start.** As with `--heading walls`, whichever `--heading` is given: the correction is absolute, so a reset with the bow off the
  pool's axis is corrected too, and `READY` needs the walls. The two give the same run.
- **Position.** x and y never jump: the frame is turned about the vessel's present place.
- **Surge, sway, yaw rate** do not contain the correction.
- **Kept, counted and shown** when the walls cannot be followed: no fresh heading, no walls, fewer than 4 of 6 scans with walls, or scatter.

### Which quantities have to be turned

| Source of x and y | Course of the steps against the topic's own heading | against the wall heading | Therefore |
| --- | --- | --- | --- |
| `/odometry/filtered` | -0.9 deg | -23.6 deg, at a heading error of -22.8 deg | the steps turn with the odometry's own heading: heading and steps are corrected, surge and sway stay as they are |
| `/map_odom` | +0.1 deg | (minus the odometry's heading: -61 deg, the angle between the frames) | the steps do not follow the odometry: only the heading is corrected, surge and sway are resolved along the corrected heading |

Two independent checks of the second row:

- *Sway under way.* A vessel under way moves nearly along its bow. The angle of the own motion off the bow is 7.3 deg without the correction and
  4.5 deg with it (35 decisions); on the odometry's own steps it is 4.3 deg.
- *Wall distances.* On the vessel's own logs the steps of `/map_odom` were turned by the correction on purpose. The position against
  the distances to the walls became worse in two of three logs (D0-5 0.10 to 0.15 m, D0-6 0.05 to 0.07 m, change over 60 s,
  median) and better in one (D0-4 0.34 to 0.24 m).

For the odometry's x and y the wall distances decide nothing on the 65 and 72 s kept here: too few scans show both walls of a pair.
The whole bag shows it across the pool (section f).

### The limits

| Value | Reason |
| --- | --- |
| 6 decisions | the 3 s of the method tried on the bag |
| at least 4 of them with walls | a single wrong wall never decides |
| scatter at most 8 deg | six readings lay within 1.9 deg on the odometry (November), 3.0 deg in February, mostly within 7 deg in the July turns. The odometry once changed by 7 deg in 2 s: with a limit of 5 deg or less the correction stays up to 7 deg behind after such a change. 17 of 2,536 scans of the lab log of 2026-12-03 gave a wall 5-16 deg wrong, up to six decisions in a row |
| no limit on the correction itself | the drift adds up without a bound |

The median is 1.25 s old on average: 0.2 deg behind a drift of 10.7 deg in 60 s, 0.4 deg behind 20 deg.

## a) Option off: nothing changed

- Parity with the simulator: 32 of 32 runs, 1,497 decisions, recorded traces 16 of 16 (`../parity/heading_correction_20261230/`).
- Decisions of the code before and after on the 19 July logs, the November logs (2 and 10 scans a second, with and without the target's hull) and the three
  recordings of 2026-12-30 from Ubuntu: identical in all 64 comparisons.
- `p3_stop_tests.py` and `field_script_tests.py` pass (in-memory sockets).

## b) Option on, November recordings (`check_logs.py`)

Error of the heading, change over 60 s, median / 95 % / largest, deg. The gyro (`/imu/data_raw`, bias removed) does not depend on the
walls scan by scan; its bias is fitted to them.

| Recording | Against | Off | On |
| --- | --- | --- | --- |
| odometry, 65 s | walls | 4.3 / 4.6 / 4.6 | 0.4 / 0.6 / 0.6 |
| | gyro | 4.0 / 4.3 / 4.3 | 0.2 / 0.6 / 0.8 |
| odometry, 72 s | walls | 2.0 / 2.8 / 2.8 | 0.2 / 0.6 / 0.9 |
| | gyro | 1.5 / 2.3 / 2.4 | 0.7 / 1.3 / 1.5 |
| whole bag from D0-4 on, 1,982 windows | walls | 3.28 / 11.18 / 21.02 | 0.33 / 1.28 / 5.11 |
| | gyro | 3.57 / 11.37 / 21.14 | 0.62 / 2.08 / 5.75 |
| the same, the method tried before the option was written | walls | 3.3 / 10.7 / 20.0 | 0.6 / 2.0 / 3.6 |

- **Time of a decision.** Each decision is compared at the stamp of its own scan. The first version of `check_logs.py` laid the first decision
  on the first scan instead, which is 1.0 s too early on the whole bag, where the first pose comes after the first scan. In the logs of this
  table the first decision does fall on the first scan: all figures came out the same after the correction. With the poses of the first second
  taken out of the 72 s log, the first version gives 6.8 / 12.3 / 12.5 deg (walls, off), the present one 2.0 / 2.8 / 2.8 as with all poses.
- Largest change of the correction in one decision: 0.43 and 0.50 deg.
- Position: the length of every step is the same with and without, so no jump is added.
- Surge, sway and yaw rate, odometry: identical to the last digit. x and y from the map: yaw rate identical, surge and sway differ by
  up to 0.006 and 0.023 m/s, as intended.
- Only 137 s of real odometry are on this computer, with a smaller drift than the bag's typical one. The whole bag is the check that counts; it was run on the Ubuntu laptop (section f).
- The vessel's own logs hold `/map_odom` only, whose heading jumps. As a hard case, change over 60 s against the walls: D0-4 1.1 / 4.3 / 5.7 to
  0.6 / 3.5 / 5.6, D0-5 1.1 / 6.1 / 11.5 to 0.4 / 1.8 / 4.3, D0-6 1.2 / 3.1 / 4.6 to 0.3 / 1.9 / 3.9. After a jump the correction needs
  four to six decisions; it moved by up to 4.9 deg in one decision. These logs' gyro has a scale error and gives no reference.

## c) In closed loop

The 15 field cases, 20 repeats, the same seeds in each pair (`p3_closed_loop.py --pillar 0.4 --static-pillar 0.4 --target-hull --scans 10
--losses november --losses-in-runs --drift ... [--correct-heading]`; `../closed_loop/walls_*.json`). The heading drifts evenly by the given angle in
60 s, to starboard in half of the repeats and to port in the other half; a run lasts about 45 s. p: sign test on the pairs that differ.

| x and y from | Drift in 60 s | At the goal of 300, off | on | Only with / only without | p | Contacts off (target, obstacle, boundary) | on | Largest position error in a run, median / 95 %, off | on | Largest heading error, off | on |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| odometry | none | 257 | 262 | 10 / 5 | 0.30 | 26, 17, 0 | 23, 14, 1 | 0.09 / 0.11 m | 0.09 / 0.11 m | - | 0.7 deg |
| odometry | 3.3 deg | 268 | 263 | 8 / 13 | 0.38 | 19, 12, 0 | 25, 10, 2 | 0.39 / 0.68 m | 0.09 / 0.12 m | 3.4 deg | 0.8 deg |
| odometry | 10.7 deg | 243 | 262 | 32 / 13 | 0.007 | 30, 12, 15 | 23, 11, 1 | 1.14 / 2.19 m | 0.14 / 0.18 m | 9.5 deg | 1.0 deg |
| map | 10.7 deg | 251 | 271 | 30 / 10 | 0.002 | 34, 14, 1 | 19, 9, 0 | 0.09 / 0.11 m | 0.09 / 0.11 m | 10.7 deg | 0.9 deg |

- **No drift: no harm seen.** The runs differ from each other because a hundredth of a degree is enough to change a policy's path; the
  difference in the outcomes is within chance.
- **Typical drift (3.3 deg): no gain in the outcomes.** The policy reaches the goal as often without the correction (268 against 263, within chance).
  The position error falls from 0.39 to 0.09 m; the runs do not profit from it.
- **Drift as in the worst 5 % (10.7 deg): a clear gain.** With the odometry, contacts with the basin's boundary fall from 15 to 1 (p = 0.001).
  With the map's x and y, contacts with the target fall from 34 to 19 (p = 0.001). The runs then succeed as often as without any drift.
- Three runs with the correction ended past the end of the path without the goal, against none without it (10.7 deg, odometry). That is within chance (p = 0.25).
- With 300 pairs, a difference of about 5 % of the runs shows; a smaller one does not.

The simulated drift is even; the real one comes and goes. The simulated walls are clean straight lines, read to 0.04 deg, against 0.6 deg
(95 %) on the water, so the correction is better in simulation than it will be in the pool.

## d) Wrong walls

- **Simulated cases** (four sets with the correction, 75,645 scans, with the target's pillar and the static pillars near the vessel): none without walls, none
  with a wall more than 5 deg wrong. A pillar of 0.4 m is too short to count as a wall (5 m).
- **Pool, 2026-11-26** (17,064 scans): one without walls. None more than 5 deg off the turn the gyro gives over 10 s (95 % 0.6 deg, largest 4.9 deg).
- **Lab, 2026-12-03** (2,536 scans, a room and not a pool): 17 scans 5-16 deg wrong, up to six decisions in a row. The scatter limit keeps
  those over 8 deg out as long as one right reading is among the six. **Not caught:** four of six readings wrong by less than 8 deg, or six in a row
  wrong by more that agree with each other. People or
  a covered wall could do this at the pool; the panel shows the correction, and a sudden change of it is the sign.

## e) Time

On the UTAS laptop, the live program on a recorded simulated run in real time (in-memory sockets, ten scans a second, `--target-hull`, three runs each):

| | Off | On |
| --- | --- | --- |
| Scan to command, median of each run | 21, 23, 34 ms | 30, 34, 42 ms |
| 99 % | 46, 33, 114 ms | 44, 128, 139 ms |

The correction itself takes 9 ms per decision (median; 99 % 17 ms, largest 34 ms, November scans). Nothing is computed for the scans between.
No frame waited behind another.

## f) On the Ubuntu laptop: the whole bag, and live

Run on 2026-12-30 with the code of commit 3470fe4fb; all five checks passed. Report: `../ubuntu_heading_correction_20261230/RESULTS.md`.

- **Heading:** the whole-bag rows of table b).
- **Position, x and y from the odometry**, each 60 s window started as a run of its own, against the wall distances, median (`position_single_walls.txt`):
  - *Across the pool* 0.34 m without the option, 0.14 m with it. Of the 17 windows that do not overlap, 13 are nearer with it (p = 0.02).
  - *Along the pool* not decided: few scans see both ends.
- **The position lines that `check_logs.py` itself prints for a whole bag are not to be quoted:** they hold the frame's whole turn since the start of the bag, not
  that of a one-minute run.
- **Live** (window, video, shadow layer, hull, ten scans a second, on mains): `release_to_sent`, median / 99 % / largest, 32 / 59 / 67 ms without and
  43 / 75 / 78 ms with the option (odometry); 34 / 83 / 248 and 46 / 71 / 275 ms (map).
- **Real sockets** and **the warning** of the map relay: passed.
