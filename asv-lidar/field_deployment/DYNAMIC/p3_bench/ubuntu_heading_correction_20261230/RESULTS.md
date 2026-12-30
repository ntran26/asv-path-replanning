# The wall correction of the heading on the whole November bag and live, Ubuntu laptop, 2026-12-30

The checks listed at the end of `../heading_correction_20261230/RESULTS.md`, on the code of commit 3470fe4fb. No field script was changed.
Bag of 2026-11-26, bench ports 15001, 15051 and 15052, commands never sent (`--no-send`).

| Check | Result |
| --- | --- |
| 1. Heading, whole bag | passed, once the time error in `check_logs.py` is taken out |
| 2. x and y of the odometry | nearer to the walls across the pool; along the pool it cannot be decided |
| 3. Real sockets | `p3_stop_tests.py` and `field_script_tests.py` passed |
| 4. Live | passed for both sources; about 12 ms more per decision |
| 5. Warning | shown in the terminal and on the panel |

## 1. Heading

**`check_logs.py` compares at the wrong time on the whole bag.** `study` puts the first decision on the first scan. On the bag the first
decision is 1.0 s after it, so every decision is compared with the walls 1.0 s too early: several degrees while the vessel turns. As delivered it prints
4.19 / 23.37 / 32.01 deg with the option on (`check_logs_as_delivered.txt`). `check_logs_true_times.py` runs the same analysis with the
stamp of each decision's own scan. The logs kept in the repository are not affected if their first scan is also the first decision; not checked here.

Change of the heading error over 60 s from D0-4 on, median / 95 % / largest, deg (1,982 windows):

| Against | Off | On |
| --- | --- | --- |
| walls | 3.28 / 11.18 / 21.02 | 0.33 / 1.28 / 5.11 |
| gyro, bias removed | 3.57 / 11.37 / 21.14 | 0.62 / 2.08 / 5.75 |

- The map relay's log gives the same within 0.1 deg: the heading is the odometry's in both.
- Of 3,337 decisions, 3,333 followed the walls. Kept: 2 with fewer than four scans at the start, 2 without a fresh heading. No reading lay more than
  5 deg off the correction. Largest change in one decision 1.88 deg.
- Surge, sway and yaw rate of the odometry are identical with and without.

## 2. Position of the odometry

Each window is taken as a run of its own, started with the heading by the walls (`position_single_walls.py`): the way the bridge gives
against the change of the distance to a wall seen at both ends. Change over 60 s:

| | Across the pool | Along the pool |
| --- | --- | --- |
| Windows (that do not overlap) | 1,501 (17) | 1,559 (17) |
| Error, median, off / on | 0.34 / 0.14 m | 1.00 / 0.88 m |
| Error, median of the separate windows, off / on | 0.29 / 0.09 m | 0.21 / 0.18 m |
| Separate windows nearer with the option | 13 of 17, p = 0.02 | 9 of 17, p = 0.89 |
| Heading drift over 5 deg: windows (separate), median off / on | 397 (10), 0.89 / 0.11 m | 338 (10), 0.32 / 0.11 m |

- **Across: yes.** The gain is in the windows with a large drift. Over 30 s it is not shown (17 of 34 nearer).
- **Along: not decided.** Of the 2,102 decisions from D0-4 on, 81 see both ends of the pool. With one wall the reference itself is
  sometimes 2 m or more wrong (another long straight edge taken for the wall), with and without the option alike, so only medians are given.
- With both walls of a pair, as `check_logs.py` asks (across, 608 windows, 11 separate): 0.18 / 0.78 / 1.54 m off, 0.11 / 0.41 / 0.61 m on;
  7 of the 11 nearer.
- The figures of `check_logs.py` itself for the position (odometry 5.22 to 0.12 m) hold the whole turn of the frame since the start of the bag, not that of a
  one-minute run. For `/map_odom` they compare two starts 22 deg apart, not the correction: its steps are the same with and without.

## 3. Real sockets

Both test files end with PASSED and exit code 0 (`p3_stop_tests.txt`, `field_script_tests.txt`).

## 4. Live

Relay, bag player, bridge with window, video and shadow layer on this laptop, `--target-hull`, ten scans a second, the same 90 s of the bag with and
without the option. `release_to_sent`, ms, median / 99 % / largest (`timing.txt`):

| x and y from | Off | On |
| --- | --- | --- |
| odometry, on mains | 32 / 59 / 67 | 43 / 75 / 78 |
| map, on mains | 34 / 83 / 248 | 46 / 71 / 275 |
| odometry, on battery above 20 % | 40 / 77 / 92 | 56 / 123 / 136 |
| map, on battery above 20 % | 46 / 100 / 367 | 57 / 133 / 350 |

- The panel shows `heading correction by the walls +14.3 deg, +14.7 since the start` (`panel_correction.png`). The odometry's heading slipped by 15 deg in
  10 s in this stretch; the correction followed it, at most 3 deg behind in the whole-bag run. Two decisions were kept for scatter.
- **Reset with the bow 20 deg off the pool's axis** (`--map-rotation` 20 deg wrong): with the option `READY`, start correction -20.6 deg, path
  straight. Without it SPACE is refused.
- **Vessel 12 deg off the path by the walls:** SPACE refused with "turn the vessel to within 10 deg to start".
- **After Esc the program stays open 14-28 s** in the long runs on mains, with and without the option: the shadow safety layer needs about 0.8 s per
  decision on this stretch and works off what is left. The runs of the first round were ended after 20 s and have no `summary.json`.

### On battery at 20 % the commands come seconds late

Ubuntu switches to its power saver at 20 % charge (`power-saver-profile-on-low-battery` is on, `PercentageLow=20`). The processor then ran at 0.8 GHz:

| On battery at 20 % or less | median / 99 % / largest, ms |
| --- | --- |
| odometry, off | 256 / 1,536 / 1,597 |
| map, off | 321 / 2,456 / 2,484 |
| map, on | 443 / 4,129 / 4,570 |

At the pool the laptop has to be on mains, or well above 20 %. It has nothing to do with the correction.

## 5. The warning

The map relay on port 15051 read with `--server-port 15051` and no `--pose-source` gives in the terminal
`*** WARNING: heading from /map_odom, not from the odometry: this is the map relay; give --pose-source map ***`, and the same line on the panel before and
after SPACE (`panel_warning.png`). It does not prevent the start.
