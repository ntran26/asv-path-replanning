# Which heading a run could use: five candidates on the pool bag of 26 November 2026

Analysis of 2026-12-30, evidence for the choice of the heading source. Nothing in the bridge was changed.
Each candidate uses only what was known at the time. All errors are counted from the start of the run, so
an odometry reset at the start is already allowed for.

Reference: the wall direction of `../heading_check_20261126` (own fit, ten scans a second).
Full tables: `results.txt`, `results.json`. Script: `compare_headings.py`.

## Heading error after 60 s, in deg (median / 95 % / largest)

| Heading | Any start, D0-4 on (518) | Not driving for 30 s before the start, whole bag (180) | At S, D0-1 and D0-2 (77) |
| --- | --- | --- | --- |
| `/odometry/filtered` as received | 3.3 / 10.7 / 20.0 | 12.7 / 35.0 / 37.2 | 27.5 / 36.9 / 37.2 |
| `/map_odom` | 1.2 / 5.7 / 11.0 | 7.7 / 25.6 / 32.3 | 8.5 / 17.3 / 30.2 |
| odometry corrected by the walls | 0.6 / 2.0 / 3.6 | 0.4 / 1.3 / 2.3 | 0.4 / 1.3 / 1.8 |
| gyro, bias taken as its mean over 30 s before | not usable (155.7 median) | 19.2 / 79.8 / 125.2 | 24.4 / 78.7 / 85.3 |
| gyro, bias measured against the walls over 30 s before | 0.8 / 3.0 / 4.9 | 0.7 / 3.5 / 4.9 | 1.1 / 2.9 / 3.2 |

The first column of the fourth row includes starts under way, for which that method is not meant.

## Sideways error over a 15 m path, in m (0.75 m/s, from the heading error alone)

| Heading | Any start, D0-4 on | Not driving for 30 s before the start |
| --- | --- | --- |
| `/odometry/filtered` as received | 0.25 / 0.76 / 3.09 | 1.02 / 1.67 / 2.44 |
| `/map_odom` | 0.18 / 0.79 / 3.13 | 0.90 / 3.84 / 6.04 |
| odometry corrected by the walls | 0.10 / 0.33 / 1.02 | 0.04 / 0.17 / 0.43 |
| gyro, bias against the walls | 0.08 / 0.29 / 0.78 | 0.05 / 0.24 / 0.42 |

## Reading

- **The odometry corrected by the walls had the smallest error over 60 and 90 s**, and its error does not grow with
  time: 1.9, 2.0 and 1.8 deg in 95 % after 30, 60 and 90 s.
- **It uses the walls itself**, as the reference does. Against the gyro without its bias, which does not see the
  walls, its change over 60 s is 0.6 / 2.0 / 4.6 deg, so the result does not rest on that.
- **The gyro's bias cannot be measured on the gyro alone on the water.** The vessel turned by 9 deg (median) and up
  to 61 deg in the 30 s before a start, and all of it is taken for bias: -0.82 to +1.13 deg/s instead of -0.18.
  Measured against the walls, the bias is -0.21 to -0.14 deg/s.
- **Scans without walls: none of 3,360.** `pool_walls.scan_walls` agrees with the reference within 1.1 deg in 95 %
  of the scans, 3.6 deg at most.

## Limits

- One recording, with the odometry settings of 26 November. They have changed since.
- The bag has no pillars and one target. Objects near the vessel may hide the walls more often in the trials.
- The walls give the heading up to 90 deg, so the frame has to be known within 45 deg at the start.
- Starts are taken every 2 s, so they overlap and are not independent.
- The correction is the running median of the last 6 scans (3 s). After a fast change of the odometry it is late:
  up to 5 deg on the way.
