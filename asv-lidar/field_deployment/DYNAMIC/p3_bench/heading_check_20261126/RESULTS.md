# Heading of /odometry/filtered and /map_odom against the pool walls

Analysis of 2026-12-30 on two recordings: the pool bag of 2026-11-26 (28 min) and the lab bag of
2026-12-03 (8.5 min, vessel on its stand). Raw ROS yaw, counter-clockwise. Nothing was changed in the
bridge. The choice of source stays open until the calibration sessions.

## Method

- Reference: the direction of the straight walls in each `/scan`, modulo 90 deg, followed from scan to
  scan. Tracking was never lost (largest gap 0.58 s in the pool).
- Check without the LiDAR: the raw gyro differs from the wall heading by a constant -0.18 deg/s.
  From minute 11 on the scatter about that line is 0.9 deg.
- `/map_odom` is not fully independent of the walls: SLAM uses the same scans.

## Results

Change of (heading minus walls) within 60 s, in deg:

| Part of the recordings | Heading | Median | 95th percentile | Largest |
| --- | --- | --- | --- | --- |
| Pool, from D0-4 on (vessel driving) | `/odometry/filtered` | 3.3 | 10.7 | 20.7 |
| | `/map_odom` | 1.2 | 6.0 | 10.7 |
| | gyro, constant bias removed | 0.5 | 1.7 | 3.4 |
| Pool, D0-1 (at the start mark) | `/odometry/filtered` | 34.9 | 37.2 | 37.5 |
| | `/map_odom` | 6.3 | 29.9 | 30.5 |
| Lab, whole bag | `/odometry/filtered` | 1.0 | 2.6 | 4.2 |
| | `/map_odom` | 1.1 | 3.9 | 5.0 |

Windows of 30 and 90 s and the other logs are in `run_length_windows.txt`. The gyro's bias was fitted on
the same data, so its row shows what is possible, not what was achieved.

- **Difference of the two topics:** 0 to 105 deg in the pool, 10 to 16 deg in the lab. `/map_odom` is the
  odometry with the SLAM correction added; every change of the difference is such a correction.
- **Real motion on the water does not explain the error.** In D0-1 (120 s) the walls show a turn of 43 deg.
  The odometry gave 105, `/map_odom` 66, the gyro 46 with its bias removed.
- **Source of the drift:** the odometry's yaw rate is the gyro's, but its yaw stays tied to `/laser_odom`
  and drifts with it. The drift does not grow with the amount of turning or with speed.
- **Limits of `/map_odom`:** not settled in the first 10 min; largest steps 21 deg and 2.5 m.
- **Position:** the two topics part by 0.93 m after 60 s (median; 95th percentile 2.45 m).

## Settings changed between the recordings

| Variance in the messages | Pool, 26 November | Lab, 3 December |
| --- | --- | --- |
| `/laser_odom_cov` yaw | 0.01 | 0.0001 |
| `/imu/data_raw` yaw rate | 0.01 | 0.001 |
| Output step of `/odometry/filtered` | 0.010 s | 0.020 s |

The lab settings have no recording on the water. They follow the laser odometry's yaw more closely, so
the same drift may appear again (inferred, not measured).

## To repeat it on a new bag

Record `/scan`, `/odometry/filtered`, `/map_odom`, `/laser_odom`, `/laser_odom_cov`, `/imu/data_raw` and
`/tf`. In an empty folder outside the repository (the extracts reach 140 MB), with ROS 2 sourced:

1. `/usr/bin/python3 extract_bag.py <bag> <name>`
2. `python yaw_difference.py <name>`, then `python steps_and_positions.py <name>`
3. `python wall_direction.py <name>`, then `python heading_against_walls.py <name>`
4. `python run_length_windows.py <name>`

The log times in `run_length_windows.py`, and all of `start_mark_and_plot.py`, belong to the 26 November
bag (name `pool`) and need new values for another one.
