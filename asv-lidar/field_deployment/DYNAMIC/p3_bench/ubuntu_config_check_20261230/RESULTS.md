# Checks of the CONFIG section on the Ubuntu laptop, 30 December 2026

Commit 46be6838c, Ubuntu 24.04, Python 3.12.3, ROS 2 Jazzy, bag of 26 November. Bench ports 15001, 15051 and 15052,
ROS domain 77 on this computer only, `--no-send` in every run. No script and no CONFIG was changed.

**The laptop was on battery throughout (90 % at the start, 76 % at the end, power mode "balanced"), not on mains.** It
stayed far above the 20 % at which the processor is slowed down. The timing below is therefore a battery measurement.

| Check | Result |
| --- | --- |
| Pull | fast-forward ce15c07ff to 46be6838c, no local changes |
| Relay, `--bag` | as before (section 1) |
| Relay, live | both sources, rates and lines as before (section 1) |
| `p3_stop_tests.py`, `field_script_tests.py` | both PASSED, exit 0; 315 ok in the first |
| Bridge started by hand with a case and SPACE | CONFIG used and shown as intended (section 2) |
| Command form with `--pose-source` and `--server-ip`/`--server-port` together | refused by the program (section 2) |
| Timing | median within 3 ms of the earlier mains run, same case (section 3) |
| `--safety shadw` | refused, exit 2, nothing started |
| imageio-ffmpeg | was not installed; 0.8.2 installed, video as expected (section 4) |
| `test_asv.py` on Linux | stops on a known path problem before the video (section 4) |

## 1. Relay

- `--help` runs, and the ROS modules load for both sources.
- **Bag to log, `--pose-decimals 3 --all-scans`:** identical to the logs written this morning, for both sources, apart from the header
  line with the starting time (map: 144,658 poses, 3,360 LiDAR lines, 13,430 scans between).
- **Bag to log, without the options:** identical to the output of the relay of commit 3470fe4fb: 1 decimal, no scans between.
- **Live, with the options:** every pose, second pose and scan of the common stretch is the same as in the earlier live logs
  and in the bag, none missing (odometry: 7,316 poses and 849 scans; map: 5,542 and 640). Stamps are left out of the comparison.
- **Live, without the options on a bench port:** 1 decimal, no SCAN lines, the same as the bag (`compare_lines.txt`).
- **Rates in the report:** poses 81 to 91 per second, LiDAR 2.0, scans between 8.0, IMU lines 30, as before.
- **Commands:** forwarded 0, dropped 0 and failed 0 in every run, so none reached a relay.

## 2. Bridge with CONFIG

- **The command with `--server-ip`, `--server-port` and `--pose-source` together is refused:** "give --pose-source, or
  --server-ip and --server-port, not both". Two allowed forms were run instead:
  - A: `udp_live_p3.py hard_3 --server-ip 127.0.0.1 --server-port 15052 --local-port 15001 --no-send`;
  - B: `--pose-source odom`, through `bridge_on_bench_ports.py`, which only moves the two relay ports to the bench.
- **Printed settings:** those of CONFIG; `*` stands only at what the command gave (case, x and y from, commands, own
  port, folder, and `--map-rotation` under "also"). The run was named `hard_3-r1`.
- **Panel before the start:** case, source, heading, wall correction, safety, hull and "commands NOT SENT"
  (`panel_before_start.png`). In form A the source reads "SERVER", not "ODOM"; the pose topic stands in the line below.
- **SPACE without a map rotation:** refused, "vessel points 90 deg to STARBOARD of the path". The bag does not start with the bow up the
  pool. With `--map-rotation=-81` SPACE started the policy, so CONFIG was in use in the timed runs and `--start-now` was not needed.
- **Map source with 1 decimal:** SPACE was refused once, because the map had moved 0.3 m against the odometry in 10 s (limit
  0.3 m). The run with 3 decimals on the same stretch started. Whether the rounding decided it was not examined.
- **After Esc:** one line, for example "the shadow layer still has 65 decisions to look at, then the program closes".
  The program closed by itself 4 to 33 s after Esc in the five runs that had started, exit 0.
- No error, no undecoded line and no traceback of the field scripts in any run (`terminals.txt`).

## 3. From the scan's release to the command (release_to_sent), ms

| Run | Power | median | 99 % | largest | n |
| --- | --- | --- | --- | --- | --- |
| earlier, medium_1, odometry | mains | 32 | 59 | 67 | 123 |
| earlier, medium_1, odometry | battery, above 20 % | 40 | 77 | 92 | 124 |
| now, medium_1, odometry | battery, 76 to 79 % | 35 | 68 | 70 | 123 |
| now, hard_3, odometry, form A | battery | 46 | 68 | 75 | 124 |
| now, hard_3, odometry, form B | battery | 46 | 65 | 67 | 123 |
| now, hard_3, map, short run | battery | 38 | 62 | 66 | 51 |

No command was computed later than 75 ms after its scan. hard_3 was not timed before the change, so its higher median has no
earlier figure to compare with. No repeat on mains is needed: the laptop runs on battery in the field trials too.

**Charge used:** about 30 % per hour under the bench load (89 % at 20:26, 77 % at 20:51). From full to the 20 % limit that is
about 2.7 hours; the load in the pool may differ. The battery holds 33 of its original 68 Wh.

## 4. imageio-ffmpeg and the video

- Before: not installed (imageio 2.34.1 was). After: 0.8.2, and no other package changed (list before and after compared).
- Installed as the other packages of this laptop are, for the user only:
  `python3 -m pip install --user --break-system-packages --upgrade --no-deps imageio-ffmpeg==0.8.2`. No sudo.
- `python src/test_asv.py easy_1 --headless --save-mp4 ...` stops with a FileNotFoundError for
  `configs\baseline_v3.json`: the `config.json` of the runs holds the path with a backslash (`trained_runs.py:62`). FIELD_SCRIPTS_GUIDE.md
  already names this. It is not caused by the package.
- With `video_check_linux.py`, which starts the unchanged `test_asv.py` and turns that backslash, the result is as expected: goal in
  49 steps (24.5 s), return 13.8; MP4 in H.264, 680 x 800, 26.5 s, 53 frames, decoded without error.

Logs and run folders: `~/bag_check/config_check` on the laptop.
