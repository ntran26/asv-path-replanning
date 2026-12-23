# Field code review before the first policy-driven pool runs (2026-12-23)

Scope: the programs used in `POOL_SESSION_S1.md` (`udp_live_p3.py`, `p3_bridge.py`, `p3_link.py`,
`log_parser.py`, `ros2_relay.py`, `udp_manoeuvre.py`, `udp_raw_logger.py`), read at commit
53136921f. The question: what happens to the vessel when something fails while it is under way.
All findings were then acted on the same day (section E); B3 waits for the pool session's data.

**How the findings were checked.** Those marked *run* were reproduced on the UTAS laptop: the
real bridge and the deployed policy fed with synthetic lines, or the real relay and manoeuvre
classes on loopback ports. No field port and no vessel were used. The others are from reading.

## Main result

In normal operation no error was found in the pose layout, headings, rudder sign, LiDAR beam
order, command scaling or goal test. The weakness is failure handling: **the bridge only sends a
command when a LiDAR frame arrives, and has no watchdog**. `udp_manoeuvre.py` has one (1.5 s).
Whether the vessel holds the last command when commands stop is still open (Q6, lab test C3 not
run), so the worst case has to be assumed.

## A. To fix before block D (the policy drives the vessel)

| # | Finding | Evidence | Proposed fix |
| --- | --- | --- | --- |
| A1 | **No stop when telemetry is lost.** If LiDAR lines stop, the bridge sends nothing: no zero command. The vessel is left on its last command. Only a banner appears, and not while any other line (IMU, pose) still arrives. | reading | Watchdog in the main loop: no decision for 1.5 s after the first one: send zeros repeatedly, red banner, latched until the run ends |
| A2 | **A frozen pose is steered on indefinitely.** With LiDAR alive and pose lines lost, the policy keeps driving on the last pose and the goal is never detected. | *run*: 15 s without a pose, 30 of 30 commands non-zero (S2 16.88 %), goal never reached | Stop after 3 consecutive stale frames (1.5 s) |
| A3 | **A network drop can end the relay.** `UdpLink.poll` sends to the vessel without catching `OSError`; the error leaves a ROS timer callback, which ends `rclpy.spin`. After that not even the bridge's zero commands reach the vessel, also once the network is back. | *run*: the error leaves `poll()`; the exit of `spin` is from reading | Catch, count and report it; keep running |
| A4 | **The same in the bridge's `send`** (direct link, without the relay): the error handler sends again, fails again, and the bridge exits. | *run* | Catch it in `send`, return False |
| A5 | **The panel does not show `goal reached`.** It is printed in the terminal only. After the goal the panel still shows the policy's command (for example `rpm=11.44 S2=47.7`) while zeros are sent. Block D relies on the operator watching the panel and calling the goal, with about 4 s to the wall line. | *run* | Large `GOAL REACHED: STOP THE VESSEL` banner, a beep, and the command actually sent |
| A6 | **No stop beyond the path's end when the vessel is wide.** Past the end at 1.9 m cross-track, the goal test never passes and the policy drives on. The simulated weave reaches 2.4 m, although all 52 simulated runs reached the goal. | *run*: last command S2 50 % at y = 28 | With `--stop-at-goal`, also stop once the vessel is past the end of the path, at any cross-track distance |

**A7 (found while testing the fixes; fixed the same day).** *The speed given to the policy was often wrong at the
relay's 50 Hz pose rate.* The live loop reads every waiting line before it handles a LiDAR frame.
If newer pose lines arrived in between, `EgoWindow.apply` no longer matched the frame and fell
back to the difference of two poses about 20 ms apart, instead of 0.5 s.
- Lab runs of 2026-12-03: 65 of 193 decisions (`lab-C6`) and 134 of 316 (`lab-R2`) did not use
  the 0.5 s estimate. In `lab-R2` the surge given to the policy reached 7.3 m/s; the 0.5 s
  estimate on the same frames stays below 0.8 m/s (vessel carried by hand).
- Those runs had 0.1 m pose steps. The pool session's 3 decimals would have reduced the error,
  not removed it.
- The July and February logs, streamed with one pose line per scan or replayed in process, are
  not affected. `decisions.jsonl` records what the policy was given and replays exactly (193/193 and
  316/316); `telemetry.log` does not reproduce the affected decisions.
- Fix: the estimate is taken when the frame is released, in `FrameHandler.take`. With lines read
  in batches of 1-12, the 0.5 s estimate is then used on 193/193 and 316/316 frames, against
  103/193 and 135/316 before.
- Why 0.5 s and not the faster difference: a pose error is divided by the window. On the bag of
  2026-11-26 the surge error while moving is 0.27 m/s RMS over 0.5 s and 1.36 m/s over 0.25 s
  (pose jumps included; 0.025 and 0.024 without them), against a training noise of 0.05 m/s. The
  cost is a delay of about 0.2 s (`p3_bench/ego_estimate_check/summary.json`).

## B. As found, with the fix or cover proposed at the time

| # | Finding | Evidence | Proposed fix or cover |
| --- | --- | --- | --- |
| B1 | **The E key does nothing after the goal.** The goal's zero command overrides the stop latch, while the panel shows the stop as engaged. E is not used in this session; it matters once astern through `$CMD` is confirmed (G-5). | *run* | The latch takes precedence over the goal stop |
| B2 | **The fence is blind without a pose in `hold`, `coast` and `steps`.** Their watchdog accepts any stamped line, so IMU or LiDAR lines keep a run going on an old position. Affects S1-check-01 and the coast-down. | *run*: `hold` completed 9 s with the pose lost, about 1 s into the run | Require fresh poses whenever `--fence` is given |
| B3 | **A position jump becomes a false speed.** A 0.9 m sideways SLAM jump gives a measured sway of 1.8 m/s for one decision. Expected in the map runs, not the odom runs. | *run* | Fly the odom run first; decide on `--ego-jump-m` from the session's data |
| B4 | **A backward clock step silences the bridge** until the clock catches up. | *run*: 30 s step, no decision in 20 s | Covered by A1; also reset on a negative time step |
| B5 | **Two programs can share a port without an error** (`SO_REUSEADDR`), and one then receives nothing. | *run* on Windows; to confirm on Ubuntu | Remove the option for UDP; until then keep the `pgrep` and `ss` checks |
| B6 | **Closing the terminal tab ends a program without the zero commands.** | reading | Handle SIGTERM and SIGHUP; until then stop with Esc or Ctrl+C only |
| B7 | **Esc needs the bridge's window in focus,** and two logger windows are also open. | reading | Click the bridge window before each start; Ctrl+C in its terminal is the fallback |
| B8 | Ctrl+C also reaches the shadow worker, so its last decisions may be missing from `shadow.jsonl`. | reading | Prefer Esc; ignore SIGINT in the worker |

## C. Procedure for block D

1. Run block D only with the radio-control override proven in block A and the
   safety person watching the vessel, not the screen.
2. The goal is called from the panel's banner (since A5) or the terminal's bell. The y = 21 marks
   remain the independent cue.
3. After a take-over, press Esc **before** the transmitter is released. Otherwise the policy's
   commands act on the vessel again.
4. Rehearse the reverse stop by radio control once from about 0.8 m/s, away from the walls.
5. Settle Q6 in the lab (C3): does the vessel hold the last command when commands stop?

## D. UTAS laptop only (fixed 2026-12-23)

The bridge and any program that loads stable-baselines3 did not start on the UTAS laptop:
`protobuf` 7.37.0 was installed in the user site-packages on 2026-12-11, with the PDF tool
`pymupdf4llm`, and hides the pinned 3.19.6 (`TypeError: Descriptors cannot be created directly`).
The newer copy was removed; 3.19.6 is found again and the bridge starts. The shore computer should
be checked for the same package.

## E. Fixes of 2026-12-23

| Item | Change |
| --- | --- |
| A1 | `--watchdog-s` (1.5): no decision for that long after the first one, then zeros for the rest of the run, repeated every 0.75 s. Covers B4 |
| A2 | `--max-stale-frames` (3): that many decisions in a row without a fresh pose, then zeros for the rest of the run |
| A3 | The relay catches and counts a failed send (`FAILED` in its report) and carries on |
| A4 | The bridge catches and counts a failed send (`send_errors` in `summary.json`) and carries on |
| A5 | Panel: large banner and border for every automatic stop, the command last sent, `NOT SENT` beside a policy command that was replaced; a bell in the terminal |
| A6 | `--stop-at-goal` also stops once the vessel is past the end of the path, at any cross-track distance |
| A7 | The speed estimate always spans the 0.5 s window (`--ego-window-s`), however many pose lines are waiting |
| B1 | The operator's latch comes before the goal stop: E after the goal commands full astern |
| B2 | With `--fence`, every manoeuvre needs fresh poses: it refuses to start without one, and ends with zeros and a take-over message when they stop for `--watchdog-s` |
| B3 | Position jumps are counted (`pose_jumps`, `pose_jump_max_m` in `summary.json`). `--ego-jump-m 0.15` takes them out of the speed; **off by default**, because it changes what the policy is given. On `lab-R2` (3 jumps, up to 1.3 m) it lowers the highest speed from 2.65 to 0.90 m/s |
| B5 | `SO_REUSEADDR` removed (`field_common.bind_udp`): a second program on a port is refused, and the bridge says so before its start-up |
| B6 | A closed terminal tab or `kill` ends the bridge, the manoeuvre sender, the logger and the relay as Ctrl+C does, zero commands included. Not on Windows for a closed console |
| B6 | The relay itself sends three zero commands to the vessel when it ends while a tool commands propulsion: the tools' own zeros can no longer pass then |
| B7 | The panel shows `KEYS OFF` while its window is not in front |
| B8 | The shadow worker ignores Ctrl+C and ends when the bridge does |

No automatic stop commands astern: the vessel coasts, and the radio-control override stops it. A
stopped run stays stopped; it is started again as a new run.

**Tests.** `python p3_stop_tests.py`: 20 checks pass (the A7 check fails on the code before the
fix), the last six on the whole live program against a stand-in vessel on loopback. The self-tests
of the relay (network drop, zeros on exit) and of the manoeuvre sender (fence with the pose lost)
were extended. Recorded runs replayed: 11 runs, 2,170 decisions, no false stop; the longest interval
between LiDAR frames is 0.61 s in the lab runs. Old and new code give the same decisions on the
four runs in `p3_runs/`; on the July and February runs every decision equals the recorded one.

**Bench replays,** on the final code: parity with the simulator in 32 of 32 runs, 1,497 decisions
(`p3_bench/parity/final_20261223_p0` to `_p7`); all 19 July logs in process and 3 over UDP pass;
1,218 of 1,218 decisions equal before and after B2-B8.

**Tests kept apart from the field scripts.** The self-tests of the relay, the manoeuvre sender and
the raw logger are in `field_script_tests.py` (their `--selftest` options are gone), and the
bridge's bench-only shadow class is in `p3_shadow_replay.py`. The manoeuvre sender and the logger
now need `field_common.py` beside them. All 22 July replays were run again after the move: every
decision equal.

**Still to do on the shore computer (Ubuntu):** `field_script_tests.py` and `p3_stop_tests.py`; a dry run of block D through the
relay on bench ports, ended once by closing the terminal tab (B6); and, in the lab with the vessel at
rest, a real network drop.
