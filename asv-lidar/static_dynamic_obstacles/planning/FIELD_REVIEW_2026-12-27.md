# Field code and session documents: independent review (2026-12-27)

Scope: the uncommitted changes after 188e28f05 in `field_deployment/DYNAMIC/`, and the eight session
documents. Read-only: no other file of the repository was changed. The question: what could go
wrong on the water, and can the documents be followed as written.

Document names without a folder are in `field_deployment/DYNAMIC/`; the three `FIELD_*_PLAN.md` files
are in `static_dynamic_obstacles/planning/`. Line numbers are those of the working copy of 27 December.

**Evidence.** *Run*: reproduced on the UTAS laptop in process, with the real bridge and the deployed
policy and with no UDP port opened. *Reading*: from the code or the text only.

## Status after the corrections (2026-12-27)

All 25 findings are closed. Runs with `--safety active` still wait for a
crash stop on the water and for target-free runs without a stop by the layer in shadow. Line numbers
below are those of the reviewed version. The tests ran on in-memory sockets; on real sockets, on the Ubuntu
laptop, they are still to be run.

## Result

25 findings: 1 critical, 5 high, 12 medium, 7 low. Seven need a decision.

**To fix before the next pool session (block D):** FR-01, FR-05, and the wording in FR-04.
**To fix before any run with the safety layer in control:** FR-02, FR-03, FR-07, FR-08.
**To fix before the trial logs are analysed:** FR-06, FR-12.

## Critical

### FR-01 After a change of pose source, the bridge receives both sources at once

**Status (2026-12-27):** **applied.** A tool reads its own server only (`field_common.Server`); a relay forgets a tool that has been silent for 10 s. On this computer address and port must match; on the direct link to the vessel only the address, because the port the vessel answers from has never been measured. New tests: four runs in turn on two relays from one local port; the own relay silent while the other streams.

- **Where:** `ros2_relay.py:158, 192-201, 214` (a client is added on START and never removed);
  `udp_live_p3.py:1101` and `udp_manoeuvre.py:481` (a datagram is accepted from any sender). All
  commands of both session documents use `--local-port 5003`.
- **Problem:** once any program has used the odom relay (5052) from port 5003, that relay keeps
  sending to 5003. A later run on the map relay (5051) from the same port receives the poses and the
  LiDAR lines of both.
- **On the water:** the position jumps between two frames, so the speeds and the commands are wrong.
  In `POOL_SESSION_S1.md` block D this starts with the **first map run**, because every manoeuvre
  before it used 5052 from port 5003; the second odom run is affected as well. In the trials it
  follows the first `SRC=` switch. The comparison of the two sources would be void.
- **Evidence:** *run*. (1) Two real relay links with stand-in sockets: after the switch, port 5003 is
  sent both the odom and the map pose. (2) The pool leg in closed loop, with the second frame turned
  60 deg (the map heading at S on 26 November) and shifted by (3, -2) m: 123 pose jumps of up to
  9.3 m, position error up to 6.6 m, and the vessel meets the wall line after 18 s at 0.81 m/s. The
  same leg with one source reaches the goal. In a log it shows as twice the usual number of LiDAR and
  pose lines (`line_kinds`) and a high `pose_jumps` in `summary.json`.
- **Fix:** the bridge, the manoeuvre sender and the logger drop datagrams that do not come from their
  `--server-ip` and `--server-port`. In addition, the relay forgets a client that has not renewed its
  START for some seconds, with the tools repeating START. A test with two relays and one local port.
- **Until then:** one local port per source (5003 for odom, 5004 for map), or both relays restarted
  at each switch.
- **Decision needed:** no.

## High

### FR-02 The goal stop cancels the safety layer's braking

**Status (2026-12-27):** **applied** (decided: yes). The layer's braking goes through after the goal and path-end stops; with the pose or the telemetry lost, zeros go. Tested for each combination.

- **Where:** `udp_live_p3.py:560`.
- **Problem:** after an automatic stop the bridge sends zeros unless the E key is latched. The
  layer's full-astern command has no such precedence and is replaced by zeros.
- **On the water:** only with `--safety active`. If the layer brakes at or after `goal reached`, the
  vessel coasts on towards the wall although the log shows a layer stop.
- **Evidence:** *run*. The pool leg and six field cases with the layer in control: in all seven the
  layer asked for full astern after the goal stop, and zeros were sent instead. On the pool leg: goal
  at y = 21.1, layer stop at y = 23.2 and 0.51 m/s, wall line 1.5 s later at 0.44 m/s.
- **Fix:** let the layer's brake through after a goal or path-end stop, as for the E key. It must
  still end in zeros when the pose or the telemetry is lost, since the measured speed is then out of
  date. A test for each combination.
- **Decision needed:** yes: whether the layer may still brake after the goal stop. Recommended: yes.

### FR-03 Runs with the layer in control are not held back until false tracks are checked

**Status (2026-12-27):** **applied** in the documents (decided: yes). `SAFE=active` only on a layout whose target-free runs show no stop by the layer in shadow, read from table F6 (stops after the goal do not count).

- **Where:** `FIELD_TRIALS_SESSIONS.md:268-275` and gate G-5 (line 29); `FIELD_CALIBRATION_PLAN.md:110`.
- **Problem:** the only condition for `SAFE=active` is a crash stop that worked. The calibration plan
  records that the layer would have stopped 15 of the 19 July replays for good, with no target on the
  water, because of false moving tracks.
- **On the water:** full astern and a permanent stop with nothing there, possibly in most runs.
- **Evidence:** *reading*.
- **Fix:** add the check on false tracks (T-15) as a second condition: the shadow layer commits no
  stop on the target-free runs of that layout and pose source, or no more than an agreed number.
- **Decision needed:** yes: the condition.

### FR-04 Several documents still make the E key the main stop

**Status (2026-12-27):** **applied** in the five documents.

- **Where:** `FIELD_SESSIONS_PLAN.md:59` ("hands on the stop key"), `98-99` (E key tried at each
  session start), `104-105` (E key as the abort), `130`; `README_P3_BRIDGE.md:34` ("Physical stop: the
  operator stop (E key), always armed"); `FIELD_TRIALS_PLAN.md:32, 196`;
  `FIELD_SCRIPTS_GUIDE.md:738-748` (no condition given); `udp_live_p3.py:36` ("the only physical stop
  in shadow mode").
- **Problem:** this contradicts the decision of 27 December (radio control first; E only after a crash
  stop has worked). `POOL_SESSION_S1.md:30` and `FIELD_TRIALS_SESSIONS.md:133-136` are right.
- **On the water:** an operator trained on the plan reaches for E. Full astern is then tried for the
  first time in an emergency, and the radio take-over comes late.
- **Evidence:** *reading*.
- **Fix:** the wording of `FIELD_TRIALS_SESSIONS.md` section 3 in each place.
- **Decision needed:** no.

### FR-05 The relay always forwards commands to the vessel; the documents say it does not

**Status (2026-12-27):** **applied.** Documents corrected; a relay on port 15000 and up forwards no commands unless `--vessel` is given, and its start line says where they go.

- **Where:** `ros2_relay.py:407` (default 192.168.8.198:5050) against its own description, lines 45-46;
  `FIELD_SCRIPTS_GUIDE.md:48, 205-206` ("only with `--vessel`"); the bench relay in the guide, line 268;
  `RELAY_LAB_TEST_PLAN.md:5` ("the relay runs without `--vessel`").
- **Problem:** since the default was added, a relay started for a bench test passes every `$CMD` to the
  real vessel's address. Only `--vessel ""` turns this off, and no document says so.
- **On the water or in the lab:** a bench replay on a laptop connected to the vessel's network can turn
  the propeller while people are working on the vessel.
- **Evidence:** *reading*.
- **Fix:** correct the four texts and add `--vessel ""` to every bench command. Safer: the relay
  forwards nothing by default when `--listen-port` is a bench port, and always prints where commands go.
- **Decision needed:** no.

### FR-06 The analysis counts the layer's stops after the goal

**Status (2026-12-27):** **applied.** The layer is counted up to the first decision stopped by the operator or the bridge; self-test extended.

- **Where:** `trial_analysis/trial_metrics.py:251-263` (`shadow_metrics`) and `192` (`layer_stop`); used by
  `make_tables.py:87-92, 118`.
- **Problem:** all decisions of the log are counted, also those after the goal stop, while the vessel
  coasts to the wall or is being handled by radio. `README_TRIAL_ANALYSIS.md:81` says that the
  policy's part ends at the stop.
- **Effect:** claim C-20 and the F1 column "would-be layer stops" report a stop in runs where the layer
  did nothing before the goal. A successful run with the layer in control is flagged "the safety layer
  stopped the vessel, the sheet says goal" and shows a layer stop in table F6.
- **Evidence:** *run*. On the pool leg in shadow mode the goal is reached at decision 85 and the
  layer's stop comes later; `shadow_stop_committed` is true. The seven runs with the layer in control
  all have their stop after the goal. On the water it depends on how soon each run is ended.
- **Fix:** count only up to and including the first decision that is no longer the policy's
  (`k <= policy_span()`); give the later ones a separate column if they are wanted.
- **Decision needed:** no.

## Medium

### FR-07 The layer's braking has no time limit

**Status (2026-12-27):** **applied** in the bridge only (decided: yes). Zeros once the measured surge reads stopped, or after 8 s, applied after the layer's decision; the simulator and the parity checks are unchanged.

- **Where:** `p3_bridge.py:536-538`. Full astern is commanded whenever the measured speed is above
  0.05 m/s. The E key has a limit of 8 s; the layer has none.
- **On the water:** after the vessel has stopped, noise in the pose reads as speed and gives short
  bursts of full astern for as long as the bridge runs, also while the vessel is being recovered.
- **Evidence:** *run*, a layer stop in open water. Full astern in the 77 decisions after standstill:
  0 without noise, 3 with 0.01 m of pose noise, 24 with 0.03 m, and 1 after a single position step of
  0.13 m. The simulated vessel cannot move astern, so the distance a real one would run backwards is
  not known.
- **Fix:** zeros for good once the vessel has read stopped, or after 8 s, as for the E key.
- **Decision needed:** yes: this differs from the layer as simulated. Recommended: in the bridge only.

### FR-08 A stop by the layer has no banner and no bell, and does not end the run

**Status (2026-12-27):** **applied.** Banner, bell and message; the run still ends with Esc, after the take-over by radio control.

- **Where:** `udp_live_p3.py:791-806`; `FIELD_TRIALS_SESSIONS.md:274-276` ("the run ends as `layer_stop`").
- **On the water:** only a small line of text changes. The operator sees the vessel stop and does not
  know why. The text does not say to press Esc.
- **Evidence:** *run*: after a layer stop no banner is shown and no automatic stop is recorded.
- **Fix:** a banner ("SAFETY LAYER STOP, TAKE OVER BY RADIO") and the bell; in the text: how the stop
  shows, radio take-over, then Esc.
- **Decision needed:** no.

### FR-09 A slow decision of the layer also delays the keys

**Status (2026-12-27):** **applied** in the documents and the bridge's description; the delay itself remains. SPACE and Esc are read again before the late command goes out, so zeros go instead of it.

- **Where:** `udp_live_p3.py:1068-1121`. With the layer in control, its calculation runs in the main loop.
- **On the water:** E, Esc and the display wait until the decision and all waiting frames are done: up
  to 1.2 s per slow decision on the Ubuntu laptop, by the bench figure in the trials document.
- **Evidence:** *reading*.
- **Fix:** state it next to the "4 % of decisions are late" sentence, with radio control as the answer.
  Optionally read the keys between waiting frames.
- **Decision needed:** no.

### FR-10 The logged command time leaves out the waiting time

**Status (2026-12-27):** **applied.** `seconds.stamp_to_sent` is logged, from the scan's arrival at the relay; the analysis uses it where present.

- **Where:** `udp_live_p3.py:1106-1113, 592-593`. The clock starts when a line is read, not when it arrives.
- **Effect:** behind a slow decision of the layer, the frames wait unread and this time is missing, so
  `command_p99_s` in table F6 is too low for exactly the runs where it matters.
- **Evidence:** *reading*. Runs in shadow mode are hardly affected.
- **Fix:** also log the sending time minus the frame's own time stamp. The relay and the bridge use the
  same clock on the shore laptop.
- **Decision needed:** no.

### FR-11 Two different frames are fixed for the trials

**Status (2026-12-27):** **closed** (decided: the start mark). The heading comes from `/odometry/filtered` (x and y from it or from `/map_odom`, compared in the calibration sessions), reset with the bow up the pool and checked against the pool walls; the landmark survey is dropped, in all four documents. The registered frame would have cured little: with the heading measured on the walls the false tracks in the July logs fall from 42 to 38 % of decisions.

- **Where:** registered map frame: `FIELD_SESSIONS_PLAN.md:261, 271-273, 337`, `FIELD_TRIALS_PLAN.md:33, 70`,
  `FIELD_CALIBRATION_PLAN.md:77, 155`. Frame anchored at the start mark: `FIELD_TRIALS_SESSIONS.md:14, 104-115`.
- **Problem:** the plans expect the registered frame to cure the false tracks near the walls (T-15).
  With the anchored frame that cure is absent. The registered frame also needs the map source, so
  choosing odom rules it out; no document says so.
- **On the water:** false tracks near the walls may remain, and the reason would not be clear.
- **Evidence:** *reading*.
- **Fix:** one choice, written in all four documents, with its consequence for T-15 and for the pose source.
- **Decision needed:** yes.

### FR-12 Table F3 finds the simulated twins of the first session only

**Status (2026-12-27):** **applied.** `make_tables.py` reads each run's twins from its own session folder and names the runs without any; self-test extended.

- **Where:** `trial_analysis/make_tables.py:210`; `FIELD_TRIALS_SESSIONS.md:330-334`. `twin.py` writes into
  each session's own folder.
- **Effect:** with several sessions, the sim-to-field comparison silently leaves out all runs after the
  first folder. T1, T2 and T3 also span several folders each (`trials_<date>`), which the command
  does not show.
- **Evidence:** *reading*.
- **Fix:** look for each run's twins in its own session folder; warn when a valid run has none. In the
  document: `twin.py` once per booking folder, `make_tables.py` with all of them.
- **Decision needed:** no.

### FR-13 The no-target run on L1 is logged without its panels

**Status (2026-12-27):** **applied**.

- **Where:** `FIELD_TRIALS_SESSIONS.md:94, 232` (`--start 5,2 --goal 5,22`).
- **Effect:** the log holds no panels, so no panel clearance and no panel contact can be calculated.
- **Evidence:** *reading*; L1 has the same leg, (5, 2) to (5, 22), so nothing else changes.
- **Fix:** `--layout L1` for that run.
- **Decision needed:** no.

### FR-14 Start-up time is understated, and the release cannot be timed as described

**Status (2026-12-27):** **applied.** The start key is built: SPACE starts, pauses and continues (`README_P3_BRIDGE.md`, "Start, pause and continue"). To be tried on the Ubuntu laptop before T1.

- **Where:** `FIELD_TRIALS_SESSIONS.md:179` ("a few seconds"); `README_P3_BRIDGE.md:172, 322` (about 30 s, and
  as long again for the shadow worker). `POOL_SESSION_S1.md` block D gives no warning.
- **On the water:** the vessel starts by itself at a moment nobody can predict, up to a minute after the
  command is entered. In 12 of the 15 cases the target leaves up to 11 s **before** the own ship, so
  counting from the first decision comes too late, and the 1 s validity limit cannot be met.
- **Evidence:** *reading*.
- **Fix:** the true time in both documents, with "keep clear of the vessel from the moment the command is
  entered". Build the start key (G-11) before T1.
- **Decision needed:** yes: whether G-11 becomes a firm condition for T1. Recommended: yes.

### FR-15 "Esc before the transmitter is released" is missing from the trials document

**Status (2026-12-27):** **applied**.

- **Where:** present in `POOL_SESSION_S1.md:276-278`; absent from `FIELD_TRIALS_SESSIONS.md` sections 3 and 4.2.
- **On the water:** after a take-over the bridge is still sending. When the transmitter is released, the
  policy, or full astern from the layer, takes the vessel again.
- **Evidence:** *reading*.
- **Fix:** the same sentence in sections 3 and 4.2.
- **Decision needed:** no.

### FR-16 The 3 m pass mark for the reverse stop leaves no margin

**Status (2026-12-27):** **applied** in the documents (decided: the 3 m counts from the call). Both documents now give the same distance to the wall.

- **Where:** `POOL_SESSION_S1.md:247-251, 335`; `FIELD_TRIALS_SESSIONS.md:138-142`.
- **Problem:** the vessel may use 3 m to stop, and the simulated wall line is 3.1 m after the goal stop.
  At 0.77 m/s each second of reaction costs about 0.8 m. The text does not say where the 3 m starts.
  The trials document says that about 4 m remain, and has no rehearsal of the stop.
- **On the water:** a stop that passes the rehearsal can still end at the wall.
- **Evidence:** *reading*. At D0, reverse stopped the vessel in about 1 m from 0.66 m/s, so the real
  stop is probably well inside the limit.
- **Fix:** keep 3 m but measure it **from the call**, so the reaction is included; or lower the mark. Use
  one distance to the wall in both documents, and rehearse the stop at each trial session.
- **Decision needed:** yes. The 3 m was confirmed on 27 December; its starting point was not stated.

### FR-17 The 5 deg start limit allows almost 2 m of position error

**Status (2026-12-27):** **applied**, then replaced the same day, and `--anchor-heading` removed from the bridge. The 2 deg were for a frame anchored at the received heading. The heading is now the odometry's as received, checked against the pool walls, and the vessel's angle at the start no longer turns the path, so the limit is 5 deg, the largest start error of the simulated runs; the bridge checks it before the start. Raised to 10 deg the same day, for the start limit and the validity rule.

- **Where:** `FIELD_TRIALS_SESSIONS.md:172`, `FIELD_SESSIONS_PLAN.md:278`; `POOL_SESSION_S1.md:335-338`.
- **Problem:** with `--anchor-heading` a heading error at the start turns the whole path. The rehearsal
  gave 1.15 m of error at the end of the leg for 3 deg and 1.9 m for 5 deg.
- **On the water:** a run counts as valid although the virtual path and walls are up to 1.9 m off the real
  ones and off the panels.
- **Evidence:** *reading* (figures of the rehearsal of 23 December).
- **Fix:** a tighter limit, for example 2 deg, or the registered frame (FR-11). Say how the heading is checked.
- **Decision needed:** yes.

### FR-18 Commands that are out of date

**Status (2026-12-27):** **applied.** Every documented command is accepted by its script's parser (129 commands).

- **Where and what:**
  - `FIELD_SESSIONS_PLAN.md:145`: `udp_raw_logger.py --selftest` stops with an error; also named in lines
    34, 115 and 116. The tests are in `field_script_tests.py`.
  - Old vessel address (10.201.205.110) and none of `--pose-source`, `--anchor-heading`, `--stop-at-goal`:
    `FIELD_SCRIPTS_GUIDE.md:682, 718, 756, 1216`, `README_P3_BRIDGE.md:132`, `FIELD_SESSIONS_PLAN.md:274`,
    `UDP_BENCH_HANDOVER.md:44-45, 115`.
  - Bench tests on the live ports 5050 and 5000: `UDP_BENCH_HANDOVER.md:42, 44`,
    `FIELD_SCRIPTS_GUIDE.md:896-934, 988-989`.
  - Paths without `DYNAMIC/`, for example `field_deployment/udp_raw_logger.py` in `FIELD_SESSIONS_PLAN.md:115`:
    the file is not there.
- **On the water:** a run started from the guide goes to the wrong address, or drives without the goal stop.
- **Evidence:** *run* for the options, *reading* for the rest.
- **Fix:** point to the two session documents for live runs; use bench ports 15000 and 15050 elsewhere.
- **Decision needed:** no.

## Low

| ID | Where | Problem and how it shows | Fix | Decision | Status (2026-12-27) |
| --- | --- | --- | --- | --- | --- |
| FR-19 | `udp_live_p3.py:1027-1030` | `--pose-source` silently replaces a given `--server-ip`, and `--server-port 5050` is not refused because it is the default. The run goes to another address than typed | refuse both when given together | no | **applied**, refused together |
| FR-20 | `udp_live_p3.py:1030`, `ros2_relay.py` | `pose_source` in the log is the port chosen, not the topic received. A relay started with `--listen-port` or `--pose-topic` gives a wrong label | the relay sends its `#RELAY` line to each new client; the bridge checks and logs it | no | **applied.** The relay describes itself, the bridge logs it and refuses a relay of the other source |
| FR-21 | `udp_live_p3.py:1051` | START is sent once. If the relay is started or restarted later, the bridge waits without a hint. Safe, but costs time | repeat START until the first line; say which relay is missing | no | **applied.** START repeated every 2 s with a hint; a restarted relay is found again |
| FR-22 | `udp_live_p3.py:1033`; `FIELD_TRIALS_SESSIONS.md:113-115` | `--origin map` is accepted with the odom source, whose zero is wherever it was last reset. The path would lie anywhere in the basin | refuse the combination; say "map source only" in the text | no | **applied**, refused |
| FR-23 | `FIELD_TRIALS_SESSIONS.md:91, 156, 272`; `udp_live_p3.py:943` | `SAFE=shadow` is explained as "(off)", but `--safety off` is a third setting that logs nothing. No run identifier is given for runs with the layer in control; a repeated identifier ends in a traceback | "shadow (records only)"; a suffix such as `-L`; a plain message | no | **applied**; `-L` ends the identifier of a run with the layer in control |
| FR-24 | `trial_io.py:155-160`, `trial_metrics.py:200-229`, `make_tables.py:87-91` | An operator stop after a layer stop raises no flag (*run*). `bridge_stop` stays blank for a layer stop. F5 mixes runs with the layer in control and in shadow without saying which. Runs with `--safety off` count in C-20 as runs without a stop. `twin.py` also simulates runs that no table uses | a "layer" stop kind; `safety` and `pose_source` columns in F5 and F6; C-20 on shadow runs only | no | **applied** |
| FR-25 | `README_P3_BRIDGE.md:4, 87`; `FIELD_TRIALS_PLAN.md:31`; `FIELD_SESSIONS_PLAN.md:104, 271-272`; `FIELD_TRIALS_SESSIONS.md:23, 43, 64`; `p3_bridge.py:566` | Old wording: shadow mode only; abort rules "written into the risk assessment"; "Status (2026-12-08)". The relay tabs of the trials document lack `unset ROS_AUTOMATIC_DISCOVERY_RANGE`, which the pool document has; without it a relay may find no topics | update the wording; add the line | no | **applied**, the description in `p3_bridge.py` with the change for FR-07 |

## Decisions needed

| Finding | Question | Recommendation |
| --- | --- | --- |
| FR-02 | May the layer still brake after the goal stop? | yes, except with pose or telemetry lost |
| FR-03 | What must be shown about false tracks before the layer is in control? | no shadow stop on the target-free runs of that layout |
| FR-07 | May the bridge limit the layer's braking, unlike the simulation? | yes: zeros once stopped, or after 8 s |
| FR-11 | Registered map frame or frame anchored at the start? | choose after the pool session; until then mark it open in all documents |
| FR-14 | Is the start key a condition for T1? | yes |
| FR-16 | Where does the 3 m of the reverse stop start? | at the call |
| FR-17 | How large may the heading error at the start be? | 2 deg with the anchored frame |

All were decided on 2026-12-27, as recommended except FR-11 (the start mark, without waiting for the pool session) and FR-17 (5 deg, raised to 10 deg the same day).

## Checked and found correct

- **Pose source.** Both topics pass through the same conversion, so the axes and the heading sign agree.
  Both relays stamp lines with the shore laptop's clock on arrival. `--anchor-heading` (removed the same day; now `--heading received`) makes the start
  independent of either frame's zero, and is refused with `--origin map`.
- **Missing topic.** With no pose from the start, no decision is made. If poses stop during a run, zeros
  are sent after three decisions.
- **Relay.** Ports 5000 and 5050 are refused. On closing, it sends zeros if the last command was not zero.
- **Layer in control before the goal.** In the seven closed-loop runs the layer committed no stop before
  the goal, and all seven reached it.
- **Order of stops.** The E key keeps its precedence over the goal stop; with pose or telemetry lost,
  zeros are sent whatever else is active.
- **Analysis.** Runs with the layer in control are left out of tables F1 to F3 and of every claim, and
  appear in F6. The fit file of `calibration_report.py` (`fit.json`) has the form `--calibrated` needs.
- **Tests run:** the frame and speed-estimate parts of `p3_stop_tests.py`, which open no port: all pass.
- **Commands.** 92 different commands from the eight documents and the analysis README were passed to the
  scripts' own option parsers, with sample values for the variables: 91 are accepted; the other is in
  FR-18. This checks options only, not that the files exist or that the run works. The field-sheet command
  (`field_test_cases.py sheet easy_1`) was run.
- **Decisions of 27 December** that are stated consistently: astern first tried in S1-C2 without a bench
  test, the limit on false tracks set after the target-free runs, and both pose sources kept.

**Can an operator follow the documents?** `POOL_SESSION_S1.md`: yes, once FR-01 is fixed and the start-up
time is added (FR-14). `FIELD_TRIALS_SESSIONS.md`: not yet for runs with the layer in control (FR-03, FR-08,
FR-15) nor for the release of the target (FR-14). `FIELD_SCRIPTS_GUIDE.md` and `README_P3_BRIDGE.md` should
not be used for live commands until FR-18 is done.

## Not checked

- **Anything over UDP.** The university laptop blocks it, and the socket tests use free loopback ports, not
  15000 and 15050. So `field_script_tests.py`, the live part of `p3_stop_tests.py` and `p3_closed_loop.py --live`
  were not run. They should be run on Ubuntu, with a new test for FR-01.
- ROS 2 itself, the real topics, and anything on the vessel: astern through `$CMD`, whether radio control
  always wins (G-4), and whether the vessel holds its last command when commands stop (Q6).
- The time of the layer's decisions on Ubuntu; the 4 % and 1.2 s are taken from the documents.
- `make_tables.py` and `twin.py` from start to end on runs with the layer in control. Only the per-run
  metrics were run on such logs.
- The closed-loop runs use one simulated start each and noise-free poses unless stated. They show how the
  program behaves, not how often it happens on the water.
