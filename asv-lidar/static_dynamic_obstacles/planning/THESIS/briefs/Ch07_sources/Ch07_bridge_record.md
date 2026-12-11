# Chapter 7 sources: the deployment bridge, condensed record (2026-12-11)

Condensed by the thesis-check session from the bridge and field-link documents, for the
Chapter 7 chat. Every figure below is copied from the file named with it. Paths are relative to
`asv-lidar/`. Paper 2 code (`field_deployment/STATIC/`, `static_obstacles/`) was not read; what
the bridge keeps from the July 2026 bridge is taken from the Paper 3 documents.

Sources:
- `field_deployment/DYNAMIC/README_P3_BRIDGE.md` (the bridge, its conventions, bench results,
  open items; current to 2026-12-04);
- `field_deployment/DYNAMIC/FIELD_SCRIPTS_GUIDE.md` sections 2, 2.1, 5.9 and 10 (the link, the
  ROS 2 relay, the options for policy-driven runs, what changed since July);
- `field_deployment/DYNAMIC/LAB_SESSION_2026-12-01.md` and `RELAY_LAB_TEST_PLAN.md`, Results
  (lab tests of 2026-12-01 and 2026-12-03);
- `field_deployment/DYNAMIC/FIELD_TRIALS_SESSIONS.md` sections 1-2 (the gate before the trials,
  the fixed configuration);
- `static_dynamic_obstacles/planning/FIELD_CALIBRATION_PLAN.md` (P-1, P-7, P-8, P-10, P-11, T-14,
  T-15);
- `static_dynamic_obstacles/planning/THESIS/THESIS_FACTS.md` section 6;
- Paper 3 rev. 9 Dec Section 5.1 (`briefs/Ch07_sources/P3_rev09Dec_Section5.1.md`).

## 1. The system and the link

- **Two computers.**
  - The vessel's own computer runs ROS 2 Jazzy: the LiDAR, SLAM (`slam_toolbox`) for the pose,
    an EKF, and the control node `amsl_skipper`. `amsl_skipper` opens the UDP port and the
    serial link to the low-level controller.
  - The shore laptop runs the bridge (`udp_live_p3.py`), which makes every decision.
  - Shore computers: the Ubuntu lab laptop is the main field computer since 2026-11-25; a
    personal laptop is the back-up. The development laptop was used for the first bench runs.
- **The July link, kept.**
  - The shore computer binds `0.0.0.0:5000` and sends the handshake `START` to the vessel side
    at port 5050. The vessel answers with `hey` lines, then streams telemetry to the address the
    `START` came from.
  - The ports and command-line names are those of the July 2026 bridge.
  - Line formats:
    - LiDAR `[HH:MM:SS.ffffff][r0, ..., r719]`: 720 integers, ranges × 10, truncated to 0.1 m
      steps, 0 for no return and for returns of 1.0 m or less;
    - pose `[HH:MM:SS.ffffff]A,B,C`;
    - commands back as `$CMD,<vessel rudder>,<S2>`, two decimals each.
  (`FIELD_SCRIPTS_GUIDE.md` section 2.)
- **The vessel's own UDP stream** (data-collection session D0, 2026-11-26):
  - a 2 Hz sample of the data the vessel logs onboard: pose and LiDAR, exactly every 0.500 s;
  - 15-30 % of the LiDAR scans lost on Wi-Fi, because their 2.9 kB datagrams are split into two
    packets;
  - no IMU lines.
  - The onboard computer showed signs of overload (EKF "Failed to meet update rate", dropped
    LiDAR messages, RViz running onboard).
  (`FIELD_SCRIPTS_GUIDE.md` section 2.)
- **The ROS 2 relay** (`ros2_relay.py`; ROS 2 Jazzy on the shore laptop since 2026-11-28):
  - subscribes to the vessel's topics itself, and serves the field tools as the vessel's UDP
    link does: START to the relay (127.0.0.1), `hey` back, lines in the vessel's own format;
  - the logger, the manoeuvre sender and the bridge run unchanged apart from the address and
    port;
  - several tools can listen at once, each on its own port;
  - commands are forwarded to the vessel from a separate socket.

  | | The vessel's UDP stream | The relay |
  |---|---|---|
  | Pose lines | 2/s | every message of the pose topic, 50-86/s |
  | LiDAR lines | 2/s, 15-30 % lost on Wi-Fi | 2/s by default |
  | IMU lines | none | `/imu/data_raw` at 10/s |

  (`FIELD_SCRIPTS_GUIDE.md` section 2.1.)
- **Pose source** (relay option, 2026-12-03):
  - `/map_odom` is the pose in the SLAM map of the pool, tied to the walls, with jumps: 13.6 per
    minute over 10 cm, up to 2.5 m, on 2026-11-26;
  - `/odometry/filtered` is the EKF's pose: smooth (0.4 jumps per minute), but drifting from the
    map (0.9 m and 3° median after 60 s) and zeroed where the odometry was last reset;
  - `--pose-decimals 3` removes most of the 0.2 m/s phantom speed that 0.1 m rounding gives at
    rest;
  - the choice is gate item G-3, made at the next pool session (`FIELD_TRIALS_SESSIONS.md`
    section 1).
- **Decision cycle.** One decision per LiDAR frame, at 2 Hz. A frame closer than 0.4 s to the
  last decision is logged but not acted on. At the relay's 2 scans per second the intervals are
  0.49 or 0.59 s (`README_P3_BRIDGE.md`; `FIELD_SCRIPTS_GUIDE.md` section 2.1).
- **Policy check.** The deployed policy file is refused unless its SHA-256 (`993db156…c2bdc8`)
  and its configuration agree with the code: schema `a25-v3-context`, 70 values, propulsion
  stage 4, the recorded constants.

## 2. The observation adapter

From `README_P3_BRIDGE.md`, "Observation adapter".
- The adapter `LiveEnv` is the simulator's environment class itself, a subclass with `env.py`
  unchanged, with its sensor models replaced by the supplied frame:
  - the raycast by the measured scan, passed through the simulator's 1 m dead zone and aft mask,
    with dropout off;
  - the pose estimate and the ego measurement by the measured ones;
  - the staleness draw by the pose-sync flag.
- The environment's own perception and observation code then run unchanged:
  - the gate against the map polygon;
  - the 27 pooled sectors and the 7 boundary rays at the estimated pose;
  - clustering, the tracker, encounter classification and the held encounter;
  - the 70-value observation.
- No physics, no targets and no reward are simulated (`p3_bridge.py`, `LiveEnv`). The attributes
  the environment would hold as truth hold the estimate.
- The command is resolved as the simulator's step resolves it.
- **Since July** (`FIELD_SCRIPTS_GUIDE.md` section 10): the observation is the 70 values from
  the onboard perception and tracker, in place of the Paper 2 observation. Propulsion runs
  0-12 RPM with cruise at 6, against the July cruise at 12.

## 3. Conventions at the field boundary, pose and ego motion

From `README_P3_BRIDGE.md` ("Conventions at the field boundary") and `FIELD_SCRIPTS_GUIDE.md`
section 2.
- **Pose layout.**
  - `nov2026`, the default since 2026-11-30, is the vessel's and the relay's output since
    November 2026: x = −B, y = A, heading = −C.
  - `july` is for the July and February 2026 logs: x = B, y = −A, heading = −C.
  - Heading is in degrees, clockwise from +y.
  - Why: read in the July layout, the D0 logs show the vessel moving stern first. Read in
    `nov2026`, course and heading agree within about 20° over 30 s windows, and the track turns
    as the heading and the gyro do. Checked against the session videos.
- **Where the pose sits.**
  - The ROS pose is the hull's (`base_link`), not the LiDAR's.
  - `/tf_static` places the LiDAR 0.63 m forward, mounted facing aft (yaw 180°).
  - The decoder reverses the beams, which puts them clockwise from the bow, so the July beam
    convention holds.
  - `--pose-point sensor` would take the pose as the simulator's LiDAR position, 0.8625 m ahead,
    and move it back.
- **Scan and motion conventions.**
  - The 720 beams are rolled from `--lidar-index0-deg` to the simulator's dead ahead.
  - The decoder's sway is positive to port and the simulator's to starboard, so its sign is
    reversed. Surge and yaw rate pass through.
- **Pose synchronisation.** Each LiDAR frame is paired with its own pose line (`PoseSync`,
  copied unchanged from the July bridge's code).
  - The bridge as run in July latched the pose line, and the LiDAR line sometimes arrived
    first, so 443 of 1,085 frames used the previous frame's pose.
  - The synchronisation was added afterwards. Replayed through every July log, it gives 0 of
    1,085 stale frames, at 6 ms worst added latency.
  - Training staleness is therefore 0.
  (`static_dynamic_obstacles/src/constants.py`, `MEASURED_POSE_STALE_PROB`, `POSE_STALE_PROB`.)
  - A frame released without its own pose line is stale. The environment holds the previous
    pose and ego estimate and does not feed the tracker, as its staleness model does.
  - A lost frame makes the tracker predict over the whole gap.
  - Every released frame is processed in order: a backlog is caught up, never dropped.
- **Ego motion** (since 2026-11-20): surge, sway and yaw rate from the difference between the
  newest pose line and the one whose age is nearest 0.5 s, the decision interval.
  - At 2 Hz that is the previous line. On the 19 July logs every frame's ego motion equals the
    decoder's.
  - At the vessel's 10 Hz stream (four February 2026 logs), the 0.1 m pose is unchanged on
    26-62 % of consecutive lines:
    - the decoder's consecutive-line speed reads zero on 18-46 % of frames moving faster than
      0.2 m/s, and peaks at 2.2-2.3 m/s against at most 1.8 m/s over 1 s;
    - over 0.5 s the speed error against the 1 s speed is 0.08-0.10 m/s RMS (decoder 0.39-0.44),
      and no moving frame reads zero;
    - the in-process replay of the four logs passes (1,179 decisions).
  - Heading lines (`HDG`) are logged but not used: their offset from the pose heading drifts
    within a run.
- **Frame and start.**
  - `--origin start` (default) anchors the first pose at the path start, with the telemetry axes
    taken as the basin's. `--anchor-heading` (2026-12-04) also turns the frame so that the first
    heading is the path's. The vessel is placed on its start mark, pointing along the path.
  - `--origin map` takes telemetry in the map frame up to a rotation and offset, for a pose
    registered on the landmark survey (P-7).
  - The choice is made at the dress rehearsal and kept for all trials
    (`FIELD_TRIALS_SESSIONS.md` section 2.3).
  - With anchoring, the simulated path and boundary sit on the basin only as well as the vessel
    sits on its mark. The physical panels and target are seen by the LiDAR, so a placement error
    moves only the virtual path and boundary against them.
- **SLAM heading at rest** (lab, 2026-12-03): SLAM, filtered and laser odometry all creep
  −1.1°/min with the vessel still.

## 4. Command mapping and stops

From `README_P3_BRIDGE.md`, `FIELD_SCRIPTS_GUIDE.md` sections 2 and 5.9, and the lab Results.
- **Rudder.**
  - The command is 100 × clip(a_δ), with no rate limiter: the bridge refuses to run with the
    limiter on.
  - Vessel rudder = −1 × command (`--rudder-sign -1`), because the vessel's sign is opposite to
    the simulator's.
  - Confirmed on the vessel through the relay on 2026-12-01: bridge command −100 % (sent as
    `$CMD,100.00,0.00`) turns to port, +100 % (sent as `$CMD,-100.00,0.00`) to starboard, and
    the rudder sign stays −1.
- **Propulsion.**
  - RPM = 6 + 6 a_n, clipped to 0-12, and S2 = RPM / 24 × 100 (0-50). RPM 6 is S2 25; RPM 12 is
    S2 50.
  - Negative S2 comes only from a stop. S2 = −100 is full astern.
- **On exit.** Three zero commands (`$CMD,0.00,0.00`) on any exit unless `--no-send`: Ctrl+C,
  Escape, a limit, a watchdog or an error. A frame the bridge cannot process is logged and
  answered with a zero command.
- **Goal stop** (`--stop-at-goal`, 2026-12-04). Once the simulator's goal test passes on the
  estimated pose, every later command is zero. Without astern the vessel coasts from there, so
  the goal leaves room to the wall.
- **Operator stop.**
  - The E key gives full astern until the measured surge reads stopped, then zero propulsion.
    It acts only while the bridge runs and has focus.
  - For the trials, the radio-control override is the operator stop until astern through `$CMD`
    is confirmed (gate items G-4 and G-5). A stop that does not depend on the shore laptop is
    outside the bridge.
- **Command reception** (lab, 2026-12-01): the vessel accepts `$CMD` forwarded by the relay
  from a socket that never sent START.
- **Open.** What the vessel does when commands stop (C3) has not been tested.

## 5. The safety layer on the bridge

From `README_P3_BRIDGE.md`, "Safety layer in shadow mode" and "Stopping-profile table".
- **Settings.** The layer is the reported one: `SafetyFilterV21EC(estop_window_s=2.5,
  use_static_points=False, braking_fallback=False)`.
  - It reads the bridge's environment interface: estimated pose, measured ego motion, tracks
    and encounter contexts, boundary polygon, gated scan.
  - It is told the issued command in the order of the simulator's step.
- **Shadow mode**, the default:
  - nothing it decides reaches the vessel, and its brake request is cleared;
  - its model of its own rudder is advanced with the command actually issued, the policy's;
  - its plan memory and stop commitment remain its own, so the first would-be stop is
    permanent, as an active stop would be.
- **Worker.** By default the layer runs in a worker process with its own adapter fed the same
  frames, so its run time never delays a command. Each worker decision checks that its
  observation equals the bridge's. `--shadow-inline` runs it in the bridge process after the
  command has gone.
- **Active mode** (`--safety active`):
  - the layer sits between the policy and the command, with its brake as full astern (S2 = −100)
    above the stop speed and zero below it;
  - it is for an optional active block only, after the ESC is shown to reverse (P-8, G-5) and
    the layer meets T-14. Neither holds (section 7).
- **Stopping-profile table.**
  - The slowdown test integrates a stop on the identified model, cached per cm/s of measured
    surge, at about 0.55 s per new value.
  - A bridge starts cold, and surge measured from 0.1 m poses jumps between values: on the July
    logs this held 32 of 49 decisions over 0.5 s.
  - `p3_stopping_profiles.pkl` holds the function's own results for 0-300 cm/s in both modes.
    It is loaded at start-up after a fingerprint check of the model sources and constants, and
    refused if they have changed.
  - On the lab laptop, LiDAR line to sent p99 was 51 ms with the table against 203 ms without.

## 6. Logging on one clock, and offline replay

From `README_P3_BRIDGE.md`, "Logs (one clock)" and "Unexpected line types";
`FIELD_TRIALS_SESSIONS.md` section 2.1.
- **One clock.** Every record is keyed to the frame's telemetry time (`t_frame`, with the
  vessel's stamp kept) and to the bridge's monotonic clock. The header records both clocks at
  start.
- **Per run, under `p3_runs/<run-id>/`:**
  - `decisions.jsonl`: a header, then one record per decision. The header holds the run
    identifier, checkpoint and configuration hashes, layer class and options, constants,
    geometry, arguments, source hashes and git head. Each record holds:
    - the 720 ranges, and the pose, ego and staleness fed to perception;
    - the previous executed action, the 70-value observation by branch and the policy action;
    - the issued command (rudder, RPM, S2, vessel rudder, `$CMD` text, sent);
    - the tracks and encounter contexts;
    - the raw pose and its sync age, any unrecognised line, the operator-stop state and the
      timings;
  - `shadow.jsonl`: per decision, the layer's branch, would-change, brake, stop commitment, the
    command it would issue, the detector's time to contact, the clearances, its plan, its run
    time and its lag behind the frame;
  - `telemetry.log`: every received line as received, with the commands, replayable by the mock
    vessel (`fake_vessel_replay.py`);
  - `summary.json`: counts, pose-sync statistics, the shadow layer's totals, operator stops;
  - `display.mp4`: the operator panel as shown.
- **Offline replay.** The decision log alone reproduces every shadow decision offline.
- **In the trials** there are also the relay log, the vessel's ROS 2 bag of every topic, a side
  camera and the run sheet. Target ground truth is kept outside the bridge.
- **Unknown line types** (2026-11-23):
  - any bracketed line that is not 720 integers is kept from the decoder, logged, listed in the
    next decision record and counted;
  - a decoder error is caught;
  - all 53,058 LiDAR lines of the April, May, July and February logs and the bench runs hold 720
    integers, so the change leaves their decisions unchanged.
  - A raw logger with no decoder (`udp_raw_logger.py`, standard library only) records any
    session as received.

## 7. Verification

**Bench parity with the simulator** (`p3_parity_replay.py`; `README_P3_BRIDGE.md`, P-9):

| Run | Result |
|---|---|
| 16 test set v4 episodes (stops, target contacts, interventions, every encounter class, L1-L3, a channel, a null encounter, a no-target leg) × {shadow, active}, development laptop, 2026-11-05 | 32 of 32 pass, 1,497 decisions. Observation (all 70 values), policy action, issued command, executed action and the layer's decision (branch, command, brake, stop, plan, every diagnostic) exactly equal; in shadow mode the worker's path equal too |
| Simulator reference against the recorded traces of the reported layer on the same episodes | 16 of 16 equal, decision by decision |
| Same, personal laptop, 2026-11-14 | 32 of 32, 1,497 decisions; traces 16 of 16 equal |
| Same, Ubuntu lab laptop, 2026-11-25 | 32 of 32, 1,497 decisions; traces 16 of 16 within 1e-9 (one filter clearance differs in the 15th-17th significant digit in 2-31 decisions per active run: the Linux maths library against the Windows one; observation, action, command, changed and brake exactly equal) |
| Same, lab laptop on Python 3.12.3 (2026-11-28) and development laptop on Python 3.12.10 (2026-12-04) | 32 of 32, traces 16 of 16 equal; the policy's actions on 256 sampled observations bit-identical to Python 3.10.11's |
| 3 episodes × {shadow, active} with the staleness model on (p = 0.2, 49 stale frames) | 6 of 6 pass |
| Telemetry encoding at full precision | ranges within the 0.05 m quantisation, pose within 5e-7 m |

Not covered: lost frames (the simulator never drops one), the operator stop, and the
conversion from real telemetry, which only the vessel can show.

**Replays of field logs** (`p3_shadow_replay.py`):
- July 2026, in process: 19 logs, 1,085 decisions. Every frame decided, every observation finite
  and inside the space, one shadow decision per decision, the worker's perception equal to the
  bridge's, no errors.
- July 2026 over UDP loopback (mock vessel → bridge with worker): three logs, 133 decisions,
  equal to the in-process run, and the decision log alone reproduces every shadow decision
  offline. Repeated on the personal laptop (2026-11-14) and the lab laptop (2026-11-25) with the
  same result.
- February 2026, in process: four logs, 1,179 decisions (418, 162, 156, 443), at the 10 Hz
  stream.
- The July runs are open loop for Paper 3: the vessel followed the Paper 2 policy at RPM 12,
  about 1.1-1.3 m/s against the deployed policy's 0.56 m/s, with no target. They test the
  pipeline, not the trials.

**The relay.**
- On the D0 recording (2026-11-26), the relay's pose lines equal the vessel's log in
  144,207 of 144,207, and its LiDAR lines in 16,743 of 16,747. The other four hold the same
  values.
- Bench, 2026-11-28 (recording played on a private ROS domain): the bridge made 254 decisions,
  0.494-0.598 s apart, with every pose fresh.

**Lab, vessel on its stand** (2026-12-03; LAB_SESSION Results). These are lab checks, not field
results.
- **R2, relay to bridge, no-send:** 316 decisions 0.50 s apart (93 % within 0.49-0.60 s, all
  within 0.47-0.61 s), every pose fresh, LiDAR line to decision p50 112 ms, p95 156 ms.
- **C6, the bridge sending through the relay:**
  - 193 decisions, LiDAR line to command sent p50 132 ms, p95 159 ms;
  - the servos and propeller followed the policy's commands (observed), and three zero commands
    were sent on exit.
  - In the lab the walls 1.1-1.5 m away became 30-40 tracks, so the policy often held full
    rudder and the shadow layer latched its stop after 12 s. This was expected in that room and
    is not a trial result.
- **Relay against the vessel's bag:** pose lines equal to `/map_odom` within the 0.1 m / 0.1°
  rounding, LiDAR lines equal to the scans exactly.

**Run time** (`p3_timing.py`; 61 test set v4 episodes, 2,590 decisions; p99, share above 0.5 s):

| Computer | Command path | Layer in the loop | Shadow worker, frame to decision |
|---|---|---|---|
| Development laptop (2026-11-05) | 37.9 ms, 0 % | 0.89 s, 1.9 % | 1.29 s, 2.5 % |
| Personal laptop (2026-11-14) | 27.2 ms, 0 % | 0.887 s, 5.0 % | 2.08 s, 6.9 % |
| Ubuntu lab laptop (2026-11-25) | 18.4 ms, 0 % | 0.697 s, 3.9 % | 1.16 s, 4.5 % |

- July logs over UDP loopback, LiDAR line to command sent, p99:
  - development laptop 86 ms;
  - personal laptop 92 ms;
  - lab laptop 51 ms with the stopping table.
- The layer on the July logs: p99 2.06 s (development laptop).
- **T-14:** the command path meets it with a wide margin; the layer in the loop does not. Shadow
  mode is unaffected, because the worker runs off the command path and its decisions do not
  depend on when they are computed.
- The vessel-link latency is not in these figures. The lab runs above include the relay.
- **Note on Chapter 6:** Section 6.6 quotes the command path as 0.04 s (the development laptop)
  beside the layer's 0.89 s (the personal laptop). Chapter 7 names the computer for every
  figure.

**C-15** (the policy runs unchanged): the bench part is supported (`THESIS_FACTS.md` section 6).

## 8. Open before the trials

From `README_P3_BRIDGE.md` ("Open items"), `FIELD_TRIALS_SESSIONS.md` section 1 (gate, status
2026-12-08) and `FIELD_CALIBRATION_PLAN.md`.
- **Phantom moving tracks** (T-15):
  - on the July logs, with no target, 42 % of decisions carry a dynamic track;
  - 61 % of these lie within 1 m of the map boundary or outside it;
  - the shadow layer would commit a stop in 15 of 19 replays.
  - Most look like basin-wall returns surviving the gate under the start-anchored frame and
    0.1 m / 0.1° poses.
  - The trials start only if the registered frame or the rehearsal removes them; otherwise their
    remaining rate is reported.
- **Telemetry resolution** (P-1): at the July resolution, the observation moves from the
  simulator's on average by 0.11-0.16 (ego), 0.03-0.09 (path), up to 0.40 (target) and 0.53
  (context), in normalised units. The relay's 50 Hz poses and three decimals address the rate
  and resolution; the pose source is still to be chosen (G-3).
- **Pose point and map frame:** the ROS pose is the hull's (section 3). Whether it is the
  simulator's reference point is to be settled; anchoring or the registered frame is to be
  chosen at the rehearsal.
- **Target platform:** a PVC twin-hull catamaran with a vertical pipe for the LiDAR.
  - The tracker's admission gates and the layer's hull completion assume a target of the own
    vessel's size.
  - Open items: the virtual hull at the tracked pipe in the bridge (G-8), the measured outline
    (G-7) and the ground-truth method (G-9).
- **Astern through `$CMD`** (G-5, P-8): accepted by the vessel's program and reversing the ESC.
  Until it is met, there is no E key and no active block.
- **Radio-control override** wins over `$CMD` (G-4): to confirm.
- **When commands stop** (C3): to test.
- **Unit mapping** of rudder % and S2 % to the servo outputs and rudder angle (G-6).
- **Release gate** for starting the own vessel against the target's launch (G-11).
