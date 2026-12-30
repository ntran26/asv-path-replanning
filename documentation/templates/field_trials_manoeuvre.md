# Field trials: the scripted manoeuvre sender

Code reference for `udp_manoeuvre.py` (in `asv-lidar/field_deployment/DYNAMIC/`). The program
sends exact rudder and propulsion commands to the vessel at exact times, for the calibration
(system identification) sessions, and records the telemetry raw on the same clock. It replaces
radio control for those runs: every command is known, timed, repeatable and in the log.

The telemetry link it uses (handshake, line formats, pose layouts, the window) is described in
`field_trials_link.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Send exact, timed commands to identify how the vessel moves, and report the result. |
| **Input** | the name of a manoeuvre and its options |
| **Output** | a raw log with the commands in it; `report.md` and `fit.json` after the session |
| **Run** | `python udp_manoeuvre.py --out <log> turn --rpm 12 --rudder 100 --heading-change 720` |
| **Read first** | [field_trials_link.md](field_trials_link.md) |
| **Related** | [vessel_model.md](vessel_model.md): the model that is fitted |

## Contents

1. Purpose and use
2. Conventions: rudder, propulsion and the command message
3. Design: manoeuvres as generators
4. Module header and helpers
5. Pose tracking: `PoseTrack`
6. The manoeuvres
7. The runner: `Runner`
8. Tests: the stand-in vessel and `field_script_tests.py`
9. Command line and checks
10. After the session: `calibration_report.py`
11. Safety summary

---

## 1. Purpose and use

```bash
python udp_manoeuvre.py --out S1b-B-01.log steps --rpm 0 --rudder 25 50 100
python udp_manoeuvre.py --out S1b-D-01.log turn --rpm 12 --rudder 100 --heading-change 720
python udp_manoeuvre.py --out S1b-E-01.log zigzag --rpm 12 --delta 20 --psi 20
python field_script_tests.py manoeuvre        # the tests, without a vessel
```

The link and the rudder sign come from the CONFIG section at the top of the script: the odom relay on this computer, local port 5003, sign
-1. `--server-ip` takes the vessel's own link instead.

| Manoeuvre | What is sent | What it identifies |
| --- | --- | --- |
| `hold` | one constant command for a time | straight-line speed points, steady turns |
| `coast` | run-up at an RPM, then zero propulsion | the speed decay (drag) |
| `steps` | rudder 0 → +a → 0 → −a → 0 for each amplitude a, repeated | the rudder's turning response |
| `ramp` | rudder ramped at a set rate to +a, to −a, back to 0 | the response over the whole rudder range |
| `turn` | run-up, then a fixed rudder until a heading change or a time | the turning circle |
| `zigzag` | run-up, then a δ/ψ zig-zag that switches on the measured heading | the standard zig-zag test (overshoots) |
| `stop` | run-up, then full astern, rudder centred, until stopped | the crash-stop distance |
| `sequence` | commands from a CSV file (time, rudder, rpm) | any custom input |

Each manoeuvre starts when Enter is pressed in the terminal, after the telemetry is flowing.

| File | Content |
| --- | --- |
| `<out>` | every datagram as received, with `#CMD` lines (each command sent) and `#MAN` lines (phases and events) between them |
| `<out>.arrivals.csv` | arrival number, wall-clock time, time since start, size |
| `<out>.commands.csv` | each command: times, phase, reason, rudder, rpm, S2, the text sent, whether it was sent |
| `<out>.meta.json` | options, events (switch times, overshoots, stop), how the run ended, the video's summary |
| `<out>.mp4` | the window as shown, in real time (by default; `--no-record-video` turns it off, `--out-video` names another file) |

## 2. Conventions

- **Rudder (`rudder_pct`).** Percent of full rudder, in the simulator's convention: positive turns
  to starboard (the heading increases). The vessel's rudder sign is opposite, so the message
  carries `--rudder-sign` (−1) times the value, as the bridges send it.
- **Propulsion (`rpm`).** The simulator's propulsion unit, 0 to 24 (cruise 6). The vessel receives
  S2 = rpm / `--rpm-max` × 100 percent of full thrust. A negative value (astern) is allowed only
  with `--allow-astern`; S2 = −100 is full astern.
- **Message.** `$CMD,<vessel rudder>,<S2>` with two decimals, for example `$CMD,-25.00,50.00` for
  25 % starboard rudder at half thrust.
- **Heading change.** Heading changes are computed from the pose's heading (clockwise positive),
  *unwrapped*, so two full turns read 720°.

## 3. Design: manoeuvres as generators

Every manoeuvre is a Python **generator function**: a function containing `yield`. Calling it
does not run it; it returns an object that runs up to the next `yield` each time the caller asks
for the next item. Each manoeuvre yields one of two things:

- a tuple `(rudder_pct, rpm, phase, reason)`, meaning "send this command now";
- `None`, meaning "nothing new: carry on receiving and keeping the link alive".

The runner's loop (section 7.6) takes one item at a time. Between items it sends commands, repeats
the current one as a keep-alive, receives telemetry, and checks the watchdog, time limit and
fence. A manoeuvre can therefore be written as straight-line code ("set the rudder, wait 4 s, set
it back"), while the runner keeps everything else going between steps. The waits are themselves
generators that yield `None` until the time has passed.

---

## 4. Module header and helpers

@code field_deployment/DYNAMIC/udp_manoeuvre.py | import argparse | RE_STAMP

- Standard library only, so the file can be copied alone to any computer.
- `ZERO` is the zero command (rudder 0, rpm 0).
- `POSE_MAPS` and `RE_POSE` are copies of the decoder's pose layouts and pose pattern
  (`field_trials_link.md`, sections 3.3 and 4.6).
- `RE_STAMP` recognises any line carrying the vessel's stamp, so telemetry can be told from the
  `hey` replies.

@code field_deployment/DYNAMIC/udp_manoeuvre.py | def stamp_seconds | < # ----

- `stamp_seconds` turns `HH:MM:SS.ffffff` into seconds of the day.
- `wrap180` maps an angle difference into [−180, 180). `+ 540` is `+ 180 + 360`, which keeps the
  value positive before `%`.
- `free_name` never overwrites a file (adds `_2`, `_3`, …), and `utc_now` gives an ISO time
  stamp for the meta file.
- `Abort` and `FenceStop` are exception types used to end a manoeuvre early. `FenceStop` is a
  kind of `Abort`, so it can be handled separately (with braking) or together.

## 5. Pose tracking: `PoseTrack`

@code field_deployment/DYNAMIC/udp_manoeuvre.py::PoseTrack

Keeps what the manoeuvres need from the pose lines: the total heading change and the speed.

- **`feed`** reads one line. A pose line is decoded with the chosen layout.
  - The heading change from the previous pose is added to `unwrapped`, through `wrap180`, so a
    pass through north counts as a small step.
  - A time that jumps back by more than 12 h is taken as a pass through midnight.
  - The history keeps (time, x, y) for at least 5 s, or three speed windows.
  - The arrival time of the last pose is kept for the pose watchdog.
- **`speed`** finds the newest pose at least one window (`--speed-window-s`, 1 s) older than the
  latest, and returns the distance between them divided by the time:
  $U = \sqrt{\Delta x^2 + \Delta y^2}/\Delta t$. A one-second baseline smooths the vessel's 0.1 m
  rounding. Until the window is covered, the speed is `None` (unknown).

The vessel's own stamps are used for the speed, not the arrival times, so network bunching does
not distort it.

---

## 6. The manoeuvres

### 6.1 Shared helpers: `Context` and the run-up

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Context

- `now()` is the time since the manoeuvre started (Enter).
- `wait(seconds)` is a generator that yields `None` until the time has passed. A manoeuvre waits
  with `for _ in ctx.wait(4.0): yield None`, which hands control back to the runner during the wait.
- `event()` records a named event (written as a `#MAN` line and kept for the meta file).

@code field_deployment/DYNAMIC/udp_manoeuvre.py::runup

Straight running at the chosen RPM for `--runup-s` before the measured part. 15 s by default,
long enough to reach about 90 % of the steady speed: about 14 s at rpm 6, 7 s at rpm 12.

### 6.2 `hold` and `coast`

@code field_deployment/DYNAMIC/udp_manoeuvre.py::m_hold

One command, then a wait of `--duration-s`.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::m_coast

Run-up at `--rpm` with the rudder centred, then propulsion off for `--coast-s`. The speed decay
after the cut gives the hull's drag.

### 6.3 `steps` and `ramp`

@code field_deployment/DYNAMIC/udp_manoeuvre.py::m_steps

1. A settling hold at rudder 0.
2. For each amplitude a and each repeat: four steps, +a, 0, −a, 0, each held for `--hold-s`.
3. With `--reversal`, also +a, −a, +a, 0 for each amplitude: direct reversals, without passing
   through 0.

Each command carries a `reason` text naming the step, which ends up in the log.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::m_ramp

Three legs (0 → +a, +a → −a, −a → 0). On each leg the fraction done is (time since the leg
started) / (leg length / rate). The rudder is the linear interpolation
`start + (end − start) × fraction`, sent every 0.05 s, with a hold after each leg. A zero-length
leg is done at once.

### 6.4 `turn`

@code field_deployment/DYNAMIC/udp_manoeuvre.py::m_turn

1. Run-up, then the heading change is zeroed (`psi0`) and the fixed rudder applied.
2. **Direction check.** After 10° of turn, the program reports which way the vessel turns and
   whether that matches the rudder's sign. Positive rudder must turn to starboard. On the first
   day on the vessel, this check confirms `--rudder-sign`.
3. The turn ends when the absolute heading change reaches `--heading-change` (for example 720° for
   two full circles), or after `--duration-s`.
4. The rudder is centred and the run continues straight for `--after-s`.

### 6.5 `zigzag`

@code field_deployment/DYNAMIC/udp_manoeuvre.py::m_zigzag

The standard δ/ψ zig-zag test: rudder δ is applied; when the heading has changed by ψ in that
direction, the rudder is reversed to −δ; when the heading has changed by ψ the other way, it is
reversed again; and so on. The rudder in percent is δ / 40° × 100 (section 9.2).

1. **Response sense.** The first helm is held until the heading has moved 5° (or ψ, if smaller).
   The direction it moved is the *sense*: +1 if a positive rudder increases the heading. Using the
   measured sense keeps the switching correct even if the rudder sign were wrong.
2. **Progress in the commanded direction:**
   `along = ψ · sense · sign(rudder)`, the heading change counted positive in the direction the
   current rudder is turning the vessel.
3. **Switch** when `along ≥ ψ`: the rudder is reversed, the switch counted and recorded, and the
   new command yielded.
4. **Overshoot.** After each switch, the vessel keeps turning the old way for a while. `peak`
   tracks how far the heading went past the switch point in the old direction. When the next
   switch comes, `peak − ψ` is that switch's overshoot angle. The first switch has no overshoot to
   report; the last one is measured during the `--after-s` tail. The overshoots are recorded as one
   event.
5. The rudder is centred at the end.

### 6.6 `stop`

@code field_deployment/DYNAMIC/udp_manoeuvre.py::m_stop

1. Run-up, and optionally a settled turn at `--rudder` for `--turn-s` (a stop from a turn).
2. The speed and heading change at the order are recorded, then full astern
   (S2 = `--astern-s2`, −100 by default) with the rudder centred.
3. Astern lasts at least `--min-astern-s`, and ends when the measured speed is at or below
   `--stop-speed` (0.08 m/s), or after `--max-astern-s` (8 s) at most.
4. Propulsion off, and logging at rest for `--after-s`.

Astern needs `--allow-astern`, a guard against sending it by mistake.

### 6.7 `sequence`

@code field_deployment/DYNAMIC/udp_manoeuvre.py::m_sequence

Each row (time, rudder, rpm) is sent when its time is reached and held until the next row: a
*zero-order hold*. The rows are read and checked in `finalise` (section 9.2).

---

## 7. The runner: `Runner`

### 7.1 State

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.__init__

Holds the options, the pose track, the socket, the current command and phase, the clocks (start,
manoeuvre start, last command sent, last telemetry, first datagram), the counts, the events, how
the run ended, and the window (`None` without one).

### 7.2 Messages and the window's panel

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.say

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.view_status

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.view_banner

- `say` prints and passes the message to the window.
- `view_status` builds the window's left panel: the manoeuvre, a coloured line saying whether
  commands are really sent or this is a dry run, the phase, the last command (text and values),
  the heading change, the speed, the telemetry age, and whether the pose is inside the fence.
- `view_banner` picks the large banner:
  - after a fence stop without astern, `TAKE OVER BY RADIO CONTROL`;
  - before telemetry, `WAITING FOR TELEMETRY`;
  - before Enter, `PRESS ENTER`.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.event

An event gets the time since the manoeuvre started and since the program started. It is kept in
the list and written into the log immediately as `#MAN,{json}`, so it sits between the telemetry
lines on the same clock. `separators=(",", ":")` writes compact JSON without spaces.

### 7.3 Commands

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.message

Builds the message text from a simulator command:

1. S2 = rpm / rpm_max × 100, limited to [0, 100], or to [−100, 100] with astern permitted.
2. Rudder limited to [−100, 100], times the rudder sign.
3. Two decimals each. `+ 0.0` turns a negative zero into a plain zero, so the text never reads
   `-0.00`.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.send

1. In a dry run nothing goes out, but everything is still logged.
2. A `#CMD` line goes into the raw log, with:
   - the time since start and the Unix time;
   - the phase and reason (commas replaced so the line stays one CSV-like record);
   - the simulator values, S2, the exact text, and whether it was sent.
3. The same goes into `commands.csv`, flushed at once.
4. Every command except keep-alives is printed.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.inside_fence

`True`/`False` for whether the latest pose is inside the fence box, which `finalise` has already
shrunk by the margin; `None` without a fence or a pose.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.zero

The safe ending: rudder 0 and propulsion 0, sent three times 0.1 s apart, so a single lost
datagram cannot leave the vessel running. Ctrl+C and a closed terminal are ignored meanwhile
(`field_common.uninterrupted`, bridge document, section 5.3).

### 7.4 Telemetry

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.receive

Waits up to `timeout` for one datagram (redrawing the window first, at most at its frame rate).

Each call also greets the server when due. A datagram of another sender is dropped.

1. The datagram goes to the log unchanged, and its arrival to the arrivals file.
2. Each line is then fed to the pose track and the window. Only stamped lines count as telemetry
   for the watchdog: the vessel answers each command with `hey`, and those replies must not keep
   the watchdog quiet if the real telemetry stops.
3. Errors while reading the lines are ignored. The datagram is already on disk.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.render

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.drain

`drain(until)` keeps receiving until a given time, in waits of at most 20 ms, and always does at
least one very short receive.

### 7.5 Files and choosing the manoeuvre

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.open_files

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.close_files

The raw log is unbuffered (each datagram written at once); the arrivals file is line-buffered. The
meta file is written at the end (`write_meta`), with `default=str` so any value JSON cannot represent is written
as text instead of failing.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.generator

Builds the chosen manoeuvre's generator. The three that use the measured heading or speed also
receive the pose track.

### 7.6 The run

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.run | def run( | self.view = None

Set-up:

1. The socket gets a 4 MB receive buffer and is bound to the local port. If another program holds
   the port, the run stops with that message.
2. The files are opened and the meta record started.
3. The window is opened, with the fence, inside `try`. Unless `--no-record-video` is given, it is
   recorded to `<out>.mp4` (or `--out-video`) until it closes (window video: telemetry link
   document, section 8.4).

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.run | # 1. Handshake | < # 2. Wait

**Step 1, handshake.** `START` is sent every `--hello-every-s` until a datagram *and* a stamped
telemetry line have arrived.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.run | # 2. Wait | # 3. The

**Step 2, waiting for Enter.**

1. Two seconds of logging. Manoeuvres that need the heading or speed (`turn`, `zigzag`, `stop`) are
   refused if no pose line was recognised, which points to a wrong format or layout. With a fence set,
   this holds for every manoeuvre, because the fence is only as good as the pose.
2. The pose is reported against the fence.
3. A background thread waits for Enter (`input()`), so the main loop keeps receiving and logging
   in the meantime. In the tests an already-set event replaces the key press.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.run | self.waiting_enter = False | self.drain(tail_end

**Step 3, the manoeuvre.** For each item the generator yields:

- **A command:** it becomes the current command and is sent at once.
- **`None`:** the current command is repeated as a keep-alive whenever `1/--cmd-rate` (0.5 s) has
  passed. The vessel always holds a fresh command.
- **Checks, every pass,** each raising an exception that ends the manoeuvre:
  - telemetry silent for longer than `--watchdog-s` (1.5 s);
  - for manoeuvres that need the pose, and for all with a fence, no pose line for that long;
  - the manoeuvre longer than `--max-s` (180 s);
  - the pose outside the fence less its margin (`FenceStop`).
- A status line every `--status-s`.
- `drain(now + 0.01)` receives for 10 ms before the next item, so the loop runs at about 100 Hz.

When the generator is exhausted, the zero command goes out three times and `--tail-s` more seconds
of telemetry are logged.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.run | except FenceStop | return self

**Endings.** Every way out sends the zero command:

- **Fence, with astern permitted:** full astern with the rudder centred, repeated as keep-alive,
  for at most 8 s or until the measured speed is 0.08 m/s or less (after at least 1 s), then zero.
- **Fence, without astern:** propulsion cut, and the message and banner say to take over by radio
  control. Coasting from rpm 12 covers about 13 m in the model, so the operator must act.
- **Other aborts** (watchdog, pose lost, time limit), **Ctrl+C** or a closed terminal, and **any
  unexpected error:** zero and record why. The error branch protects even the zeroing with its own `try`.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::Runner.finish

Closes the socket, completes and writes the meta file, prints a summary, and draws the window a
last time. After a fence stop, the take-over banner stays visible for 2 s before the window closes.
Closing the window finishes its video, and the meta file is written again with the video's
summary.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::describe

A one-line description of the manoeuvre and its parameters, for the console, the window and the
meta file.

---

## 8. Tests: the stand-in vessel and `field_script_tests.py`

The tests are kept in a script of their own, so the deployed program holds no test code.

@code field_deployment/DYNAMIC/field_script_tests.py::ToyVessel

A thread that behaves like the vessel, fast enough that a whole manoeuvre takes seconds:

1. It waits for the handshake, then every 0.1 s reads any commands (replying `hey` to each, as the
   vessel does) and integrates simple kinematics:
   - the speed tends to 0.2 m/s per rpm unit, with a 0.5 s time constant: $u \leftarrow u + (u^* - u)\,\min(1, \Delta t/0.5)$;
   - astern brakes at 2 m/s²;
   - the yaw rate is 3°/s per percent of rudder at 1 m/s. The vessel's rudder is minus the
     simulator's, hence `-rud_vessel`.
2. It sends a pose line at 10 Hz and a LiDAR line (all 10 m) at 2 Hz. `silent_after_s` stops the
   telemetry after a time, and `pose_silent_after_s` the pose lines alone, to test the watchdog.

The stand-in writes its pose in the July layout. Under the default `nov2026` reading its position
appears rotated by 180°, while heading changes and speeds, which the manoeuvres use, are the same.
The fence case still ends at the fence, at the box's opposite edge.

@code field_deployment/DYNAMIC/field_script_tests.py::test_manoeuvre

Eight cases, each against a fresh stand-in vessel, with the window off and Enter pre-pressed:

| Case | Checks |
| --- | --- |
| `steps` | every command sent reached the vessel and is in `commands.csv`; ±25 % are sent as `$CMD,∓25.00,0.00` (the rudder sign) |
| `zigzag` | four switches with alternating rudder (−50, +50, −50, +50, i.e. δ = 20° of 40°), overshoots reported |
| `stop` | refused without `--allow-astern`; with it, full astern sent and the "stopped" event reached |
| watchdog | telemetry stops after 3 s; the run aborts with "telemetry lost" and the last command is zero |
| fence | the vessel leaves a small box; the run aborts at the fence and the last command is zero |
| fence, pose lost | the pose lines stop while LiDAR lines go on; the run aborts and the last command is zero |
| fence, no pose | no pose line at all: the run is refused and nothing is sent |
| `sequence` | rows from a CSV file sent at their times (±30 % rudder at rpm 6, S2 25) |

---

## 9. Command line and checks

### 9.1 Options

@code field_deployment/DYNAMIC/udp_manoeuvre.py::common_args

The link and safety options. They are accepted both before and after the manoeuvre name. To make
that work, they are added twice: once to the main parser with defaults, and once to a shared
parser with `argparse.SUPPRESS` as the default. A suppressed default leaves the value from the main
parser untouched unless the option is actually given after the manoeuvre name.

Notable defaults:

- `--cmd-rate 2` (keep-alive every 0.5 s);
- `--watchdog-s 1.5`;
- `--max-s 180`;
- `--speed-window-s 1.0`;
- `--fence-margin-m 1.5`. The pose is the hull reference point and the bow is 0.86 m ahead of it.

`--fence` must be written with `=` (`--fence=-10,0,0,25`), because a value starting with `-` would
otherwise be read as an option.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::build_parser

One sub-command per manoeuvre, each with its own options. The `add_parser` wrapper gives every
sub-command the shared options and turns off abbreviated option names.

### 9.2 Derived values and checks: `finalise`

@code field_deployment/DYNAMIC/udp_manoeuvre.py::finalise

- `zigzag`: the rudder angle δ in degrees becomes percent of the 40° maximum.
- `turn`: an end condition is required (heading change or duration).
- `stop`: refused without `--allow-astern`. The astern S2 is converted back to the rpm unit.
- `sequence`:
  - the CSV is read, skipping comment lines (`#`) and the header (a row that does not convert to
    numbers);
  - an empty file is refused;
  - negative rpm needs `--allow-astern`.
- The rpm must lie within 0 and `--rpm-max`.
- The fence is parsed, refused if it is smaller than twice the margin, and stored already shrunk
  by the margin (`fence_box`).
- Without `--out`, the log goes to `manoeuvre_logs/<manoeuvre>_<date>_<time>.log`.

@code field_deployment/DYNAMIC/udp_manoeuvre.py::main

CONFIG's relay and rudder sign are applied here, for a run started by hand; the tests build their options from the parser and do not read them.

The exit status is 0 for a completed manoeuvre, 1 for an aborted one, and 2 if the port could not
be opened.

---

## 10. After the session: `calibration_report.py`

Reads the logs of a session and writes what the vessel did, beside what the present vessel model does
under the same commands. It then fits the model's parameters to the logs. Nothing in the simulator
changes.

```bash
python calibration_report.py pool_2027-01-15/*.log --out pool_2027-01-15/calibration
python calibration_report.py pool_2027-01-15/*.log --out pool_2027-01-15/calibration --no-fit
```

| File | Content |
| --- | --- |
| `report.md` | measured and modelled quantities, data quality, the fit, the thresholds these logs can answer |
| `measures.csv` | the quantities, one per row |
| `fit.json` | the fitted parameters with their intervals |

### 10.1 Reading a log

@code field_deployment/DYNAMIC/calibration_report.py::read_log

The commands (`#CMD` lines) carry the laptop's clock and the telemetry the vessel's. The offset between
the two is the smallest arrival delay seen (the 1st percentile): a datagram can arrive late, never early.

@code field_deployment/DYNAMIC/calibration_report.py::Run

Everything is put on one 0.05 s grid. Speeds are slopes of a quadratic fitted over 1.05 s of poses. The
turn rate comes from the gyro when the log has it, less its bias at rest. `ok` marks the samples without
a telemetry gap.

### 10.2 The model and the measures

@code field_deployment/DYNAMIC/calibration_report.py::simulate

The simulator's equations (`bluefin/dynamics.py`) for many runs at once. The rudder delay may lie between
two steps, so the result changes smoothly with it, which the fit needs.

@code field_deployment/DYNAMIC/calibration_report.py::measure

The quantities of each manoeuvre: steady turn rate and radius after the first 90° of a turn, the
overshoots and period of a zig-zag, the speed at the end of a `hold`, the drag from a coast-down
($1/u = 1/u_0 + kt$), and the time and head reach of a stop. The same function measures the model's runs.

### 10.3 The fit

@code field_deployment/DYNAMIC/calibration_report.py::Windows

The logs are cut into 10 s windows of motion. The model starts each window from the measured state. A small
error in that state grows over the window, most of all in heading, because the hull damps yaw weakly.
`weights` carries this uncertainty through the model, so the fit does not mistake it for damping.

@code field_deployment/DYNAMIC/calibration_report.py::descend

@code field_deployment/DYNAMIC/calibration_report.py::fit

Nine parameters are fitted by weighted least squares (Levenberg-Marquardt, `descend`) from four starting
points. The 95 % intervals come from drawing the runs again with replacement. A parameter that ends at its
bound is reported as not identified.

@code field_deployment/DYNAMIC/calibration_report.py::thresholds

Which identification thresholds of the calibration plan these logs meet.

---

## 11. Safety summary

| Situation | Action |
| --- | --- |
| Ctrl+C or a closed terminal | zero command three times, stop |
| No telemetry for `--watchdog-s` (1.5 s) | zero, abort |
| No pose for 1.5 s (turn, zig-zag, stop; every manoeuvre with a fence) | zero, abort |
| Manoeuvre longer than `--max-s` | zero, abort |
| Pose within `--fence-margin-m` of the fence | with astern: brake until stopped, then zero; without: zero and the take-over message |
| Any program error | zero, abort |
| Astern requested without `--allow-astern` | refused before anything is sent |

The radio-control override on the vessel remains the physical safety at all times. The window
only displays; it never commands.
