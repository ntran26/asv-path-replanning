<!-- Built by documentation/tools/build_code_docs.py from templates/field_trials_manoeuvre.md; edit the template, not this file. -->
# Field trials: the scripted manoeuvre sender

Code reference for `udp_manoeuvre.py` (in `asv-lidar/field_deployment/DYNAMIC/`). The program
sends exact rudder and propulsion commands to the vessel at exact times, for the calibration
(system identification) sessions, and records the telemetry raw on the same clock. It replaces
radio control for those runs: every command is known, timed, repeatable and in the log.

The telemetry link it uses (handshake, line formats, pose layouts, the window) is described in
`field_trials_link.md`.

## Contents

1. Purpose and use
2. Conventions: rudder, propulsion and the command message
3. Design: manoeuvres as generators
4. Module header and helpers
5. Pose tracking: `PoseTrack`
6. The manoeuvres
7. The runner: `Runner`
8. The stand-in vessel and the self-test
9. Command line and checks
10. Safety summary

---

## 1. Purpose and use

```bash
python udp_manoeuvre.py --server-ip 10.201.205.110 --out S1b-B-01.log steps --rpm 0 --rudder 25 50 100
python udp_manoeuvre.py --server-ip 10.201.205.110 --out S1b-D-01.log turn --rpm 12 --rudder 100 --heading-change 720
python udp_manoeuvre.py --server-ip 10.201.205.110 --out S1b-E-01.log zigzag --rpm 12 --delta 20 --psi 20
python udp_manoeuvre.py --selftest
```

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

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 57-84</sub>

```python
import argparse
import csv
import json
import math
import os
import re
import socket
import sys
import threading
import time
from datetime import datetime, timezone

HELLO = "START"
ZERO = (0.0, 0.0)

# The pose format of log_parser.BluefinStreamDecoder (copied: standard library only).  A pose line
# [ts]A,B,C is read by --pose-map: nov2026 (default) x = -B, y = A, heading = -C, the vessel's output
# since November 2026 (D0 logs and videos of 2026-11-26: x across the basin from the left wall, y up
# the basin from the near end); july x = B, y = -A, heading = -C, the July decoder.  Heading changes
# and speeds are the same under both; the --fence box is written in the chosen frame.
POSE_MAPS = {
    "nov2026": lambda a, b, c: (-b, a, -c),
    "july": lambda a, b, c: (b, -a, -c),
}
RE_POSE = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]"
    r"(?P<y>[-+]\d+\.\d+),(?P<x>[-+]\d+\.\d+),(?P<yaw>[-+]\d+\.\d+)\s*$")
RE_STAMP = re.compile(r"^\[\d{2}:\d{2}:\d{2}\.\d+\]")        # a telemetry line carries the vessel's stamp
```

- Standard library only, so the file can be copied alone to any computer.
- `ZERO` is the zero command (rudder 0, rpm 0).
- `POSE_MAPS` and `RE_POSE` are copies of the decoder's pose layouts and pose pattern
  (`field_trials_link.md`, sections 3.3 and 4.6).
- `RE_STAMP` recognises any line carrying the vessel's stamp, so telemetry can be told from the
  `hey` replies.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 87-115</sub>

```python
def stamp_seconds(ts):
    hh, mm, rest = ts.split(":")
    return int(hh) * 3600 + int(mm) * 60 + float(rest)


def wrap180(deg):
    return (deg + 540.0) % 360.0 - 180.0


def free_name(path):
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    k = 2
    while os.path.exists("%s_%d%s" % (stem, k, ext)):
        k += 1
    return "%s_%d%s" % (stem, k, ext)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Abort(Exception):
    pass


class FenceStop(Abort):
    pass
```

- `stamp_seconds` turns `HH:MM:SS.ffffff` into seconds of the day.
- `wrap180` maps an angle difference into [−180, 180). `+ 540` is `+ 180 + 360`, which keeps the
  value positive before `%`.
- `free_name` never overwrites a file (adds `_2`, `_3`, …), and `utc_now` gives an ISO time
  stamp for the meta file.
- `Abort` and `FenceStop` are exception types used to end a manoeuvre early. `FenceStop` is a
  kind of `Abort`, so it can be handled separately (with braking) or together.

## 5. Pose tracking: `PoseTrack`

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 121-164</sub>

```python
class PoseTrack:
    """Heading change (unwrapped) and speed over a window, from the vessel's pose lines and stamps."""

    def __init__(self, speed_window_s, pose_map="nov2026"):
        self.window = float(speed_window_s)
        self.pose_map = POSE_MAPS[pose_map]
        self.history = []               # (t_vessel, x, y)
        self.heading = None             # deg, decoder convention
        self.unwrapped = 0.0
        self.t_last_mono = None
        self.count = 0

    def feed(self, line, t_mono):
        m = RE_POSE.match(line.strip())
        if m is None:
            return False
        t = stamp_seconds(m.group("ts"))
        x, y, hdg = self.pose_map(float(m.group("y")), float(m.group("x")), float(m.group("yaw")))
        if self.heading is not None:
            self.unwrapped += wrap180(hdg - self.heading)
        self.heading = hdg
        if self.history and t < self.history[-1][0] - 43200:     # past midnight
            t += 86400
        self.history.append((t, x, y))
        while len(self.history) > 2 and t - self.history[0][0] > max(5.0, 3 * self.window):
            self.history.pop(0)
        self.t_last_mono = t_mono
        self.count += 1
        return True

    def speed(self):
        """Speed over the window (m/s), or None until the window is covered."""
        if len(self.history) < 2:
            return None
        t1, x1, y1 = self.history[-1]
        best = None
        for t0, x0, y0 in reversed(self.history[:-1]):
            if t1 - t0 >= self.window:
                best = (t0, x0, y0)
                break
        if best is None:
            return None
        t0, x0, y0 = best
        return math.hypot(x1 - x0, y1 - y0) / (t1 - t0)
```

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

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 170-184</sub>

```python
class Context:
    def __init__(self, runner):
        self.r = runner

    def now(self):
        return time.monotonic() - self.r.t_manoeuvre

    def wait(self, seconds):
        """Yield control until `seconds` have passed (the runner keeps receiving and sending)."""
        end = self.now() + float(seconds)
        while self.now() < end:
            yield None

    def event(self, kind, **data):
        self.r.event(kind, **data)
```

- `now()` is the time since the manoeuvre started (Enter).
- `wait(seconds)` is a generator that yields `None` until the time has passed. A manoeuvre waits
  with `for _ in ctx.wait(4.0): yield None`, which hands control back to the runner during the wait.
- `event()` records a named event (written as a `#MAN` line and kept for the meta file).

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 239-242</sub>

```python
def runup(ctx, a):
    yield (0.0, a.rpm, "runup", "start")
    for _ in ctx.wait(a.runup_s):
        yield None
```

Straight running at the chosen RPM for `--runup-s` before the measured part. 15 s by default,
long enough to reach about 90 % of the steady speed: about 14 s at rpm 6, 7 s at rpm 12.

### 6.2 `hold` and `coast`

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 187-190</sub>

```python
def m_hold(ctx, a):
    yield (a.rudder, a.rpm, "hold", "start")
    for _ in ctx.wait(a.duration_s):
        yield None
```

One command, then a wait of `--duration-s`.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 193-199</sub>

```python
def m_coast(ctx, a):
    yield (0.0, a.rpm, "runup", "start")
    for _ in ctx.wait(a.runup_s):
        yield None
    yield (0.0, 0.0, "coast", "propulsion off")
    for _ in ctx.wait(a.coast_s):
        yield None
```

Run-up at `--rpm` with the rudder centred, then propulsion off for `--coast-s`. The speed decay
after the cut gives the hull's drag.

### 6.3 `steps` and `ramp`

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 202-218</sub>

```python
def m_steps(ctx, a):
    yield (0.0, a.rpm, "steps", "start")
    for _ in ctx.wait(a.hold_s):
        yield None
    for amp in a.rudder:
        for k in range(a.repeats):
            for target in (amp, 0.0, -amp, 0.0):
                yield (target, a.rpm, "steps", "step to %+.0f (amplitude %.0f, repeat %d)" % (target, amp, k + 1))
                for _ in ctx.wait(a.hold_s):
                    yield None
    if a.reversal:
        for amp in a.rudder:
            for k in range(a.repeats):
                for target in (amp, -amp, amp, 0.0):
                    yield (target, a.rpm, "reversal", "step to %+.0f (amplitude %.0f, repeat %d)" % (target, amp, k + 1))
                    for _ in ctx.wait(a.hold_s):
                        yield None
```

1. A settling hold at rudder 0.
2. For each amplitude a and each repeat: four steps, +a, 0, −a, 0, each held for `--hold-s`.
3. With `--reversal`, also +a, −a, +a, 0 for each amplitude: direct reversals, without passing
   through 0.

Each command carries a `reason` text naming the step, which ends up in the log.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 221-236</sub>

```python
def m_ramp(ctx, a):
    yield (0.0, a.rpm, "ramp", "start")
    for _ in ctx.wait(a.hold_s):
        yield None
    for start, end in ((0.0, a.to), (a.to, -a.to), (-a.to, 0.0)):
        span = abs(end - start) / a.rate
        t0 = ctx.now()
        while True:
            frac = min(1.0, (ctx.now() - t0) / span) if span > 0 else 1.0
            yield (start + (end - start) * frac, a.rpm, "ramp", "ramp")
            if frac >= 1.0:
                break
            for _ in ctx.wait(0.05):
                yield None
        for _ in ctx.wait(a.hold_s):
            yield None
```

Three legs (0 → +a, +a → −a, −a → 0). On each leg the fraction done is (time since the leg
started) / (leg length / rate). The rudder is the linear interpolation
`start + (end − start) × fraction`, sent every 0.05 s, with a hold after each leg. A zero-length
leg is done at once.

### 6.4 `turn`

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 245-271</sub>

```python
def m_turn(ctx, a, track):
    for c in runup(ctx, a):
        yield c
    psi0 = track.unwrapped
    yield (a.rudder, a.rpm, "turn", "helm %+.0f" % a.rudder)
    ctx.event("helm", heading_change=0.0)
    t0 = ctx.now()
    told = False
    while True:
        signed = track.unwrapped - psi0
        change = abs(signed)
        if not told and change >= 10.0:
            told = True
            side = "starboard (heading increasing)" if signed > 0 else "port (heading decreasing)"
            expected = (signed > 0) == (a.rudder > 0)
            ctx.event("turning", side=side, as_expected=expected,
                      note="positive rudder should turn to starboard" if not expected else "")
        if a.heading_change and change >= a.heading_change:
            ctx.event("heading change reached", heading_change=round(signed, 1), seconds=round(ctx.now() - t0, 2))
            break
        if a.duration_s and ctx.now() - t0 >= a.duration_s:
            ctx.event("duration reached", heading_change=round(signed, 1))
            break
        yield None
    yield (0.0, a.rpm, "straighten", "rudder centred")
    for _ in ctx.wait(a.after_s):
        yield None
```

1. Run-up, then the heading change is zeroed (`psi0`) and the fixed rudder applied.
2. **Direction check.** After 10° of turn, the program reports which way the vessel turns and
   whether that matches the rudder's sign. Positive rudder must turn to starboard. On the first
   day on the vessel, this check confirms `--rudder-sign`.
3. The turn ends when the absolute heading change reaches `--heading-change` (for example 720° for
   two full circles), or after `--duration-s`.
4. The rudder is centred and the run continues straight for `--after-s`.

### 6.5 `zigzag`

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 274-315</sub>

```python
def m_zigzag(ctx, a, track):
    for c in runup(ctx, a):
        yield c
    psi0 = track.unwrapped
    rudder = a.delta_pct
    yield (rudder, a.rpm, "zigzag", "first helm %+.0f" % rudder)
    ctx.event("first helm", rudder=rudder)
    sense = None                    # heading change sign for a positive rudder, from the response
    switches = 0
    peak, peaks = 0.0, []
    while switches < a.switches:
        psi = track.unwrapped - psi0
        if sense is None:
            if abs(psi) >= min(5.0, a.psi):
                sense = 1.0 if psi > 0 else -1.0
                ctx.event("response sense", positive_rudder_turns="heading increasing" if sense > 0 else "heading decreasing")
            yield None
            continue
        along = psi * sense * (1.0 if rudder > 0 else -1.0)      # change in the commanded direction
        if switches > 0:
            peak = max(peak, -psi * sense * (1.0 if rudder > 0 else -1.0))  # overshoot past the last switch
        if along >= a.psi:
            if switches > 0:
                peaks.append(round(peak - a.psi, 2))
            rudder = -rudder
            switches += 1
            peak = -1e9
            ctx.event("switch", n=switches, heading_change=round(psi, 1), rudder=rudder)
            yield (rudder, a.rpm, "zigzag", "switch %d to %+.0f" % (switches, rudder))
            continue
        yield None
    # the overshoot after the last switch
    t_end = ctx.now() + a.after_s
    while ctx.now() < t_end:
        psi = track.unwrapped - psi0
        peak = max(peak, -psi * sense * (1.0 if rudder > 0 else -1.0))
        yield None
    peaks.append(round(peak - a.psi, 2))
    ctx.event("overshoots", degrees=peaks, note="heading past +/-psi after each switch, from the pose")
    yield (0.0, a.rpm, "straighten", "rudder centred")
    for _ in ctx.wait(2.0):
        yield None
```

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

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 318-339</sub>

```python
def m_stop(ctx, a, track):
    for c in runup(ctx, a):
        yield c
    if a.rudder:
        yield (a.rudder, a.rpm, "turn", "settle into the turn at %+.0f" % a.rudder)
        for _ in ctx.wait(a.turn_s):
            yield None
    ctx.event("stop ordered", speed=track.speed(), heading_change=round(track.unwrapped, 1))
    yield (0.0, a.astern_rpm, "astern", "full astern, rudder centred")
    t0 = ctx.now()
    while True:
        u = track.speed()
        if ctx.now() - t0 >= a.min_astern_s and u is not None and u <= a.stop_speed:
            ctx.event("stopped", seconds=round(ctx.now() - t0, 2), speed=round(u, 3))
            break
        if ctx.now() - t0 >= a.max_astern_s:
            ctx.event("astern time limit", seconds=round(ctx.now() - t0, 2), speed=u)
            break
        yield None
    yield (0.0, 0.0, "rest", "propulsion off")
    for _ in ctx.wait(a.after_s):
        yield None
```

1. Run-up, and optionally a settled turn at `--rudder` for `--turn-s` (a stop from a turn).
2. The speed and heading change at the order are recorded, then full astern
   (S2 = `--astern-s2`, −100 by default) with the rudder centred.
3. Astern lasts at least `--min-astern-s`, and ends when the measured speed is at or below
   `--stop-speed` (0.08 m/s), or after `--max-astern-s` (8 s) at most.
4. Propulsion off, and logging at rest for `--after-s`.

Astern needs `--allow-astern`, which is given only after the speed controller's reverse test (P-8)
has passed on the bench.

### 6.7 `sequence`

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 342-349</sub>

```python
def m_sequence(ctx, a):
    rows = a.rows
    for i, (t, rud, rpm) in enumerate(rows):
        while ctx.now() < t:
            yield None
        yield (rud, rpm, "sequence", "row %d" % (i + 1))
    for _ in ctx.wait(a.after_s):
        yield None
```

Each row (time, rudder, rpm) is sent when its time is reached and held until the next row: a
*zero-order hold*. The rows are read and checked in `finalise` (section 9.2).

---

## 7. The runner: `Runner`

### 7.1 State

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 356-374</sub>

```python
def __init__(self, args, out=sys.stdout):
    self.a = args
    self.out = out
    self.track = PoseTrack(args.speed_window_s, getattr(args, "pose_map", "nov2026"))
    self.sock = None
    self.command = None             # (rudder_pct, rpm)
    self.phase = "waiting"
    self.t_start = time.monotonic()
    self.t_manoeuvre = None
    self.t_last_sent = None
    self.t_last_rx = None           # last time-stamped telemetry line
    self.t_first_rx = None          # first datagram of any kind
    self.n_rx = 0
    self.n_cmd = 0
    self.events = []
    self.ended = None
    self.view = None                # telemetry_view.SafeView when the window is open
    self.last_text = None           # the last $CMD text, for the window
    self.waiting_enter = False
```

Holds the options, the pose track, the socket, the current command and phase, the clocks (start,
manoeuvre start, last command sent, last telemetry, first datagram), the counts, the events, how
the run ended, and the window (`None` without one).

### 7.2 Messages and the window's panel

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 376-383</sub>

```python
def say(self, text):
    try:
        self.out.write(text + "\n")
        self.out.flush()
    except Exception:
        pass
    if self.view is not None:
        self.view.note(text)
```

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 385-411</sub>

```python
def view_status(self):
    a = self.a
    lines = [describe(a)[:52],
             ("DRY RUN: no command is sent", (255, 200, 60)) if a.dry_run
             else ("COMMANDS ARE SENT to %s" % a.server_ip, (120, 230, 140)),
             "phase: %s" % self.phase]
    if self.command is not None:
        text, s2 = self.message(*self.command)
        lines.append("last command: %s" % (self.last_text or text))
        lines.append("rudder %+.0f %%   rpm %.1f   S2 %.1f" % (self.command[0], self.command[1], s2))
    else:
        lines.append("last command: none yet")
    u = self.track.speed()
    lines.append("heading change %+.1f deg" % self.track.unwrapped)
    lines.append("speed %s" % ("-" if u is None else "%.2f m/s" % u))
    if self.t_last_rx is not None:
        lines.append("telemetry age %.2f s" % (time.monotonic() - self.t_last_rx))
    inside = self.inside_fence()
    if inside is None:
        lines.append("fence: none" if getattr(a, "fence_box", None) is None else "fence: no pose yet")
    else:
        lines.append(("fence: inside (margin %.1f m)" % a.fence_margin_m, (120, 230, 140)) if inside
                     else ("fence: OUTSIDE the margin", (255, 90, 90)))
    if self.ended:
        lines.append(("ended: %s" % self.ended, (255, 200, 60)))
    lines.append(("Enter starts, Ctrl+C stops (in the terminal)", (150, 156, 170)))
    return lines
```

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 413-422</sub>

```python
def view_banner(self):
    if self.ended and "fence" in self.ended and not self.a.allow_astern:
        return ("FENCE: TAKE OVER BY RADIO CONTROL", (255, 90, 90))
    if self.ended:
        return None
    if self.t_first_rx is None:
        return ("WAITING FOR TELEMETRY", (255, 200, 60))
    if self.waiting_enter:
        return ("PRESS ENTER IN THE TERMINAL TO START", (255, 200, 60))
    return None
```

- `say` prints and passes the message to the window.
- `view_status` builds the window's left panel: the manoeuvre, a coloured line saying whether
  commands are really sent or this is a dry run, the phase, the last command (text and values),
  the heading change, the speed, the telemetry age, and whether the pose is inside the fence.
- `view_banner` picks the large banner:
  - after a fence stop without astern, `TAKE OVER BY RADIO CONTROL`;
  - before telemetry, `WAITING FOR TELEMETRY`;
  - before Enter, `PRESS ENTER`.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 424-429</sub>

```python
def event(self, kind, **data):
    t = None if self.t_manoeuvre is None else round(time.monotonic() - self.t_manoeuvre, 3)
    item = dict(kind=kind, t_manoeuvre_s=t, t_mono_s=round(time.monotonic() - self.t_start, 6), **data)
    self.events.append(item)
    self.log.write(("#MAN," + json.dumps(item, separators=(",", ":")) + "\n").encode())
    self.say("[MAN] %s %s" % (kind, ", ".join("%s=%s" % (k, v) for k, v in data.items())))
```

An event gets the time since the manoeuvre started and since the program started. It is kept in
the list and written into the log immediately as `#MAN,{json}`, so it sits between the telemetry
lines on the same clock. `separators=(",", ":")` writes compact JSON without spaces.

### 7.3 Commands

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 432-436</sub>

```python
def message(self, rudder, rpm):
    s2 = rpm / self.a.rpm_max * 100.0
    s2 = max(-100.0 if self.a.allow_astern else 0.0, min(100.0, s2))
    rud = max(-100.0, min(100.0, rudder))
    return "$CMD,%.2f,%.2f" % (self.a.rudder_sign * rud + 0.0, s2 + 0.0), s2     # + 0.0: no "-0.00"
```

Builds the message text from a simulator command:

1. S2 = rpm / rpm_max × 100, limited to [0, 100], or to [−100, 100] with astern permitted.
2. Rudder limited to [−100, 100], times the rudder sign.
3. Two decimals each. `+ 0.0` turns a negative zero into a plain zero, so the text never reads
   `-0.00`.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 438-459</sub>

```python
def send(self, rudder, rpm, phase, reason):
    text, s2 = self.message(rudder, rpm)
    sent = False
    if not self.a.dry_run:
        try:
            self.sock.sendto(text.encode(), (self.a.server_ip, self.a.server_port))
            sent = True
        except OSError as exc:
            self.say("[CMD] not sent (%s)" % exc)
    now = time.monotonic()
    t_rel = now - self.t_start
    self.log.write(("#CMD,t_mono=%.6f,t_unix=%.6f,phase=%s,reason=%s,rudder_pct=%.2f,rpm=%.3f,s2=%.2f,cmd=%s,sent=%d\n"
                    % (t_rel, time.time(), phase, reason.replace(",", ";"), rudder, rpm, s2, text, int(sent))).encode())
    self.cmd_csv.writerow(["%.6f" % t_rel, "%.6f" % time.time(), phase, reason, "%.2f" % rudder, "%.3f" % rpm,
                           "%.2f" % s2, text, int(sent)])
    self.cmd_fh.flush()
    self.t_last_sent = now
    self.n_cmd += 1
    self.last_text = text
    if reason != "keepalive":
        self.say("[CMD] %6.2f s  %-10s %s  (%s)" % (0.0 if self.t_manoeuvre is None else now - self.t_manoeuvre,
                                                 phase, text, reason))
```

1. In a dry run nothing goes out, but everything is still logged.
2. A `#CMD` line goes into the raw log, with:
   - the time since start and the Unix time;
   - the phase and reason (commas replaced so the line stays one CSV-like record);
   - the simulator values, S2, the exact text, and whether it was sent.
3. The same goes into `commands.csv`, flushed at once.
4. Every command except keep-alives is printed.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 461-467</sub>

```python
def inside_fence(self):
    """True or False against --fence (shrunk by the margin), None without a fence or a pose."""
    box = getattr(self.a, "fence_box", None)
    if box is None or not self.track.history:
        return None
    _, x, y = self.track.history[-1]
    return box[0] <= x <= box[1] and box[2] <= y <= box[3]
```

`True`/`False` for whether the latest pose is inside the fence box, which `finalise` has already
shrunk by the margin; `None` without a fence or a pose.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 469-472</sub>

```python
def zero(self, reason):
    for _ in range(3):
        self.send(0.0, 0.0, "end", reason)
        time.sleep(0.1)
```

The safe ending: rudder 0 and propulsion 0, sent three times 0.1 s apart, so a single lost
datagram cannot leave the vessel running.

### 7.4 Telemetry

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 475-502</sub>

```python
def receive(self, timeout):
    self.render()                   # at most --render-fps times a second; a no-op without a window
    self.sock.settimeout(timeout)
    try:
        data, _ = self.sock.recvfrom(65535)
    except socket.timeout:
        return False
    except ConnectionResetError:
        return False
    except OSError as exc:
        self.say("[RAW] receive error (%s)" % exc)
        return False
    now = time.monotonic()
    self.log.write(data if data.endswith(b"\n") else data + b"\n")
    self.n_rx += 1
    self.arrivals.write("%d,%.6f,%.6f,%d\n" % (self.n_rx, time.time(), now - self.t_start, len(data)))
    if self.t_first_rx is None:
        self.t_first_rx = now
    try:
        for line in data.decode("utf-8", errors="replace").splitlines():
            if RE_STAMP.match(line.strip()):
                self.t_last_rx = now        # telemetry; the `hey` answers to commands do not count
            self.track.feed(line, now)
            if self.view is not None:
                self.view.feed(line, now)
    except Exception:
        pass
    return True
```

Waits up to `timeout` for one datagram (redrawing the window first, at most at its frame rate).

1. The datagram goes to the log unchanged, and its arrival to the arrivals file.
2. Each line is then fed to the pose track and the window. Only stamped lines count as telemetry
   for the watchdog: the vessel answers each command with `hey`, and those replies must not keep
   the watchdog quiet if the real telemetry stops.
3. Errors while reading the lines are ignored. The datagram is already on disk.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 504-506</sub>

```python
def render(self):
    if self.view is not None:
        self.view.tick(self.view_status, self.view_banner())
```

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 508-515</sub>

```python
def drain(self, until):
    """Receive until the monotonic time `until` (at least one short wait)."""
    while True:
        left = until - time.monotonic()
        if left <= 0:
            self.receive(0.0005)
            return
        self.receive(min(left, 0.02))
```

`drain(until)` keeps receiving until a given time, in waits of at most 20 ms, and always does at
least one very short receive.

### 7.5 Files and choosing the manoeuvre

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 518-528</sub>

```python
def open_files(self):
    path = free_name(self.a.out)
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    self.path = path
    self.log = open(path, "wb", buffering=0)
    self.arrivals = open(path + ".arrivals.csv", "w", encoding="utf-8", buffering=1)
    self.arrivals.write("n,t_unix_s,t_since_start_s,bytes\n")
    self.cmd_fh = open(path + ".commands.csv", "w", newline="", encoding="utf-8")
    self.cmd_csv = csv.writer(self.cmd_fh)
    self.cmd_csv.writerow(["t_since_start_s", "t_unix_s", "phase", "reason", "rudder_pct", "rpm", "s2", "message", "sent"])
```

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 530-536</sub>

```python
def close_files(self, meta):
    for fh in (self.log, self.arrivals, self.cmd_fh):
        try:
            fh.close()
        except Exception:
            pass
    self.write_meta(meta)
```

The raw log is unbuffered (each datagram written at once); the arrivals file is line-buffered. The
meta file is written at the end (`write_meta`), with `default=str` so any value JSON cannot represent is written
as text instead of failing.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 545-564</sub>

```python
def generator(self):
    a, ctx = self.a, Context(self)
    name = a.manoeuvre
    if name == "hold":
        return m_hold(ctx, a)
    if name == "coast":
        return m_coast(ctx, a)
    if name == "steps":
        return m_steps(ctx, a)
    if name == "ramp":
        return m_ramp(ctx, a)
    if name == "turn":
        return m_turn(ctx, a, self.track)
    if name == "zigzag":
        return m_zigzag(ctx, a, self.track)
    if name == "stop":
        return m_stop(ctx, a, self.track)
    if name == "sequence":
        return m_sequence(ctx, a)
    raise SystemExit("unknown manoeuvre %s" % name)
```

Builds the chosen manoeuvre's generator. The three that use the measured heading or speed also
receive the pose track.

### 7.6 The run

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 566-602</sub>

```python
def run(self, start_event=None):
    a = self.a
    self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    except OSError:
        pass
    try:
        self.sock.bind((a.bind_ip, a.local_port))
    except OSError as exc:
        self.say("[MAN] cannot listen on %s:%d (%s): close the other program or give --local-port"
                 % (a.bind_ip, a.local_port, exc))
        return None
    self.local_port = self.sock.getsockname()[1]
    self.open_files()
    meta = {"program": "udp_manoeuvre.py", "log": os.path.abspath(self.path), "started_utc": utc_now(),
            "options": {k: v for k, v in vars(a).items() if k != "rows"}, "python": sys.version.split()[0]}
    self.say("[MAN] logging to %s" % os.path.abspath(self.path))
    self.say("[MAN] %s; vessel %s:%d; %s" % (describe(a), a.server_ip, a.server_port,
                                             "DRY RUN: no command is sent" if a.dry_run else "commands are sent"))
    if getattr(a, "render", False):
        try:
            import telemetry_view
            fence = None
            if a.fence:
                fence = tuple(float(v) for v in a.fence.split(","))
            video = None
            if getattr(a, "record_video", False):
                video = a.out_video or self.path + ".mp4"
                meta["video"] = {"path": os.path.abspath(video)}
            self.view = telemetry_view.open_view("Manoeuvre  " + os.path.basename(self.path), self.say,
                                                 fps=a.render_fps, fence=fence, fence_margin_m=a.fence_margin_m,
                                                 pose_map=a.pose_map, video_path=video, video_fps=a.video_fps)
        except Exception as exc:
            self.say("[VIEW] no display (%s: %s); the run goes on without the window" % (type(exc).__name__, exc))
            self.view = None
```

Set-up:

1. The socket gets a 4 MB receive buffer and is bound to the local port. If another program holds
   the port, the run stops with that message.
2. The files are opened and the meta record started.
3. The window is opened, with the fence, inside `try`. Unless `--no-record-video` is given, it is
   recorded to `<out>.mp4` (or `--out-video`) until it closes (window video: telemetry link
   document, section 8.4).

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 603-617</sub>

```python
try:
    # 1. Handshake, until telemetry flows.
    hellos, t_hello = 0, -1e9
    while self.t_first_rx is None or self.t_last_rx is None:
        if time.monotonic() - t_hello >= a.hello_every_s:
            try:
                self.sock.sendto((a.hello + "\n").encode(), (a.server_ip, a.server_port))
            except OSError as exc:
                self.say("[MAN] handshake not sent (%s)" % exc)
            hellos += 1
            t_hello = time.monotonic()
            if hellos > 1:
                self.say("[MAN] nothing received yet; handshake sent again (%d)" % hellos)
        self.receive(0.2)
    self.say("[MAN] telemetry flowing")
```

**Step 1, handshake.** `START` is sent every `--hello-every-s` until a datagram *and* a stamped
telemetry line have arrived.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 618-657</sub>

```python
# 2. Wait for the start (Enter), logging all the while.
needs_pose = a.manoeuvre in ("turn", "zigzag", "stop")
t_wait = time.monotonic()
while time.monotonic() - t_wait < 2.0:
    self.receive(0.05)
if needs_pose and self.track.count == 0:
    self.say("[MAN] no pose line recognised in 2 s: this manoeuvre needs the heading or speed. "
             "Check the telemetry (udp_raw_logger.py --check), or use hold / steps / sequence.")
    self.ended = "no pose"
    return self.finish(meta)
if start_event is None:
    go = threading.Event()

    def wait_enter():
        try:
            input()
        except Exception:
            pass
        go.set()

    if getattr(a, "fence_box", None) is not None:
        if self.track.history:
            _, x, y = self.track.history[-1]
            self.say("[MAN] pose (%.1f, %.1f) is %s the fence less its %.1f m margin"
                     % (x, y, "inside" if self.inside_fence() else "OUTSIDE", a.fence_margin_m))
        else:
            self.say("[MAN] no pose yet: the fence cannot be checked")
    self.say("[MAN] pose lines %d, last heading %s. Press Enter to start, Ctrl+C to quit."
             % (self.track.count, self.track.heading))
    threading.Thread(target=wait_enter, daemon=True).start()
else:
    go = start_event
last_status = time.monotonic()
self.waiting_enter = True
while not go.is_set():
    self.receive(0.1)
    if time.monotonic() - last_status >= 5.0:
        last_status = time.monotonic()
        self.say("[MAN] waiting for Enter; datagrams %d, pose lines %d" % (self.n_rx, self.track.count))
# 3. The manoeuvre.
```

**Step 2, waiting for Enter.**

1. Two seconds of logging. Manoeuvres that need the heading or speed (`turn`, `zigzag`, `stop`) are
   refused if no pose line was recognised, which points to a wrong format or layout.
2. The pose is reported against the fence.
3. A background thread waits for Enter (`input()`), so the main loop keeps receiving and logging
   in the meantime. In the self-test an already-set event replaces the key press.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 658-691</sub>

```python
self.waiting_enter = False
self.t_manoeuvre = time.monotonic()
self.event("manoeuvre start", manoeuvre=a.manoeuvre)
steps = self.generator()
last_status = time.monotonic()
for item in steps:
    now = time.monotonic()
    if item is not None:
        rudder, rpm, phase, reason = item
        self.command, self.phase = (rudder, rpm), phase
        self.send(rudder, rpm, phase, reason)
    elif self.command is not None and now - self.t_last_sent >= 1.0 / a.cmd_rate:
        self.send(self.command[0], self.command[1], self.phase, "keepalive")
    if a.watchdog_s > 0 and now - (self.t_last_rx or now) > a.watchdog_s:
        raise Abort("telemetry lost for %.1f s" % (now - self.t_last_rx))
    if needs_pose and a.watchdog_s > 0 and now - (self.track.t_last_mono or now) > a.watchdog_s:
        raise Abort("no pose line for %.1f s" % (now - self.track.t_last_mono))
    if now - self.t_manoeuvre > a.max_s:
        raise Abort("manoeuvre longer than --max-s %.0f s" % a.max_s)
    inside = self.inside_fence()
    if inside is False:
        _, x, y = self.track.history[-1]
        raise FenceStop("fence: pose (%.1f, %.1f) within %.1f m of the basin edge" % (x, y, a.fence_margin_m))
    if now - last_status >= a.status_s:
        last_status = now
        u = self.track.speed()
        self.say("[MAN] %6.1f s  %-10s heading change %+7.1f deg  speed %s  telemetry age %.2f s"
                 % (now - self.t_manoeuvre, self.phase, self.track.unwrapped,
                    "-" if u is None else "%.2f m/s" % u, now - (self.t_last_rx or now)))
    self.drain(now + 0.01)
self.zero("manoeuvre complete")
self.ended = "complete"
tail_end = time.monotonic() + a.tail_s
self.drain(tail_end)
```

**Step 3, the manoeuvre.** For each item the generator yields:

- **A command:** it becomes the current command and is sent at once.
- **`None`:** the current command is repeated as a keep-alive whenever `1/--cmd-rate` (0.5 s) has
  passed. The vessel always holds a fresh command.
- **Checks, every pass,** each raising an exception that ends the manoeuvre:
  - telemetry silent for longer than `--watchdog-s` (1.5 s);
  - for manoeuvres that need it, no pose line for that long;
  - the manoeuvre longer than `--max-s` (180 s);
  - the pose outside the fence less its margin (`FenceStop`).
- A status line every `--status-s`.
- `drain(now + 0.01)` receives for 10 ms before the next item, so the loop runs at about 100 Hz.

When the generator is exhausted, the zero command goes out three times and `--tail-s` more seconds
of telemetry are logged.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 692-727</sub>

```python
except FenceStop as exc:
    # With astern permitted the vessel is braked (full astern, rudder centred) until the
    # measured speed reads stopped; otherwise propulsion is cut and the radio-control
    # override must stop it: cut, it coasts (about 13 m from RPM 12 in the model).
    if a.allow_astern:
        self.event("fence", reason=str(exc), action="full astern until stopped")
        t0 = time.monotonic()
        self.send(0.0, -a.rpm_max, "fence", "full astern")
        while time.monotonic() - t0 < 8.0:
            self.drain(time.monotonic() + 0.05)
            if time.monotonic() - self.t_last_sent >= 1.0 / a.cmd_rate:
                self.send(0.0, -a.rpm_max, "fence", "keepalive")
            u = self.track.speed()
            if time.monotonic() - t0 >= 1.0 and u is not None and u <= 0.08:
                break
    else:
        self.event("fence", reason=str(exc), action="propulsion cut: TAKE OVER BY RADIO CONTROL")
        self.say("[MAN] *** FENCE: propulsion cut; the vessel coasts. TAKE OVER BY RADIO CONTROL ***")
    self.zero("abort: %s" % exc)
    self.ended = "abort: %s" % exc
except Abort as exc:
    self.zero("abort: %s" % exc)
    self.ended = "abort: %s" % exc
    self.event("abort", reason=str(exc))
except KeyboardInterrupt:
    self.zero("abort: Ctrl+C")
    self.ended = "abort: Ctrl+C"
    self.event("abort", reason="Ctrl+C")
except Exception as exc:
    try:
        self.zero("abort: error %s" % type(exc).__name__)
    except Exception:
        pass
    self.ended = "error: %r" % (exc,)
    self.say("[MAN] error: %r" % (exc,))
return self.finish(meta)
```

**Endings.** Every way out sends the zero command:

- **Fence, with astern permitted:** full astern with the rudder centred, repeated as keep-alive,
  for at most 8 s or until the measured speed is 0.08 m/s or less (after at least 1 s), then zero.
- **Fence, without astern:** propulsion cut, and the message and banner say to take over by radio
  control. Coasting from rpm 12 covers about 13 m in the model, so the operator must act.
- **Other aborts** (watchdog, time limit), **Ctrl+C**, and **any unexpected error:** zero and record
  why. The error branch protects even the zeroing with its own `try`.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 729-748</sub>

```python
def finish(self, meta):
    try:
        self.sock.close()
    except Exception:
        pass
    meta.update(finished_utc=utc_now(), ended=self.ended, datagrams=self.n_rx, commands=self.n_cmd,
                pose_lines=self.track.count, events=self.events)
    self.close_files(meta)
    self.say("[MAN] ended (%s): %d datagrams, %d commands; %s" % (self.ended, self.n_rx, self.n_cmd,
                                                                 os.path.abspath(self.path)))
    if self.view is not None:
        self.view.tick(self.view_status, self.view_banner(), force=True)
        if "fence" in str(self.ended):
            time.sleep(2.0)         # keep the take-over banner on screen a moment
        self.view.close()
        if self.view.video is not None:
            meta["video"] = self.view.video
            self.write_meta(meta)
        self.view = None
    return meta
```

Closes the socket, completes and writes the meta file, prints a summary, and draws the window a
last time. After a fence stop, the take-over banner stays visible for 2 s before the window closes.
Closing the window finishes its video, and the meta file is written again with the video's
summary.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 751-774</sub>

```python
def describe(a):
    n = a.manoeuvre
    if n == "hold":
        return "hold rudder %+.0f %%, rpm %.1f for %.0f s" % (a.rudder, a.rpm, a.duration_s)
    if n == "coast":
        return "run-up %.0f s at rpm %.1f, then coast %.0f s" % (a.runup_s, a.rpm, a.coast_s)
    if n == "steps":
        return "rudder steps %s %%, %d repeats, %.1f s holds, rpm %.1f%s" % (
            a.rudder, a.repeats, a.hold_s, a.rpm, ", with reversals" if a.reversal else "")
    if n == "ramp":
        return "rudder ramp to +/-%.0f %% at %.0f %%/s, rpm %.1f" % (a.to, a.rate, a.rpm)
    if n == "turn":
        return "run-up %.0f s at rpm %.1f, then rudder %+.0f %% until %s" % (
            a.runup_s, a.rpm, a.rudder, ("%.0f deg" % a.heading_change) if a.heading_change else ("%.0f s" % a.duration_s))
    if n == "zigzag":
        return "run-up %.0f s at rpm %.1f, then zig-zag %.0f/%.0f (rudder %.0f %%), %d switches" % (
            a.runup_s, a.rpm, a.delta, a.psi, a.delta_pct, a.switches)
    if n == "stop":
        return "run-up %.0f s at rpm %.1f%s, then astern S2 %.0f until %.2f m/s (at most %.0f s)" % (
            a.runup_s, a.rpm, (", turn at %+.0f %% for %.0f s" % (a.rudder, a.turn_s)) if a.rudder else "",
            a.astern_rpm / a.rpm_max * 100.0, a.stop_speed, a.max_astern_s)
    if n == "sequence":
        return "sequence of %d rows over %.1f s" % (len(a.rows), a.rows[-1][0] if a.rows else 0.0)
    return n
```

A one-line description of the manoeuvre and its parameters, for the console, the window and the
meta file.

---

## 8. The stand-in vessel and the self-test

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 780-835</sub>

```python
class ToyVessel(threading.Thread):
    """Answers START, streams pose (10 Hz) and LiDAR (2 Hz) lines in the vessel's format, obeys $CMD.

    Fast kinematics, so a whole manoeuvre takes seconds: speed tends to 0.2 m/s per rpm unit
    (time constant 0.5 s), yaw rate to 3 deg/s per rudder percent at 1 m/s, astern brakes."""

    def __init__(self, silent_after_s=None):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.received = []
        self.stop_flag = threading.Event()
        self.silent_after_s = silent_after_s

    def run(self):
        self.sock.settimeout(10.0)
        data, client = self.sock.recvfrom(4096)
        self.sock.settimeout(0.0)
        x = y = hdg = u = 0.0
        rud_vessel, s2 = 0.0, 0.0
        t0 = time.monotonic()
        last, k = t0, 0
        while not self.stop_flag.is_set():
            try:
                while True:
                    d, _ = self.sock.recvfrom(4096)
                    text = d.decode()
                    self.received.append((time.monotonic() - t0, text))
                    if text.startswith("$CMD,"):
                        _, r, s = text.strip().split(",")
                        rud_vessel, s2 = float(r), float(s)
                        self.sock.sendto(b"hey\n", client)
            except (BlockingIOError, socket.timeout):
                pass
            except OSError:
                pass
            now = time.monotonic()
            dt = now - last
            last = now
            target = 0.2 * (s2 / 100.0 * 24.0) if s2 >= 0 else 0.0
            if s2 < 0:
                u = max(0.0, u - 2.0 * dt)
            else:
                u += (target - u) * min(1.0, dt / 0.5)
            hdg += 3.0 * (-rud_vessel) * u * dt          # vessel rudder = -simulator rudder
            x += u * math.sin(math.radians(hdg)) * dt
            y += u * math.cos(math.radians(hdg)) * dt
            if self.silent_after_s is None or now - t0 < self.silent_after_s:
                ts = time.strftime("%H:%M:%S", time.localtime()) + ".%06d" % int((time.time() % 1) * 1e6)
                yaw_field = wrap180(-hdg)
                self.sock.sendto(("[%s]%+06.1f,%+06.1f,%+06.1f\n" % (ts, -y, x, yaw_field)).encode(), client)
                if k % 5 == 0:
                    self.sock.sendto(("[%s][%s]\n" % (ts, ",".join(["100"] * 720))).encode(), client)
            k += 1
            time.sleep(0.1)
```

A thread that behaves like the vessel, fast enough that a whole manoeuvre takes seconds:

1. It waits for the handshake, then every 0.1 s reads any commands (replying `hey` to each, as the
   vessel does) and integrates simple kinematics:
   - the speed tends to 0.2 m/s per rpm unit, with a 0.5 s time constant: $u \leftarrow u + (u^* - u)\,\min(1, \Delta t/0.5)$;
   - astern brakes at 2 m/s²;
   - the yaw rate is 3°/s per percent of rudder at 1 m/s. The vessel's rudder is minus the
     simulator's, hence `-rud_vessel`.
2. It sends a pose line at 10 Hz and a LiDAR line (all 10 m) at 2 Hz. `silent_after_s` stops the
   telemetry after a time, to test the watchdog.

The stand-in writes its pose in the July layout. Under the default `nov2026` reading its position
appears rotated by 180°, while heading changes and speeds, which the manoeuvres use, are the same.
The fence case still ends at the fence, at the box's opposite edge.

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 838-923</sub>

```python
def selftest():
    import tempfile
    problems = []
    folder = tempfile.mkdtemp(prefix="udp_manoeuvre_selftest_")

    class Quiet:
        def write(self, _):
            pass

        def flush(self):
            pass

    def run_case(argv, silent_after_s=None, name=None):
        vessel = ToyVessel(silent_after_s)
        vessel.start()
        args = build_parser().parse_args(["--server-ip", "127.0.0.1", "--server-port", str(vessel.port), "--no-render",
                                          "--local-port", "0", "--out", os.path.join(folder, (name or argv[0]) + ".log")] + argv)
        finalise(args)
        go = threading.Event()
        go.set()
        meta = Runner(args, out=Quiet()).run(start_event=go)
        vessel.stop_flag.set()
        vessel.join(2.0)
        return meta, vessel

    # steps: every command reaches the vessel and is logged
    meta, vessel = run_case(["steps", "--rpm", "0", "--rudder", "25", "50", "--repeats", "1", "--hold-s", "0.3"])
    sent = [t for _, t in vessel.received if t.startswith("$CMD")]
    with open(meta["log"] + ".commands.csv", encoding="utf-8") as fh:
        logged = [row["message"] for row in csv.DictReader(fh)]
    if meta["ended"] != "complete" or sent != logged:
        problems.append("steps: ended %s, %d sent, %d logged" % (meta["ended"], len(sent), len(logged)))
    if "$CMD,-25.00,0.00" not in sent or "$CMD,25.00,0.00" not in sent:
        problems.append("steps: rudder sign or format wrong: %s" % sent[:4])

    # zigzag: switches alternate and overshoots are reported
    meta, _ = run_case(["zigzag", "--rpm", "5", "--delta", "20", "--psi", "20", "--switches", "4",
                        "--runup-s", "1.0", "--after-s", "1.5"])
    sw = [e for e in meta["events"] if e["kind"] == "switch"]
    over = [e for e in meta["events"] if e["kind"] == "overshoots"]
    if meta["ended"] != "complete" or len(sw) != 4 or [e["rudder"] for e in sw] != [-50.0, 50.0, -50.0, 50.0] or not over:
        problems.append("zigzag: ended %s, switches %s" % (meta["ended"], [(e["rudder"], e["heading_change"]) for e in sw]))

    # stop without --allow-astern is refused; with it, astern until stopped
    try:
        args = build_parser().parse_args(["--server-ip", "127.0.0.1", "--no-render", "stop", "--rpm", "6"])
        finalise(args)
        problems.append("stop: accepted without --allow-astern")
    except SystemExit:
        pass
    meta, vessel = run_case(["stop", "--rpm", "5", "--runup-s", "1.5", "--allow-astern", "--after-s", "0.5",
                             "--min-astern-s", "0.3"])
    kinds = [e["kind"] for e in meta["events"]]
    sent = [t for _, t in vessel.received if t.startswith("$CMD")]
    if meta["ended"] != "complete" or "stopped" not in kinds or "$CMD,0.00,-100.00" not in sent:
        problems.append("stop: ended %s, events %s" % (meta["ended"], kinds))

    # watchdog: telemetry stops, zero commands go out
    meta, vessel = run_case(["hold", "--rpm", "6", "--duration-s", "10", "--watchdog-s", "0.8"], silent_after_s=3.0)
    sent = [t for _, t in vessel.received if t.startswith("$CMD")]
    if not str(meta["ended"]).startswith("abort: telemetry lost") or sent[-1] != "$CMD,0.00,0.00":
        problems.append("watchdog: ended %s, last command %s" % (meta["ended"], sent[-1:]))

    # fence: the vessel runs north out of a 3 m box (1 m margin), zero commands go out
    meta, vessel = run_case(["--fence=-5,5,-5,3", "--fence-margin-m", "1", "hold", "--rpm", "6",
                             "--duration-s", "20"], name="fence")
    sent = [t for _, t in vessel.received if t.startswith("$CMD")]
    if not str(meta["ended"]).startswith("abort: fence") or sent[-1] != "$CMD,0.00,0.00":
        problems.append("fence: ended %s, last command %s" % (meta["ended"], sent[-1:]))

    # sequence from a file
    seq = os.path.join(folder, "seq.csv")
    with open(seq, "w", encoding="utf-8") as fh:
        fh.write("t_s,rudder_pct,rpm\n0,0,6\n0.5,30,6\n1.0,-30,6\n1.5,0,0\n")
    meta, vessel = run_case(["sequence", "--file", seq, "--after-s", "0.3"])
    sent = [t for _, t in vessel.received if t.startswith("$CMD") and not t.startswith("$CMD,0.00,0.00")]
    if meta["ended"] != "complete" or "$CMD,-30.00,25.00" not in sent or "$CMD,30.00,25.00" not in sent:
        problems.append("sequence: ended %s, sent %s" % (meta["ended"], sent[:6]))

    print("[SELFTEST] files in %s" % folder)
    if problems:
        print("[SELFTEST] FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("[SELFTEST] PASSED: steps (sign and format), zig-zag switching on the heading, stop with astern "
          "and its refusal without --allow-astern, telemetry watchdog, basin fence, sequence file")
    return 0
```

Six cases, each against a fresh stand-in vessel, with the window off and Enter pre-pressed:

| Case | Checks |
| --- | --- |
| `steps` | every command sent reached the vessel and is in `commands.csv`; ±25 % are sent as `$CMD,∓25.00,0.00` (the rudder sign) |
| `zigzag` | four switches with alternating rudder (−50, +50, −50, +50, i.e. δ = 20° of 40°), overshoots reported |
| `stop` | refused without `--allow-astern`; with it, full astern sent and the "stopped" event reached |
| watchdog | telemetry stops after 3 s; the run aborts with "telemetry lost" and the last command is zero |
| fence | the vessel leaves a small box; the run aborts at the fence and the last command is zero |
| `sequence` | rows from a CSV file sent at their times (±30 % rudder at rpm 6, S2 25) |

---

## 9. Command line and checks

### 9.1 Options

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 927-967</sub>

```python
def common_args(p, suppress):
    """The link and safety options, accepted before or after the manoeuvre name."""
    def d(value):
        return argparse.SUPPRESS if suppress else value
    p.add_argument("--bind-ip", default=d("0.0.0.0"))
    p.add_argument("--local-port", type=int, default=d(5000))
    p.add_argument("--server-ip", default=d("127.0.0.1"), help="the vessel-control computer")
    p.add_argument("--server-port", type=int, default=d(5050))
    p.add_argument("--hello", default=d(HELLO))
    p.add_argument("--hello-every-s", type=float, default=d(2.0), help="handshake repeated until telemetry arrives")
    p.add_argument("--out", default=d(None), help="log file (default manoeuvre_logs/<manoeuvre>_<date>_<time>.log)")
    p.add_argument("--rudder-sign", type=float, default=d(-1.0), help="vessel rudder = sign x rudder (as the bridges)")
    p.add_argument("--rpm-max", type=float, default=d(24.0), help="S2 = rpm / rpm-max x 100 (as the bridges)")
    p.add_argument("--cmd-rate", type=float, default=d(2.0), help="Hz; the current command is repeated this often "
                                                                   "(changes go out at once)")
    p.add_argument("--watchdog-s", type=float, default=d(1.5), help="abort when telemetry stops this long; 0: off")
    p.add_argument("--max-s", type=float, default=d(180.0), help="abort a manoeuvre running longer than this")
    p.add_argument("--speed-window-s", type=float, default=d(1.0), help="speed from pose lines this far apart")
    p.add_argument("--status-s", type=float, default=d(2.0))
    p.add_argument("--tail-s", type=float, default=d(3.0), help="telemetry kept after the final zero command")
    p.add_argument("--fence", default=d(None), metavar="XMIN,XMAX,YMIN,YMAX",
                   help="the basin in the pose frame of --pose-map (nov2026 by default), "
                        "e.g. the assumed 10 m x 25 m; a manoeuvre is stopped when the pose comes within "
                        "--fence-margin-m of an edge. Write it with '=' (--fence=-10,0,0,25), since a "
                        "negative first value would otherwise read as an option")
    p.add_argument("--fence-margin-m", type=float, default=d(1.5),
                   help="clearance kept from the fence (the pose is the hull reference point; the bow is "
                        "0.86 m ahead of it)")
    p.add_argument("--allow-astern", action="store_true", default=d(False),
                   help="permit negative S2 (only after the ESC test P-8)")
    p.add_argument("--dry-run", action="store_true", default=d(False), help="log the commands but send none")
    p.add_argument("--no-render", dest="render", action="store_false", default=d(True),
                   help="no window: terminal only (the window is on by default)")
    p.add_argument("--render-fps", type=float, default=d(10.0), help="window redraws per second")
    p.add_argument("--no-record-video", dest="record_video", action="store_false", default=d(True),
                   help="do not record the window (it is recorded by default to <out>.mp4)")
    p.add_argument("--out-video", default=d(None), help="MP4 file for the window (default <out>.mp4)")
    p.add_argument("--video-fps", type=float, default=d(10.0), help="frames per second of the window video")
    p.add_argument("--pose-map", choices=("nov2026", "july"), default=d("nov2026"),
                   help="pose layout: nov2026 x=-B, y=A, heading=-C (the vessel since November 2026); july "
                        "x=B, y=-A, heading=-C (July and February logs). Sets the frame of --fence")
```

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

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 970-1033</sub>

```python
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    common_args(ap, suppress=False)
    ap.add_argument("--selftest", action="store_true", help="loopback test with a stand-in vessel, then exit")
    shared = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    common_args(shared, suppress=True)
    sub = ap.add_subparsers(dest="manoeuvre")
    _add_parser = sub.add_parser

    def add_parser(name, **kw):
        return _add_parser(name, parents=[shared], allow_abbrev=False, **kw)

    sub.add_parser = add_parser

    def runup_args(p, runup=15.0):
        p.add_argument("--rpm", type=float, required=True)
        p.add_argument("--runup-s", type=float, default=runup, help="straight run before the manoeuvre "
                                                                    "(90 %% of steady speed: about 14 s at rpm 6, 7 s at rpm 12)")

    p = sub.add_parser("hold", help="a constant command for a time")
    p.add_argument("--rpm", type=float, required=True)
    p.add_argument("--rudder", type=float, default=0.0)
    p.add_argument("--duration-s", type=float, required=True)
    p = sub.add_parser("coast", help="run-up, then zero propulsion")
    runup_args(p)
    p.add_argument("--coast-s", type=float, default=20.0)
    p = sub.add_parser("steps", help="rudder steps")
    p.add_argument("--rpm", type=float, default=0.0)
    p.add_argument("--rudder", type=float, nargs="+", required=True, help="amplitudes, percent")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--hold-s", type=float, default=4.0)
    p.add_argument("--reversal", action="store_true", help="also +a -> -a -> +a -> 0 for each amplitude")
    p = sub.add_parser("ramp", help="rudder ramp")
    p.add_argument("--rpm", type=float, default=0.0)
    p.add_argument("--rate", type=float, default=10.0, help="percent per second")
    p.add_argument("--to", type=float, default=100.0)
    p.add_argument("--hold-s", type=float, default=3.0)
    p = sub.add_parser("turn", help="run-up, then a fixed rudder")
    runup_args(p)
    p.add_argument("--rudder", type=float, required=True)
    p.add_argument("--heading-change", type=float, default=0.0, help="deg; end the turn here (e.g. 720)")
    p.add_argument("--duration-s", type=float, default=0.0, help="or end after this long")
    p.add_argument("--after-s", type=float, default=3.0, help="straight running after the turn")
    p = sub.add_parser("zigzag", help="delta/psi zig-zag on the measured heading")
    runup_args(p)
    p.add_argument("--delta", type=float, required=True, help="rudder angle, deg (of the 40 deg maximum)")
    p.add_argument("--psi", type=float, required=True, help="heading change that triggers each switch, deg")
    p.add_argument("--max-rudder-deg", type=float, default=40.0)
    p.add_argument("--switches", type=int, default=4)
    p.add_argument("--after-s", type=float, default=6.0, help="logging after the last switch, for its overshoot")
    p = sub.add_parser("stop", help="crash stop (needs --allow-astern)")
    runup_args(p)
    p.add_argument("--rudder", type=float, default=0.0, help="settle into a turn at this rudder first")
    p.add_argument("--turn-s", type=float, default=15.0)
    p.add_argument("--astern-s2", type=float, default=-100.0)
    p.add_argument("--stop-speed", type=float, default=0.08, help="m/s, from the pose over --speed-window-s")
    p.add_argument("--min-astern-s", type=float, default=1.0)
    p.add_argument("--max-astern-s", type=float, default=8.0)
    p.add_argument("--after-s", type=float, default=10.0, help="logging at rest after the stop")
    p = sub.add_parser("sequence", help="commands from a CSV file: t_s, rudder_pct, rpm")
    p.add_argument("--file", required=True)
    p.add_argument("--after-s", type=float, default=3.0)
    return ap
```

One sub-command per manoeuvre, each with its own options. The `add_parser` wrapper gives every
sub-command the shared options and turns off abbreviated option names.

### 9.2 Derived values and checks: `finalise`

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 1036-1078</sub>

```python
def finalise(args):
    """Derived values and checks; raises SystemExit with a plain message."""
    if args.manoeuvre is None:
        raise SystemExit("give a manoeuvre: hold, coast, steps, ramp, turn, zigzag, stop or sequence (-h for help)")
    if args.manoeuvre == "zigzag":
        args.delta_pct = 100.0 * args.delta / args.max_rudder_deg
    if args.manoeuvre == "turn" and not (args.heading_change or args.duration_s):
        raise SystemExit("turn: give --heading-change or --duration-s")
    if args.manoeuvre == "stop":
        if not args.allow_astern:
            raise SystemExit("stop: full astern needs --allow-astern (only after the ESC reverse test, P-8)")
        args.astern_rpm = args.astern_s2 / 100.0 * args.rpm_max
    if args.manoeuvre == "sequence":
        rows = []
        with open(args.file, encoding="utf-8") as fh:
            for row in csv.reader(fh):
                if not row or row[0].strip().startswith("#"):
                    continue
                try:
                    rows.append((float(row[0]), float(row[1]), float(row[2])))
                except ValueError:
                    continue            # a header line
        if not rows:
            raise SystemExit("sequence: no rows in %s" % args.file)
        if any(r[2] < 0 for r in rows) and not args.allow_astern:
            raise SystemExit("sequence: negative rpm needs --allow-astern")
        args.rows = rows
    rpm = getattr(args, "rpm", 0.0)
    if rpm < 0 or rpm > args.rpm_max:
        raise SystemExit("rpm must be within 0 and --rpm-max")
    args.fence_box = None
    if args.fence:
        try:
            x0, x1, y0, y1 = (float(v) for v in args.fence.split(","))
        except ValueError:
            raise SystemExit("--fence takes XMIN,XMAX,YMIN,YMAX")
        m = args.fence_margin_m
        if x1 - x0 <= 2 * m or y1 - y0 <= 2 * m:
            raise SystemExit("--fence is smaller than twice --fence-margin-m")
        args.fence_box = (x0 + m, x1 - m, y0 + m, y1 - m)
    if args.out is None:
        args.out = os.path.join("manoeuvre_logs", "%s_%s.log" % (args.manoeuvre, time.strftime("%Y%m%d_%H%M%S")))
    return args
```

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

<sub>`field_deployment/DYNAMIC/udp_manoeuvre.py`, lines 1081-1089</sub>

```python
def main():
    args = build_parser().parse_args()
    if args.selftest:
        return selftest()
    finalise(args)
    meta = Runner(args).run()
    if meta is None:
        return 2
    return 0 if meta.get("ended") == "complete" else 1
```

The exit status is 0 for a completed manoeuvre, 1 for an aborted one, and 2 if the port could not
be opened.

---

## 10. Safety summary

| Situation | Action |
| --- | --- |
| Ctrl+C | zero command three times, stop |
| No telemetry for `--watchdog-s` (1.5 s) | zero, abort |
| No pose for 1.5 s (turn, zig-zag, stop) | zero, abort |
| Manoeuvre longer than `--max-s` | zero, abort |
| Pose within `--fence-margin-m` of the fence | with astern: brake until stopped, then zero; without: zero and the take-over message |
| Any program error | zero, abort |
| Astern requested without `--allow-astern` | refused before anything is sent |

The radio-control override on the vessel remains the physical safety at all times. The window
only displays; it never commands.
