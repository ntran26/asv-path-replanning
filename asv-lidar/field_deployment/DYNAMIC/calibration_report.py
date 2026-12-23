"""
Calibration analysis: logs of `udp_manoeuvre.py` in, measured behaviour, fitted vessel model and
threshold table out (FIELD_CALIBRATION_PLAN.md section 7; bluefin/CALIBRATION_FIT_INPUTS.md).

    python calibration_report.py pool_2027-01-15/*.log --out pool_2027-01-15/calibration
    python calibration_report.py pool_2027-01-15/*.log --out pool_2027-01-15/calibration --no-fit

For each log: the commands sent and the telemetry on one clock, then the measures of its manoeuvre
beside those of the present model (`src/ship.py`) driven by the same commands from the same state.
Then nine parameters of the present structure are fitted to every 10 s window of motion, by weighted
least squares from four starts, with a bootstrap over runs for their intervals.  The hull damps yaw
weakly, so a small error in a window's measured starting state grows over the window; the weighting
carries that uncertainty (START_SD) through the model, so the fit does not mistake it for damping.
Nothing in the simulator changes.

Definitions
  clock       vessel stamp to computer time by the smallest arrival delay (1st percentile)
  speeds      from the pose lines, a quadratic over 1.05 s; turn rate from GYRO when the log has it
              (its bias from the samples at rest, else against the pose heading), else from the pose
  turn        means after the first 90 deg of heading change, while the rudder is held; radius U / r
  zig-zag     overshoot: heading beyond the switching angle after each switch
  hold        speed over the last 3 s; "steady" if it changed less than 0.03 m/s over them
  coast       drag over mass k from 1/u = 1/u0 + k t, above 0.2 m/s
  stop        from the first astern command to surge below 0.05 m/s

Not covered: the servo alone (steps at rest need the rudder angle from a camera or feedback), astern
thrust in the fit, the alternative structures M1-M4, and validation on a second session.
Output: report.md, measures.csv, fit.json.  Tests: calibration_tests.py.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from multiprocessing import get_context

import numpy as np
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.normpath(os.path.join(HERE, "..", "..", "static_dynamic_obstacles"))
for p in (os.path.join(SIM, "bluefin"), os.path.join(SIM, "src")):
    if p not in sys.path:
        sys.path.append(p)
import dynamics as dyn  # noqa: E402
import log_parser  # noqa: E402
import ship  # noqa: E402

DT = 0.05
DT_FIT = 0.1                    # the simulator's physics step
WINDOW_S, STRIDE_S = 10.0, 5.0
GAP_S = 1.5
RE_STAMP = re.compile(r"^\[(\d\d):(\d\d):(\d\d(?:\.\d+)?)\](.*)$")
RE_POSE = re.compile(r"^([-+]\d+\.\d+),([-+]\d+\.\d+),([-+]\d+\.\d+)$")
RE_GYRO = re.compile(r"^\d+,GYRO,[-+.\d]+,[-+.\d]+,([-+.\d]+)$")
RE_CMD = re.compile(r"^#CMD,t_mono=([\d.]+),.*?phase=([^,]*),.*cmd=\$CMD,([-+.\d]+),([-+.\d]+),sent=1")
SD = np.array([0.03, 0.03, math.radians(0.3)])               # m, m, rad: fit residuals of x, y, psi
START_SD = (0.03, 0.05, math.radians(0.5), math.radians(0.3), 0.02, 0.02)   # u, v, r, psi, x, y
FREE = {"T12": (2.0, 45.0), "X_uu": (0.5, 40.0), "X_vv": (0.0, 60.0), "Y_v": (0.0, 300.0), "k_R": (0.05, 15.0),
        "N_r": (0.0, 120.0), "N_uv": (-250.0, 250.0), "rud_tau": (0.01, 1.6), "rud_delay": (0.0, 1.6)}


# ----------------------------------------------------------------------------- reading
class Run:
    """One log on a 0.05 s grid: t, x, y (m), psi (rad, unwrapped), u, v (m/s), r (rad/s),
    rudder (sim %, positive to starboard) and rpm as commanded, ok (no telemetry gap here)."""

    def finish(self, tp, x, y, psi, tg, gz):
        keep = np.concatenate([[True], np.diff(tp) > 1e-4])
        tp, x, y, psi = tp[keep], x[keep], y[keep], np.unwrap(psi[keep])
        self.t = np.arange(tp[0], tp[-1], DT)
        n = 21                                       # 1.05 s
        f = lambda z, d=0: savgol_filter(np.interp(self.t, tp, z), n, 2, deriv=d, delta=DT)
        self.x, self.y, self.psi = f(x), f(y), f(psi)
        vx, vy, s, c = f(x, 1), f(y, 1), np.sin(self.psi), np.cos(self.psi)
        self.u, self.v = vx * s + vy * c, vx * c - vy * s
        self.r, self.r_source, self.gyro_bias = f(psi, 1), "pose", None
        if len(tg) > 50:
            g = -np.radians(np.interp(self.t, tg, gz))        # GYRO z is counter-clockwise positive
            rest = (np.hypot(vx, vy) < 0.03) & (np.abs(self.r) < math.radians(0.5))
            bias = np.median(g[rest]) if rest.sum() > 40 else np.median(g - self.r)
            self.r, self.r_source, self.gyro_bias = savgol_filter(g - bias, 5, 1), "gyro", math.degrees(-bias)
        i = np.clip(np.searchsorted(tp, self.t), 1, len(tp) - 1)
        self.ok = tp[i] - tp[i - 1] <= GAP_S
        k = np.searchsorted(self.tc, self.t, side="right") - 1
        self.rudder = np.where(k < 0, 0.0, self.rudder_cmd[np.maximum(k, 0)])
        self.rpm = np.where(k < 0, 0.0, self.rpm_cmd[np.maximum(k, 0)])
        return self


def read_log(path):
    run = Run()
    run.name = os.path.basename(path)
    with open(path + ".meta.json", encoding="utf-8") as fh:
        run.meta = json.load(fh)
    opt = run.options = run.meta["options"]
    with open(path + ".arrivals.csv", encoding="utf-8") as fh:
        arrival = [float(row["t_since_start_s"]) for row in csv.DictReader(fh)]
    pose_fn = log_parser.POSE_MAPS[opt.get("pose_map", "nov2026")]
    n, stamps, poses, gyro, cmds, unknown = 0, [], [], [], [], 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("#"):
                m = RE_CMD.match(line)
                if m:
                    cmds.append((float(m[1]), float(m[3]), float(m[4]), m[2]))
                continue
            if n >= len(arrival):
                break
            at, n = arrival[n], n + 1
            m = RE_STAMP.match(line.strip())
            if not m:
                unknown += 1
                continue
            t = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
            if stamps and t < stamps[-1][0] - 43200:
                t += 86400
            stamps.append((t, at))
            p, g = RE_POSE.match(m[4]), RE_GYRO.match(m[4])
            if p:
                poses.append((t, *pose_fn(float(p[1]), float(p[2]), float(p[3]))))
            elif g:
                gyro.append((t, float(g[1])))
    if len(poses) < 50 or not cmds:
        raise ValueError(f"{len(poses)} pose lines and {len(cmds)} commands sent: nothing to analyse")
    s = np.array(stamps)
    delay = s[:, 1] - s[:, 0]
    offset = np.percentile(delay, 1)
    run.latency_ms = (float(np.median(delay - offset) * 1e3), float(np.percentile(delay - offset, 95) * 1e3))
    c = np.array([q[:3] for q in cmds])
    run.tc, run.phases = c[:, 0], [q[3] for q in cmds]
    run.rudder_cmd = c[:, 1] / float(opt.get("rudder_sign", -1.0))
    run.rpm_cmd = c[:, 2] * float(opt.get("rpm_max", 24.0)) / 100.0
    p, g = np.array(poses), np.array(gyro).reshape(-1, 2)
    return run.finish(p[:, 0] + offset, p[:, 1], p[:, 2], np.radians(p[:, 3]), g[:, 0] + offset, g[:, 1])


# ----------------------------------------------------------------------------- model
def simulate(theta, state0, rudder, rpm, lead):
    """The model under commands held on the DT_FIT grid.  `theta` {name: (N,)}, `state0` (6, N) =
    u, v, r, psi, x, y; `rudder`, `rpm` (N, lead + steps), of which `lead` steps set the rudder
    before the start.  Returns (steps, 3, N): x, y, psi after each step."""
    n = state0.shape[1]
    row = np.arange(n)
    angle = dyn.cmd_percent_to_angle(-rudder)
    shift = np.floor(theta["rud_delay"] / DT_FIT + 1e-9).astype(int)
    part = theta["rud_delay"] / DT_FIT - shift          # between steps: linear, so the fit sees a slope
    late = lambda k: (1 - part) * angle[row, np.maximum(k - shift, 0)] + part * angle[row, np.maximum(k - shift - 1, 0)]
    delta = late(0)
    for k in range(lead):
        delta = dyn.advance_rudder(delta, late(k), theta, DT_FIT)
    s = np.stack([np.maximum(state0[0], 0.0), state0[1], state0[2], state0[3], delta, state0[4], state0[5]])
    out = np.empty((rudder.shape[1] - lead, 3, n))
    for k in range(lead, rudder.shape[1]):
        s = dyn.rk4_step(s, rpm[:, k], late(k), theta, DT_FIT)
        astern = rpm[:, k] < 0.0
        if astern.any():
            force = ship.REVERSE_THRUST_EFFICIENCY * theta["T12"] * (rpm[:, k] / 12.0) ** 2
            s[0] = np.where(astern, np.maximum(0.0, s[0] - force / dyn.M11 * DT_FIT), s[0])
        out[k - lead] = s[5], s[6], s[3]
    return out


def model_runs(runs, params):
    """The present model over each whole log, from the state at its first command."""
    i0 = [int(np.clip(np.searchsorted(r.t, r.tc[0]), 0, len(r.t) - 100)) for r in runs]
    skip = int(round(DT_FIT / DT))
    steps = max((len(r.t) - a) // skip for r, a in zip(runs, i0))
    hold = lambda z, a: np.pad(z[a::skip], (0, steps + 1))[:steps]
    theta = {k: np.full(len(runs), float(params[k])) for k in dyn.PARAM_NAMES}
    s0 = np.array([[z[a] for z in (r.u, r.v, r.r, r.psi, r.x, r.y)] for r, a in zip(runs, i0)]).T
    q = simulate(theta, s0, np.array([hold(r.rudder, a) for r, a in zip(runs, i0)]),
                 np.array([hold(r.rpm, a) for r, a in zip(runs, i0)]), 0)
    out = []
    for k, (run, a) in enumerate(zip(runs, i0)):
        m, n = Run(), (len(run.t) - a) // skip
        m.name, m.options, m.tc, m.phases = run.name, run.options, run.tc, run.phases
        m.rudder_cmd, m.rpm_cmd = run.rudder_cmd, run.rpm_cmd
        path = np.vstack([[run.x[a], run.y[a], run.psi[a]], q[:n, :, k]])
        out.append(m.finish(run.t[a] + DT_FIT * np.arange(n + 1), path[:, 0], path[:, 1], path[:, 2], np.zeros(0), np.zeros(0)))
    return out


# ----------------------------------------------------------------------------- measures
def segments(command):
    edges = np.flatnonzero(np.abs(np.diff(command)) > 1e-6) + 1
    return list(zip(np.r_[0, edges], np.r_[edges, len(command)]))


def measure(run):
    kind, opt, m = run.options["manoeuvre"], run.options, {}
    U, full = np.hypot(run.u, run.v), [(a, b) for a, b in segments(run.rudder) if abs(run.rudder[a]) > 1]
    if kind == "turn" and full:
        a, b = max(full, key=lambda q: q[1] - q[0])
        turned = np.degrees(np.abs(run.psi[a:b] - run.psi[a]))
        late = a + np.flatnonzero((turned > 90.0) & run.ok[a:b])
        m["heading_change_deg"] = float(turned.max())
        m["run_up_speed_mps"] = float(np.mean(U[max(0, a - 20):a]))
        if len(late) >= 60:
            r = float(np.mean(run.r[late]))
            m.update(turn_rate_degps=math.degrees(r), speed_in_turn_mps=float(np.mean(U[late])))
            m["radius_m"] = m["speed_in_turn_mps"] / max(abs(r), 1e-6)
            m["speed_ratio"] = m["speed_in_turn_mps"] / max(m["run_up_speed_mps"], 1e-6)
    elif kind == "zigzag" and len(full) >= 2:
        h0, over, starts = np.mean(run.psi[max(0, full[0][0] - 20):full[0][0]]), [], [a for a, _ in full]
        for k in range(1, len(full)):
            a = starts[k]
            b = starts[k + 1] if k + 1 < len(full) else len(run.t)
            side = np.sign(run.rudder[starts[k - 1]])
            over.append(float(np.degrees(np.max(side * (run.psi[a:b] - h0)))) - float(opt["psi"]))
        for k, o in enumerate(over[:2]):
            m[f"overshoot_{k + 1}_deg"] = o
        if len(starts) >= 3:
            m["period_s"] = float(2 * (run.t[starts[2]] - run.t[starts[1]]))
    elif kind == "hold":
        on = np.flatnonzero(run.rpm > 0.5)
        if len(on) > 80:
            last = on[-60:]
            m["speed_mps"], m["rpm"] = float(np.mean(run.u[last])), float(run.rpm[on[-1]])
            m["steady"] = bool(abs(run.u[last[-1]] - run.u[last[0]]) < 0.03)
            m["turn_rate_degps"] = float(np.degrees(np.mean(run.r[last])))
    elif kind == "coast":
        on = np.flatnonzero(run.rpm > 0.5)
        if len(on):
            i = np.arange(on[-1] + 10, len(run.t))
            i = i[(np.cumsum(run.u[i] < 0.2) == 0) & run.ok[i]] if len(i) else i
            m["run_up_speed_mps"] = float(np.mean(run.u[on[-20:]]))
            if len(i) > 40:
                m["drag_over_mass_per_m"] = float(np.polyfit(run.t[i], 1.0 / run.u[i], 1)[0])
    elif kind == "stop" and np.any(run.rpm < -0.5):
        a = int(np.argmax(run.rpm < -0.5))
        rest = np.flatnonzero(run.u[a:] < 0.05)
        if len(rest):
            b = a + rest[0]
            m.update(speed_mps=float(run.u[a]), stop_time_s=float(run.t[b] - run.t[a]),
                     head_reach_m=float((run.x[b] - run.x[a]) * math.sin(run.psi[a])
                                        + (run.y[b] - run.y[a]) * math.cos(run.psi[a])),
                     stop_heading_change_deg=float(np.degrees(run.psi[b] - run.psi[a])))
    return m


# ----------------------------------------------------------------------------- fit
class Windows:
    def __init__(self, runs):
        n, lead, skip = int(WINDOW_S / DT), int(4.0 / DT), int(round(DT_FIT / DT))
        self.lead, self.at, rows = lead // skip, np.arange(4, n // skip, 5), []
        for k, run in enumerate(runs):
            for a in range(0, len(run.t) - n - 1, int(STRIDE_S / DT)):
                b = slice(a, a + n + 1)
                if not run.ok[b].all() or np.min(run.rpm[b]) < 0 or np.max(np.abs(run.u[b])) < 0.1:
                    continue                        # a gap, astern, or at rest
                i, j = np.arange(a - lead, a + n, skip), a + skip * (self.at + 1)
                hist = lambda z: np.where(i < 0, 0.0, z[np.maximum(i, 0)])
                rows.append((k, [z[a] for z in (run.u, run.v, run.r, run.psi, run.x, run.y)], hist(run.rudder),
                             hist(run.rpm), np.stack([run.x[j], run.y[j], run.psi[j]])))
        if not rows:
            raise ValueError("no 10 s window of motion")
        self.run = np.array([q[0] for q in rows])
        self.s0, self.rudder, self.rpm = np.array([q[1] for q in rows]).T, np.array([q[2] for q in rows]), np.array([q[3] for q in rows])
        self.target = np.array([q[4] for q in rows])           # (W, 3, samples)

    def residuals(self, theta, state0=None):
        """(P, n_params) -> model minus measured x, y (m) and psi (rad), (P, W, 3, samples)."""
        P, W = len(theta), len(self.run)
        full = {k: np.repeat(theta[:, i], W) for i, k in enumerate(dyn.PARAM_NAMES)}
        s0 = np.tile(self.s0, P) if state0 is None else state0
        with np.errstate(all="ignore"):
            q = simulate(full, s0, np.tile(self.rudder, (P, 1)), np.tile(self.rpm, (P, 1)), self.lead)
        e = q[self.at].reshape(len(self.at), 3, P, W).transpose(2, 3, 1, 0) - self.target
        return np.clip(np.nan_to_num(e, nan=50.0), -50.0, 50.0)

    def errors(self, params):
        e = self.residuals(dyn.as_vector(params)[None])[0]
        return {"heading_rms_deg": float(np.degrees(np.sqrt(np.mean(e[:, 2] ** 2)))),
                "position_rms_m": float(np.sqrt(np.mean(e[:, 0] ** 2 + e[:, 1] ** 2)))}

    def weights(self, theta):
        """Per window, the inverse square root of the residuals' covariance: SD, plus START_SD
        carried through the model at `theta`."""
        step = np.array(START_SD)
        s0 = np.concatenate([self.s0] + [self.s0 + step[:, None] * (np.arange(6) == i)[:, None] for i in range(6)], axis=1)
        e = self.residuals(np.tile(theta, (7, 1)), s0).reshape(7, len(self.run), -1)
        J = (e[1:] - e[0]).transpose(1, 2, 0)                       # (W, 3 samples, 6), one sd each
        C = J @ J.transpose(0, 2, 1) + np.diag(np.repeat(SD ** 2, len(self.at)))
        return np.linalg.inv(np.linalg.cholesky(C))


WHERE = [dyn.PARAM_NAMES.index(k) for k in FREE]
LO, HI = np.array([q[0] for q in FREE.values()]), np.array([q[1] for q in FREE.values()])


def descend(job):
    """Levenberg-Marquardt from one start.  Returns (x, cost, whitened residuals, their slopes)."""
    win, x, iterations = job
    base, span = dyn.as_vector(ship.IDENTIFIED), HI - LO

    def white(xs, L):
        theta = np.tile(base, (len(xs), 1))
        theta[:, WHERE] = xs
        e = win.residuals(theta).reshape(len(xs), len(win.run), -1)
        z = np.einsum("wij,pwj->pwi", L, e)
        size = np.sqrt(np.mean(z ** 2, axis=2, keepdims=True))      # Huber: a bad window counts less
        return z * np.sqrt(np.where(size > 3.0, 3.0 / np.maximum(size, 1e-9), 1.0))

    def full(x):
        theta = base.copy()
        theta[WHERE] = x
        return theta

    lam, L = 1e-2, win.weights(full(x))
    for it in range(iterations):
        if it in (3, 7):
            L = win.weights(full(x))
        h = 0.005 * span * np.where(x + 0.005 * span > HI, -1.0, 1.0)
        z = white(np.vstack([x, x + np.diag(h)]), L)
        J = (z[1:] - z[0]) / h[:, None, None] * span[:, None, None]
        A, g = np.einsum("awi,bwi->ab", J, J), np.einsum("awi,wi->a", J, z[0])
        lams = lam * np.array([0.1, 1.0, 10.0, 100.0, 1e4])
        tries = np.array([np.clip(x - span * np.linalg.solve(A + m * np.diag(np.diag(A) + 1e-9), g), LO, HI) for m in lams])
        cost = np.sum(white(tries, L) ** 2, axis=(1, 2))
        k, now = int(np.argmin(cost)), float(np.sum(z[0] ** 2))
        if cost[k] >= now:
            if it > 7:
                break
            continue
        moved, x, lam = np.max(np.abs(tries[k] - x) / span), tries[k], float(np.clip(lams[k], 1e-6, 1e3))
        if it > 7 and moved < 1e-4:
            break
    return x, float(np.mean(z[0] ** 2)), z[0], J


def fit(win, *, boot, iterations=16, processes=4, seed=0):
    names, base = list(FREE), dyn.as_vector(ship.IDENTIFIED)
    rng, x0 = np.random.default_rng(seed), np.clip(base[WHERE], LO, HI)
    starts = [x0] + [np.clip(x0 * np.exp(rng.normal(0, 0.4, len(x0))), LO + 0.02 * (HI - LO), HI) for _ in range(3)]
    with get_context("spawn").Pool(processes) as pool:
        ends = pool.map(descend, [(win, x, iterations) for x in starts], chunksize=1)
    best, cost, z, J = min(ends, key=lambda q: q[1])
    live = np.flatnonzero(np.bincount(win.run))
    k = len(live)
    A = np.stack([np.einsum("awi,bwi->ab", J[:, win.run == q], J[:, win.run == q]) for q in live])
    g = np.stack([np.einsum("awi,wi->a", J[:, win.run == q], z[win.run == q]) for q in live])
    draws = []
    for _ in range(boot):                           # runs drawn with replacement, one linear step each
        w = rng.multinomial(k, np.full(k, 1.0 / k))
        step = np.linalg.solve(np.tensordot(w, A, 1) + 1e-6 * np.diag(np.diag(A.sum(0)) + 1e-9), w @ g)
        draws.append(np.clip(best - (HI - LO) * step, LO, HI))
    lo, hi = LO, HI
    params = dict(ship.IDENTIFIED)
    params.update({n: float(v) for n, v in zip(names, best)})
    present = {"present": win.errors(ship.IDENTIFIED), "fitted": win.errors(params)}
    ci = {n: [float(v) for v in np.percentile([d[i] for d in draws], [2.5, 97.5])] for i, n in enumerate(names)} if boot else {}
    return {"free": names, "params": params, "present_params": {n: float(ship.IDENTIFIED[n]) for n in names},
            "interval_95": ci, "at_bound": [n for i, n in enumerate(names) if min(best[i] - lo[i], hi[i] - best[i]) < 0.001 * (hi[i] - lo[i])],
            "errors_10s": present, "runs": k, "windows": len(win.run), "bootstrap": boot, "cost": cost,
            "start_costs": [q[1] for q in ends]}


# ----------------------------------------------------------------------------- thresholds
def thresholds(rows, result):
    """(id, quantity, status, evidence): the identification thresholds these logs can answer."""
    turns = [r for r in rows if r["manoeuvre"] == "turn" and "turn_rate_degps" in r["measured"]]
    helms = lambda rpm: {r["rudder"] for r in turns if abs(r["rpm"] - rpm) < 0.5}
    h12, h6 = helms(12), helms(6)
    both = lambda hs: {abs(h) for h in hs if -h in hs}
    out = []
    width = None
    if result and result["interval_95"]:
        width = [(b - a) / 2 for a, b in (result["interval_95"][k] for k in ("rud_delay", "rud_tau"))]
    out.append(("T-2", "transport delay to 0.1 s", "not measured" if width is None else "met" if width[0] <= 0.1 else "not met",
                "" if width is None else f"fit: {result['params']['rud_delay']:.2f} s, 95 % half-width {width[0]:.2f} s (with the lag, {result['params']['rud_tau']:.2f} s)"))
    pts = {}
    for r in rows:
        if r["manoeuvre"] == "hold" and r["measured"].get("steady"):
            pts.setdefault(r["measured"]["rpm"], []).append(r["measured"]["speed_mps"])
    if len(pts) >= 2:
        k = 2 * float(np.polyfit(np.log(list(pts)), np.log([np.mean(v) for v in pts.values()]), 1)[0])
    out.append(("T-3", "thrust exponent, 5 RPM points", "met" if len(pts) >= 5 else "not met" if pts else "not measured",
                f"{len(pts)} steady points" + (f", exponent {k:.2f}" if len(pts) >= 2 else "")))
    ok = len(both(h12)) >= 3 and 100.0 in both(h6)
    out.append(("T-4", "turn rate: 3 helms both signs at RPM 12, full helm at RPM 6", "met" if ok else "not met" if turns else "not measured",
                f"RPM 12: {sorted(h12)}; RPM 6: {sorted(h6)}"))
    out.append(("T-5", "turning radius", "met" if turns else "not measured",
                ", ".join(f"{r['rudder']:+.0f} % at RPM {r['rpm']:.0f}: {r['measured']['radius_m']:.2f} m" for r in turns)))
    z = [r for r in rows if r["manoeuvre"] == "zigzag" and "overshoot_2_deg" in r["measured"]]
    n = {d: sum(r["options"]["delta"] == d for r in z) for d in (10.0, 20.0)}
    out.append(("T-6", "zig-zag overshoot, 10/10 and 20/20, 2 repeats", "met" if min(n.values()) >= 2 else "not met" if z else "not measured",
                f"valid runs: 10/10 {n[10.0]}, 20/20 {n[20.0]}"))
    s = [r["measured"]["head_reach_m"] for r in rows if r["manoeuvre"] == "stop" and "head_reach_m" in r["measured"]]
    out.append(("T-11", "crash-stop head reach, at most 2.36 m", "not measured" if not s else "met" if max(s) <= 2.36 else "failing",
                ", ".join(f"{q:.2f} m" for q in s)))
    return out


def analyse(paths, out, *, do_fit=True, boot=200):
    runs, rows, skipped = [], [], []
    for path in paths:
        try:
            run = read_log(path)
        except (OSError, ValueError, KeyError) as exc:
            skipped.append((os.path.basename(path), str(exc)))
            continue
        k = int(np.argmax(np.abs(run.rudder_cmd)))
        rows.append({"log": run.name, "manoeuvre": run.options["manoeuvre"], "options": run.options,
                     "rudder": float(run.rudder_cmd[k]), "rpm": float(run.rpm_cmd.max()), "ended": run.meta.get("ended"),
                     "gaps": int(np.sum(np.diff(run.ok.astype(int)) < 0)), "latency_ms": run.latency_ms,
                     "turn_rate_from": run.r_source, "gyro_bias_degps": run.gyro_bias,
                     "measured": measure(run)})
        runs.append(run)
    for row, m in zip(rows, model_runs(runs, ship.IDENTIFIED) if runs else []):
        row["model"] = measure(m)
    result, why = None, "not asked for"
    if do_fit and runs:
        try:
            result = fit(Windows(runs), boot=boot)
        except ValueError as exc:
            why = str(exc)
    table = thresholds(rows, result)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "measures.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["log", "manoeuvre", "rudder_pct", "rpm", "ended", "quantity", "measured", "present_model", "ratio"])
        for r in rows:
            for q, a in r["measured"].items():
                b = r["model"].get(q)
                w.writerow([r["log"], r["manoeuvre"], r["rudder"], r["rpm"], r["ended"], q, a, b,
                            a / b if isinstance(b, float) and isinstance(a, float) and abs(b) > 1e-9 else ""])
    with open(os.path.join(out, "fit.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    num = lambda z: "" if z is None else ("yes" if z else "no") if isinstance(z, bool) else f"{z:.3g}"
    t = ["# Calibration report", "", f"{len(rows)} logs read, {len(skipped)} skipped.", ""]
    t += [f"- skipped: {a}: {b}" for a, b in skipped]
    t += ["", "## Measured, beside the present model under the same commands", "",
          "| Log | Manoeuvre | Rudder % | RPM | Quantity | Measured | Present model |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        t += [f"| {r['log']} | {r['manoeuvre']} | {r['rudder']:+.0f} | {r['rpm']:.0f} | {q} | {num(a)} | {num(r['model'].get(q))} |"
              for q, a in r["measured"].items()] or [f"| {r['log']} | {r['manoeuvre']} | {r['rudder']:+.0f} | {r['rpm']:.0f} | (nothing measurable) | | |"]
    t += ["", "## Data quality", "", "| Log | Ended | Telemetry gaps | Arrival delay above the smallest, median and 95 % (ms) | Turn rate from | Gyro bias (deg/s) |",
          "| --- | --- | --- | --- | --- | --- |"]
    t += [f"| {r['log']} | {r['ended']} | {r['gaps']} | {r['latency_ms'][0]:.0f}, {r['latency_ms'][1]:.0f} | {r['turn_rate_from']} | {num(r['gyro_bias_degps'])} |" for r in rows]
    t += ["", "## Fit", ""]
    if result is None:
        t.append(f"No fit: {why}.")
    else:
        e = result["errors_10s"]
        t += [f"{result['windows']} windows of 10 s from {result['runs']} runs, {result['bootstrap']} bootstrap draws. "
              f"Error over 10 s, present model then fitted: heading {e['present']['heading_rms_deg']:.1f} then {e['fitted']['heading_rms_deg']:.1f} deg, "
              f"position {e['present']['position_rms_m']:.2f} then {e['fitted']['position_rms_m']:.2f} m (on the fitted data, not a validation).",
              "", "| Parameter | Present | Fitted | 95 % interval |", "| --- | --- | --- | --- |"]
        t += [f"| {n} | {num(result['present_params'][n])} | {num(result['params'][n])} | "
              + (" to ".join(num(q) for q in result["interval_95"][n]) if n in result["interval_95"] else "") + " |" for n in result["free"]]
        if result["at_bound"]:
            t += ["", "At a bound, so not identified: " + ", ".join(result["at_bound"]) + "."]
    t += ["", "## Thresholds these logs can answer", "", "| Id | Quantity | Status | Evidence |", "| --- | --- | --- | --- |"]
    t += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in table]
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(t) + "\n")
    return {"rows": rows, "fit": result, "thresholds": table, "skipped": skipped}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="logs of udp_manoeuvre.py, with their .arrivals.csv and .meta.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-fit", action="store_true", help="measures only (seconds)")
    ap.add_argument("--boot", type=int, default=200, help="bootstrap draws over runs")
    args = ap.parse_args()
    paths = sorted({q for pattern in args.logs for q in glob.glob(pattern)})
    if not paths:
        raise SystemExit("no log matches")
    analyse(paths, args.out, do_fit=not args.no_fit, boot=args.boot)
    print(open(os.path.join(args.out, "report.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
