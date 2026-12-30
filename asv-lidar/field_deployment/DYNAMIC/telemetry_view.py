"""
Live display for the lab tools without the policy (udp_raw_logger.py, udp_manoeuvre.py).

A pygame window beside the terminal: a status panel (the tool's own state, its last console
messages, a NO TELEMETRY banner) and a map in the pose frame (the track, the hull and its heading,
the latest LiDAR returns and, for the manoeuvre sender, the fence and its margin).  It only reads
the lines the tool has already written to disk; it never decides anything and never sends.

The display is optional by design.  The tools import this module inside a guard, so a tool copied
on its own, a computer without pygame or without a screen, or any error while drawing leaves the
recording untouched: the tool prints one warning and goes on without the window.  Drawing is
rate-limited (--render-fps, 10 by default), so it adds at most a few milliseconds to a loop that
already waits on the socket.  Closing the window closes the display only; the recording goes on
until Ctrl+C in the terminal.

Window video (VideoRecorder; the tools record by default to `<log>.mp4`, --no-record-video turns
it off): the window as drawn, to MP4 on the wall clock, so it plays back in real time from the
moment the window opened until it closed (closing the window early ends the video there).  The
encoding runs in a writer thread; without numpy and opencv-python, or if the file cannot be
written, one message is printed and the window runs unrecorded.  The video is for rewatching;
the log beside it is the record.

Pose layout (--pose-map): a pose line `[ts]A,B,C` is read as
  nov2026 (default): x = -B, y = A, heading = -C   the vessel's output since November 2026 (checked
                     on the D0 logs and videos of 2026-11-26: x across the basin from the left wall,
                     y up the basin from the near end, heading clockwise from +y);
  july:              x = B, y = -A, heading = -C   log_parser.BluefinStreamDecoder, the July 2026
                     and February 2026 logs.
With the July layout the November logs show the vessel moving stern first (position and heading
180 deg apart).  A LiDAR line holds 720 ranges in decimetres (0: no return),
reversed so that beam i lies i x 0.5 deg clockwise from the bow; a return at range r on bearing
a is drawn at (x + r sin a, y + r cos a), from the pose point (the LiDAR offset is not applied,
O-9).
"""

import collections
import math
import os
import queue
import re
import threading
import time

RE_POSE = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]"
    r"(?P<y>[-+]\d+\.\d+),(?P<x>[-+]\d+\.\d+),(?P<yaw>[-+]\d+\.\d+)\s*$")
RE_LIDAR = re.compile(r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]\[(?P<body>[\d,\s]*)\]\s*$")
LIDAR_UNIT_M = 0.1
POSE_MAPS = {
    "nov2026": lambda a, b, c: (-b, a, -c),
    "july": lambda a, b, c: (b, -a, -c),
}


def read_pose(line, pose_map="nov2026"):
    """(x, y, heading_deg) from a pose line under the given layout, or None."""
    m = RE_POSE.match(line.strip())
    if m is None:
        return None
    return POSE_MAPS[pose_map](float(m.group("y")), float(m.group("x")), float(m.group("yaw")))
LIDAR_BEAMS = 720
LOA, BEAM = 1.725, 0.50
TRAIL_MAX = 50000

BG, PANEL, INK, DIM = (18, 20, 26), (28, 31, 40), (232, 234, 240), (150, 156, 170)
GRID, GRID_TXT = (40, 44, 55), (110, 116, 130)
TRAIL, HULL, SCAN = (90, 160, 255), (255, 255, 255), (235, 220, 110)
FENCE, MARGIN, WARN, ALERT = (220, 90, 90), (150, 80, 80), (255, 200, 60), (255, 90, 90)


class VideoRecorder:
    """The window to MP4 (OpenCV, mp4v) on the wall clock, so the video plays in real time.

    The window is copied after each redraw (at most once per 1/fps, as raw RGB bytes: about 5 ms
    for 1180 x 720, against about 25 ms for `surfarray.array3d`); the colour conversion and the
    encoding run in a writer thread, so recording never delays the tool.  A redraw that comes late
    (the tool waited on its socket) is written as many times as the frames it covers, and the last
    picture is held until the window closes, so the video lasts as long as the window was open.
    When the writer falls behind, the newest copy is dropped and counted rather than queued
    without bound.  Needs numpy and opencv-python; without them the window runs unrecorded.
    """

    MAX_REPEAT_S = 600.0                      # one late redraw never fills more than this

    def __init__(self, path, fps, size):
        import cv2                            # inside, with numpy: optional, the window also runs unrecorded
        import numpy
        self.cv2, self.np = cv2, numpy
        self.path, self.fps = path, float(fps)
        self.period = 1.0 / self.fps
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (int(size[0]), int(size[1])))
        if not self.writer.isOpened():
            raise RuntimeError("cv2.VideoWriter could not open %s" % path)
        self.size = (int(size[0]), int(size[1]))
        self.tobytes = None                   # pygame.image.tobytes (tostring before pygame 2.1.3)
        self.frames = self.redraws = self.dropped = 0
        self.t_first = self.t_next = None
        self.error = None
        self.queue = queue.Queue(maxsize=max(2, int(2 * self.fps)))
        self.thread = threading.Thread(target=self._write, name="video-writer", daemon=True)
        self.thread.start()

    def offer(self, pg, surface):
        if self.error is not None:
            return
        if self.tobytes is None:
            self.tobytes = getattr(pg.image, "tobytes", None) or pg.image.tostring
        now = time.monotonic()
        if self.t_next is not None and now < self.t_next:
            return
        self.t_next = now + self.period
        try:
            self.queue.put_nowait((self.tobytes(surface, "RGB"), now))    # a copy, rows of RGB, ~5 ms
        except queue.Full:
            self.dropped += 1

    def _write(self):
        last = None
        while True:
            item = self.queue.get()
            if item is None:
                return
            frame, t = item
            try:
                if self.t_first is None:
                    self.t_first = t
                due = int((t - self.t_first) * self.fps) + 1          # frames the video should hold by t
                repeat = min(due - self.frames, int(self.MAX_REPEAT_S * self.fps))
                if frame is not None:
                    rgb = self.np.frombuffer(frame, self.np.uint8).reshape(self.size[1], self.size[0], 3)
                    last = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
                    self.redraws += 1
                    repeat = max(repeat, 1)
                for _ in range(repeat if last is not None else 0):
                    self.writer.write(last)
                    self.frames += 1
            except Exception as exc:                                   # stop recording, never the tool
                self.error = "%s: %s" % (type(exc).__name__, exc)
                return

    def close(self):
        """Hold the last picture to now, finish the file; a summary dict."""
        try:
            self.queue.put((None, time.monotonic()), timeout=5.0)
            self.queue.put(None, timeout=5.0)
        except queue.Full:
            pass
        self.thread.join(timeout=60.0)
        self.writer.release()
        out = {"path": os.path.abspath(self.path), "fps": self.fps, "frames": self.frames,
               "redraws": self.redraws, "dropped": self.dropped, "video_s": round(self.frames / self.fps, 2)}
        if self.error is not None:
            out["error"] = self.error
        return out


class TelemetryView:
    """The window.  Create with `TelemetryView.open(...)`; returns None (with a reason) if it cannot."""

    def __init__(self, pg, screen, title, fps, fence, fence_margin_m, pose_map="nov2026"):
        self.pg, self.screen, self.title = pg, screen, title
        self.pose_map = pose_map
        self.period = 1.0 / max(1.0, float(fps))
        self.fence = fence                    # (xmin, xmax, ymin, ymax) in the pose frame, or None
        self.margin = float(fence_margin_m or 0.0)
        self.font = pg.font.SysFont("dejavusansmono,liberationmono,monospace", 15)
        self.small = pg.font.SysFont("dejavusansmono,liberationmono,monospace", 12)
        self.big = pg.font.SysFont("dejavusans,liberationsans,sans", 19, bold=True)
        self.trail = collections.deque(maxlen=TRAIL_MAX)
        self.pose = None                      # (x, y, heading_deg)
        self.scan = []                        # [(bearing_deg_from_bow, range_m)]
        self.messages = collections.deque(maxlen=8)
        self.t_next = 0.0
        self.t_last_line = None
        self.bounds = None                    # expand-only view box (xmin, xmax, ymin, ymax)
        self.closed = False
        self.frames = 0
        self.recorder = None                  # VideoRecorder while the window is being recorded
        self.video = None                     # the recorder's summary once the window has closed
        self.say = None                       # set by open_view: where the video messages go

    @classmethod
    def open(cls, title, fps=10.0, fence=None, fence_margin_m=0.0, size=(1180, 720), pose_map="nov2026"):
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame                     # inside: optional, the tool goes on without a window
            pygame.display.init()
            pygame.font.init()
            screen = pygame.display.set_mode(size)
            pygame.display.set_caption(title)
            return cls(pygame, screen, title, fps, fence, fence_margin_m, pose_map), None
        except Exception as exc:              # no pygame, no screen (SSH, no DISPLAY), any other failure
            return None, "%s: %s" % (type(exc).__name__, exc)

    # -- input --------------------------------------------------------------------------------
    def note(self, text):
        for line in str(text).splitlines():          # tables and continuation lines stay in the terminal
            if line.startswith("["):
                self.messages.append(line.strip()[:110])

    def feed(self, line, now=None):
        s = line.strip()
        if not s:
            return
        if s.startswith("["):
            self.t_last_line = time.monotonic() if now is None else now
        m = RE_POSE.match(s)
        if m:
            x, y, h = POSE_MAPS[self.pose_map](float(m.group("y")), float(m.group("x")), float(m.group("yaw")))
            self.pose = (x, y, h)
            if not self.trail or (x - self.trail[-1][0]) ** 2 + (y - self.trail[-1][1]) ** 2 > 1e-4:
                self.trail.append((x, y))
            return
        m = RE_LIDAR.match(s)
        if m:
            vals = [int(v) for v in m.group("body").replace(" ", "").split(",") if v]
            if len(vals) == LIDAR_BEAMS:
                vals.reverse()
                step = 360.0 / LIDAR_BEAMS
                self.scan = [(i * step, v * LIDAR_UNIT_M) for i, v in enumerate(vals) if v > 0]

    # -- drawing ------------------------------------------------------------------------------
    def tick(self, status_lines, banner=None, force=False):
        """Draw if a frame is due.  `status_lines` is a list, or a function returning one."""
        if self.closed:
            return
        now = time.monotonic()
        if not force and now < self.t_next:
            return
        self.t_next = now + self.period
        for event in self.pg.event.get():
            if event.type == self.pg.QUIT:
                self.close()
                return
        lines = status_lines() if callable(status_lines) else status_lines
        if banner is None and self.t_last_line is not None and now - self.t_last_line > 1.5:
            banner = ("NO TELEMETRY FOR %.1f s" % (now - self.t_last_line), WARN)
        self._draw(lines, banner)
        self.frames += 1

    def _view(self, rect):
        pts = list(self.trail)
        if self.pose is not None:
            x, y, _ = self.pose
            pts += [(x - 5.0, y - 5.0), (x + 5.0, y + 5.0)]
        if self.fence is not None:
            pts += [(self.fence[0], self.fence[2]), (self.fence[1], self.fence[3])]
        if not pts:
            pts = [(-5.0, -5.0), (5.0, 5.0)]
        b = (min(p[0] for p in pts) - 1.0, max(p[0] for p in pts) + 1.0,
             min(p[1] for p in pts) - 1.0, max(p[1] for p in pts) + 1.0)
        if self.bounds is not None:                      # expand only, so the map does not jitter
            b = (min(b[0], self.bounds[0]), max(b[1], self.bounds[1]),
                 min(b[2], self.bounds[2]), max(b[3], self.bounds[3]))
        self.bounds = b
        scale = min(rect.width / (b[1] - b[0]), rect.height / (b[3] - b[2]))
        cx, cy = (b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0

        def w2s(p):
            return (int(rect.centerx + (p[0] - cx) * scale), int(rect.centery - (p[1] - cy) * scale))
        return w2s, scale, b

    def _draw(self, lines, banner):
        pg, scr = self.pg, self.screen
        W, H = scr.get_size()
        scr.fill(BG)
        panel = pg.Rect(0, 0, 450, H)
        pg.draw.rect(scr, PANEL, panel)
        y = 12
        scr.blit(self.big.render(self.title, True, INK), (14, y))
        y += 34
        if banner is not None:
            scr.blit(self.big.render(banner[0], True, banner[1]), (14, y))
            y += 30
        for s in lines:
            colour = INK
            if isinstance(s, tuple):
                s, colour = s
            scr.blit(self.font.render(str(s)[:52], True, colour), (14, y))
            y += 21
        y = max(y + 10, H - 22 - 18 * len(self.messages))
        if self.messages:
            scr.blit(self.small.render("console:", True, DIM), (14, y - 18))
        for s in self.messages:
            scr.blit(self.small.render(s[:68], True, DIM), (14, y))
            y += 18

        rect = pg.Rect(panel.right + 20, 20, W - panel.right - 40, H - 50)
        w2s, scale, b = self._view(rect)
        step = 1.0 if (b[1] - b[0]) < 30 else 5.0
        gx = math.floor(b[0] / step) * step
        while gx <= b[1]:
            p0, p1 = w2s((gx, b[2])), w2s((gx, b[3]))
            pg.draw.line(scr, GRID, p0, p1, 1)
            if abs(gx / 5.0 - round(gx / 5.0)) < 1e-6:
                scr.blit(self.small.render("%g" % gx, True, GRID_TXT), (p0[0] - 6, rect.bottom + 4))
            gx += step
        gy = math.floor(b[2] / step) * step
        while gy <= b[3]:
            p0, p1 = w2s((b[0], gy)), w2s((b[1], gy))
            pg.draw.line(scr, GRID, p0, p1, 1)
            if abs(gy / 5.0 - round(gy / 5.0)) < 1e-6:
                scr.blit(self.small.render("%g" % gy, True, GRID_TXT), (rect.left - 30, p0[1] - 7))
            gy += step
        scr.blit(self.small.render("pose frame, m (x right, y up), layout %s" % self.pose_map, True, GRID_TXT),
                 (rect.left, rect.bottom + 20))

        if self.fence is not None:
            x0, x1, y0, y1 = self.fence
            pg.draw.rect(scr, FENCE, pg.Rect(w2s((x0, y1)), (int((x1 - x0) * scale), int((y1 - y0) * scale))), 2)
            m = self.margin
            if m > 0 and x1 - x0 > 2 * m and y1 - y0 > 2 * m:
                pg.draw.rect(scr, MARGIN, pg.Rect(w2s((x0 + m, y1 - m)),
                                                  (int((x1 - x0 - 2 * m) * scale), int((y1 - y0 - 2 * m) * scale))), 1)
        if len(self.trail) > 1:
            pg.draw.lines(scr, TRAIL, False, [w2s(p) for p in self.trail], 2)
        if self.pose is not None:
            x, y, h = self.pose
            for bearing, r in self.scan:
                a = math.radians(h + bearing)
                q = w2s((x + r * math.sin(a), y + r * math.cos(a)))
                if rect.collidepoint(q):
                    scr.set_at(q, SCAN)
            hr = math.radians(h)
            fwd, side = (math.sin(hr), math.cos(hr)), (math.cos(hr), -math.sin(hr))
            hull = []
            for a_, s_ in ((-0.5 * LOA, -0.5 * BEAM), (0.32 * LOA, -0.5 * BEAM), (0.5 * LOA, 0.0),
                           (0.32 * LOA, 0.5 * BEAM), (-0.5 * LOA, 0.5 * BEAM)):
                hull.append(w2s((x + a_ * fwd[0] + s_ * side[0], y + a_ * fwd[1] + s_ * side[1])))
            pg.draw.polygon(scr, HULL, hull, 2)
            pg.draw.circle(scr, HULL, w2s((x, y)), 3)
        else:
            scr.blit(self.font.render("waiting for a pose line", True, DIM), (rect.left + 10, rect.top + 10))
        pg.display.flip()
        if self.recorder is not None:
            self.recorder.offer(pg, scr)

    def start_video(self, path, fps=10.0):
        """Record the window to `path` from now until it closes; None, or the reason it cannot."""
        try:
            self.recorder = VideoRecorder(path, fps, self.screen.get_size())
            return None
        except Exception as exc:              # no opencv/numpy, a path that cannot be written, ...
            self.recorder = None
            return "%s: %s" % (type(exc).__name__, exc)

    def close(self):
        if not self.closed:
            self.closed = True
            if self.recorder is not None:
                recorder, self.recorder = self.recorder, None
                try:
                    self.video = recorder.close()
                except Exception as exc:
                    self.video = {"path": os.path.abspath(recorder.path), "error": "%s: %s" % (type(exc).__name__, exc)}
                if self.say is not None:
                    v = self.video
                    if "frames" in v:
                        self.say("[VIDEO] saved %s: %.0f s, %d frames at %g fps%s" % (
                            v["path"], v["video_s"], v["frames"], v["fps"],
                            "" if "error" not in v else " (writer stopped early: %s)" % v["error"]))
                    else:
                        self.say("[VIDEO] %s not finished: %s" % (v["path"], v["error"]))
            try:
                self.pg.display.quit()
            except Exception:
                pass


class SafeView:
    """Wraps a TelemetryView so that no drawing error can reach the tool: the first error closes the
    window with one message; feed/tick/note/close are then no-ops."""

    def __init__(self, view, say):
        self.view, self.say = view, say
        self.video = None                     # the recorder's summary once the window has closed

    def _guard(self, fn, *a, **k):
        if self.view is None:
            return
        try:
            fn(*a, **k)
            if self.view is not None and self.view.closed:
                self.video = self.view.video
                self.view = None
                self.say("[VIEW] window closed; the log continues (Ctrl+C in the terminal stops)")
        except Exception as exc:
            view, self.view = self.view, None          # off first, so the message below cannot re-enter
            try:
                view.close()
            except Exception:
                pass
            self.video = view.video
            self.say("[VIEW] display stopped after an error, recording continues: %s: %s" % (type(exc).__name__, exc))

    def feed(self, line, now=None):
        self._guard(lambda: self.view.feed(line, now))

    def note(self, text):
        self._guard(lambda: self.view.note(text))

    def tick(self, status_lines, banner=None, force=False):
        self._guard(lambda: self.view.tick(status_lines, banner, force))

    def close(self):
        if self.view is not None:
            view, self.view = self.view, None          # off first: the video message must not re-enter
            try:
                view.close()
            except Exception:
                pass
            self.video = view.video

    @property
    def frames(self):
        return 0 if self.view is None else self.view.frames


def open_view(title, say, fps=10.0, fence=None, fence_margin_m=0.0, pose_map="nov2026", size=(1180, 720),
              video_path=None, video_fps=10.0):
    """A SafeView, or None with the reason printed once.  With `video_path`, the window is also
    recorded to that MP4 until it closes; if it cannot be, the window runs unrecorded."""
    view, why = TelemetryView.open(title, fps=fps, fence=fence, fence_margin_m=fence_margin_m, size=size,
                                   pose_map=pose_map)
    if view is None:
        say("[VIEW] no display (%s); recording continues without the window" % why)
        return None
    say("[VIEW] display open (closing the window does not stop the recording)")
    if video_path:
        why = view.start_video(video_path, video_fps)
        if why is None:
            view.say = say
            say("[VIDEO] recording the window to %s at %g fps" % (os.path.abspath(video_path), video_fps))
        else:
            say("[VIDEO] window not recorded (%s); the log is unaffected" % why)
    return SafeView(view, say)
