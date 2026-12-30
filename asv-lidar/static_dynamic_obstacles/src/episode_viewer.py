"""The window and the MP4 recording of `test_asv.py`."""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pygame

HOLD_S = 1.5                        # the last frame stays this long (window and video)
RUN, NEXT_EPISODE, QUIT = "run", "next episode", "quit"


class EpisodeViewer:
    """Shows an environment's frames in the window, records them, or both.

    Keys: SPACE pause, N next episode, 1-7 panel blocks, `,` / `.` panel history back and
    forward (L live), ESC or Q quit.
    """

    def __init__(self, env, fps: float, headless: bool):
        self.env, self.fps, self.headless = env, fps, headless
        self.video = None
        self.paused = False

    def start_episode(self, caption: List[str], video_path: Optional[Path] = None) -> None:
        """Call after `env.reset`: put the caption on the frame and open the video."""
        self.paused = False
        if video_path is not None:
            import imageio.v2 as imageio         # here: needed only to save a video
            video_path.parent.mkdir(parents=True, exist_ok=True)
            self.video = imageio.get_writer(video_path, fps=self.fps, codec="libx264", pixelformat="yuv420p",
                                            macro_block_size=8, ffmpeg_params=["-crf", "18"])
        self.env.renderer.clock = _FrameClock(None if self.headless else self.fps)
        self.env.renderer.overlay = caption
        self.env.render()
        self.record_frame()

    def record_frame(self) -> None:
        if self.video is not None:
            pixels = pygame.surfarray.array3d(self.env.renderer.surface)
            self.video.append_data(np.transpose(pixels, (1, 0, 2)))

    def handle_keys(self) -> str:
        """Act on the keys pressed; waits here while paused.  Returns RUN, NEXT_EPISODE or QUIT."""
        while not self.headless:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return QUIT
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        return QUIT
                    if event.key == pygame.K_n:
                        return NEXT_EPISODE
                    self._panel_key(event.key)
            if not self.paused:
                break
            pygame.time.wait(50)
        return RUN

    def _panel_key(self, key: int) -> None:
        renderer = self.env.renderer
        if key == pygame.K_SPACE:
            self.paused = not self.paused
            return
        if pygame.K_1 <= key <= pygame.K_7:
            renderer.toggle_index(key - pygame.K_0)
        elif key == pygame.K_l:
            renderer.scrub = 0
        elif key in (pygame.K_COMMA, pygame.K_PERIOD):
            renderer.scrub_by(1 if key == pygame.K_COMMA else -1)
        else:
            return
        self.env.render()

    def end_episode(self, hold: bool) -> None:
        """Hold the last frame, then close the video.  `hold` keeps the window up as well."""
        if self.video is not None:
            for _ in range(int(round(HOLD_S * self.fps))):
                self.record_frame()
            self.video.close()
            self.video = None
        if hold and not self.headless:
            time.sleep(HOLD_S)


class _FrameClock:
    """Replaces the renderer's clock: runs the window at `fps`, or does not wait (None)."""

    def __init__(self, fps: Optional[float]):
        self.fps, self.clock = fps, pygame.time.Clock()

    def tick(self, *_) -> int:
        return self.clock.tick(self.fps) if self.fps else 0
