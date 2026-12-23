# LiDAR lecture page

Source of the artifact "LiDAR to observation": a lecture from the raw scan to the 27 sector and 16
target values of the observation, with a comparison of Paper 2 (as published) and Paper 3.

| File | Purpose |
| --- | --- |
| `lidar_steps.py` | Every step in one script, numpy only; shown in full on the page |
| `check_against_src.py` | Compares `lidar_steps.py` with `src/` on 60 random scenes |
| `make_example.py`, `example.json` | The worked example and its numbers |
| `core.js` | The same steps in JavaScript, for the figures |
| `figs.js`, `template.html` | Figures and text |
| `build_page.py` | Builds `index.html`; every worked number is computed, not typed |

Rebuild: `python make_example.py`, then `python build_page.py`.
