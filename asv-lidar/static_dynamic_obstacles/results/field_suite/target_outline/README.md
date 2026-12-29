# What the LiDAR sees of the field target (2026-12-27 and 2026-12-28)

211 episodes of test set v4 with a constant-speed target, deployed policy, safety layer off. Only the
target's outline in the scan (and, where stated, its true hull) is changed. Paired sign tests against
the full hull; `*` marks p < 0.05. `episodes.csv` holds every episode.

| Target in the scan | True hull | Success | Target collisions |
| --- | --- | --- | --- |
| full hull | 1.73 x 0.50 m | 0.905 | 0.052 |
| pipe 0.11 m, no drawn hull | 1.73 x 0.50 m | 0.725* | 0.251* |
| pipe 0.30 m, no drawn hull | 1.73 x 0.50 m | 0.867 | 0.057 |
| drawn hull, 5 cm and up to 10 deg off | 1.73 x 0.50 m | 0.882 | 0.062 |
| the same, only within 8 m | 1.73 x 0.50 m | 0.839* | 0.104* |
| the same, only within 5 m | 1.73 x 0.50 m | 0.763* | 0.209* |
| drawn hull, 5 cm and up to 10 deg off | **1.48 x 0.65 m (measured)** | 0.896 | 0.052 |
| box around the deck, 0.92 x 0.65 m, no drawn hull | measured | 0.900 | 0.028 |
| pipe 0.25 m, no drawn hull | measured | 0.877 | 0.076 |
| one plate along the deck, 0.92 m, no drawn hull | measured | 0.858 | 0.095 |
| one plate across the deck, 0.65 m, no drawn hull | measured | 0.891 | 0.038 |

The pipe, box and plates are centred on the hull and return at every range.

## Square pillar, hull drawn from it (`pillar_study.py`, `pillar_episodes.csv`)

The target carries a square pillar in the middle of its hull, 0.3 to 0.5 m a side and higher than the
scan plane. 421 episodes (all of test set v4 with a constant-speed target), measured hull. The hull is
drawn 5 cm and up to 10 deg off, only in scans where the pillar spans four beams. Each cell is success /
target collisions; `*` marks p < 0.05 against the hull drawn in every scan (0.891 / 0.038).

| Side | Always found | Found as in July | As in July, hull kept 2 s | No hull drawn |
| --- | --- | --- | --- | --- |
| 0.3 m | 0.888 / 0.055 | 0.800* / 0.152* | 0.843* / 0.102* | 0.850* / 0.086* |
| 0.4 m | 0.891 / 0.052 | not run | not run | 0.846* / 0.074* |
| 0.5 m | 0.891 / 0.050 | 0.798* / 0.147* | 0.841* / 0.097* | 0.872 / 0.045 |

"Found as in July" draws each scan at random with the shares of the table below. The kept hull follows
the target's true pose with the same errors; a hull predicted from the track would be less exact.

## Hull and squares drawn by the field bridge (`passing_side.py`, `passing_side.csv`, `video/`)

The bridge's own drawing (`--target-hull`) in the closed-loop rehearsal, 2026-12-29: 0.4 m pillars, both
ships from rest, ten repeats a case, safety layer off. "Found as in July" drops each pillar from a scan at
the shares of the table below. Side: where the target passes at the closest approach.

| Case | Pillar always in the scan: goal, target to port, median closest centres | Found as in July: the same |
| --- | --- | --- |
| easy_1, head-on | 10/10, 10/10, 2.84 m | 4/10, **0/10**, 1.39 m |
| easy_2, crossing from starboard | 10/10, 10/10, 2.61 m | 7/10, 4/10, 2.38 m |
| easy_3, crossing from port | 10/10, 0/10, 2.29 m | 10/10, 0/10, 3.34 m |
| easy_4, overtaking | 10/10, 0/10, 2.83 m | 10/10, 0/10, 2.83 m |
| easy_5, being overtaken | 9/10, 9/10, 2.36 m | 8/10, 10/10, 1.89 m |
| hard_1, head-on | 10/10, 10/10, 3.07 m | 7/10, **2/10**, 1.67 m |

With July's losses the head-on runs mostly pass starboard to starboard, against Rule 14, also where they
reach the goal. The hull is then first drawn at a median range of 6.2 m (`easy_1`) and 3.9 m (`hard_1`),
against 12.7 and 12.9 m. `video/` shows one `hard_1` run of each kind. The ten medium and hard cases are
in `field_deployment/DYNAMIC/README_P3_BRIDGE.md`.

## Returns from the black obstacles in the July logs

The static obstacles of July 2026 were tall black square pillars, called panels below. `july_panel_returns.py` finds them in the 15 logs
of 2 and 3 July from the logged poses (positions approximate) and counts the beams within 1.5 m of
each; four beams make a cluster.

| Range (m) | 2-4 | 4-6 | 6-8 | 8-10 | 10-13 |
| --- | --- | --- | --- | --- | --- |
| Scans with 4 or more beams | 0.94 | 0.64 | 0.21 | 0.09 | 0.03 |
| Beams towards the panel's middle with no return | 0.26 | 0.64 | 0.89 | 0.92 | 0.94 |

Beyond the panels the end wall can be out of the LiDAR's range, so a beam that misses a panel can also
come back empty; the first row does not depend on this. The logs hold no white
panel, so they do not show that the colour is the cause; the LiDAR's tilt and position error are
other candidates. In a separate test (2026-12-28) black and white performed almost the same at close range.

## Returns from the target in November (`november_target_returns.py`, `.txt`)

Run D0-6 of 26 November 2026 is the only recorded run with the target in the water. It carried a white
cylinder, about 0.25 m wide in the scan, and was followed at 1 to 9 m for 260 s (10 scans/s).

| Range (m) | 1-2 | 2-4 | 4-6 | 6-8 | 8-10 |
| --- | --- | --- | --- | --- | --- |
| Scans | 296 | 945 | 726 | 525 | 98 |
| Two or more beams | 1.00 | 1.00 | 1.00 | 0.79 | 1.00 |
| Four or more beams (a cluster) | 1.00 | 0.99 | 0.94 | 0.38 | 0.57 |
| July's pillars, four or more | - | 0.94 | 0.64 | 0.21 | 0.09 |

Some scans hold the deck as well, which adds beams (most of the clusters at 8-10 m). Two effects lower
the counts beyond 6 m:

- **Width.** A 0.25 m object spans only about four beams at 7 m. A 0.40 m object spans six to seven.
- **Two real losses of about 5 s each**, at 6.5 to 8 m. In them 92 % of the beams towards the target
  returned from the wall behind it, so they passed over the cylinder. Both have the target on the same
  side of the bow (39 to 85 deg off it); the scans that show the deck have it on the other side and
  astern. This fits a tilted scan plane. The IMU reads a mean of 4 deg about one axis, which is 0.6 m
  at 8 m; its mounting offset is not known.

July is different: towards the pillars, and 1.5 to 2.5 m beside them, the beams came back empty (0.89 and
0.85 at 6-8 m). The cause is not settled; the logs do not separate tilt, surface and distance to the wall.
One run cannot give a detection range beyond 9 m.

## Dropouts: a longer hold against more scans (`dropout_study.py`, `dropout_study.csv`)

**Superseded for the ten-scan rows (2026-12-30).** The rows with any of five scans below assume that every scan has its own chance. With ten scans a second simulated one by one the gain is not there: 661 of 800 runs reach the goal with two scans a second and 663 with ten (`field_deployment/DYNAMIC/README_P3_BRIDGE.md`, section on all ten scans). The rows on the longer hold stand.

The 15 field cases in the closed-loop rehearsal, ten repeats each, 0.4 m pillars, hull and squares drawn,
safety layer off. Head-on: `easy_1` and `hard_1`, passing with the target to port as Rule 14 asks.

| Chance of finding a pillar | Hold | Easy, of 50 | Medium and hard, of 100 | Hits the target, of 150 | Head-on, target to port, of 20 |
| --- | --- | --- | --- | --- | --- |
| as in July, 2 scans/s | 2 s | 39 | 77 | 28 | 2 |
| as in July, 2 scans/s | 6 s | 39 | 78 | 28 | 2 |
| as in July, any of 5 scans | 2 s | 47 | 86 | 11 | 9 |
| as in November, 2 scans/s | 2 s | 48 | 85 | 8 | 16 |
| as in November, any of 5 scans | 2 s | 49 | 96 | 1 | 20 |

- A longer hold changes nothing: the losses cost most before the target is first found (median 5.9 m in
  `easy_1` with July's shares, 9.9 m with five scans), and there is no track to hold then.
- The five scans are drawn as independent, which is an upper bound. In D0-6 at 6-8 m one scan gave four beams in
  0.38 of the decisions and any of five in 0.69, not 0.91.
- November's shares are those of the 0.25 m cylinder, with 0.38 assumed beyond 9 m, and leave out that its two
  long losses came in one piece.
