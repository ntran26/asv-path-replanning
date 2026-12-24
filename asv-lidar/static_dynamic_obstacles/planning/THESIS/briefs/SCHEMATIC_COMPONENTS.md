# Components for the six thesis schematics (24 December 2026)

Figures 1.1, 3.4, 4.1, 5.1, 5.5 and 6.1 of the thesis, to be assembled in draw.io. Section 1 gives the
common style. Section 2 describes the components that draw.io shapes cannot give, one image each, ready to
paste into an image generator. Section 3 gives the layout, labels and arrows of each figure. Section 4 is
the check before a figure goes into the master. Contents were checked against the master (AW22) and the
code on 24 December 2026.

## 1. Common style

- **File:** `results/paper_figures_draft/Paper3_schematics.drawio`, one new page per figure, named "Thesis 1.1"
  and so on. The Paper 3 pages stay as they are.
- **Page width:** 454 pt, the text width of the thesis (160 mm). The heights are given per figure. Every
  size in section 3 is in points at this width, so nothing is scaled in Word.
- **Type:** Arial; labels 8 pt, secondary labels 7 pt, column headings 8.5 pt bold. Nothing below 7 pt.
  Symbols in italics with real subscripts (Format, Text, Formatted text), as in the master.
- **Lines:** 0.8 pt for boxes, 1 pt for arrows, small filled arrowheads. Dashed means optional or not acting.
- **Colours,** those of the perception pipeline page:

| Use | Fill | Line |
|---|---|---|
| Sensing, vessel side | #DAE8FC | #6C8EBF |
| Perception, shore side | #D5E8D4 | #82B366 |
| Policy | #FFF2CC | #D6B656 |
| Safety, stop | #F8CECC | #B85450 |
| Neutral box | #F6F8FA | #57606A |
| Water | #F7FBFF | #6E7781 |
| Land, wall | #ECEFF2 | #24292F |

- **Words:** British spelling; "own vessel", "target vessel", "panel", "leg". No code names, no episode names,
  no parameter values. The one exception is Figure 3.4, where the layer sizes are the content.

## 2. Components to generate

Add this sentence to every prompt: *"Flat technical line art for an engineering thesis, thin dark grey
outlines (#24292F), at most two pale flat fills, no shading, no gradient, no shadow, no text, no
background (transparent), centred, square canvas, SVG or PNG at 2000 px."*

| No. | Component | Description to paste | Used in |
|---|---|---|---|
| C1 | Own vessel, plan view | "A small survey vessel seen exactly from above, bow pointing up. Slender single hull with a pointed bow and a square stern, length about four times the beam, one centreline, a small circle at the bow for a sensor, a short rudder at the stern. Pale blue fill." | 1.1, 4.1, 6.1 |
| C2 | Target vessel, plan view | "A small vessel seen exactly from above, bow pointing up, the same slender hull as a survey vessel, length about four times the beam, pointed bow and square stern, no equipment on deck. Pale red fill." | 1.1 |
| C3 | Coastal survey area | "A bay seen from above as a simple map: land along the top and the right edge with an irregular shoreline, open water elsewhere, and one straight channel that leaves the bay to the right between two banks. Land pale grey, water nearly white. No symbols, no contours, no compass." | 1.1 |
| C4 | 2D LiDAR | "A compact cylindrical laser scanner seen from the front, a dark band around its middle, on a short flat base." | 5.5, 6.1 |
| C5 | Onboard computer | "A small rugged single-board computer in an open case, seen from the front at a slight angle, two connectors on one side." | 6.1 |
| C6 | Shore laptop | "An open laptop seen from the front, blank screen, plain keyboard." | 6.1 |
| C7 | Radio-control transmitter | "A handheld radio-control transmitter with two sticks and one short aerial, seen from the front." | 6.1 |

- C2 has the same hull as C1, because the target in simulation has the own vessel's dimensions. The physical
  target platform is a different craft and does not belong in these figures.
- Panels, legs, boxes, arcs, dimension lines, neurons and the Wi-Fi arcs are draw.io shapes; none needs generating.
- If the hull on the "Workspace geometries" page of the existing file is preferred, C1 and C2 are not needed. That
  hull is already to scale.

## 3. The figures

### Figure 1.1: the two-level architecture (454 × 230 pt)

**Left half, "Global level: coverage planner"** (0 to 215 pt)
- C3 as the background, 205 × 190 pt.
- In the bay, six parallel vertical legs, 22 pt apart, thin solid lines, joined at alternate ends by light grey
  dashed half circles.
- One further leg along the channel at the right: the channel reach.
- One leg in the bay drawn thick, with a small dot at its start and a star at its end. A dashed rectangle
  around this leg.
- Labels: "survey area", "legs", "turns", "channel reach".

**Hand-over:** one arrow from the dashed rectangle to the right half, labelled "one leg and the map of
navigable water".

**Right half, "Local level: learned policy"** (240 to 454 pt)
- Top, 120 pt high: the same leg enlarged and drawn horizontally, start at the left. C1 on the leg near the start, two
  panels (8 pt grey squares) on or near the leg, C2 ahead with a short arrow for its course, and the dashed map
  boundary on both sides. Labels: "leg", "panel", "target vessel", "own vessel", "map boundary".
- Bottom: one policy box (90 × 34 pt) labelled "policy".
  - Four arrows in, from the left: "LiDAR scan", "own-vessel motion", "path", "map boundary".
  - Two arrows out, to the right: "rudder", "propulsion".
- One thin line from the outputs back to the own vessel.

**Leave out:** scale bar, ranges, sensor rays, the domain, the number of legs in the caption. The half circles carry no arrow, because the turns
are not part of the policy.

### Figure 3.4: the network shared by the four learners (454 × 210 pt)

Left to right, layers as upright rectangles 14 pt wide whose height grows with the number of units; the number above each,
the name below.

1. **Input, upper group:** a stack of five labelled cells with a total of 42: "range sectors 27", "boundary rays 7",
   "own-vessel motion 3", "path 3", "previous action 2".
2. **Input, lower group:** two cells with a total of 28: "target 16", "encounter 12".
3. **Scene encoder:** 128, 128, fed by the upper group.
4. **Target encoder:** 64, 64, 32, fed by the lower group. A small circle with × stands before its first layer and another after
   its last; one line from the "target" cell to both circles, labelled "presence bit".
5. **Concatenation:** one rectangle, 160.
6. **Two branches:**
   - upper: "actor", 256, 256, then the output "action: rudder, propulsion";
   - lower: "critic", 256, 256, then the output "value".
7. **LSTM:** one dashed box, 256, on each branch between the concatenation and the head, labelled "LSTM, recurrent PPO only".
   A small loop arrow on each.

**Colours:** scene path green, target path red, heads yellow, LSTM boxes white with a dashed line.

**Two points the drawing must not get wrong**
- The critic of SAC and TQC also takes the action. Either add one dashed arrow "action (SAC, TQC)" into the critic head,
  or leave the critic's input unlabelled. The caption need not mention it.
- PPO and recurrent PPO share the encoders between actor and critic; SAC and TQC give each its own copy. The title says that the
  architecture is shared, so the word "shared" does not go on the encoders themselves.

### Figure 4.1: the path-relative frame (320 × 300 pt, centred)

Coordinates in points; the origin is the closest point, x to the right, y up. All values follow from one geometry, so
the angles add up.

- **Leg:** a solid line along x = 0 from y = −60 (dot, "start") to y = 230 (star, "goal").
- **Closest point:** a small filled circle at (0, 0). From it a short arrow up along the leg, labelled ψ_p, "path tangent".
- **Own vessel:** C1 centred at (130, 0), 50 pt long, turned 8° to the left of the leg's direction.
- **Cross-track error:** a dimension line from (0, 0) to (130, 0), labelled e_y, with "positive to starboard" in 7 pt below it.
- **Boundary:** a dashed line along x = 190, labelled "map boundary".
- **Distance to the boundary:** a dimension line at y = −35 from x = 0 to x = 190, labelled h_side. It starts at the path, not at the vessel.
- **Reference direction:** a thin dashed line up from the vessel, parallel to the leg.
- **Course over ground:** an arrow from the vessel, 13° to the left of the dashed line, 90 pt long, labelled "course over ground".
- **Look-ahead point:** a small open circle at (0, 200), labelled "look-ahead point". Dimension line on the left of the
  leg from (0, 0) to (0, 200), labelled D_LA.
- **Bearing to it:** a thin line from the vessel to (0, 200). It lies 33° to the left of the dashed line.
- **Two arcs at the vessel:** χ from the dashed line to the course (13°), radius 45 pt; χ_LA from the course to the bearing (20°),
  radius 65 pt.

**Leave out:** the heading angle, numbers of degrees, panels, the opposite boundary.

### Figure 5.1: the engagement state machine (454 × 200 pt)

- **Three rounded boxes in a row,** 96 × 44 pt: "Idle", "Engaged", "Clearing", 70 pt apart. Idle neutral, Engaged red,
  Clearing yellow.
- **Second line inside each box** (7 pt): Idle "class reported, nothing held"; Engaged "obligation active"; Clearing
  "values still held".
- **Entry:** a short arrow into Idle.
- **Four transitions:**

| From, to | Position | Label |
|---|---|---|
| Idle to Engaged | straight | C ≠ ⌀, 0 < TCPA ≤ T_eng and DCPA < κ_eng d_req |
| Engaged to Clearing | upper arc | TCPA < 0 or DCPA > κ_rel d_req |
| Clearing to Engaged | lower arc | condition no longer holds; same held values |
| Clearing to Idle | long arc below all three | TCPA < 0 and range > d_req for N_clr steps; values released |

- **Held values:** a dashed bracket over Engaged and Clearing, labelled "held: class, crossing side, σ, ψ_e, u_e, t_e".
- **Bottom right, one arrow** out of the bracket to two small neutral boxes: "encounter features" and "COLREGs reward terms".

**Notes**
- Use the symbols, not 25 s, 1.5, 2.5 and 6; Eq. (5.5) and Table 5.1 give the values. The placeholder in the master shows 2.5 and 6.
- `results/paper_figures_draft/fig2_engagement_state_machine.svg` has the same transitions and may serve as a base. Its
  legend repeats the numbers and says "own ship" and "latched"; the thesis says "own vessel" and "held".

### Figure 5.5: the safety layer between the policy and the actuators (454 × 230 pt)

**Main row, left to right**
1. "Policy" (yellow, 60 × 36 pt).
2. Arrow labelled a_π.
3. A large box "Runtime safety layer" (red outline, white fill, 210 × 165 pt).
4. Arrow "issued command".
5. "Command limits, brake to zero" (neutral, 74 × 36 pt).
6. Arrow to "Rudder and propeller" (neutral, 60 × 36 pt).

**Inside the layer, from top to bottom**
- "Snapshot" with four small boxes in two rows: "motion observer", "static memory, cleared by free space", "target hypotheses",
  "hull completion".
- "Hazard in reach?" as a small diamond. The "no" exit goes to the output, labelled "command unchanged".
- "Predictive filter" with a smaller box "stored plan" beside it and a double arrow between them. Its output is labelled
  "keep or replace".
- "Permanent emergency stop" (red fill). It is entered from the filter only, labelled "no checked plan". Its output is labelled "full
  astern, for the rest of the run".

**Input from below** into the snapshot, one arrow each: "LiDAR returns" (C4), "estimated pose and motion", "map boundary",
"target tracks".

**Feedback:** one line from "Command limits" back under the figure, with two ends: to the policy, "previous action in the next
observation"; to the motion observer, "issued command".

**Leave out:** the reach distances, the horizon, the numbers of candidates, the internal version name, and shadow mode, which belongs to Section 6.1.

### Figure 6.1: the data path between the vessel and the bridge (454 × 260 pt)

Page 3 of the draw.io file ("Section 5.1 - Vessel-shore link") already holds this figure for Paper 3. Copy the page and change
it as follows instead of starting anew.

**Left column, "Bluefin"** (0 to 160 pt, blue)
- "LiDAR" (C4) and "IMU" at the top.
- A box "Vessel-control computer, ROS 2" (C5) holding "LiDAR driver", "SLAM", "EKF" and "control node".
- Below it: "low-level controller", then "rudder servo" and "propeller". The line from the control node to the controller is labelled "serial".
- "RC receiver" beside the low-level controller, fed by C7 "operator's radio-control override".

**Gap, 160 to 215 pt**
- Upper arrow to the right: "ROS 2 topics over Wi-Fi", second line "scan, pose, IMU".
- Lower arrow to the left: "command", second line "rudder, propulsion".

**Right column, "Shore laptop"** (215 to 454 pt, green)
- "Relay" (upright box, 45 pt wide) at the left edge; both arrows end or begin there.
- "Bridge" box with four stages from top to bottom: "observation adapter", "observation", "deployed policy" (yellow), "command mapping".
- Beside the bridge, dashed: "runtime safety layer, shadow mode". A dashed arrow into it from the adapter, and one from it to the logs only. No arrow
  from it to the command.
- Bottom strip: "logs", with thin arrows from the relay, the bridge and the shadow mode.

**Changes against page 3 of the file**
- Width 454 instead of 511 pt, and labels of 7 to 8 pt; the present 6.2 to 6.8 pt would print too small.
- "2 Hz" and "70 values" out; the text gives them.
- "Perception (Fig. 2)" becomes "observation adapter".
- The note "stop sends zero commands" goes out: the operator's stop on the bridge commands full astern first (Section 6.1.4).
- The low-level controller's behaviour when commands stop, and whether the override wins over the command line, are not yet confirmed.
  The figure therefore shows the override as an input and states no priority.

## 4. Check before a figure goes into the master

1. Every symbol in the drawing is in the nomenclature, and in italics.
2. Printed at 160 mm width, every label is at least 7 pt.
3. No value, file name or episode name in the drawing (layer sizes in Figure 3.4 excepted).
4. The drawing still reads in greyscale.
5. Export as PDF or as PNG at 300 dpi or more; the caption is already in the master beneath each placeholder.
