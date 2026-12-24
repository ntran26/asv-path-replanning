# Paper 3 nomenclature and abbreviations (source of the back-matter lists)

*Compiled 2026-12-13 (shorter Nomenclature for the paper chosen by the user the same day; corrected 2026-12-15 after the check of block V, applied in the draft by block W; tau row 2026-12-16, block X; reference-width symbols 2026-12-24, Z18) from the accepted text of block T with the changes of blocks U and V, at the user's request relayed by the thesis session (13 Dec 2026). Format of Paper 2 (Drones 2026, 10, 680, back matter) and of THESIS/NOMENCLATURE.md: abbreviations in two columns, alphabetical; symbols in three columns (symbol, meaning, where defined), in order of first use. Equation, table and algorithm numbers are those of the draft after block V (no equation is renumbered by U or V).*

**How the lists are kept:**
- Block V inserts both lists into the draft; this file is their source. A later block that adds, renames or removes a symbol or abbreviation updates this file and the draft together.
- Symbols follow the notation of the draft exactly; where the thesis uses the same quantity, the symbol is the thesis's (THESIS/NOMENCLATURE.md, AW4 and AW6).
- Symbols in LaTeX notation; the draft sets them in its own typefaces (italic scalars, bold vectors and matrices, calligraphic sets, upright label subscripts).

**One meaning per symbol (block V, 2026-12-13).** Changed in the draft to remove a second meaning or to match the thesis:

| Was | Now | Where | Reason |
|---|---|---|---|
| $L$ | $L_{pp}$ | Table 1; Section 2.2.2 ($a_f = 2L_{pp}$, $a_a = L_{pp}$); Table 6 | thesis AW4; no bare L |
| $\rho$ (water density) | $\rho_w$ | Eq. (6), its where-clause, Table 1 | $\rho$ is the proximity weight (Eq. 15); thesis AW4 |
| $\langle S, A, P, R, \Omega, O, \gamma\rangle$ | words only | Section 2.1.1 | $S$ is the stopping test, $A$ the turn feasibility |
| $n$ (release count) | $n_{clr}$ | Algorithm 1 | $n$ is the propeller setting |
| $\tau$ (a track) | $\xi$ | Algorithm 2 | $\tau$ is the time variable (Eqs. 15, 18) |
| $M$ (matched pairs) | $\mathcal{M}$ | Algorithm 2 | $\mathbf{M}$ is the inertia matrix |
| $F$, $F_0$ (free-space record) | $\mathcal{F}$, $\mathcal{F}_0$ | Algorithm 2 | next to $F_N$ |
| $W$ (motion window) | $\mathcal{W}$ | Algorithm 2, Table 6 | $W$ is the channel width (Section 2.2.4) |
| $\hat{\mathbf{p}}$ (Algorithm 2) | $\hat{\mathbf{p}}_{OS}$ | Algorithm 2 | same quantity as in Algorithm 1 |
| $p$ (presence bit) | $i_{pres}$ | Eq. (23) | bold $\mathbf{p}$ is the relative position, $p$ the p-value of the stated test in Sections 4.1 and 6.1 (plain text, not listed); flags are $i_{(\cdot)}$ |
| $k$ (room test evaluated) | $i_{room}$ | Eq. (24) | $k$ is the sector index (Eq. 20) |
| $r$ (recovery) | $a_2$ | Algorithm 3 | $r$ is the yaw rate |
| $k$ (continuation) | $\zeta$ | Algorithm 3 | $k$ is the sector index |
| $m$ (reverse-thrust model) | $\mu$ | Algorithm 3 | $m$ is the mass |
| $n/N$ (field counts) | words | Section 6.1 | $n$ is the propeller setting, $N$ a coefficient letter |
| $T$ (episode length) | $T_{ep}$ | Eq. (1) and its where-clause (block W) | $T(n)$ is the propeller thrust |
| $n$ (episodes per run, Table 9) | words | Table 9 and its note (block W) | $n$ is the propeller setting |
| italic $o_t$, $a_t$, $a_\pi$, $a$, $a_{t-1}$ | bold $\mathbf{o}_t$, $\mathbf{a}_t$, $\mathbf{a}_\pi$, $\mathbf{a}$, $\mathbf{a}_{t-1}$ | Sections 2.1.1, 2.3.2, Algorithm 3 (block W) | vectors are bold, as $\mathbf{a}_1$, $\mathbf{a}_2$ and the thesis's $\mathbf{a}_{t-1}$; the executed command $\mathbf{a}$ is then distinct from the semi-axis $a$ |
| $c$ (heading-crossing angle) | $C_T$ | Section 2.2.2, Table 2, Algorithm 1, Eq. (23) (Z27) | as in Waltz and Okhrin |
| $\rho_{pk}$ | $\rho_{max}$ | Eqs. (15), (32a), Algorithm 1 (Z27) | usual subscript for a maximum |
| $v_{r8}$ | $v_{act}$ | Eqs. (31), (36c) (Z27) | named by its meaning, like the other violation terms |

Kept, as in the thesis (AW6): letters reused with a different subscript, accent or typeface ($r$ and $r_t$, $v$ and $v_{col}$, $\mathbf{C}$ and $\mathcal{C}$, $\mathbf{D}$ and $\mathcal{D}$, $T(n)$ and $T_{eng}$, $C_T$ and $\mathbf{C}$, $\mathcal{C}$, $b$ and $\mathbf{b}$, $H$ and $\mathcal{H}$, $S$ and $\mathcal{S}$, $W$ and $W_{loc}$), the indices $i$, $k$ and $t$, and $e$ as the base of the exponential in Eq. (30c).

**For the thesis to follow (if its chapters use the same quantities):** the algorithm-local renames above ($n_{clr}$, $\xi$, $\mathcal{M}$, $\mathcal{F}$, $\mathcal{W}$, $a_2$, $\zeta$, $\mu$) and the observation flags $i_{pres}$, $i_{room}$; the thesis list has none of these quantities yet. Paper 3 takes from the thesis $L_{OA}$, $L_{pp}$, $\rho_w$, $\bar{d}_k$, $\dot{\delta}_{max}$, "soft actor-critic" with a hyphen, and RPM as the motor-controller setting.

# Nomenclature

The following symbols are used in more than one place in this manuscript and are listed in the order in which they are introduced; a symbol used only within one equation group, algorithm, or table, apart from its value in Table 6, is defined there. Where a letter is reused with a different subscript, accent, or typeface, each meaning is listed.

| Symbol | Meaning | Where defined |
|---|---|---|
| $t$, $\Delta t$ | Decision step; decision interval, 0.5 s | Section 2.1.1 |
| $\gamma$ | Discount factor per decision | Section 2.1.1 |
| $\mathbf{o}_t$, $\mathbf{a}_t = [a_\delta, a_n]$ | Observation and action at step t; rudder and propulsion commands, each in [−1, 1] | Section 2.1.1 |
| $r_t$, $T_{ep}$ | Reward at step t; episode length in decision steps, at most 180 | Eq. (1) |
| $e_y$ | Cross-track error, positive to starboard; $\hat{e}_y$ its estimate | Section 2.1.1, Eq. (22) |
| $\delta_c$, $n_c$ | Commanded rudder angle; commanded propeller setting in RPM, the setting of the vessel's motor controller | Eq. (2) |
| $U_{ref}$ | Reference speed, 0.558 m/s at the cruise setting of 6 RPM | Section 2.1.1 |
| $x$, $y$, $\psi$ | Position in the basin-fixed frame, x to the east and y to the north; heading, measured from the y axis toward the x axis | Eq. (3) |
| $\boldsymbol{\nu} = [u, v, r]^\top$ | Body-fixed velocity: surge, sway (positive to starboard), and yaw rate; r is distinct from the reward $r_t$ and its terms, v from the violation terms of Eqs. (31)–(36) | Eqs. (3)–(4) |
| $n$ | Propeller setting in RPM, equal to the command $n_c$ | Eqs. (5a), (8) |
| $L_{OA}$, $L_{pp}$, $B$ | Length overall; length between perpendiculars; breadth | Table 1 |
| $\alpha$, $C_T$ | Relative bearing of the target, 0° ahead and 90° to starboard; heading-crossing angle, 180° for reciprocal courses | Section 2.2.2 |
| $(\cdot)_{OS}$, $(\cdot)_{TS}$ | Quantity of the own ship; of the target | Section 2.2.2 |
| $\psi_p$ | Direction of the path tangent at the own ship | Section 2.2.2 |
| $U_{OS}$, $U_{TS}$ | Speeds of the own ship and the target | Table 2 |
| $\sigma$ | Required turn sense: +1 starboard, −1 port, 0 none | Table 2 |
| $\mathbf{p}_{OS}$, $\mathbf{p}_{TS}$, $\mathbf{v}_{OS}$, $\mathbf{v}_{TS}$ | Positions and velocities of the own ship and the target | Eq. (9) |
| $\mathbf{p}$, $\mathbf{v}$ | Position and velocity of the target relative to the own ship | Eq. (9) |
| $a_f$, $a_a$, $b$ | Semi-axes of the ship domain ahead ($2L_{pp}$), astern ($L_{pp}$), and abeam | Eq. (10) |
| $R_{dom}(\alpha)$ | Radius of the ship domain at relative bearing α | Eq. (10) |
| $d_{dom}$, $\mathrm{DCPA}_{dom}$ | Distance to the target's domain; DCPA measured to the domain | Eq. (11) |
| $d_{req}$ | Required passing distance, 2b | Eq. (11) |
| $\mathcal{C}$ | Encounter class; $\mathcal{C} = \varnothing$ is the class none | Eq. (13) |
| $T_{eng}$, $\kappa_{eng}$ | Engagement horizon; engagement factor | Eq. (13) |
| $\hat{\psi}$, $\hat{u}$, $\hat{v}$, $\hat{r}$ | Estimated heading, surge, sway, and yaw rate | Section 2.2.3, Eq. (21) |
| $\psi_e$, $u_e$, $t_e$ | Heading, surge, and time held at engagement | Section 2.2.3 |
| $\kappa_{rel}$, $N_{clr}$ | Clearing factor; steps to release | Section 2.2.3 |
| $\Delta y_{req}$ | Lateral offset still required | Eq. (14) |
| $\rho$, $\rho_{max}$ | Proximity weight of the engaged encounter; its peak since engagement | Eq. (15) |
| $\tau$ | Time: a step since engagement in Eq. (15); time ahead along the braking maneuver in Eq. (18a) | Eqs. (15), (18) |
| $R_{side}$, $c_{wall}$ | Room on one side of the own ship; wall clearance | Eq. (16) |
| $s$, $s_0$ | Along-path position; its value at the own ship | Eq. (16) |
| $A$, $A_{side}$, $A_{stbd}$, $A_{port}$ | Feasibility of the required turn; by side | Eq. (17) |
| $D_{stop}$ | Least distance between the target and the braking own ship | Eq. (18a) |
| $S$, $S_{stop}$, $S_{coast}$ | Stopping test; with the full-astern stop; coasting at zero RPM | Eq. (18b) |
| $d_{clr}$ | Clearance required by the stopping test | Eq. (18b) |
| $d_{wall}$, $W$ | Least distance of a vessel's track from the wall, $B/2 + c_{wall}$; channel width below which a maneuver stops fitting | Section 2.2.4 |
| $T_{ext}$ | In-extremis horizon | Section 2.2.4 |
| $\hat{\mathbf{p}}_{OS}$, $\hat{\mathbf{v}}_{OS}$ | Estimated own-ship position and velocity | Algorithm 1 |
| $\Delta\theta$, $R_{max}$ | Angular beam spacing; maximum range | Section 2.3.1, Eq. (20) |
| $\mathbf{c}$, $\mathbf{b}$ | Range-sensor and boundary features | Eq. (19) |
| $\mathbf{x}_{OS}$, $\mathbf{x}_{path}$, $\mathbf{x}_{TS}$, $\mathbf{x}_{enc}$ | Own-ship motion, path, target, and encounter features | Eq. (19) |
| $U_s$ | Speed scale of the observation, $2U_{ref}$ | Eq. (21) |
| $\tilde{\chi}$, $\tilde{\chi}_{LA}$ | Course error; look-ahead course error | Eq. (22) |
| $w_{pf}, \dots, w_{col}$ | Weights of the reward terms | Eq. (25), Table 6 |
| $r_{pf}$, $r_{prog}$, $r_{time}$, $r_{smooth}$ | Reward terms: path following, progress, time penalty, smoothness | Eq. (25) |
| $r_{obs}$, $r_{bnd}$, $r_{dom}$, $r_{col}$, $r_{term}$ | Reward terms: static obstacles, boundary, ship domain, COLREGs group; terminal reward | Eq. (25) |
| $\kappa_{ex}$ | Time-penalty switch: 0 under exception R-5, otherwise 1 | Eq. (25) |
| $U_{eff}$ | Speed reference of the path-following term | Eq. (26c) |
| $v_{col}$ | COLREGs violation, $r_{col} = -v_{col}$ | Eq. (31) |
| $v_{port}$, $v_{bow}$, $v_{side}$, $v_{hold}$, $v_{act}$ | Violation terms: wrong-way turn or heading, bow crossing, wrong side, hold course and speed, late or insufficient give-way action | Eqs. (31)–(36) |
| $r_p$ | Yaw rate needed to track the path | Eq. (32) |
| $a_{req}$ | Action still required | Eq. (36a) |

# Abbreviations

The following abbreviations are used in this manuscript:

| | |
|---|---|
| AIS | Automatic identification system |
| ASV | Autonomous surface vessel |
| COLREGs | International Regulations for Preventing Collisions at Sea |
| CPA | Closest point of approach |
| CRI | Collision-risk index |
| DCPA | Distance at the closest point of approach |
| DRL | Deep reinforcement learning |
| DWA | Dynamic window approach |
| IHO | International Hydrographic Organization |
| IMO | International Maritime Organization |
| LiDAR | Light detection and ranging |
| LOS | Line of sight |
| LOS-DWA | Line-of-sight guidance with dynamic-window avoidance |
| LSTM | Long short-term memory |
| MPC | Model predictive control |
| PID | Proportional–integral–derivative |
| POMDP | Partially observable Markov decision process |
| PPO | Proximal policy optimization |
| RK4 | Fourth-order Runge–Kutta method |
| RMS | Root mean square |
| RPM | Revolutions per minute; for the propulsion of the vessel, the setting of its motor controller, not a measured shaft speed |
| SAC | Soft actor-critic |
| TCPA | Time to the closest point of approach |
| TQC | Truncated quantile critics |
| VO | Velocity obstacle |

IMU appears only inside a [PENDING] marker in Section 5.1; it joins the list when that marker is resolved.

# Full symbol list (source for checks; not inserted)

Every symbol of the draft after block V, including those used only within one equation group, algorithm, or table (user decision 2026-12-13: the paper carries the shorter list above). Kept to check renames and as the match list for the thesis.

The following symbols are used in this manuscript, in the order in which they are introduced. Where a letter is reused with a different subscript, accent, or typeface, each meaning is listed, so that the intended quantity is unambiguous at each point of use.

| Symbol | Meaning | Where defined |
|---|---|---|
| $t$, $\Delta t$ | Decision step; decision interval, 0.5 s | Section 2.1.1 |
| $\gamma$ | Discount factor per decision | Section 2.1.1 |
| $\pi$, $J_\pi$ | Policy; expected discounted return | Eq. (1) |
| $\mathbf{o}_t$, $\mathbf{a}_t = [a_\delta, a_n]$ | Observation and action at step t; rudder and propulsion commands, each in [−1, 1] | Section 2.1.1 |
| $r_t$, $T_{ep}$ | Reward at step t; episode length in decision steps, at most 180 | Eq. (1) |
| $e_y$ | Cross-track error, positive to starboard; $\hat{e}_y$ its estimate | Section 2.1.1, Eq. (22) |
| $\delta_c$, $n_c$ | Commanded rudder angle; commanded propeller setting in RPM, the setting of the vessel's motor controller | Eq. (2) |
| $U_{ref}$ | Reference speed, 0.558 m/s at the cruise setting of 6 RPM | Section 2.1.1 |
| $x$, $y$, $\psi$ | Position in the basin-fixed frame, x to the east and y to the north; heading, measured from the y axis toward the x axis | Eq. (3) |
| $\boldsymbol{\nu} = [u, v, r]^\top$ | Body-fixed velocity: surge, sway (positive to starboard), and yaw rate; r is distinct from the reward $r_t$ and its terms, v from the violation terms of Eqs. (31)–(36) | Eqs. (3)–(4) |
| $\mathbf{M}$, $\mathbf{C}(\boldsymbol{\nu})$, $\mathbf{D}(\boldsymbol{\nu})$ | Inertia matrix; Coriolis and centripetal terms; hydrodynamic damping | Eq. (4) |
| $\boldsymbol{\tau}_R$, $\boldsymbol{\tau}_P$ | Rudder and propeller forces | Eq. (4) |
| $m_{11}$, $m_{22}$, $m_{33}$ | Surge, sway, and yaw inertia, including added mass | Eq. (5), Table 1 |
| $n$ | Propeller setting in RPM, equal to the command $n_c$ | Eqs. (5a), (8) |
| $T(n)$, $T_{12}$ | Propeller thrust at setting n; its value at 12 RPM | Eqs. (5a), (8) |
| $X_{uu}$, $X_{vv}$, $X_{rr}$, $X_\delta$ | Surge resistance: hull, sway-induced, yaw-induced; rudder drag | Eq. (5a), Table 1 |
| $L_{OA}$ | Length overall | Eq. (5a), Table 1 |
| $F_N$, $\delta$ | Rudder normal force; rudder angle, positive to port | Eqs. (5)–(6) |
| $Y_v$, $Y_{vv}$ | Linear and quadratic sway damping | Eq. (5b), Table 1 |
| $a_H$, $k_R$ | Rudder–hull interaction factor; rudder force factor | Eq. (5b), Table 1 |
| $N_r$, $N_{rr}$, $N_{uv}$ | Linear and quadratic yaw damping; sway–surge yaw coefficient | Eq. (5c), Table 1 |
| $x_R$, $x_H$ | Longitudinal positions of the rudder and of the hull's interaction force | Eq. (5c), Table 1 |
| $\rho_w$, $A_R$, $f_\alpha$ | Water density; rudder area; rudder lift-gradient coefficient | Eq. (6) |
| $u_R$, $\alpha_R$ | Inflow speed and angle of attack at the rudder | Eq. (7) |
| $w_R$, $l_R$, $k_{race}$ | Wake fraction at the rudder; effective longitudinal rudder position in the inflow angle; propeller-race inflow | Eq. (7) |
| $\tau_d$, $\tau_\delta$, $\dot{\delta}_{max}$ | Rudder transport delay, servo lag, and rate limit | Section 2.1.2, Table 1 |
| $m$, $I_z$ | Mass; yaw moment of inertia | Table 1 |
| $L_{pp}$, $B$ | Length between perpendiculars; breadth | Table 1 |
| $\delta_{max}$ | Rudder angle limit | Table 1 |
| $T_0$ | Time to the closest point of approach drawn for an encounter | Section 2.1.4 |
| $\alpha$, $C_T$ | Relative bearing of the target, 0° ahead and 90° to starboard; heading-crossing angle, 180° for reciprocal courses | Section 2.2.2 |
| $(\cdot)_{OS}$, $(\cdot)_{TS}$ | Quantity of the own ship; of the target | Section 2.2.2 |
| $\psi_p$ | Direction of the path tangent at the own ship | Section 2.2.2 |
| $U_{OS}$, $U_{TS}$ | Speeds of the own ship and the target | Table 2 |
| $\sigma$ | Required turn sense: +1 starboard, −1 port, 0 none | Table 2 |
| $\mathbf{p}_{OS}$, $\mathbf{p}_{TS}$, $\mathbf{v}_{OS}$, $\mathbf{v}_{TS}$ | Positions and velocities of the own ship and the target | Eq. (9) |
| $\mathbf{p}$, $\mathbf{v}$ | Position and velocity of the target relative to the own ship | Eq. (9) |
| $a_f$, $a_a$, $b$, $a$ | Semi-axes of the ship domain ahead ($2L_{pp}$), astern ($L_{pp}$), and abeam; the fore or aft semi-axis by bearing | Eq. (10) |
| $R_{dom}(\alpha)$ | Radius of the ship domain at relative bearing α | Eq. (10) |
| $d_{dom}$, $\mathrm{DCPA}_{dom}$ | Distance to the target's domain; DCPA measured to the domain | Eq. (11) |
| $d_{req}$ | Required passing distance, 2b | Eq. (11) |
| $CR_{CPA}$, $CR_{ED}$ | Collision-risk terms from the closest point of approach and from the distance to the domain | Eq. (12b) |
| $T_s$, $f_{bow}$, $\varphi$ | Time scale of $CR_{CPA}$; bow factor; bearing of the own ship from the target's heading | Eq. (12b) |
| $\mathcal{C}$ | Encounter class; $\mathcal{C} = \varnothing$ is the class none | Eq. (13) |
| $T_{eng}$, $\kappa_{eng}$ | Engagement horizon; engagement factor | Eq. (13) |
| $\hat{\psi}$, $\hat{u}$ | Estimated heading and surge | Section 2.2.3 |
| $\psi_e$, $u_e$, $t_e$ | Heading, surge, and time held at engagement | Section 2.2.3 |
| $\kappa_{rel}$, $N_{clr}$ | Clearing factor; steps to release | Section 2.2.3 |
| $\Delta y_{req}$ | Lateral offset still required | Eq. (14) |
| $\rho$, $\rho_{max}$ | Proximity weight of the engaged encounter; its peak since engagement | Eq. (15) |
| $\tau$ | Time: a step since engagement in Eq. (15); time ahead along the braking maneuver in Eq. (18a) | Eqs. (15), (18) |
| $R_{side}$, $d_{side}(s)$, $c_{wall}$ | Room on one side; beam-on map distance to the boundary on that side; wall clearance | Eq. (16) |
| $s$, $s_0$, $\mathcal{P}$ | Along-path position; its value at the own ship; passage over which the room is assessed | Eq. (16) |
| $A$, $A_{side}$, $A_{stbd}$, $A_{port}$ | Feasibility of the required turn; by side | Eq. (17) |
| $D_{stop}$, $\mathbf{p}_b(\tau)$ | Least distance between the target and the braking own ship; position of the braking own ship | Eq. (18a) |
| $S$, $S_{stop}$, $S_{coast}$ | Stopping test; with the full-astern stop; coasting at zero RPM | Eq. (18b) |
| $d_{clr}$, $d_{safe}$ | Clearance required by the stopping test; safety margin | Eq. (18b) |
| $d_{wall}$, $W$ | Least distance of a vessel's track from the wall, $B/2 + c_{wall}$; channel width below which a maneuver stops fitting | Section 2.2.4 |
| $T_{ext}$ | In-extremis horizon | Section 2.2.4 |
| $\hat{\mathbf{p}}_{OS}$, $\hat{\mathbf{v}}_{OS}$ | Estimated own-ship position and velocity | Algorithm 1 |
| $\mathcal{H}$ | Held encounter state of a track | Algorithm 1 |
| $\mathcal{C}^*$, $\mathcal{C}_{held}$, $N_{per}$ | Class at this step; held class; steps before a new class replaces it | Algorithm 1 |
| $n_{clr}$ | Count of steps toward release | Algorithm 1 |
| $\Delta\theta$ | Angular beam spacing | Section 2.3.1 |
| $\mathbf{G}$, $\mathbf{R}$ | Gated and raw scan of one revolution | Algorithm 2 |
| $\mathcal{T}$, $\xi$, $\mathcal{T}_m$ | Tracks; one track; confirmed moving tracks | Algorithm 2 |
| $\mathcal{W}$ | Motion window of a track | Algorithm 2 |
| $\mathcal{D}$, $n_{min}$ | Detections (cluster centroids); minimum cluster size | Algorithm 2 |
| $R_{max}$, $\Delta_{brk}$ | Maximum range; segmentation break threshold | Algorithm 2 |
| $\mathcal{M}$, $z$, $g$ | Matched track–detection pairs; a detection; association gate | Algorithm 2 |
| $\mathcal{F}$, $\mathcal{F}_0$, $Z_0$ | Free-space record of a scan; oldest record and detection in the window | Algorithm 2 |
| $n_{mv}$, $f_{mv}$ | Motion evidence: points and fraction of the points compared | Algorithm 2 |
| $n_{on}$, $n_{off}$ | Updates with and without motion before a track is promoted or demoted | Algorithm 2 |
| $n_{hit}$, $n_{miss}$ | Hits to confirm a track; misses to delete it | Algorithm 2 |
| $\mathbf{c}$, $\mathbf{b}$ | Range-sensor and boundary features | Eq. (19) |
| $\mathbf{x}_{OS}$, $\mathbf{x}_{path}$, $\mathbf{x}_{TS}$, $\mathbf{x}_{enc}$ | Own-ship motion, path, target, and encounter features | Eq. (19) |
| $k$, $\bar{d}_k$, $c_k$ | Sector index; pooled range of sector k; its encoded value | Eq. (20) |
| $i$, $\beta_i$, $\ell_i$, $b_i$ | Boundary-ray index; bearing, length, and encoded value of ray i | Eq. (20) |
| $U_s$ | Speed scale of the observation, $2U_{ref}$ | Eq. (21) |
| $\hat{v}$, $\hat{r}$ | Estimated sway and yaw rate | Eq. (21) |
| $h_{side}$ | Distance from the path to the boundary on the vessel's side | Eq. (22) |
| $\tilde{\chi}$, $\tilde{\chi}_{LA}$ | Course error; look-ahead course error | Eq. (22) |
| $v_{rel}$, $\mathbf{e}_\mathcal{C}$, $i_{pres}$ | Relative speed; class as five binary indicators; presence bit | Eq. (23) |
| $i_{eng}$, $i_{clr}$, $i_{room}$, $i_{ext}$ | Engaged and clearing flags; room test evaluated against a boundary; in extremis | Eq. (24) |
| $\mathbf{a}_{t-1}$ | Previous executed action, after any override | Eq. (24) |
| $w_{pf}, \dots, w_{col}$ | Weights of the reward terms | Eq. (25), Table 6 |
| $r_{pf}$, $r_{prog}$, $r_{time}$, $r_{smooth}$ | Reward terms: path following, progress, time penalty, smoothness | Eq. (25) |
| $r_{obs}$, $r_{bnd}$, $r_{dom}$, $r_{col}$, $r_{term}$ | Reward terms: static obstacles, boundary, ship domain, COLREGs group; terminal reward | Eq. (25) |
| $\kappa_{ex}$ | Time-penalty switch: 0 under exception R-5, otherwise 1 | Eq. (25) |
| $\tilde{e}$, $W_{loc}$ | Width-normalized cross-track error; local width of the navigable corridor | Eq. (26a) |
| $\chi^*$, $q$ | Blended course error; path-following quality | Eqs. (26a)–(26b) |
| $g_u$, $g_{over}$, $U_{eff}$ | Speed gate; its withdrawal above $1.2U_{ref}$; speed reference of the path-following term | Eq. (26c) |
| $s_t$, $L_{path}$, $N_{ref}$, $L_{ref}$ | Along-path position at step t; path length; reference step count; reference length | Eq. (28) |
| $\eta_t$, $\Delta a_\delta$, $\Delta a_n$ | Smoothness factor; changes of the executed rudder and propulsion commands | Eq. (29) |
| $d_{bnd}$, $d_{obs}$ | Distance from the hull to the boundary; hull-to-hull clearance to the nearest static obstacle | Eqs. (30a), (30c) |
| $v_{col}$ | COLREGs violation, $r_{col} = -v_{col}$ | Eq. (31) |
| $v_{port}$, $v_{bow}$, $v_{side}$, $v_{hold}$, $v_{act}$ | Violation terms: wrong-way turn or heading, bow crossing, wrong side, hold course and speed, late or insufficient give-way action | Eqs. (31)–(36) |
| $r_p$ | Yaw rate needed to track the path | Eq. (32) |
| $m_r$, $m_\psi$ | Wrong-way yaw rate and heading change beyond their deadbands | Eq. (32b) |
| $\beta_{CPA}$, $\omega_{bow}$ | Bearing of the own ship from the target at the projected closest point of approach; bow-cone weight | Eq. (33) |
| $y_{CPA}$ | Lateral offset of the target at the projected closest point of approach, positive to starboard | Eq. (34) |
| $a_{req}$, $a_{done}$ | Action required; action taken since engagement | Eq. (36) |
| $\Delta\psi_c$, $\Delta u$, $\Delta u_{min}$ | Heading turned in the required sense and speed lost since engagement; speed credit unit | Eq. (36) |
| $w_s$ | Safe width of feasibility pooling | Table 6 |
| $\mathbf{a}_\pi$ | The policy's command, before the runtime safety layer | Algorithm 3 |
| $\mathcal{S}$, $H$, $\Pi$ | Snapshot of the safety layer's perception; actuator history; stored plan | Algorithm 3 |
| $\mathbf{a}_1$, $\mathcal{A}$ | Candidate first command; bank of first commands | Algorithm 3, Table 4 |
| $\mathbf{a}_2$, $\mathcal{R}$ | Recovery maneuver; set of recoveries | Algorithm 3, Table 4 |
| $T_1$, $T_h$ | Hold time of the first command; rollout horizon | Algorithm 3, Table 4 |
| $c_{keep}$, $c_{tol}$ | Clearance at which the policy's command is kept; tolerance of the selection | Algorithm 3, Table 4 |
| $\mathcal{A}'$, $\zeta$, $\mathcal{K}$ | First commands of the stop test; a continuation; continuations | Algorithm 3, Table 4 |
| $\mathcal{G}$ | Candidate commands of LOS-DWA (it was $\mathcal{C}$, which is the encounter class) | additional material only |
| $\mu$, $t_c$, $T_{stop}$ | Reverse-thrust model; time to contact; contact window of the stop | Algorithm 3, Table 4 |
