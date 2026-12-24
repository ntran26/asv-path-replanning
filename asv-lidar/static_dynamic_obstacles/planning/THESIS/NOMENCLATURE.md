# Nomenclature and abbreviations: source of the thesis front-matter lists

*Compiled 11 Dec 2026 from the Word master (Ch1 v1, Ch2 v12, Ch3 v12, Ch4 v11, Ch5 v7, Ch6 v4, Appendix F) and inserted in the master as AW3. Format of Paper 2 (Drones 2026, 10, 680, back matter): abbreviations in two columns, alphabetical; symbols in three columns (symbol, meaning, where defined), in order of first use, each reused symbol listed with every meaning.*

**How the lists are kept:**
- The Word master holds the live lists. This file is their source and is reinserted only while the master's lists are still tracked changes.
- A chapter drafted later (Chapter 1, Chapter 6 from Section 6.2, Chapter 7) adds its new symbols and abbreviations here and in the master, with a log entry in `corrections/WORD_MASTER_LOG.md`.
- Symbols follow the notation of the chapters exactly. A meaning is changed here only when the chapter changes.
- Insert from `build/` with `python word_tracked_insert.py ../NOMENCLATURE.md --only Nomenclature Abbreviations`. Only those two sections are inserted; this note is not.

**Symbols made distinct in the master (AW4, 2026-12-11):** the hull length is $L_{OA}$ (length overall) in Chapter 3 and $L_{pp}$ (length between perpendiculars) in the ship domain of Chapter 5, where both chapters had used L; the water density is $\rho_w$; Eq. (3.7) uses the integration sub-step $h$ and its index $j$, so that $\Delta t$ is only the decision interval and $k$ only the sector index.

**No symbol has two meanings (AW6, 2026-12-13):** the candidate and pooled ranges of feasibility pooling are $d$ and $\bar{d}_k$ in Eqs. (4.2)-(4.3) (they were $\rho$ and $\bar{\rho}_k$), so $\rho$ is only the proximity weight of Eq. (5.7), as in Paper 3; the reference path is $\mathbf{p}_\mathrm{path}(s)$ (it was $\mathbf{p}(s)$), so $\mathbf{p}$ is only the relative position of the target in Eq. (5.1). Letters reused with different subscripts, accents or typefaces (for example $r$ and $r_t$, $v$ and $v_{col}$, $\mathbf{C}$ and $\mathcal{C}$, $T(n)$ and $T_{eng}$) and the indices $i$, $k$ and $t$ are kept, as in the chapters.

**Algorithm symbols as in Paper 3 (AW7, 2026-12-13):** Algorithm 5.1 writes the held state as $\mathcal{H}$ and the release count as $n_{clr}$ (they were H, which Algorithm 5.2 uses for the actuator history, and n, the propeller setting); Algorithm 5.2 writes the recovery as $a_2$, the continuation as $\zeta$ and the reverse-thrust model as $\mu$ (they were r, the yaw rate, k, the sector index, and m, the mass). These follow `PAPER/PAPER3_NOMENCLATURE.md` (block V).

**Three symbols renamed (AW26, 2026-12-24), as in Paper 3 (Z27):** the heading-crossing angle is $C_T$ (it was $c$), as in Waltz and Okhrin; the peak proximity weight is $\rho_{max}$ (it was $\rho_\mathrm{pk}$); the give-way action term is $v_{act}$ (it was $v_\mathrm{r8}$). The code keeps its names. Capital C has three typefaces, one meaning each: italic $C_T$ (a scalar, like the other values of the observation), script $\mathcal{C}$ (the encounter class, a label) and bold $\mathbf{C}$ (the Coriolis matrix); Algorithm 5.1 follows this since AW27.

# Nomenclature

The following symbols are used in this thesis, in the order in which they are introduced. Where a symbol is reused, each meaning is listed with the place where it is defined, so that the intended quantity is unambiguous at each point of use.

<!-- table: borderless; widths 22,55,23 -->
| | | |
|---|---|---|
| $(\cdot)_{OS}$, $(\cdot)_{TS}$ | Quantity of the own vessel; of the target | Section 3.6 |
| $x$, $y$ | Position in the basin-fixed frame, x to the east and y to the north | Eq. (3.1) |
| $\psi$ | Heading, measured from the y axis towards the x axis | Eq. (3.1) |
| $\boldsymbol{\nu} = [u, v, r]^\top$ | Body-fixed velocity: surge, sway (positive to starboard) and yaw rate; r is distinct from the reward $r_t$ and its terms, v from the violation terms of Eq. (5.12) | Eqs. (3.1)–(3.2) |
| $\mathbf{M}$, $\mathbf{C}$, $\mathbf{D}$ | Inertia matrix (rigid-body and added mass), Coriolis and centripetal terms, hydrodynamic damping | Eq. (3.2) |
| $\boldsymbol{\tau}_R$, $\boldsymbol{\tau}_P$ | Rudder and propeller forces | Eq. (3.2) |
| $m$, $I_z$ | Mass and yaw moment of inertia | Table 3.1 |
| $m_{11}$, $m_{22}$, $m_{33}$ | Surge, sway and yaw inertia, including added mass | Eq. (3.3), Table 3.1 |
| $T(n)$, $T_{12}$ | Propeller thrust at setting n; its value at 12 RPM | Eq. (3.6) |
| $X_{uu}$, $X_{vv}$, $X_{rr}$, $X_\delta$ | Surge resistance coefficients: hull drag, cross-flow drag from sway and from yaw, rudder drag | Eq. (3.3a) |
| $L_{OA}$ | Length overall, 1.725 m | Eq. (3.3a), Table 3.1 |
| $Y_v$, $Y_{vv}$ | Linear and quadratic sway damping coefficients | Eq. (3.3b) |
| $N_r$, $N_{rr}$, $N_{uv}$ | Linear and quadratic yaw damping coefficients; drift-moment coefficient | Eq. (3.3c) |
| $\delta$ | Rudder angle, positive to port | Eq. (3.3) |
| $a_H$ | Hull interaction factor on the rudder force | Eq. (3.3) |
| $k_R$ | Identified rudder force factor | Eq. (3.3), Table 3.1 |
| $x_R$, $x_H$ | Longitudinal positions of the rudder and of the hull interaction force; $\lvert x_R + a_H x_H \rvert$ is the effective lever of the rudder moment | Eq. (3.3c) |
| $F_N$ | Rudder normal force | Eq. (3.4) |
| $\rho_w$ | Water density | Eq. (3.4) |
| $A_R$ | Rudder area | Eq. (3.4) |
| $f_\alpha$ | Lift-gradient coefficient of the rudder | Eq. (3.4) |
| $u_R$, $\alpha_R$ | Inflow speed and inflow angle at the rudder | Eqs. (3.4)–(3.5) |
| $w_R$ | Wake fraction at the rudder | Eq. (3.5) |
| $l_R$ | Effective longitudinal position of the rudder in the inflow angle | Eq. (3.5) |
| $k_\mathrm{race}$ | Contribution of the propeller race to the rudder inflow | Eq. (3.5) |
| $n$ | Propeller setting in RPM, the setting of the vessel's motor controller | Eqs. (3.5)–(3.6) |
| $\delta_c$, $\delta_j$ | Commanded rudder angle; rudder angle at integration sub-step j | Eq. (3.7) |
| $\tau_d$, $\tau_\delta$ | Transport delay and first-order servo lag of the rudder | Eq. (3.7) |
| $\dot{\delta}_\mathrm{max}$ | Rudder rate limit | Eq. (3.7) |
| $h$ | Integration sub-step of the simulator, 0.05 s | Eq. (3.7) |
| $\Delta t$ | Decision interval, 0.5 s | Table 3.1 |
| $\mathbf{a} = [a_\delta, a_n]$ | Continuous action: rudder and propulsion commands, each in [−1, 1] | Eq. (3.8) |
| $n_c$ | Commanded propeller setting | Eq. (3.8) |
| $U_\mathrm{ref}$ | Reference speed, 0.558 m/s at the cruise setting of 6 RPM | Section 3.2 |
| $L_{pp}$, $B$ | Length between perpendiculars, 1.57 m; beam, 0.50 m | Table 3.1 |
| $\gamma$ | Discount factor, 0.951 per decision | Table 3.1 |
| $C_T$ | Heading-crossing angle, $(\psi_{TS} - \psi) \bmod 360°$, 180° for reciprocal courses | Sections 3.6, 5.2 |
| $\mathbf{p}_{OS}$, $\mathbf{p}_{TS}$, $\mathbf{v}_{OS}$, $\mathbf{v}_{TS}$ | Positions and velocities of the own vessel and the target | Eqs. (3.9), (5.1) |
| $U_{OS}$, $U_{TS}$ | Speeds of the own vessel and the target | Eq. (3.9) |
| $T_0$, $d_0$ | Time to the closest point of approach and miss distance drawn for an encounter | Eq. (3.9), Table 3.2 |
| $\hat{\mathbf{h}}$, $\hat{\mathbf{n}}$ | Unit heading vector; unit normal to the relative velocity | Eq. (3.9) |
| $\boldsymbol{\theta}_A$, $\boldsymbol{\theta}_B$, $\boldsymbol{\theta}$ | Two of the bootstrap parameter vectors of the identification; their blend for one episode | Eq. (3.10) |
| $\lambda$ | Blend weight, uniform on [0, 1] | Eq. (3.10) |
| $P(\cdot)$ | Rate of episodes reaching the goal or colliding, in the checkpoint score | Eq. (3.11) |
| $\mathbf{p}_\mathrm{path}(s)$, $s$ | Reference path, parameterised by arc length s | Section 4.1 |
| $s_c$, $\psi_p$ | Arc length of the path point closest to the vessel; direction of the path tangent there | Section 4.1 |
| $\hat{\mathbf{p}}$, $\hat{u}$, $\hat{v}$, $\hat{r}$, $\hat{\psi}$ | Estimated position, surge, sway, yaw rate and heading | Sections 4.1, 4.4 |
| $e_y$, $\sigma_y$ | Signed cross-track error, positive to starboard; its sign | Eq. (4.1) |
| $\tilde{\chi}$, $\tilde{\chi}_{LA}$ | Course error and look-ahead course error | Section 4.1 |
| $D_{LA}$, $L_\mathrm{path}$ | Look-ahead distance; length of the leg | Section 4.1 |
| $h_\mathrm{side}$ | Distance from the path to the boundary on the vessel's side | Section 4.1 |
| $k$, $S_k$ | Sector index; the beams of sector k | Eq. (4.2) |
| $d_i$, $\Delta\theta$ | Range of beam i; angular beam spacing | Eq. (4.2) |
| $d$ | Candidate range in feasibility pooling, one of the beam ranges $d_i$ of the sector | Eq. (4.2) |
| $\bar{d}_k$ | Pooled range of sector k | Eq. (4.2) |
| $w_s$ | Safe width: the beam B with 0.15 m added on each side | Eq. (4.2) |
| $\Theta_k$ | Angular width of sector k | Section 4.2 |
| $c_k$, $R_\mathrm{max}$ | Closeness of sector k; maximum range of the encoding, 16 m | Eq. (4.3) |
| $\beta_i$, $\ell_i$, $b_i$ | Relative bearing, length and encoded value of boundary ray i | Eq. (4.4) |
| $\mathbf{x}_{OS}$, $\mathbf{x}_\mathrm{path}$ | Own-vessel motion features and path features of the observation | Eqs. (4.5)–(4.6) |
| $U_s$ | Speed scale of the observation, $2U_\mathrm{ref}$ = 1.116 m/s | Eq. (4.5) |
| $r_t$ | Reward at step t | Eq. (4.7) |
| $r_{pf}$, $r_{prog}$, $r_{time}$, $r_{smooth}$, $r_{obs}$, $r_{bnd}$ | Reward terms: path following, progress, time penalty, smoothness, obstacle clearance, boundary | Eq. (4.7), Table 4.1 |
| $r_{dom}$, $r_{col}$, $r_{term}$ | Reward terms: ship domain, COLREGs group, terminal reward | Eq. (4.7), Table 5.2 |
| $w_{pf}, \dots, w_{col}$ | Weights of the reward terms | Eq. (4.7), Tables 4.1, 5.2 |
| $\kappa_{ex}$ | Time-penalty switch: 0 under exception R-5, otherwise 1 | Eq. (4.7) |
| $\tilde{e}$, $\chi^*$, $q$ | Width-normalised cross-track error; blended course error; path-following quality | Eqs. (4.8a)–(4.8b) |
| $g_u$, $g_\mathrm{over}$ | Speed gate of the path-following term; its withdrawal above $1.2U_\mathrm{ref}$ | Eq. (4.8c) |
| $U_\mathrm{eff}$ | Speed reference of the path-following term: $U_\mathrm{ref}$, or lower under exceptions R-2 and R-5 | Eqs. (4.8c), (5.18) |
| $s_t$, $N_\mathrm{ref}$, $L_\mathrm{ref}$ | Along-path position at step t; reference step count, 71.7; reference leg length, 20 m | Eq. (4.9) |
| $\eta_t$, $\Delta a_\delta$, $\Delta a_n$ | Smoothness factor, 0.25 for four steps after engagement and otherwise 1; changes of the executed rudder and propulsion commands | Eq. (4.10) |
| $d_{bnd}$, $d_{obs}$ | Distance from the hull to the boundary; hull-to-hull clearance to the nearest static obstacle | Eqs. (4.11)–(4.12) |
| $\alpha$ | Relative bearing of the target, 0° ahead and 90° to starboard | Section 5.2 |
| $\mathbf{p}$, $\mathbf{v}$ | Position and velocity of the target relative to the own vessel, $\mathbf{p}_{TS} - \mathbf{p}_{OS}$ and $\mathbf{v}_{TS} - \mathbf{v}_{OS}$ | Eq. (5.1) |
| $a_f$, $a_a$, $b$ | Semi-axes of the ship domain ahead ($2L_{pp}$), astern ($L_{pp}$) and abeam | Eq. (5.2) |
| $R_{dom}(\alpha)$ | Radius of the ship domain at relative bearing α | Eq. (5.2) |
| $d_{dom}$, $\mathrm{DCPA}_{dom}$ | Distance from the target to the own vessel's domain; DCPA measured to the domain | Eq. (5.3) |
| $d_{req}$ | Required passing distance, 2b = 2.5 m | Eq. (5.3) |
| $CR_{CPA}$, $CR_{ED}$ | Collision-risk terms from the closest point of approach and from the distance to the domain | Eq. (5.4b) |
| $T_s$, $f_{bow}$, $\varphi$ | Time scale of $CR_{CPA}$; bow factor; bearing of the own vessel from the target's heading | Eq. (5.4b), Table 5.1 |
| $\mathcal{C}$ | Encounter class; $\mathcal{C} = \varnothing$ is the class none | Eq. (5.5) |
| $T_{eng}$, $\kappa_{eng}$ | Engagement horizon, 25 s; engagement distance factor, 1.5 | Eq. (5.5) |
| $N_{per}$ | Persistence required before the class changes | Table 5.1 |
| $\kappa_{rel}$, $N_{clr}$ | Clearing distance factor, 2.5; steps to release, 6 | Table 5.1 |
| $\mathcal{H}$, $n_{clr}$ | Held encounter state of a track; count of steps towards release | Algorithm 5.1 |
| $T_{ext}$ | In-extremis horizon, 5 s | Table 5.1 |
| $\sigma$ | Required turn sense: +1 starboard, −1 port, 0 none | Table 5.1 |
| $\psi_e$, $u_e$, $t_e$ | Heading, surge speed and time held at engagement | Section 5.3 |
| $\Delta y_{req}$ | Lateral offset still required | Eq. (5.6) |
| $\rho$, $\rho_{max}$ | Proximity weight of the engaged encounter; its peak since engagement | Eq. (5.7) |
| $R_{side}$, $d_{side}(s)$, $c_{wall}$ | Room on the side of the required turn; beam-on map distance to the boundary on that side; wall clearance, 0.65 m | Eq. (5.8) |
| $d_{wall}$ | Least distance between a vessel's track and the wall | Section 5.4 |
| $W$ | Channel width | Section 5.4 |
| $\mathcal{P}$, $s_0$ | Passage over which the room is assessed; its start on the path | Eq. (5.8) |
| $A$, $A_{side}$, $A_{stbd}$, $A_{port}$ | Feasibility of the required turn, overall and by side | Eq. (5.9) |
| $D_{stop}$, $\mathbf{p}_b(\tau)$ | Least distance between the target and the braking own vessel; position of the braking own vessel at time τ | Eq. (5.10) |
| $d_{clr}$, $d_{safe}$ | Clearance required by the stopping test, 1.76 m; safety margin, 0.35 m | Eq. (5.10) |
| $S$, $S_{stop}$, $S_{coast}$ | Stopping test; with the full-astern stop; when coasting at zero RPM | Eq. (5.10) |
| $v_{col}$ | COLREGs violation, $r_{col} = -v_{col}$ | Eq. (5.12) |
| $v_{port}$, $v_{bow}$, $v_{side}$, $v_{hold}$, $v_{act}$ | Violation terms: wrong-way turn or heading, bow crossing, wrong side, hold course and speed, late or insufficient give-way action | Eqs. (5.13)–(5.17) |
| $r_p$ | Yaw rate needed to track the path | Eq. (5.13) |
| $m_r$, $m_\psi$ | Wrong-way yaw rate and heading change beyond their deadbands | Eq. (5.13) |
| $\beta_{CPA}$, $\omega_{bow}$ | Bearing of the own vessel from the target at the projected closest point of approach; bow-cone weight | Eq. (5.14) |
| $y_{CPA}$ | Lateral offset of the target at the projected closest point of approach, positive to starboard | Eq. (5.15) |
| $a_{req}$, $a_{done}$ | Action required; action taken since engagement | Eq. (5.17) |
| $\Delta\psi_c$, $\Delta u$ | Heading turned in the required sense and speed lost since engagement | Eq. (5.17a) |
| $\mathbf{a}_{t-1}$ | Previous executed rudder and propulsion commands | Section 5.5 |
| $\mathbf{a}_\pi$ | The policy's command, before the runtime safety layer | Section 5.9.2 |
| $\mathcal{S}$, $H$, $\Pi$ | Snapshot of the safety layer's perception; actuator history; stored plan | Algorithm 5.2 |
| $T_1$, $T_h$ | Hold time of a candidate first command, 1 s; rollout horizon, 8 s | Section 5.9.2 |
| $c_{keep}$ | Clearance at which the policy's command is kept, 0.15 m | Section 5.9.2 |
| $T_{stop}$ | Contact window that commits the stop, 2.5 s | Section 5.9.3 |
| $\mathbf{a}_1$, $\mathcal{A}$ | Candidate first command; the bank of first commands | Algorithm 5.2, Table F.1 |
| $\mathbf{a}_2$, $\mathcal{R}$ | Recovery manoeuvre; the set of recoveries | Algorithm 5.2, Table F.1 |
| $c_{tol}$ | Clearance tolerance in the selection of the filter's command | Table F.1 |
| $\mathcal{A}'$, $\zeta$, $\mathcal{K}$ | First commands of the stopping check; a continuation; the continuations | Algorithm 5.2, Table F.1 |
| $\mathcal{G}$ | Candidate commands of LOS-DWA (it was $\mathcal{C}$, which is the encounter class) | Algorithm F.2 |
| $\mu$, $t_c$ | Reverse-thrust model of the stopping check; time to contact | Algorithm 5.2 |

# Abbreviations

The following abbreviations are used in this thesis:

<!-- table: borderless; widths 20,80 -->
| | |
|---|---|
| AIS | Automatic identification system |
| APF | Artificial potential field |
| ASV | Autonomous surface vessel |
| CoC | Confirmation of Candidature |
| COLREGs | International Regulations for Preventing Collisions at Sea |
| CPA | Closest point of approach |
| CRI | Collision-risk index |
| DCPA | Distance at the closest point of approach |
| DDPG | Deep deterministic policy gradient |
| DOF | Degrees of freedom |
| DQN | Deep Q-network |
| DRL | Deep reinforcement learning |
| DWA | Dynamic window approach |
| EKF | Extended Kalman filter |
| GPS | Global positioning system |
| IHO | International Hydrographic Organization |
| IMO | International Maritime Organization |
| IMU | Inertial measurement unit |
| INS | Inertial navigation system |
| IQM | Interquartile mean |
| KL | Kullback–Leibler |
| LiDAR | Light detection and ranging |
| LOS | Line of sight |
| LOS-DWA | Line-of-sight guidance with dynamic-window avoidance |
| LSTM | Long short-term memory |
| MMG | Manoeuvring Modelling Group [CHECK: expansion of MMG; not given in the abstract of Yasukawa and Yoshimura (2015), full text needed] |
| MPC | Model predictive control |
| NMPC | Nonlinear model predictive control |
| PID | Proportional-integral-derivative |
| POMDP | Partially observable Markov decision process |
| PPO | Proximal policy optimisation |
| RK4 | Fourth-order Runge–Kutta method |
| RMS | Root mean square |
| ROS 2 | Robot Operating System 2 |
| RPM | Revolutions per minute; for the propulsion of the vessel, the setting of its motor controller (0 to 24), not a measured shaft speed |
| RRT | Rapidly-exploring random tree |
| SAC | Soft actor-critic |
| SHA-256 | Secure Hash Algorithm with a 256-bit digest |
| SLAM | Simultaneous localisation and mapping |
| TCPA | Time to the closest point of approach |
| TQC | Truncated quantile critics |
| UDP | User Datagram Protocol |
| USV | Unmanned surface vehicle |
| VO | Velocity obstacle |
