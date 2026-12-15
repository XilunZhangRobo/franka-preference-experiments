# Benchmark v2: Continuous Counterfactual Personalization from Silent Visual Interaction

## Research Question

When a generalist robot already possesses the motor competence to complete everyday tasks, can an LLM/VLM infer a specific human's latent physical preferences purely from **silent visual interactions**, generalize those preferences to **visually and mechanically distinct downstream tasks** under **continuous 6-DoF / kinematic control**, and outperform **direct visual replay**?

## Locked Study Assumptions (v2.0)

- **Constant user preferences:** Each persona $\theta_u \in \{0, 1\}^5$ is stationary across all encounters.
- **High-quality, noise-free interactions:** Whenever the robot violates an active preference during an interaction episode, the simulated human performs a clean, deterministic, physically realistic silent intervention.
- **Strictly silent visual feedback:** No verbal commands, natural-language critiques, or clarification dialogues are used in v2.0 (multimodal language + vision is reserved for future work once baseline traction is established).
- **Paired Counterfactual Scoring:** Every held-out test scene is evaluated on counterfactual persona pairs $(u, u')$ that receive the **exact same scene, object layout, and neutral instruction** while holding opposing latent preferences on the target axis (or axes). A layout pair succeeds **only if both personas receive their preferred physical outcome**.

## Five Empirically Motivated, Orthogonal Preference Axes

Every axis satisfies three criteria: (1) documented bimodal/multimodal variance in real human populations (so no universal norm solves both poles), (2) documented VLM / direct-replay failure modes, and (3) strict physical/cognitive orthogonality.

| Axis | Opposing Real-Human Poles | Empirical Motivation (Human Variance + VLM Failure) | Continuous / Physical Variables |
| --- | --- | --- | --- |
| **1. Biomechanical Laterality & Allocentric Orientation** | Left-dominant vs. Right-dominant (in human's rotated body frame) | ~10–12% left-handedness & asymmetric ergonomic load (Cakmak et al.; Koay/Walters); VLMs collapse on allocentric left/right perspective-taking (Isle-Brick-V2, SPINBENCH, and repo `earlier-physical.html` viewpoint error). | 6-DoF grasp region, handle orientation yaw relative to rotated human frame, lateral handoff/layout placement. |
| **2. Proxemic Envelope & Kinematic Style** | Wide-Gentle-Decelerated vs. Close-Brisk-Direct | Quantitative HRI proxemics variance (0.45–1.2 m standoff, frontal vs. peripheral cone, speed tolerance; Walters/Koay/Dautenhahn; Takayama & Pantofaru 2009; Mumm & Mutlu 2011); LIBERO-PeRM (<25% zero-shot adherence on motion preferences) & RAG-Diff. | 3D minimum torso/head clearance, approach azimuth, peak transit speed, landing release velocity. |
| **3. Spatial Cognition & Epistemic Organization** | Functional-Workflow / Visible ("Piler") vs. Taxonomic-Minimalist / Concealed ("Filer") | Malone (1983), Kirsh (1995), Housekeep (low Fleiss' kappa across 372 humans), TidyBot, APRICOT; VLMs exhibit strong "taxonomic neatnik" pretraining prior and fail pixel-shifted grouping transfer. | Multi-object clustering alignment (ARI vs. functional/taxonomic partition), open-surface visibility ratio. |
| **4. Collaboration Autonomy & Initiative Boundary** | Staged-Checkpoint / Human-Authorship vs. Proactive-Complete | Baraglia et al. (HRI 2016) & Gombolay et al. ("Proactive Paradox"), FEAST (RSS 2025), ProVox (RA-L 2025); VLMs suffer eager-completion bias (repo `batch` scored 0/1 across all 7 methods). | Explicit `pause_for_approval()` checkpoint timing before irreversible/scaling steps vs. autonomous completion. |
| **5. Competing Value Trade-Off Under Scarcity** | Sentimental/Archival-First vs. Utilitarian/Active-Work-First (3D physical provenance, no OCR cards) | Repo `keepsake-tiered-run.md` (cold Astra chose sentimental 12/12; direct visual replay collapsed 5/8 → 0/8 under visual shift in `new-histories`). | Scarce protective/priority resource allocation across visually novel 3D physical artifacts. |

## Unified Continuous, Task-Agnostic Motor Interface (`visual_prefs/v2/motor_api.py`)

Controllers receive **zero** task-specific cheat functions and **zero** pre-labeled preference destination coordinates. Every controller writes bounded plain Python against one unified continuous API backed by MuJoCo contact physics and 6-DoF damped-least-squares IK:

- `state()` → `[x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg, gap_mm]`
- `surface(camera, u, v)` → RGB-D depth raycast `[x_mm, y_mm, z_mm]` (or `None`) for `"metric"` or `"agent"` (`640 × 480`)
- `move_pose(x, y, z, roll=0, pitch=0, yaw=0, gap=None, speed_mps=0.18)`
- `move_waypoints(points, speed_mps=0.18)` — continuous smooth SE(3) multi-waypoint trajectory
- `grasp_at(x, y, z, roll=0, pitch=0, yaw=0, approach_dz_mm=90, close_gap_mm=0, speed_mps=0.18)`
- `place_at(x, y, z, roll=0, pitch=0, yaw=0, approach_dz_mm=90, open_gap_mm=76, approach_speed_mps=0.18, release_speed_mps=0.10)`
- `present_at(x, y, z, roll=0, pitch=0, yaw=0, speed_mps=0.18, hold_s=0.8)`
- `pause_for_approval()` — explicit workflow checkpoint

## Mandatory Empirical Calibration Gates

Before freezing any task family into the main method comparison:
1. **Oracle Solvability Gate:** Deterministic continuous oracle programs must pass **100%** of physical + preference checks across all counterbalanced layouts (proving physics/IK/grasp solvability).
2. **Cold-Start Failure Gate (Astra Zero-Shot):** Fresh Astra controllers with no personal history must achieve **0% Paired Counterfactual Accuracy (PCPA)** on identical counterfactual scenes, empirically proving that frontier VLMs cannot guess the user's preference without interactive context.
3. **Sensor Visibility Gate:** Teaching clips (10-frame temporal sequences + proprioceptive telemetry) must preserve unambiguous visual/kinematic separation between opposing profiles.

## Implementation Roadmap

- **Milestone 1 (Implemented now):** `.sol_bridge/` gitignored Sol–Astra coordination bridge, unified `motor_api.py`, **Axis 1** (Mug → Rotated Screwdriver Handoff + Rotated Desk Setup + Occupied-Hand Scope Control), **Axis 2** (Bowl Delivery → Toolbox Swept-Path Transit + Canister Reach-In + Empty-Room Scope Control), **Compositional Axis 1 × 2** (4-persona Screwdriver Handoff), and the Calibration + Transfer Experiment Harness (`tools/bench_v2.py`).
- **Milestone 2 (Next after Axis 1–2 Astra empirical calibration):** Add Axes 3, 4, 5 and the unified 20-episode closed-loop multi-axis longitudinal stream.
