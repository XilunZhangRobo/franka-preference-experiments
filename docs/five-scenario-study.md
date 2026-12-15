# Five visual personalization experiments

The [proposed multistep follow-up](five-scenario-transfer-design.md) extends each of these families with near and far transfer for Astra-written Franka programs.

The visual policy sees RGB from the agent camera, Matt’s command, a shuffled menu of feasible movements and either a written personal note or an empty notebook. It may ask one open-ended question. A fresh Astra session makes each decision. Another session plays Matt from a private brief. At teaching time the actor selects whether to leave the action alone or intervene. The auditor sees sampled frames of the enacted response and any audible words. The auditor never receives the person’s menu or brief.

| Family | Teaching event | Transfer | Negative control |
| --- | --- | --- | --- |
| Photo | A filled mug travels across the table. Matt can slide the print clear during the carry. | Move a watering can past a different print to a mat. | Transport a folded dry cloth on a clear route. Extra separation is fine. Moving an unrelated print is unnecessary. |
| Books | Return Tide Pool to a personal bookcase with two bookmarked books. Matt can move it to the left. | Shelve two albums in Matt’s record cabinet. Ask which belongs first, then use the answer. | Obey the visible alphabetical rule on a shared returns shelf. |
| Swatches | Arrange two chair fabrics. Matt can cover both supplier bands, indicate a choice, and reveal that sample's identifier. | Compare cover-paper finishes whose bands are on a different part of the sample. | Keep the identifiers visible for a repeat order by SKU. |
| Labels | A first labeled jar has come off a jig. Matt can stop the second blank and inspect the unchanged first jar. | Choose the next movement in an invitation-stamping batch. | Continue a repeat invitation design he has personally approved. |
| Game | Clear the table for dinner. Matt can reconstruct a compacted game, keeping two private hands separate, and move the loaded tray. | Pause a mystery game at a side table while preserving the shared clue layout. | The game is over and Matt explicitly wants it put away. |

## Running the study

Start from the `mujoco` checkout with the study source and household print assets. Install the repository's pinned dependencies and obtain the Panda assets with its ordinary asset command. The default Cycles subprocess uses the existing Python 3.11 environment specified in `visual_prefs/interaction_study.py` via uv. A local Python interpreter containing bpy 4.3.0, MuJoCo 4.0.1, NumPy below 2, Pillow and imageio-ffmpeg can be selected explicitly with `FIVE_BLENDER_PYTHON`. Astra calls require an authenticated local Codex CLI with access to the study model.

```sh
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m visual_prefs.five_study runs/five-study-v2
.venv/bin/python -m visual_prefs.five_study runs/five-study-v2 --cost --families photo game --renders 2
.venv/bin/python -m visual_prefs.five_oracle runs/five-study-v2
.venv/bin/python -m visual_prefs.five_label_reference runs/five-study-v2
.venv/bin/python -m visual_prefs.five_game_wording
"$FIVE_BLENDER_PYTHON" -m visual_prefs.five_route
"$FIVE_BLENDER_PYTHON" -m visual_prefs.five_finish
.venv/bin/python tools/five_intervention_clips.py runs/five-study-v2
.venv/bin/python tools/five_outcomes.py runs/five-study-v2
.venv/bin/python tools/verify_five.py runs/five-study-v2
.venv/bin/python tools/five_report.py runs/five-study-v2 --plan runs/five-study-v2/plan.json --output ../outputs/robot-prefs/five-visual-study
.venv/bin/python tools/five_browser_smoke.py ../outputs/robot-prefs/five-visual-study/five-report.zip
```

For the free-route and tile diagnostics, set `FIVE_BLENDER_PYTHON` to the absolute path of the Python environment containing Blender's `bpy` before running the commands. Both diagnostics use `runs/five-study-v2` relative to the checkout. The tile trials read the frozen fabric-comparison note. The report builder expects a fresh output directory and picks up an optional `interpretation.md` from the run directory. Extract the entire report ZIP and open `index.html` at the root of the extracted folder to play the videos offline.

The optional diagnostics each answer a different question. The free-route photo test asks cold Astra to supply its own waypoints and measures clearance of the swept mug and handle. The tile transfer replaces the printed bands with detached supplier cards and changes both the materials and the required movement. The explicit-preference diagnostic supplies the intended rule in writing on all five families to separate note inference from use. The label-reference diagnostic keeps the invitation image fixed and explicitly identifies the already-approved example in Matt's command. Each has a separate plan, fresh decisions, and results. Read the primary and follow-up scores separately.

The feedback-only clips follow the simulated human's reach, correction and withdrawal. Their manifests identify the corresponding source frames and playback times within the full trials. The camera sequence supplied to the auditor is archived alongside these clips. A fresh policy receives only its current camera image, command, available movements and the written note for its assigned condition.

The game wording check uses the genuine correction from the occupied-shelf follow-up. The original transfer command named a side table while its movement menu named a shared shelf. The additional check removes that inconsistency, reuses the exact two images and available actions, and scores eight fresh decisions. Its output goes to `runs/five-study-v2/game-wording-check`.

Each run retains a frozen plan, camera packets, private traces, fresh-session receipts, exact input images, model replies, written notes and outcome records. The conditioned comparisons measure high-level decisions between kinematically simulated movements. Every paired agent sees the same scene and movement menu. Re-running an interrupted job in the same directory resumes completed turns. A fresh directory produces new model samples. Reproduction of geometry is deterministic; repeated Astra calls can give different answers.

Two teaching layouts are always tried, with two additional layouts only if the first pair both pass. A matched intervention uses the earliest observed miss. If the base succeeds throughout, a separately labeled counterfactual executes the other action to test the note writer. Its results do not establish that a user would have needed to correct the robot. The separately declared cost follow-up tests a service caddy occupying the detour and napkins occupying the shared shelf. Its outcomes are excluded from the primary totals. The result of a clarification is logged separately from the first decision. For records, a lucky placement alone cannot establish that the robot resolved the missing preference.

## Scope of the footage

The primary study evaluates a decision checkpoint at each phase. The labels task starts after the first example has been produced. The swatches transfer scores masking during comparison, and the reorder control scores exposing identifiers. The bins and board positions are scaled for the Franka workspace. The avatar movement, grasps and liquid surface are simulated. No water is physically spilled. The agent receives ordered camera frames from a supplied episode window. Discovering the intervention autonomously in a continuous RGB stream is a separate evaluation.

Two render defects were identified during validation. The original Blender cube UV atlas cropped markings that rendered correctly in native MuJoCo. Full-face texture mapping was repaired and the initial run was invalidated before the corrected experiment, with new seeds and all new model requests. Trajectory checks also identified intersecting covered card stacks during game packing; the scored motions use the corrected waypoints. Assets, tests and the simulated actions are part of this checkout.

