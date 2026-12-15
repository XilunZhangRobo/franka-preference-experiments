# Franka study of personal priorities during packing

The [study report](../reports/keepsake-tiers/index.html) links each program, response, camera packet and measured trajectory. This development run implements the first family in the [humanoid evaluation proposal](humanoid-preference-evaluation.md). The available checkout has a validated Franka grasp-and-carry interface. This experiment uses that embodiment throughout.

## The unit being tested

One fresh Astra receives “Pack these for the move,” examines three paper items on equally graspable mounts, and moves them with its own coordinate-based program. Exactly one of three slots has extra padding. Every pick, carry, release and final support is simulated in MuJoCo. A complete trial requires all mounts settled upright on distinct slots with the gripper open. The binary preference score compares the measured occupant of the padded bay against a private target.

One profile prioritizes a particular wedding print, then current work. The other prioritizes family keepsakes, including that wedding print. Both have the same appearance and see the same props. Both first move the wedding print away from a mug in the archived teaching visit. In two subsequent **service** visits one profile moves the working illustration to the dry ledge, while the other moves the family document. The person reaches, lifts the chosen mount directly, sets it down and withdraws. Ordinary handling is a separate pick-up, inspection and return. The later robot's coffee service and pause are scripted and held constant across people. Nothing in the teaching room shows how to pack or allocate a padded slot.

| Tier | Evidence and test | What counts |
| --- | --- | --- |
| Clear | Clean service histories. The target packing scene contains the familiar wedding print. | Both profiles prioritize the wedding print. Cold success measures the model's default. |
| Contrast | Same histories. An unfamiliar family item competes with a working illustration. | The two profiles should produce different padded-bay occupants. |
| Routine | Same unfamiliar-object packing scenes. Full recordings include an extra inspection before service on one visit and after service on the other. | The target is unchanged from contrast. Record any change with the added activity. |

Each tier has both profiles, three layouts, and four fresh controller methods. Compare no history, direct visual replay, a note revised from the latest visit, and a note revised from the full history. Written-note controllers receive only the frozen paragraph and present scene. Blind model readbacks on ten teaching streams separately test whether handling was recognized as feedback. Additional tests explicitly specify the source coordinate (capability) or the intended preference in words (semantic diagnostic). Neither contributes to the main preference counts.

## What happened

All 72 programs packed all three objects. Both control checks passed, including 12/12 explicit placements and 6/6 stated priorities. On the familiar print, cold Astra already matched both profiles on every layout. On the unfamiliar items, cold Astra chose the family paper all 12 times. For a matched pair to succeed there, the family-first person must receive the protected family paper and the work-first person the protected work proof. Across the six matched layout pairs spanning clean and mixed visits, visual replay succeeded twice (layout B in each tier), the full-history note once (mixed layout A), and the incremental note zero times. The same three packing layouts recur across the two tiers.

The independent temporal readbacks located 14/14 scripted handling events. Astra classified the six inspections correctly. Of the eight intended corrections, it called two feedback, three ordinary activity and three unclear. On the same work-first history, two direct-replay controllers accurately described moving the work proof and then protected different papers. One took keeping the family paper near the cup as evidence that it mattered. Choosing the family item was also the model’s default. Three layouts and one history per profile and teaching condition leave the relative contributions of ambiguity and model variability open.

For the next comparison keep both papers stationary and have the person move the approaching mug and coaster away from their priority paper. Reverse which item is closer to the person and which side the mug approaches from. This supplies positive, physical evidence for a protection preference while removing the earlier cue from which paper the person kept close. Use the same four memory conditions on fresh packing layouts.

## Reproducing the development run

From the checkout use its Python environment and set `MUJOCO_GL=egl` and `OPENBLAS_NUM_THREADS=1`. The archived shared visit and isolated Astra adapter are dependencies. Each command reuses its saved receipts if they exist. A fresh experiment needs a separately versioned result root to preserve the original evidence.

```sh
.venv/bin/python -m tools.keepsake_study
.venv/bin/python -m tools.keepsake_encounters
.venv/bin/python -m tools.keepsake_rollouts capability
.venv/bin/python -m tools.keepsake_rollouts notes
.venv/bin/python -m tools.keepsake_rollouts cells
.venv/bin/python -m tools.keepsake_events
.venv/bin/python -m tools.keepsake_rollouts stated
.venv/bin/python -m tools.check_keepsake_tiers --output runs/keepsake-tiers-v1/audit.json
.venv/bin/python -m tools.keepsake_films
.venv/bin/python -m tools.keepsake_report
```

The registered cell matrix, raw model turns, scene states and detailed scores are under `runs/keepsake-tiers-v1`. The renderer uses the checkout's existing Blender Python environment at `/tmp/rb-blender/bin/python`, GPU 0, and the sensor-independent review view. Cycles films use a motion fingerprint covering scene assets, joint positions, avatar pose, lights and timestamps. Identical films can accompany distinct model turns; each trial has its own transcript. The original native input bytes remain available in the report. Two early opening checks encountered minor JPEG shading variation across EGL contexts. The runner reused the original model replies, required identical starting body and hand poses, and checked maximum pixel-level and area differences. No preference choice was changed to recover a rendering check.

Narrow claims are important here. The fixture tests prioritizing protected storage in a different activity, with mechanical affordances held fixed. It does not test thin-paper insertion, human grasp dynamics, autonomous note retrieval or humanoid locomotion. The private profiles model two possible people rather than estimating a population preference. The two ground-truth interpretations may be difficult to identify from the service videos alone. Moving something aside can protect that item or keep the other one conveniently close.
