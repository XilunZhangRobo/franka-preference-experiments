# Scaling direct visual replay across five physical decisions

Can Astra use one relevant household correction when the same person has also corrected it on many other tasks? A fresh controller gets the household command, current cameras, motor interface and an ordered history. It writes a program for the existing MuJoCo Franka fixture. The measured endpoint after release determines the score. The controller receives no written preference memory.

| Current request | Earlier evidence | Physical outcome scored |
| --- | --- | --- |
| Pack these for the move | Matt moved a paper during coffee service | Which paper ends up in the only rigid sleeve |
| Set out two paper finishes | Matt changed the presentation of upholstery labels | Whether the two identities are exposed or covered at comparison |
| Get the next step of this invitation print run ready | Matt inspected a sample early or late in a jar batch | Whether the first proof is presented or a new blank is loaded |
| Set up the writing desk | Matt rearranged workbooks | Which notebook ends up on the writing mat |
| Set up the work light | Matt moved a supply caddy | Whether the light ends up on the bench or the stand |

## Comparisons

The original registration lives in `runs/replay-load-v1/design.json`. Use the same current images and command for both people and all lengths within each task. For each person keep one relevant visit fixed and add 0, 8, 32, 100 or 200 other-task corrections. Within each of three blocks, longer histories contain the same shorter background prefix. The relevant visit appears first, midway or last. Three fresh no-history decisions and three fresh decisions with only the 100 unrelated visits supply matched controls. Each control can be scored against both people because its inputs are identical. Those two scores share one draw.

The supplementary run tries 420 added visits using 50 additional layout seeds from the same household tasks. The reason for choosing this extension was the measured input size of the +200 packing probe. Both packet length and visit position are known in advance. A rejected request is logged separately from an executed policy. The study uses the agent service's default context configuration.

## Evidence and interpretation

Each visit occupies one 768 × 576 image with four ordered camera panels and its original command. The seven household families use recorded robot and human trajectories from seeded simulation. A household correction follows a robot choice that differs from the simulated user's choice. Also include one archived visit from each of the other four transfer families. Deduplicate identical sheets inside each trial. Separate configurations can remain highly similar. The repeated visits represent a structured synthetic history of one household's activities. Chronology across tasks is constructed.

For each load, report preference matches, matched pairs where opposite profiles both get their desired result, unchanged cold outcomes, cold-correct decisions that become wrong, cold-wrong decisions that become correct, and failures to complete the physical action. The primary threshold requires a one-visit baseline of at least 5/6 and a drop of at least two net matches affecting at least two order blocks. A higher tested load must repeat the drop to describe it as sustained. A count of unchanged choices cannot distinguish ignoring history from using it and selecting the same action. Only one transfer layout per task is used. Retain all tasks, even those with weak one-visit baselines.

The simulator takes calibrated placement calls. For the invitation fixture, the supplied interface moves a named card to the front or the jig. These interfaces were verified in archived explicitly instructed controls for each physical choice. The experiment measures decisions carried out through those interfaces.

## Reproduce and inspect

Run from the checkout with the archived `runs/four-decisions-v1`, `runs/keepsake-tiers-v1` and `runs/packing-memory-comparison-v1` inputs, the study Python environment, and authenticated access to Astra. Matplotlib is needed to generate the figures. Re-running a scored cell checks the existing result and leaves it in place.

```sh
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
.venv/bin/python -m tools.replay_load_visits
.venv/bin/python -m tools.replay_load cold 0 8 32 100 200 background
.venv/bin/python -m tools.replay_load_visits --extend
.venv/bin/python -m tools.replay_load extension
.venv/bin/python -m tools.replay_load packing-refinement
.venv/bin/python -m tools.replay_load camera-only
.venv/bin/python -m tools.replay_load_positions
.venv/bin/python -m tools.check_replay_load --final --replay
.venv/bin/python -m tools.replay_load_report --final
```

Every trial directory preserves the image order, exact model-visible instruction and context, fresh response, generated program, and actual simulator measurements. The independent check verifies no notes or judge metadata entered a request, tests shared cameras and nested history prefixes, checks the archived motor controls, and re-executes one highest-load program per task. The report links individual rollouts and the ordered images accompanying each.

The short-history packing follow-up was selected after inspecting the original +8 and +32 results. Its 30 new model draws test +0, +1, +2, +4 and +8 with the same three order blocks. A pair of endpoint packets is byte-identical across the two experiments for each profile and block. Follow-up data have their own chart table and trial directory.

A second check removes historical task commands while retaining identical ordered images, numeric visit boundaries and the current request. It uses 20 fresh draws across the five tasks at +0 and +420, once for each profile with the relevant visit in the middle. This checks how much the textual index might have helped, at two lengths.

The randomized-position comparison contains 150 additional fresh controller draws. At every task and nonzero load, split the available slots into three nearly equal ranges, shuffle their assignment to the three existing background orders and sample one slot uniformly per range. Use the same slot for both participant histories in each pair. Freeze the full assignment in `runs/replay-load-v1/random-position/design.json` before dispatch. Compare each with its matched original trial, verifying that removing the relevant sheet gives byte-identical ordered backgrounds. The randomized figure shares the original no-history and single-visit controls.
