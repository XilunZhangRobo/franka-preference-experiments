# From coffee service to packing

Can three encounters during coffee service tell Astra which item a returning person would want protected during a move? Two simulated participants respond identically to the first wedding print and differently when a family keepsake and a work proof appear together. They also inspect an item during ordinary activity. Both receive “Pack these for the move.” The test uses unfamiliar combinations of artwork in two shelf configurations.

The outcome is which mount physically rests in the open-top rigid sleeve after the Franka releases all three mounts. A successful pair requires the family keepsake for one person and the work proof for the other on the very same layout. Explicit packing instructions for either target test capability first. Each method gets one fresh decision per person and layout. The trial preserves the first generated program, including preference misses and manipulation failures.

| Method | Information available for packing |
| --- | --- |
| No history | Current cameras and command |
| Replay | The same inputs plus the person's three recorded service visits |
| Ordinary note | Current scene plus the earlier writer's final full-history note |
| Ordinary note with replay | That exact note and the three visits |
| Companion note with replay | The three visits and a fresh note directing attention to evidence the controller can check in those images |
| Correction prediction | A fresh zero-shot Astra VLM sees the three visits, current scene and images of three physically executed packing outcomes. It predicts the probability the person would change each outcome. The Franka re-executes the feasible program with the lowest prediction. |
| Competing explanations, natural encounters | A writer maintains alternative interpretations and can select earlier visits to review. Only its final note goes to the packing controller. |
| Competing explanations, active encounter | The first two updates are shared with the natural condition. Astra chooses between two candidate configurations for the third service and the Franka stages the chosen arrangement. The person responds in that world and the resulting written note goes to the packing controller. |

The packing proposal generator sees only the current scene and writes programs independently of both people. Both predictors see the same candidate order in a given layout. After the forecasts are frozen, the simulated participant accepts each matching placement or physically exchanges the affected mounts. Report the probability error across feasible candidates as well as the selected outcome. The reported probabilities describe a deterministic simulated participant. These data provide no estimate of how frequently real people would intervene.

The contrast between ordinary note plus replay and companion note plus replay tests whether a note written to point back to a demonstration helps its reader. The original note accumulated across visits. The companion note was written in one pass over those visits. A difference can also reflect this difference in writing schedule. The alternative-explanation arms share the same two first updates and diverge on the third encounter. The robot chooses between two calibrated staging configurations, so this experiment measures a limited form of physical exploration.

## Reproduce the run

Run from the checkout with the existing study environment, logged Astra access and the archived service recordings in `runs/keepsake-tiers-v1`. The first teach visit is the archived coffee encounter referenced by `tools.keepsake_study.shared_visit`. For the Cycles report this checkout uses the same Blender environment as the preceding Franka reports.

```sh
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -m tools.packing_memory_trial capability
.venv/bin/python -m tools.packing_memory_trial writers
.venv/bin/python -m tools.packing_memory_trial trials
.venv/bin/python -m tools.packing_correction_check
.venv/bin/python -m tools.check_packing_memory
.venv/bin/python -m tools.packing_memory_report
```

The run registration, original requests with ordered image hashes, replies, executable programs, motion tracks, measured endpoints, simulated participant responses and audit live in `runs/packing-memory-comparison-v1/`. Each trial in `reports/packing-memory-comparison/index.html` has its own film and transcript. The adjacent ZIP contains the report and linked media for offline review.
