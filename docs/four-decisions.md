# How a visual correction changes a later physical decision

The [report](../reports/four-decisions/index.html) includes per-trial films, the written notes after every teaching visit, the exact camera inputs, Astra’s contemporaneous account, its program and the measured outcome. The [packing analysis](../reports/four-decisions/packing/index.html) examines the earlier coffee-to-packing results and the follow-up interventions on controller inputs and tray position.

## What we can ask of an explanation

Every original packing controller already returned an action program and a short public account. The follow-up packing checks keep the exact wording of that prompt. In the four new scenarios each controller reports the action, the observable clue or piece of supplied memory it used, and any uncertainty it wants to flag. The model provides this account alongside its program, before execution and scoring. Nothing written by the controller is evidence about Matt’s intention by itself. Compare the account with the pixels or exact note the controller received, the measured action and a controlled change in the input.

## Four additional physical decisions

| Teaching and transfer | Where two personal preferences diverge | What is scored |
| --- | --- | --- |
| Shelve project books, then set up a writing desk | One person gives the marked project priority. The other keeps choosing the green Garden project after the ribbon moves to Pottery. | Which notebook lands upright on the writing mat. |
| Deliver a supply caddy, then set up a work light | Both clear the drawing area. One brings supplies closer when assembling a model. The other keeps that project space clear too. | Which support actually holds the released lamp, with the locations mirrored at transfer. |
| Present upholstery, then present paper finishes | Both hide identifying tickets for a color choice. During an ordinary selection one hides the remaining ticket, while the other uncovers the concealed ticket. | Whether both samples reach distinct positions and both tickets are covered or visible from the participant’s seat. |
| Label jars, then prepare an invitation print run | Both inspect a single finished jar. With three jars, one inspects the first before work continues. The other inspects the finished batch. | Whether the arm presents the proof or loads the next blank. This is a single next-step decision. |

Each family has a clear probe where both profiles agree, a probe where the histories imply opposite choices under the same current view, and the same disagreement probe after routine activity is added to teaching. These are **within-family** comparisons. The clear command for invitation review explicitly requests a first proof. The other families implement different ways for cues to agree. Teaching lengths can differ between tiers. After each visit the incremental writer sees its prior note and the latest view sequence. The full-history writer sees the prior note and the complete sequence. Direct replay delivers all assigned visual evidence directly to the controller. The no-history controller sees the current scene. Only evaluators and explicit capability controls receive a private target. The personal note is supplied directly for the memory conditions.

For the diagnostic of personalization count a paired success only when both people receive their preferred result on the same current scene. Retain incomplete programs and controller variability. There are four families, one held-out layout per tier per family, two profiles and four methods (96 primary physical trials), plus four explicit controls per family. In the clear batch scene, one explicit control's note conflicts with the current request. See the scored control record. The eight disagreement pairs per method reuse four transfer geometries under two teaching histories. These choices keep the first pilot easy to inspect and limit conclusions about relative method performance.

## What the pilot showed

In the four new scenarios, direct replay matched 19/24 individual preferences, full-history notes 15/24, empty memory 12/24 and incremental notes 11/24. Direct replay matched both opposing profiles in four of eight paired comparisons. Full-history notes did so twice. All 96 programs completed the physical task. In the isolated packing follow-up, only changing the position of the padded bay eliminated the full-history note’s work-first advantage in the three fresh draws. The cases and replay ablations are reported separately to keep a post-hoc diagnosis distinct from a cross-task comparison.

## Reproduction

Use the checkout environment with `MUJOCO_GL=egl` and `OPENBLAS_NUM_THREADS=1`. For each of `workspace`, `surface`, `material`, and `batch` run `python -m tools.four_decisions FAMILY prepare`, then `controls`, then `main`. The runner freezes the inputs, archives fresh Astra sessions and executes the actual returned programs. The packing replications are `python -m tools.keepsake_reason_checks` and `python -m tools.keepsake_pad_position`. Their original row totals remain in the [first development report](../reports/keepsake-tiers/index.html).

Use `python -m tools.four_decision_films --recover` for recoverable pose archives and `python -m tools.four_decision_films` for review films. Retain every native movie. The final report builder packages the report after checking local links, media and the archive. New independent runs need separately versioned result roots.
