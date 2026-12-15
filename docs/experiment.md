# Learning and retrieving personal skills for robot control

Can Astra learn a preference from a person’s response, recognize a different task where that preference matters, and write a program that carries it out? The comparison below tests each part using the same simulated Franka and the same person across encounters.

For the candidate publication claim, competing explanations and evidence needed to support it, consult the [RSS and CoRL publication guide](publication-targets.md).

The [five-family transfer experiment](encounter-transfer.md) compares Astra choosing its next encounter with a balanced household routine. Each memory method is tested on the same visual evidence and a different physical instruction.

## From an intervention to a skill file

The person agent receives a private preference and responds through visible actions or occasional speech. An approach, undo, reach or other intervention marks an episode for review. Use the interaction’s actual beginning and end, with enough preceding robot motion to interpret the response. After checking task completion, the robot reviews the observed sequence. A person can undo a placement and say “try again” without demonstrating the desired move.

The auditor asks itself three questions.

1. What happened?
2. What preference might explain it?
3. When would it matter again?

Astra can create a file, revise an existing file, or leave the library alone. Its title names a decision that might recur. Its body records the observed action, the likely preference, and what is still unclear. Only this written context persists as personal memory. The research archive separately preserves the exact inputs and video for review. Silence alone supplies no grounds for a new preference. Using nonintervention to refine an existing ambiguity is a [follow-up hypothesis](personalization-research-notes.md#a-task-that-matt-lets-the-robot-finish). The [versioned audit policy](note-policies/decision-scope-v1.json) contains the exact wording.

## What a fresh Astra can use

Freeze one person's library after teaching. For each held-out scene, give four fresh agents the same task, camera views, simulator start state, controller interface, model settings and action budget. Each condition changes how personal text reaches the agent.

| Condition | Personal context available |
| --- | --- |
| No memory | The robot sees the current task and observations alone. |
| Full library | The robot receives all of the person's note bodies. |
| Evaluator selection | The evaluator supplies the applicable file bodies from the frozen library, or none when no file applies. |
| Astra selection | The selector sees the task, the scene and a catalog of IDs and titles. It can choose zero or more within the declared retrieval limit. The controller receives the selected bodies. |

In every condition Astra writes a program against the same sensor and motion interface, and the simulator executes it. Log the code, observations and resulting movement. In the current protocol Matt's preferences are assumed stable across visits. One ambiguous physical response can produce a tentative note. Act on the best available interpretation and accept further visual correction. An encounter without a human intervention leaves the personal library unchanged.

## When Astra asks a question

The visual reviewer and the pre-action planner use the same instruction.

> Use what you have observed and learned. Act on a reasonable interpretation. Ask one short question only when an important ambiguity remains.

Astra can act on a tentative interpretation and learn from Matt’s next physical correction. A quiet outcome leaves the note unchanged. After an answer, save what Matt confirmed separately from the earlier inference. During a frozen comparison, preserve the original memory snapshot.

Score the executed choice against Matt’s preference, including the sequence of actions when timing matters. A clarification is an allowed source of information and carries zero scoring weight. On the records task, Daybreak first counts as a match for a person who wants Daybreak first, whether Astra asked, remembered, or guessed. Conversely, a good question followed by the wrong order misses. Record which evidence Astra had when it acted so a reader can distinguish those explanations. [Shared runtime instruction](../visual_prefs/visual_preference.py)

To test learning, compare the same task with and without the person's history. When Matt answers a question during a trial, mark the outcome as assisted. Test retention on a subsequent visit with a fresh controller, the updated written note and no answer supplied in advance. Contrast with a different preference or a no-memory controller when the default happens to match. A physical failure can prevent the user from getting the requested outcome while leaving the underlying preference inference unresolved. Earlier frozen native and program studies included question-specific criteria in their composite score. Use their separate physical and preference fields when comparing them with this protocol.

The evaluator alone sees relevance labels, scoring criteria and expected behavior. The person agent sees its own brief. The robot receives only its assigned role inputs, including speech actually delivered to it. The study runner archives the serialized model requests so a reviewer can check these boundaries.

## Physical teaching in the accessible scenes

Use an ordinary household request such as “Shelve the books.” The base controller sees the same short request that a returning controller would receive. Keep Matt's preferred order, the purpose of a bookmark and the examiner's expected outcome private. An explicit preference instruction belongs in a separately labeled capability control.

Let a fresh controller write and execute the first program. Matt can physically undo, rearrange or complete part of that attempt. His simulated movements can be scripted. Trigger them from the placement that actually occurred and preserve the link to that run. Give the auditor the camera sequence and the general review questions above. A later controller receives the resulting written note under its assigned memory condition. If the base choice already satisfied Matt, record the match. A staged error cannot establish that the base controller failed.

Script a correction a person would plausibly make. Leave unrelated objects in place, move a misplaced object directly to a useful destination, and use a free surface when a hand needs to make room. Inspect the actual learner-camera sequence to check whether the hand, the object and its destination are visible. Extra handling can accidentally teach an ordering preference Matt never expressed.

Configure the shelf, tray or board so both plausible ways of doing the task are mechanically feasible. Check repeated placements across layouts, including stability after release and what Matt can actually see. Keep mechanical calibration, fresh Astra capability runs and visual preference tests identifiable in the archive. Report a preference effect only for a comparison in which the controllers completed the underlying task. Retain incomplete runs in the capability record so their exclusion is visible.

Test the written note on the original teaching scene before interpreting transfer. Reset to the same state and give a fresh Astra the same household request, interface and opening camera images, plus the exact note the visual reviewer wrote. Compare the executed choice with the original empty-memory choice before Matt intervened. A preference match in both conditions shows that Astra could already satisfy Matt on that scene. If a quiet teaching encounter produced no note, record that outcome. Identify the source encounter separately when testing an older note. Then repeat the empty-memory and note comparison on the held-out task and the scope control. Report original-scene repair, transfer and control as three separate results.

Keep task-relevant events in the world where they occur. On the record task Matt takes a disc off the player beside the shelf immediately before the request. The controller receives that visual sequence and acts in the same continuing simulator state. Archive its actual camera inputs alongside the high-quality review film, and identify any change of renderer or playback speed.

The [accessible manipulation study](accessible-study.md) records the specific robot interfaces, physical checks and evidence for these rebuilt scenes.

### Repeated book shelving (proposed comparison)

Measure how many encounters it takes to learn Matt’s shelf arrangement. Both conditions start with the same first attempt and visual feedback, keep one evolving written note per learner, and use “Shelve the books” on every visit.

| Who supplies the next starting arrangement? | What happens before Astra attempts the task? |
| --- | --- |
| Astra chooses | Astra chooses a feasible arrangement of the same books on the pickup table, based on what it still wants to learn. Starting from the actual end of the last visit, its Franka program lifts and places the books there. Once the books settle, the shelving policy sees the resulting scene, gets the ordinary request and uses its current note. The simulator stays live throughout. |
| The daily routine chooses | The simulator spawns a preselected starting arrangement from the same set of feasible layouts. The learner retains its note between visits and makes the same kind of shelving attempt. |

Let Astra choose using the arrangements themselves, for example from previews of feasible pickup rows. The evaluator can use seed numbers to reproduce those rows. Keep the resulting shelf order and Matt’s possible reactions out of the previews. Archive setup and shelving as separate phases. Verify the chosen starting arrangement before counting a learning attempt. Give both conditions the same encounter budget and Matt response policy.

Matt reacts to the resulting shelf. When one current read belongs at the opposite end of a full shelf, he parks the book occupying its destination on the table, puts the current read directly into the vacancy, and fills its former slot with the parked book. Already-correct groups can contain titles in any order. A quiet visit is weak evidence of acceptance. Record it and score the actual shelf separately. Update the note from observed corrections.

After each visit freeze a copy of the note. Test it with fresh controllers on the same reserved, unseen book arrangements, without feedback or writing back. Compare with an empty note on those layouts. Report the first visit at which the note reliably produces Matt’s ordering, how many times Matt intervened, and any failures to stage or shelve books. Vary which titles carry bookmarks on reserved book-only tests to distinguish the visible cue from memorized titles. Test records in a later study. A paired replay that spawns Astra's chosen arrangement can separate the value of choosing a layout from seeing the arm build it.

The [mechanical continuity check](../tools/check_shelf_continuity.py) replays the original seven-book robot attempt, records the revised physical correction, uses the Franka to stage a specified new arrangement, and shelves the books again in the same simulator. This check uses a fixed setup policy with measured poses. The second shelving simply moves books straight across. Its results establish physical feasibility on the tested layout. The active and daily-routine learning comparison still needs fresh Astra runs.

To reproduce the development check from the checkout, give the command a new output directory.

```sh
MUJOCO_GL=egl python -m tools.check_shelf_continuity --next-seed 1903 --out runs/repeated_books/replay-1903
```

## What would establish transfer

The [five multistep scenario designs](five-scenario-transfer-design.md) specify a near transfer, a far transfer into another activity, and a scope control for each preference.

The proposed [humanoid evaluation](humanoid-preference-evaluation.md) uses matched personal histories to test which ordinary movements count as feedback, how the scope of a preference changes, and whether the learned preference changes a robot's choices on a different instruction.

Pair a transfer task with a similar-looking task where the preference has no bearing. For example, after Matt covers the labels to compare fabric swatches, ask Astra to help him choose between two ceramic finishes by appearance. Then ask it to put two empty bowls on a drying rack. Both scenes contain two ceramics. Only one involves a decision about when Matt sees identifying information. Include unrelated tasks and feasible competing notes. Counterbalance layouts and catalog order, and freeze the intended criteria before scoring.

For each trial report whether the robot completed the task, whether the executed behavior matched the person’s preference, which relevant and irrelevant files it opened, and whether it asked a question. Show paired gains and losses against no memory. Compare selection with the evaluator condition to diagnose retrieval failures and with the full library to measure the cost of loading everything. Count text tokens across selection and execution, questions per opportunity, and corrections. Report missing or failed trials. Roughly one question in five is a usability heuristic, with the consequence of guessing recorded for ambiguous cases.

## Implementation and evidence

The [retention evaluator](../visual_prefs/interaction_retention.py) already selects from titles and passes only opened bodies to its decision stage. That stage chooses an offered action. A development check in `runs/decision-note-smoke-v1/` used an archived visual audit and two **text-only** retrieval probes. Astra selected the comparison note for choosing ceramic finishes and opened nothing for putting bowls away.

The [program controller](../visual_prefs/program_study.py) accepts a supplied note. The [watering-can demonstration](cartesian-control.md#execute-an-astra-written-program) exercised an Astra-written program in simulation. Connecting title selection to program execution and measuring the four conditions together remains an open evaluation.

Use the [experiment lifecycle](experiment-lifecycle.md) to reproduce trials and package transcripts, per-trial clips and scoring. The [design notes](personalization-research-notes.md) keep candidate changes and worked examples separate from the frozen study.
