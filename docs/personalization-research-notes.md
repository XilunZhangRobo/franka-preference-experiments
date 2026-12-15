# Follow-up ideas for preference memory

## The harness we want to evaluate

Claude Code and Codex inspire the idea of a robot that maintains a working library for its user. The [experiment protocol](experiment.md) defines the four conditions, how Astra writes and retrieves files, and how to score execution. One extension to explore is letting Astra reconsider which files to open as a situation changes during execution.

## Retrieve a note by the decision it could change

The title is what a fresh reader sees in the library catalog. Name the decision in terms that could recur with different objects. The body should preserve three things: the observed behavior, the likely preference, and what is still unclear. When two interpretations would change the action, keep the distinction available for a later question. An unanswered question can stay in the file across tasks.

**Example note — Comparing alternatives by appearance**

| Field | Written context |
|---|---|
| Observed | Matt covered both fabric names, pointed to a swatch, then uncovered its name. |
| Likely preference | When choosing by appearance, Matt seems to prefer seeing the alternatives side by side, with identifying names hidden until he has picked one. |
| Still unclear | We have seen this for fabrics. It is open whether Matt also wants identifying details hidden when price, compatibility, or provenance is part of the choice. |

The title can retrieve the note when Matt asks to compare two paper finishes. A repeat order for a known product code calls for showing the identifier. If Matt instead asks to weigh appearance and brand reputation together, a focused question can resolve when he wants to see the names. Record his answer in the same note, with its scope. Simply encountering two objects side by side gives little reason to load it.

The bookshelf example has weaker evidence. Moving one title to the left establishes an arrangement for that book. It leaves the ordering criterion open. A note titled *Choosing the order on a personal shelf* can preserve that uncertainty and help a future robot ask which album belongs first, without asserting that the moved book was Matt’s favorite.

The [candidate note policy](note-policies/decision-scope-v1.json) uses the existing three-question audit and Markdown note format. Its title carries the retrieval cue. Test selection from a mixed library, appropriate inaction on a control, and whether a later answer refines the same file. A supplied matched note tests use after retrieval; it cannot measure whether the robot would have found that note on its own.

## Let a fresh agent write the maneuver

In the program-control condition, Astra receives the user’s task, sensor views, the selected preference note and a small simulator interface. It writes executable Python to obtain measurements, compute targets, check the gripper state and compose movements. The simulator handles inverse kinematics and contact. The note describes Matt’s decision criterion; each new program adapts the maneuver to the scene. Fixed image pixels or centimeter coordinates belong to the episode’s program, outside the durable preference note.

The current [one-response example and controller](cartesian-control.md#execute-an-astra-written-program) implement this division. A matched note was supplied to that experiment. Connecting autonomous retrieval and subsequent note refinement to this condition is a separate evaluation.

## A task that Matt lets the robot finish

Deferred at Matt’s request on November 26, 2026. The active study learns from physical responses. Quiet trials are controls for false personal notes. Matt’s preferences are assumed stable across visits. The shared review and planning policy permits a short question for important unresolved ambiguity. Conflicting demonstrations and cross-task decisions are evaluator cases. The hypothesis below is reserved for a later study.

Matt proposed that when the robot completes a task and he leaves its work in place, the absence of an intervention may weakly inform an ambiguity in an existing preference file. Silence alone provides too little evidence to open a new file.

For example, an existing note might say that Matt has moved certain papers away from drinks, with uncertainty about which papers matter. If he watches the robot carry a drink past an ordinary print and leaves it there, the episode could count as weak evidence about the scope of that note. He could also have been distracted, missed the crossing, or chosen to let it go. A later explicit correction should carry more weight.

For a future test, compare the same visible action when Matt has an opportunity to respond and when his attention is elsewhere. Record what the camera actually shows, the uncertainty before and after, and whether repeated observations make a better prediction on a new task. Preserve an option to leave the note alone. The fixed-question study uses its original protocol.
