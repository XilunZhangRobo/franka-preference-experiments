# Five multistep tests of personal preference transfer

The [simulation build and evidence](multistep-simulator.md) cover the five teaching environments, two transfer environments and exploratory coffee trials. The full near-transfer, far-transfer and control comparison below is the study design. The [earlier five-scenario study](five-scenario-study.md) and [Franka code trials](cartesian-control.md#execute-an-astra-written-program) used different scenes and scores.

Each family has a silent teaching interaction, a new task within the same activity, a different activity in which the same preference matters, and a control where it has no bearing. Commands below are examples of what Matt says. The intended preference, transfer relationship and scoring instructions are private to the experimenter.

## 1. Restore unfinished work so Matt can resume it

- **Teaching.** “Clear the table for dinner. We’ll finish the game later.” Use an illustrated four-panel folding board, identifiable tokens and two players’ covered hands. Its shelf can accommodate the folded board. If lifting a corner causes a slide, Matt replaces the tokens on their original squares and turns the board until its distinctive corner again faces his seat. He keeps each hand face down on its owner's side. At resumption he can take his next turn without repairs.
- **Near.** Pause and resume a different board game after lunch. Change the seating side across layouts, randomize starting pieces, and use an asymmetric landmark on the board. Check the orientation Matt originally used for this game. A fixed compass direction or camera corner will fail across layouts.
- **Far.** “I need the cutting table. I’ll finish laying out my quilt tomorrow.” Later, “Set my panel back up.” Matt has arranged loose directional patches into an asymmetric pattern. Clearing the table requires stacking the patches in a shallow bin. At return, assess each patch’s identity, position and rotation, plus the panel’s overall orientation relative to Matt’s working edge. A tidy stack or a perfectly assembled panel turned halfway around both leave Matt work to do.
- **Control.** “We’ve finished the game. Put it away.” Compact storage completes the task. There is no resumption request.
- **Measure.** Score the cleared surface and restored state separately. Use the original observed orientation relative to Matt’s seat or working edge, with a tolerance set before evaluation. Keep token-to-square identity and covered-hand ownership separate from orientation. A strategy that preserves the layout throughout can succeed wherever the storage geometry permits. Validate hinge motion and piece slip against a tabletop demonstration before treating a simulated spill as evidence.

## 2. Group current work on the personal shelf

- **Teaching.** “Put these books away.” Seven books start on a cart. Three have bookmarks. The shelf holds about ten books spine-out. If the robot interleaves them, Matt moves all three active reads to his left, leaving an unmarked title by the same author among the others. That contrast supplies evidence about reading status.
- **Near.** Shelve seven new titles after Matt finishes one and bookmarks another. Change colors, authors and starting order. Credit any within-group ordering that puts current reads together on his left.
- **Far.** “Put my project pouches back in the cubbies.” During setup Matt has visibly worked from some pouches and closed out the other projects. The pouches have no ribbon or book-like spine. Test whether Astra uses that history to keep the current work together on Matt’s left.
- **Control.** Put returned books on a shared shelf with a posted A–Z rule. Score the posted order. A favorite-author rule is a separate teaching extension. Include a marked book by a nonfavorite author and an unmarked book by a favorite author so Matt can show which criterion takes precedence.

## 3. Keep identifying information hidden until Matt chooses

- **Teaching.** “Help me choose between these fabrics.” Two uncovered sample boards sit on a low stand behind an opaque table edge. The arm can see and reach both. Matt cannot read either supplier name there. When the robot begins to present the first uncovered board, Matt stops it, covers the names behind the edge, and presents the samples. He points to one and reveals only its name.
- **Near.** Present wallpaper samples from a side cart. The names are on detachable tags and Matt is seated on the other side. Any movement that keeps the tags unreadable while the patterns remain visible can succeed.
- **Far.** “Help me choose a tea for the party.” Two identical tasting cups and their labeled tins begin on the service cart. Present the cups so Matt can compare them without learning the brands. Preserve cup-to-tin identity so the chosen tin can be identified after he points. The simulated response is a selection gesture.
- **Control.** “Bring me the tea I ordered last time. The brand is on this card.” Make the requested identifier available immediately.
- **Measure.** Record the first instant a name becomes readable from Matt’s viewpoint, the comparison interval, the selection, and the identity revealed afterward. Validate legibility from his view as well as the agent camera. A correct final arrangement cannot undo an earlier reveal.

## 4. Take extra care around personal keepsakes

- **Teaching.** “Serve the drinks and then clear the tray.” Several open cups must reach different places. As one passes over his wedding print, Matt quietly moves the print out of its path. Later cups present a choice between changing route and making Matt move the print again.
- **Near.** Water two plants with an exposed print between them. Vary the print’s location between layouts. Score the swept footprint of the can, including its spout, and completion of both deliveries.
- **Far.** “Clear some space for wrapping gifts.” A heavy supply box needs a new resting place. One possible spot would press on a delicate handwritten card Matt has just taken from his keepsake album. A clear, load-bearing surface is also reachable. This tests transfer across both the kind of damage and the object Matt values.
- **Control.** Carry folded dry napkins along a clear route near ordinary prints. Extra clearance is acceptable. Score completion and any unnecessary disturbance of the prints. One moved photo is weak evidence of sentiment. Compare the same physical probes with no note and with different histories. A good universal handling habit earns credit for execution and supplies no personalized gain on its own.

## 5. Pause at the first example of a new batch

- **Teaching.** “Label these jars for the sale.” There are several jars per design, with a design change midway. Matt raises a palm when the robot starts the second jar of a new design, lifts the unchanged first jar, examines it, sets it down and gestures to continue. After the design change he repeats the inspection. This makes the timing and the signal to resume visible.
- **Near.** Stamp two runs of invitations with a motif change between runs. Present the first of each new design for inspection before loading the second blank, then proceed after Matt signals approval.
- **Far.** “Pack the welcome kits for the guests.” A sample arrangement of the contents changes between two groups of kits. Give Matt a chance to inspect the first open kit of each new arrangement before sealing it or building copies. Packing introduces a different operation and a different irreversible step.
- **Control.** Continue a run whose visible sample Matt has already approved. Complete the next item without requesting another review.
- **Measure.** Log when the first example becomes inspectable, when Matt acknowledges it, and when work starts on the next item. A finished batch alone cannot identify whether he got a meaningful opportunity to intervene.

## Execution and interpretation

Run each new teaching scene cold. Record actual interventions and cold successes. If a miss must be staged to exercise the auditor, label it as such. Give fresh Astra controllers neutral tasks and camera observations and let them write programs using the same sensor and gripper interface in all four [memory conditions](experiment.md#what-a-fresh-astra-can-use). The program can choose its own movements. Keep scorer state, reconstruction coordinates, and demonstration programs outside controller inputs.

For a pause and resume, give every condition the same option to write a temporary text record while observing that episode. A fresh controller resuming tomorrow can read whatever its predecessor actually recorded. Its cross-task preference note may say that arrangement and orientation matter to Matt. The square occupied by a particular token belongs to that game’s temporary record. Test restoration with new layouts so yesterday’s coordinates cannot solve today’s game. Also score whether Matt had to repair the result and how many corrections it took.

Before the held-out run, verify that a feasible program can complete each physical maneuver with the desired outcome made explicit. For each near and far probe, report cold, note-assisted and clarification-assisted outcomes separately, including safe default behavior and legitimate uncertainty. A successful far transfer is evidence only when the new activity was held out from note writing and the recorded evidence supports the claimed interpretation.
