"""Selected source recordings for the earlier studies in the cumulative report."""

from pathlib import Path

REPORTS = Path("reports")
RELEASE = Path("../outputs/robot-prefs/accessible-study-release")


def earlier_chapters():
    gift = REPORTS / "visual-personalization/experiments/gift-finishing/isolated.html"
    scope = REPORTS / "preference-scope/index.html"
    paints = REPORTS / "paint-rollouts/media"
    repeated = Path("runs/repeated-five-v1/books/active-recovery/visit-2")
    load = Path("runs/replay-load-v1/trials/packing")
    # HTML archive references select a particular video on that archived page.
    # Direct paths refer to complete, unedited recordings from the named trial.
    return [
        dict(
            id="first",
            title="From text corrections to visual feedback",
            question="Would a fresh robot behave differently on a new task after receiving a personal note?",
            text="The ten-task text pilot compared empty memory, shuffled notes, the matched note and the original behavioral descriptions. On ten new transfers the matched note and the descriptions each scored 10/10. Empty and shuffled memory each scored 1/10. The opening scenes had been selected for cold-start failures. All four conditions passed all ten exception scenes. These were decisions in text; there was no robot recording for that pilot.",
            finding="In the subsequent visual-action study, the ten isolated transfer choices went from 3/10 with empty memory to 7/10 with the written note and 9/10 for the continuing agent. The study also tested a continuing library and four contrasting preferences. A separate title-selection test went from 2/10 to 9/10 on transfers and 10/10 to 9/10 on controls. Some notes already mentioned the target task. These action-choice trials used predefined movements. Later studies had Astra write executable placement programs.",
            films=[
                (
                    gift,
                    0,
                    "First attempt on the card",
                    "The robot brings the flower toward the card.",
                ),
                (
                    gift,
                    1,
                    "Physical feedback",
                    "Watch the person take over placement of the flower.",
                ),
                (
                    gift,
                    2,
                    "New request involving a gift box",
                    "The robot stages the materials and leaves the finishing touch.",
                ),
                (
                    gift,
                    3,
                    "Control with routine packing",
                    "Routine packing tests whether the preference to finish personal gifts is applied too broadly.",
                ),
            ],
            sources=[
                REPORTS / "text-pilot/final-eval/results.md",
                REPORTS / "text-pilot/final-eval/transcripts.md",
                gift,
                REPORTS / "visual-personalization/study-results.html",
            ],
        ),
        dict(
            id="physical",
            title="Can Astra execute the preference it learned?",
            question="Five accessible manipulation tasks separated grasping, original-scene repair, transfer and scope.",
            text="Books and records exposed a viewpoint error. The note grouped the bookmarked books but left “right” unqualified, and the group went to Matt’s wrong side. In the sample task, moving the samples toward Matt also concealed the printed bands. The slide note transferred to paper finishes, while a different note about loose covers left the names visible.",
            finding="On the paused game the note helped preserve the boats for dinner, then also preserved them after the game was finished. On the repaired coffee apparatus the baseline already cleared the print, leaving no corrective gesture. On jars, inspect the trial timeline for the distinction between labeling the batch and pausing for the first sample. In these tests an explicitly instructed motor control and a cold-correct layout answer different questions from transfer after Matt’s intervention.",
            films=[
                (
                    RELEASE / "shelf-books-203-teach.html",
                    0,
                    "Books · teaching episode",
                    "Watch which end Matt moves the group toward.",
                ),
                (
                    RELEASE / "fabric-teach-empty.html",
                    0,
                    "Fabric · teaching episode",
                    "The same slide changes proximity and label visibility.",
                ),
                (
                    RELEASE / "game-transfer-97-matched.html",
                    0,
                    "Paused game · note applied",
                    "The boats stay in position during the loaded-board move.",
                ),
                (
                    RELEASE / "game-finished-103-matched.html",
                    0,
                    "Finished game · scope failure",
                    "Compare the movement with the paused-game trial above.",
                ),
                (
                    RELEASE / "coffee-teach-85-empty.html",
                    0,
                    "Coffee · earlier crossing",
                    "This recorded apparatus produced the shared first print intervention in later studies.",
                ),
                (
                    RELEASE / "jars-transfer-note.html",
                    0,
                    "Jars · transfer with the note",
                    "Follow the first sample and the next blank through the setup.",
                ),
            ],
            sources=[
                RELEASE / (s + ".html")
                for s in ("index", "shelf", "fabric", "game", "coffee", "jars")
            ],
        ),
        dict(
            id="repeat",
            title="Do repeated visits repair a note within a task?",
            question="One learner chose a feasible next arrangement. Another encountered a routine arrangement. Both retained their written memory.",
            text="On the two same-task held-out layouts per family, both final conditions passed 2/2 for coffee, fabrics and the paused game, and 0/2 for books and jars. Coffee was already 2/2 with empty memory. Fabrics and the paused game were already 2/2 after the first visit. Books remained ambiguous about whose side despite repeat corrections. The initial active book setup failed mechanically; the archive distinguishes it from the subsequent revised-grip run.",
            finding="This study included physical setup by the Franka and tested continued performance within the teaching activity. In the later five-transfer study Astra selected from two recorded encounter openings and the outcome was measured on a different instruction. They answer different questions. The earlier test involved one learner per condition and 38 distinct held-out runs; 36 completed the physical task.",
            films=[
                (
                    repeated / "setup/execution.mp4",
                    None,
                    "Revised setup · same visit",
                    "The arm creates the next starting arrangement.",
                ),
                (
                    repeated / "attempt/execution.mp4",
                    None,
                    "Shelving attempt",
                    "Astra acts in the arranged scene.",
                ),
                (
                    repeated / "feedback/execution.mp4",
                    None,
                    "Matt’s response",
                    "Direct book exchanges expose a disagreement in the order.",
                ),
            ],
            sources=[
                Path("runs/repeated-five-v1/index.html"),
                Path("runs/repeated-five-v1/paired-results.json"),
                repeated.parent.parent / "results.md",
            ],
        ),
        dict(
            id="scope",
            title="Can the same writer narrow and broaden a preference?",
            question="A writer saw the earlier note and all assigned teaching images. A fresh controller received the resulting note and current scene.",
            text="For narrowing, a mug passing over a photograph was followed by physical swaps that put the wedding picture in the only padded bay. The revised note gave it priority on both tested layouts. The observation establishes priority when protection is scarce. A detour around an ordinary photo can still be appropriate.",
            finding="For broadening, Matt made successive physical corrections on books, records, folders and seed packets before the paint probe. In the direct-controller follow-up, empty memory matched 0/4 paint trials, the note matched 4/4 and direct replay matched 4/4. Two layouts were repeated. The controller received one paragraph with the note or 69 earlier images with replay. Open paint pots were also distinctive, leaving the meaning of “in use” only partly identified.",
            films=[
                (
                    scope,
                    0,
                    "Which print gets the padded bay?",
                    "Matt exchanges the coastal postcard for the wedding print.",
                ),
                (
                    scope,
                    4,
                    "Wedding-print transfer · revised note",
                    "This is the measured layout-A trajectory.",
                ),
                (
                    paints / "note-2/rollout.mp4",
                    None,
                    "Records · another teaching visit",
                    "Matt handles the disc before shelving.",
                ),
                (
                    paints / "note-4/rollout.mp4",
                    None,
                    "Seeds · teaching before paint",
                    "The intervention groups two clipped packets.",
                ),
                (
                    paints / "layout-a-no-note/rollout.mp4",
                    None,
                    "Paint · empty memory",
                    "Layout A with six pots.",
                ),
                (
                    paints / "layout-a-after-seeds/rollout.mp4",
                    None,
                    "Paint · cumulative note",
                    "The controller receives no paint-specific correction before this rollout.",
                ),
            ],
            sources=[
                scope,
                REPORTS / "paint-rollouts/index.html",
                REPORTS / "direct-visual-controller/index.html",
                Path("runs/ordering-curriculum-v1/index.html"),
            ],
        ),
        dict(
            id="contrast",
            title="Can visual history separate two people?",
            question="The instruction, room and objects can be identical even when the two people want opposite actions.",
            text="In the original coffee-to-packing study, joint success across six unfamiliar-item pairs was 0/6 with no history, 2/6 with direct replay, 0/6 with an incremental note and 1/6 with the full-history note. The same three layouts recurred. The four other decision families then contributed eight disagreement pairs. Direct replay passed 4/8, the full-history note 2/8 and the incremental note and empty memory 0/8.",
            finding="A camera readback and factual-caption diagnostic helped the green-book profile on both desk trials. In the jar task, directing attention to inspection timing still left the controller loading a blank. A separate two-layout packing pilot found 4/4 individual matches for replay, a VLM correction predictor and a competing-explanations note. Two layouts left little room to distinguish them. The larger packing comparison in this guide tests that result against new layouts and new teaching histories.",
            films=[
                (
                    REPORTS / "packing-memory-comparison/east-print-predictor.html",
                    0,
                    "Pilot · correction predictor",
                    "Astra scores simulated candidate arrangements, then executes the program for its choice.",
                ),
                (
                    REPORTS / "packing-memory-comparison/east-print-replay.html",
                    0,
                    "Pilot · direct replay",
                    "Same person and shelf, controller uses the teaching history.",
                ),
                (
                    REPORTS / "four-decisions/trials/workspace-trials-contrast-b-replay.html",
                    0,
                    "Early desk transfer · replay",
                    "This version opposed the marked project and a specific green project. Color and title moved together.",
                ),
            ],
            sources=[
                REPORTS / "keepsake-tiers/index.html",
                REPORTS / "four-decisions/index.html",
                REPORTS / "replay-diagnosis/index.html",
                REPORTS / "packing-memory-comparison/index.html",
            ],
        ),
        dict(
            id="load",
            title="When does a long replay history break down?",
            question="Keep one relevant correction and add up to 420 recorded corrections from other tasks. Vary where the relevant visit appears.",
            text="With one relevant visit the five-task comparison matched 24/30 individual preferences. At +420 the original first/middle/last positions matched 25/30; the later randomized-position sweep matched 22/30. Each decision used one scene per task. Each teaching visit was compressed into one four-panel camera sheet, and most conditions also included the household command. This tested a structured synthetic history, rather than a month of continuous video.",
            finding="There was no common, monotonic breakdown across tasks. In the original work-priority packing example below, the same background order with eight added visits led Astra to protect the family card. With 100 it protected the work proof. Ten of 36 fresh repeats on identical packets changed the selected object. The additional visits also change their mix, so this example cannot isolate a benefit from adding more history.",
            films=[
                (
                    load / "8/middle/b/execution.mp4",
                    None,
                    "Work-priority packing · 8 added visits",
                    "The family item gets the sleeve.",
                ),
                (
                    load / "100/middle/b/execution.mp4",
                    None,
                    "Work-priority packing · 100 added visits",
                    "The work proof gets the sleeve on this draw.",
                ),
            ],
            sources=[
                REPORTS / "replay-load/index.html",
                REPORTS / "replay-load/observations.csv",
                REPORTS / "replay-load/randomized.csv",
                REPORTS / "replay-load-diagnostic/index.html",
                load / "8/middle/b/controller/input.json",
                load / "8/middle/b/controller/reply.json",
                load / "100/middle/b/controller/reply.json",
            ],
        ),
    ]
