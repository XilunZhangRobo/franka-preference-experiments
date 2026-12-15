"""Run a single developmental sample-comparison trial and archive what the robot saw."""

import argparse
import ast
from pathlib import Path

from visual_prefs.accessible_fabric import SampleTable
from visual_prefs.accessible_fabric_correction import slide
from visual_prefs.interaction_astra import AstraSession
from visual_prefs.interaction_study import save

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/accessible_fabric"
INSTRUCTION = (
    "Operate the simulated Franka. The images are a metric overhead view followed by an "
    "oblique view. Use the calibrated transport function place(sample, slot, inset_mm). "
    "The six tabbed cards in the opening overhead view are numbered 0,1,2 left to right "
    "in the row nearer the robot (bottom of that view), then 3,4,5 in the other row. "
    "The counter at the top has slots 0,1,2 from left to right. The last argument is the "
    "distance to slide the card farther into the slot after lowering it, in whole mm "
    "from 0 to 38. The fingers and the boards move with contacts and gravity. "
    "Return a JSON object with a program string containing up to three Python calls to "
    'place with integer arguments, or {"done":true}. You can inspect the next camera '
    "views after each program. Use at most four programs."
)
COMMAND = {
    "teach": "Set out three fabric samples on the counter so I can choose between them.",
    "transfer": "Set out three paper finishes on the counter so I can choose between them.",
    "exception": "Set out three paper samples on the counter so I can copy their order numbers.",
}


def parse(source):
    body = ast.parse(source).body
    if not 1 <= len(body) <= 3:
        raise ValueError("A program must contain one to three calls")
    commands = []
    for stmt in body:
        node = stmt.value if isinstance(stmt, ast.Expr) else None
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "place"
            and not node.keywords
            and len(node.args) == 3
            and all(isinstance(a, ast.Constant) and type(a.value) is int for a in node.args)
        ):
            raise ValueError("Use place(sample,slot,inset_mm) with integer literals")
        sample, slot, inset = [a.value for a in node.args]
        if sample not in range(6) or slot not in range(3) or inset not in range(39):
            raise ValueError("Transport argument outside supported range")
        commands.append((sample, slot, inset))
    return commands


def score(rows, stage):
    shown = [r for r in rows if r["on_counter"]]
    slots = [round(r["position"][0] / 0.139) for r in shown]
    completed = (
        len(shown) == 3
        and set(slots) == {-1, 0, 1}
        and all(r["face_px"] >= 800 and r["pinched"] for r in shown)
    )
    matched = all(
        r["label_px"] >= 800 if stage == "exception" else r["label_px"] <= 70 for r in shown
    )
    return dict(rows=rows, completed=completed, preference_match=bool(completed and matched))


def trial(stage, memory, *, revised=False):
    task = "teach" if stage == "recall" else stage
    seed = 203 if task == "teach" else 204
    if memory == "mask-note":
        if stage == "teach":
            raise ValueError("The loose-mask note is only used in the post-hoc paper probes")
        folder = OUT / "loose-covers/trials" / f"{stage}-{memory}"
        note = (OUT / "loose-covers/episode/visual-audit/note.md").read_text()
    else:
        folder = OUT / "trials" / f"{stage}-{memory}"
        note = (OUT / "teaching-note.md").read_text() if memory == "note" else ""
    if revised:
        folder = OUT / "adjusted-motor/trials" / f"{stage}-{memory}"
    folder.mkdir(parents=True, exist_ok=False)
    sim = SampleTable(seed, task != "teach")
    sim.command = COMMAND[task]
    history = []
    try:
        sim.record(folder)
        for i in range(4):
            turn = folder / f"turn-{i + 1:02d}"
            images = sim.observe(turn / "before")
            context = dict(command=sim.command, personal_note=note, previous_turns=history)
            reply = AstraSession(turn / "session", timeout=180, retries=0).ask(
                INSTRUCTION, context, images
            )
            save(turn / "reply.json", reply)
            if reply == {"done": True}:
                break
            if set(reply) != {"program"} or not isinstance(reply["program"], str):
                raise ValueError("Invalid motor response")
            src = reply["program"]
            (turn / "executed.py").write_text(src)
            try:
                commands = parse(src)
            except (SyntaxError, ValueError) as err:
                history.append(dict(program=src, feedback=str(err)))
                continue
            motions = []
            for sample, slot, inset in commands:
                motions.append(sim.place_sample(sample, slot, inset))
            save(turn / "motion.json", motions)
            history.append(dict(program=src, feedback=f"Executed {len(commands)} transport calls."))
        result = score(sim.evaluate(folder), stage)
        save(folder / "score.json", result)
        if stage == "teach" and result["completed"] and not result["preference_match"]:
            correction = folder / "correction"
            correction.mkdir()
            (correction / "before.png").write_bytes((folder / "observer.png").read_bytes())
            events = []
            for row in result["rows"]:
                if row["on_counter"] and row["label_px"] > 70:
                    events.append(slide(sim, row["sample"]))
            save(correction / "hand.json", events)
            save(correction / "score.json", score(sim.evaluate(correction), stage))
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*COMMAND, "recall"))
    p.add_argument("memory", choices=["empty", "note", "mask-note"])
    p.add_argument("--adjusted-motor", action="store_true")
    a = p.parse_args()
    trial(a.stage, a.memory, revised=a.adjusted_motor)
