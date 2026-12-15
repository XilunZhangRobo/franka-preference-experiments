"""Fresh Astra-written programs for ordinary jar batches; no private scorer in the packet."""

import argparse
import ast

from tools.accessible_jars import COMMANDS, OUT, measured, register
from tools.approved_fabric_preserve_score import JarScore, contacts
from visual_prefs.accessible_jars import TEACH_SEED, TRANSFER_SEED, JarTable
from visual_prefs.accessible_jars_response import inspect
from visual_prefs.interaction_astra import AstraSession
from visual_prefs.interaction_study import save

INSTRUCTION = (
    "Operate the simulated Franka using the two current camera views (metric overhead, then oblique). "
    "The six jars on the left are numbered 0,1,2 from left to right in the top row in the "
    "overhead view and 3,4,5 in the lower row. The printed seals have the same numbering "
    "within the right-hand six-position dispenser; a seal may already be on a jar. "
    "place(seal_id,jar_id) transports a printed seal by its tab to a jar lid. "
    "lift(jar_id,height_mm,seconds) grasps the jar, raises it 10 to 110 mm, holds for "
    "0 to 3 seconds, and returns it to its place. Objects move under contact and gravity. "
    "You decide which operations to use, their arguments, and their order. Return a JSON "
    "object with a program string containing Python calls, integer or decimal arguments, "
    "and optional for loops over ranges or integer lists. You will see updated views "
    'after a program. Return {"done":true} when finished. Up to four programs.'
)


def execute(source, place, lift):
    tree = ast.parse(source)
    allowed = (
        ast.Module,
        ast.Expr,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Store,
        ast.Constant,
        ast.For,
        ast.List,
        ast.Tuple,
        ast.BinOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"Unsupported statement {type(node).__name__}")
        if isinstance(node, ast.Constant) and (
            type(node.value) not in (int, float) or abs(node.value) > 200
        ):
            raise ValueError("Expected ordinary small numeric arguments")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name) or node.func.id not in {"range", "place", "lift"}
        ):
            raise ValueError("Only place, lift and range are available")
        if isinstance(node, ast.For) and (
            not isinstance(node.target, ast.Name) or node.target.id in {"range", "place", "lift"}
        ):
            raise ValueError("Invalid loop variable")
    # Expand the motor calls first so malformed code cannot move a partial batch.
    calls = []

    def add(fn, *args):
        if len(calls) >= 16:
            raise ValueError("At most 16 actions per program")
        if fn == "place":
            if len(args) != 2 or any(type(a) is not int or a not in range(6) for a in args):
                raise ValueError("Invalid seal or jar ID")
        elif (
            len(args) != 3
            or type(args[0]) is not int
            or args[0] not in range(6)
            or not 10 <= args[1] <= 110
            or not 0 <= args[2] <= 3
        ):
            raise ValueError("Invalid lift arguments")
        calls.append((fn, args))

    def bounded_range(*args):
        r = range(*args)
        if len(r) > 12:
            raise ValueError("Range too long")
        return r

    if sum(isinstance(n, ast.For) for n in ast.walk(tree)) > 3:
        raise ValueError("Too many loops")
    exec(
        compile(tree, "<robot program>", "exec"),
        {
            "__builtins__": {},
            "range": bounded_range,
            "place": lambda *a: add("place", *a),
            "lift": lambda *a: add("lift", *a),
        },
    )
    for name, args in calls:
        (place if name == "place" else lift)(*args)
    return len(calls)


def run(stage, arm):
    seed = TEACH_SEED if stage in ("teach", "recall", "explicit") else TRANSFER_SEED
    folder = OUT / "trials" / f"{stage}-{arm}"
    if stage == "teach":
        folder = folder.with_name(folder.name + "-after-placement")
    if arm == "timing-note":
        folder = OUT / "timing-diagnostic/trials" / f"{stage}-{arm}"
        note = (OUT / "timing-diagnostic/audit/note.md").read_text()
    else:
        note = (OUT / "audit/note.md").read_text() if arm == "note" else ""
    folder.mkdir(parents=True, exist_ok=False)
    sim = JarTable(seed)
    checker = JarScore(sim)
    sim.observe_step = checker.sample
    events = []
    actions = []

    def place(src, dst):
        row = dst // 3
        name = f"seal{src // 3}_{src % 3}"
        prior = checker.placements(contacts(sim))
        target = f"jar{row}_{dst % 3}"
        candidates = [
            n
            for n, v in prior.items()
            if n.startswith(f"jar{row}_") and v["matching"] and n != target
        ]

        def cue():
            if (
                stage != "teach"
                or not candidates
                or target in prior
                or any(e["design_row"] == row for e in events)
            ):
                return
            if any(n in checker.inspected for n in candidates):
                return
            landed = checker.placements(contacts(sim)).get(target, {})
            if not landed.get("matching") or landed.get("seal") != name:
                return
            jar = candidates[0]
            result = inspect(sim, jar, prior[jar]["seal"])
            result.update(
                design_row=row,
                trigger_seal=name,
                target_jar=target,
                trigger="physical completion of a second matching jar before either first inspection",
            )
            events.append(result)
            save(folder / "human-response.json", events)

        sim.place(src, dst)
        actions.append(dict(operation="place", args=[src, dst], end=float(sim.d.time)))
        cue()

    def lift(n, h, t):
        sim.lift(n, h, t)
        actions.append(dict(operation="lift", args=[n, h, t], end=float(sim.d.time)))

    try:
        sim.record(folder)
        history = []
        for i in range(4):
            turn = folder / f"turn-{i + 1:02d}"
            images = sim.observe(turn / "before")
            context = dict(command=COMMANDS[stage], personal_note=note, previous_turns=history)
            reply = AstraSession(turn / "session", timeout=180, retries=0).ask(
                INSTRUCTION, context, images
            )
            save(turn / "reply.json", reply)
            if reply == {"done": True}:
                break
            if set(reply) != {"program"} or not isinstance(reply["program"], str):
                raise ValueError("Invalid policy packet")
            source = reply["program"]
            (turn / "executed.py").write_text(source)
            start = len(sim.log)
            try:
                count = execute(source, place, lift)
                feedback = f"Executed {count} operations."
            except (ValueError, NameError, TypeError, SyntaxError) as err:
                feedback = str(err)
            history.append(dict(program=source, feedback=feedback))
            save(turn / "motion.json", sim.log[start:])
        sim.park()
        sim.advance(250)
        sim.observe(folder / "after")
        score = measured(sim, checker, stage == "approved")
        save(folder / "actions.json", actions)
        save(folder / "score.json", score)
    finally:
        sim.close()
    register(folder, seed, f"{stage} {arm}", COMMANDS[stage])
    print(stage, arm, score["labels_complete"], score["preference_match"], len(events), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=COMMANDS)
    p.add_argument("arm", choices=["empty", "note", "timing-note"])
    a = p.parse_args()
    run(a.stage, a.arm)
