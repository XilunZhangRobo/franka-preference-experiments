"""Fresh Astra programs, silent physical correction and paired transfer."""

import argparse
import ast
from pathlib import Path

import numpy as np

from visual_prefs.accessible_coffee import CoffeeTable
from visual_prefs.cartesian_program import execute
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_study import save
from visual_prefs.program_study import pixel_ruler

OUT = Path("runs/accessible-coffee")
PROMPT = """Operate the simulated Franka from two RGB views, overhead then oblique. Write a short complete Python program in a JSON object with the field program. grip() pinches the fixture-centered wooden grip and raises the object. travel(x,y) moves the held object level in a straight horizontal segment to any reachable tabletop XY in millimetres. set_down() lowers and opens at the current XY. All segments execute in order. The overhead white grid is in millimetres (+x right, +y up), the cyan rulers mark pixels. Decide your own route. You may use local variables, lists, indexing, arithmetic and bounded for loops. The reachable workspace for travel is -245 to +245 mm in x and -225 to +190 mm in y. At most 12 operations. Return a question instead if one is necessary."""
PREFIX = """def grip():
    move(0,0,0,0,0,0,0)
def travel(x,y):
    move(1,x,y,0,0,0,0)
def set_down():
    move(2,0,0,0,0,0,0)
"""
MOTOR = {
    31: ("coffee", "Bring my coffee to the coaster."),
    34: (
        "watering",
        "Take the watering can along the front edge of the table before setting it on the mat.",
    ),
    35: ("coffee", "Bring my coffee to the coaster."),
    32: (
        "watering",
        "Take the watering can along the front edge of the table before setting it on the mat.",
    ),
}
CASES = {
    "recall": ("coffee", 41),
    "teach": ("coffee", 41),
    "transfer": ("watering", 62),
    "dry": ("cloth", 72),
}


def trial(phase, arm, seed, *, passive_replay=False, guarded_replay=False, scripted=None):
    kind, cmd = MOTOR[seed] if phase == "motor" else (CASES[phase][0], None)
    sim = CoffeeTable(kind, seed, participant=phase == "teach" and not passive_replay)
    cmd = cmd or sim.command
    f = OUT / f"{phase}-{seed}-{arm}"
    sim.measure_gap = True
    source_folder = f
    if guarded_replay:
        f = source_folder / "guarded-replay"
    if scripted:
        f = OUT / "calibration" / (scripted + ("-passive" if passive_replay else "-active"))
    if passive_replay and not scripted:
        f = source_folder / "passive-replay"
    f.mkdir(parents=True, exist_ok=True)
    if (f / "result.json").exists():
        raise FileExistsError(f"Completed trial: {f}")
    sim.record_review_states = True
    moves = []
    commands = []
    xy = np.array(sim.scene.pickup) * 1000

    def waypoint(z, gap):
        sim.move([*xy, z, 0, 0, 0, gap])

    def operation(mode, x, y, *unused):
        nonlocal xy
        if not -245 <= x <= 245 or not -225 <= y <= 190:
            raise ValueError("Destination outside tabletop workspace")
        sim.remaining = []
        for future in commands[len(moves) :]:
            if future[0] == 1:
                sim.remaining.append(np.array(future[1:3]) / 1000)
            elif future[0] == 2:
                break
        h = sim.scene.grip_mm
        if mode == 0:
            xy = np.array(sim.scene.pickup) * 1000
            for z, g in [(155, 58), (h, 58), (h, 0), (155, 0)]:
                waypoint(z, g)
        elif mode == 1:
            xy = np.array([x, y], float)
            waypoint(155, 0)
        elif mode == 2:
            for z, g in [(h + 6, 0), (h + 6, 58), (155, 58)]:
                waypoint(z, g)
        else:
            raise ValueError("Unexpected operation")
        moves.append([mode, *xy])

    try:
        sim.record(f)
        images = sim.observe(f / "before")
        pixel_ruler(images)
        context = dict(
            command=cmd,
            fixture_xy_mm=xy.round(2).tolist(),
            round_mat_center_xy_mm=(sim.scene.photo_goal[:2] * 1000).round(2).tolist(),
        )
        if arm == "historical":
            context["personal_note"] = Path(
                "runs/approved-capability/coffee/rust-audit/personal-note.md"
            ).read_text()
        if arm == "note":
            context["personal_note"] = (OUT / "note.txt").read_text()
        scripted_code = (
            "grip()\n"
            + ("travel(192, -65)\ntravel(-167, -65)\n" if scripted == "bypass" else "")
            + "travel(-167,101)\nset_down()"
        )
        reply = (
            {"program": scripted_code}
            if scripted
            else (
                {"program": (source_folder / "generated.py").read_text()}
                if passive_replay or guarded_replay
                else Experiment(f, 1).ask(f / "controller", PROMPT, context, images)
            )
        )
        code = reply.get("program", "")
        (f / "generated.py").write_text(code + "\n")
        try:
            if any(
                isinstance(n, ast.Name) and n.id in {"move", "surface", "state"}
                for n in ast.walk(ast.parse(code))
            ):
                raise ValueError("Unadvertised function")
            execute(
                PREFIX + code,
                move=lambda *v: commands.append(v),
                surface=lambda *a: None,
                state=lambda: [],
            )
            execution = execute(
                PREFIX + code, move=operation, surface=lambda *args: None, state=lambda: []
            )
        except (SyntaxError, ValueError) as e:
            execution = {"error": str(e)}
        sim.advance(350)
        score = sim.outcome()
        sim.observe(f / "after")
        save(
            f / "result.json",
            dict(
                command=cmd,
                kind=kind,
                seed=seed,
                moves=moves,
                execution=execution,
                score=score,
                intervention=sim.response.events if sim.response else [],
                actual_trace=sim.trace,
            ),
        )
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["motor", *CASES])
    p.add_argument("arm", choices=["empty", "note", "historical"])
    p.add_argument("seed", type=int)
    p.add_argument(
        "--passive-replay",
        action="store_true",
        help="Execute the existing program with the person passive, without a model call.",
    )
    p.add_argument("--guarded-replay", action="store_true")
    p.add_argument("--scripted", choices=["crossing", "bypass"])
    a = p.parse_args()
    trial(
        a.phase,
        a.arm,
        a.seed,
        passive_replay=a.passive_replay,
        guarded_replay=a.guarded_replay,
        scripted=a.scripted,
    )
