"""Free bounded Python controller for the Harbor Run simulation."""

import argparse

import numpy as np

from tools.accessible_game import COMMANDS, Game, MOTOR, OBJECTS, OUT
from visual_prefs.cartesian_camera import DepthView
from visual_prefs.cartesian_program import execute
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_study import save
from visual_prefs.native_suite_env import pose_path
from visual_prefs.program_study import pixel_ruler

ROOT = OUT / "code"
PROMPT = """Operate the simulated Franka from two 640x480 images, overhead metric then oblique agent. White grid lines on metric are 25 mm apart on the table (+x right, +y up); cyan ticks label image pixels. Decide your own actions. Write a short Python program as {"program":"..."}, or ask one short question if needed. surface("metric",u,v) measures visible [x,y,z] in millimetres from the overhead snapshot at an integer pixel. carry(source,target) executes a generic top-down pinch-and-carry, using source=[x,y,z] at the TOP of a flat-sided object's grip or central board handle and target=[x,y,z] at the desired SUPPORT surface. It pinches 15 mm below the source top, lifts, transports level and releases 19 mm above support. Contacts and friction carry objects. Choose all sources, targets, ordering and number of moves. Coordinates are free. Each snapshot is fixed at program start. Use assignments, indexing/slicing, local functions, if/else, for over lists or range, arithmetic, print, round, len, min, max, abs. No imports or attributes. Up to eight carries. Measurements are available directly inside the code."""
PREFIX = """def carry(source,target):
    return move(source[0],source[1],source[2],target[0],target[1],target[2],0)
"""


def trial(seed, phase, arm):
    dest = ROOT / f"{phase}-{seed}-{arm}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "result.json").is_file():
        return
    cmd = MOTOR[seed] if phase == "motor" else COMMANDS["teach" if phase == "recall" else phase]
    note = (ROOT / "note.txt").read_text() if arm == "matched" else ""
    sim = Game(seed, cmd)
    sim.record_review_states = True
    try:
        sim.record(dest)
        images = sim.observe(dest / "camera")
        pixel_ruler(images)
        sensor = DepthView(sim)
        sensor.sample("metric", 0, 0)
        sensor.sample("agent", 0, 0)
        reply = Experiment(dest, 1).ask(
            dest / "policy", PROMPT, {"task": cmd, "personal_note": note}, images
        )
        log = []

        def drive(x, y, z, a, b, c, pad):
            if (
                not all(-250 <= v <= 250 for v in (x, y, a, b))
                or not 16 <= z <= 78
                or not -5 <= c <= 65
                or pad != 0
            ):
                raise ValueError("Target outside tabletop carry bounds")
            log.append([x, y, z, a, b, c])
            pose_path(
                sim, (x, y), (a, b), z - 15, release_height=max(3, c + 19), open_gap=55, lift=105
            )
            return sim.state().tolist()

        source = reply.get("program", "")
        (dest / "program.py").write_text(source)
        try:
            outcome = execute(
                PREFIX + source,
                move=drive,
                surface=sensor.sample,
                state=lambda: sim.state().tolist(),
                max_moves=8,
            )
        except ValueError as e:
            outcome = {"error": str(e)}
        sim.advance(150)
        sim.observe(dest / "end")
        save(
            dest / "result.json",
            dict(
                command=cmd,
                reply=reply,
                moves=log,
                execution=outcome,
                final_poses={n: sim.d.body(n).xpos.tolist() for n in OBJECTS},
                score=sim.score(),
            ),
        )
        if phase == "teach":
            np.savez(
                dest / "terminal.npz",
                qpos=sim.d.qpos,
                qvel=sim.d.qvel,
                ctrl=sim.d.ctrl,
                initial=np.array([sim.initial[n] for n in OBJECTS]),
            )
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("motor", "recall", *COMMANDS))
    p.add_argument("arm", choices=("matched", "empty"))
    p.add_argument("seeds", type=int, nargs="+")
    a = p.parse_args()
    for seed in a.seeds:
        trial(seed, a.phase, a.arm)
