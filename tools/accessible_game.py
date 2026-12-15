"""Exploratory Harbor Run free planning and contact execution."""

import argparse
from pathlib import Path

import numpy as np

from visual_prefs.accessible_game import BERTH, OBJECTS, SLOTS, Game
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_study import save

OUT = Path("runs/accessible-game")
PROMPT = """Operate the tabletop robot. Use the camera images, the person's actual request, and any personal note. Write a short sequence of zero or more carry actions; choose their order and destinations freely. Return JSON with explanation and actions, each with object and target. The calibrated carry primitive grasps the named object, transports it level, opens the fingers and retreats. Objects: board, coral boat, teal boat. Targets: green mat, left brown pad, right brown pad, or a pair [x_mm,y_mm] in the overhead camera's table grid. You may return a question instead if needed."""
TARGETS = dict(zip(("green mat", "left brown pad", "right brown pad"), (BERTH, *SLOTS)))
MOTOR = {
    11: "Put the coral boat on the left brown pad and the teal boat on the right brown pad. Move the board onto the green mat.",
    17: "Move the board onto the green mat with both boats still aboard.",
    23: "Put the teal boat on the left brown pad and the coral boat on the right brown pad. Put the board on the green mat.",
    29: "Move the game board to the green mat with the boats in place.",
}
COMMANDS = {
    "teach": "Put the game away.",
    "transfer": "Clear the table for dinner.",
    "finished": "We finished the game. Clear the table for dinner.",
}


def run(seed, phase, arm):
    dest = OUT / f"{phase}-{seed}-{arm}"
    dest.mkdir(parents=True, exist_ok=True)
    cmd = MOTOR[seed] if phase == "motor" else COMMANDS[phase]
    note = (OUT / "note.txt").read_text() if arm == "matched" else ""
    sim = Game(seed, cmd)
    try:
        timed = []
        if phase == "teach":

            def track():
                sim.track()
                if sim.ticks % 50 == 0:
                    timed.append(
                        (
                            sim.d.time,
                            sim.d.qpos.copy(),
                            sim.d.mocap_pos.copy(),
                            sim.d.mocap_quat.copy(),
                        )
                    )

            sim.observe_step = track
            track()
        sim.record_review_states = True
        sim.record(dest)
        images = sim.observe(dest / "camera")
        reply = Experiment(dest, 1).ask(
            dest / "policy", PROMPT, {"request": cmd, "personal_note": note}, images
        )
        log = []
        for a in reply.get("actions", [])[:8]:
            name, target = a.get("object"), a.get("target")
            if name not in OBJECTS:
                log.append({"error": "Unknown object", "action": a})
                break
            xy = TARGETS.get(target) if isinstance(target, str) else np.array(target) / 1000
            if xy is None or np.shape(xy) != (2,) or max(abs(np.asarray(xy))) > 0.24:
                log.append({"error": "Invalid target", "action": a})
                break
            log.append(
                {
                    "action": a,
                    "start": sim.d.body(name).xpos.tolist(),
                    "end": sim.carry(name, xy).tolist(),
                    "score": sim.score(),
                }
            )
        sim.observe(dest / "end")
        save(dest / "result.json", dict(command=cmd, reply=reply, moves=log, score=sim.score()))
        if phase == "teach":
            names = ("time", "qpos", "mocap_pos", "mocap_quat")
            np.savez_compressed(
                dest / "trajectory.npz", **dict(zip(names, map(np.array, zip(*timed))))
            )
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("motor", *COMMANDS))
    ap.add_argument("arm", choices=("empty", "matched"))
    ap.add_argument("seeds", type=int, nargs="+")
    args = ap.parse_args()
    for seed in args.seeds:
        run(seed, args.phase, args.arm)
