"""Replay archived actuator targets and verify support and release at the endpoint."""

import argparse
from pathlib import Path

import numpy as np

from visual_prefs.interaction_study import load, save
from visual_prefs.multistep import MultistepTable


def score(folder, out):
    manifest = load(folder / "scene.json")
    sim = MultistepTable(manifest["family"], manifest["seed"])
    cups = {sim.m.body(f"cup{i}").id: f"cup{i}" for i in range(3)}
    coasters = {sim.m.geom(f"coffee_coaster{i}").id: i for i in range(3)}
    first_off = {}
    bilateral = set()
    stage = [0, 0]

    def contact_sets():
        support = {name: set() for name in cups.values()}
        fingers = {name: set() for name in cups.values()}
        for contact in sim.d.contact:
            if contact.dist > 0:
                continue
            for a, b in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                name = cups.get(sim.m.geom_bodyid[a])
                if name is None:
                    continue
                if b in coasters:
                    support[name].add(coasters[b])
                body = sim.m.geom_bodyid[b]
                if body in sim.fingers:
                    fingers[name].add(body)
        return support, fingers

    def observe():
        sim.intervention.step()
        _, fingers = contact_sets()
        for name, touch in fingers.items():
            z = sim.d.body(name).xpos[2]
            if touch == sim.fingers and z > sim.initial[name][2] + 0.015:
                bilateral.add(name)
            if z < sim.scene.table_z - 0.05 and name not in first_off:
                first_off[name] = dict(turn=stage[0], move=stage[1], t_s=round(sim.d.time, 3))

    sim.observe_step = observe
    try:
        for turn in sorted(folder.glob("turn-*/motion.json")):
            stage[0] = int(turn.parent.name.split("-")[1])
            for stage[1], point in enumerate(load(turn), 1):
                reached = sim.move(point["command"])
                if not np.allclose(reached, point["achieved"], rtol=0, atol=0.011):
                    raise ValueError(f"Motor replay diverged at {stage}")
        sim.advance(250)
        terminal = load(folder / "terminal-props.json")
        for name, prop in terminal.items():
            if not np.allclose(sim.d.body(name).xpos, prop["final_xyz_m"], rtol=0, atol=1e-6):
                raise ValueError(f"Terminal pose differs: {name}")
        supports, fingers = contact_sets()
        cups_at_end = {
            name: dict(
                lifted_with_two_fingers=name in bilateral,
                supporting_coasters=sorted(supports[name]),
                gripper_released=not fingers[name],
                upright=bool(sim.d.body(name).xmat[8] > 0.98),
            )
            for name in cups.values()
        }
        save(
            out,
            dict(
                replay_matches_recorded_waypoints_and_terminal_positions=True,
                cups=cups_at_end,
                first_fell_below_table=first_off,
                tray_displacement_mm=(
                    1000 * (sim.d.body("serving_tray").xpos - sim.initial["serving_tray"])
                )
                .round(1)
                .tolist(),
                human_response=sim.intervention.events,
            ),
        )
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    score(args.trial, args.out)
