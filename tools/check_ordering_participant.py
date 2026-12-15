"""Mechanically exercise both silent response types on a deliberately reversed row."""

import argparse
from pathlib import Path

import mujoco

from tools.ordering_participant import respond
from visual_prefs.accessible_shelf import SHELF_TOP, SHELF_Y, ShelfTable
from visual_prefs.interaction_study import save
from visual_prefs.ordering_scenes import OrderingTable


def check(kind, destination):
    # This is a response fixture, not a robot-policy trial. Put the active items
    # at the far end to exercise travel across the whole row.
    sim = (
        ShelfTable("records", 203)
        if kind == "records"
        else OrderingTable(kind, 203, active_slots=(1, 3))
    )
    root = destination / kind
    root.mkdir(parents=True, exist_ok=False)
    active = {sim.scene.played} if kind == "records" else sim.scene.current_reads
    try:
        order = sorted(active) + sorted(set(sim.names) - active)
        for name, x in zip(order, sim.scene.slots, strict=True):
            joint = sim.m.body(name).jntadr[0]
            addr = sim.m.jnt_qposadr[joint]
            vel = sim.m.jnt_dofadr[joint]
            sim.d.qpos[addr : addr + 7] = [x, SHELF_Y, SHELF_TOP + 0.0002, 1, 0, 0, 0]
            sim.d.qvel[vel : vel + 6] = 0
        mujoco.mj_forward(sim.m, sim.d)
        sim.advance(200)
        for name, correct in (("exchange", False), ("inspect", True)):
            out = root / name
            out.mkdir()
            sim.record(out)
            frames = respond(sim, out / "frames", active, already_correct=correct)
            if len(frames) != (3 if correct else 1 + 6 * len(active)):
                raise RuntimeError("Returned observations disagree with the exchange count")
            sim.close()
            sim.writer = sim.renderer = None
        save(
            root / "check.json",
            {"seed": 203, "active": sorted(active), "initial_x_order": order, "passed": True},
        )
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("records", "folders", "seeds", "paints"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(args.kind, args.out)
