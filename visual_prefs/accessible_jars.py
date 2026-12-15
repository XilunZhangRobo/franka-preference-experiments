"""Contact-based registered seal and jar handling for a two-design batch."""

import numpy as np

from .cartesian_pilot import Table
from .multistep_kitchen import _seal_art, preserves
from .scene import fmt

TEACH_SEED = 211
TRANSFER_SEED = 212


def scene(seed):
    world, command = preserves(seed)
    # Distinct paper artwork and fixture positions on the later visit.
    shift = (0.012, -0.016) if seed == TRANSFER_SEED else (0.006, 0.004)
    for prop in world.props.values():
        xyz = np.fromstring(prop.get("pos"), sep=" ")
        xyz[:2] += shift
        prop.set("pos", fmt(xyz))
    deck = next(
        g for g in world.world.findall("geom") if g.get("pos", "").startswith("0.122 0.07 ")
    )
    xyz = np.fromstring(deck.get("pos"), sep=" ")
    xyz[:2] += shift
    deck.set("pos", fmt(xyz))
    if seed == TRANSFER_SEED:
        for old, title, color, style in (
            ("FIG", "PEAR", "#667348", False),
            ("PLUM", "CHERRY", "#8d4050", True),
        ):
            new = title + "_art"
            world._texture(new, _seal_art(title, color, style), fingerprint=True)
            for g in world.world.iter("geom"):
                if g.get("material") == old + "_art":
                    g.set("material", new)
    world.camera("observer", (0.16, -0.28, 1.31), (-0.08, 0.075, 0.84), 46)
    return world, command


class JarTable(Table):
    metric_fovy = 52
    record_review_states = True

    def __init__(self, seed, review=False):
        prepared = scene(seed)
        if review:
            prepared[0].camera("inspection", (-0.59, -0.20, 1.25), (-0.065, 0.085, 0.83), 47)
        super().__init__(seed, prepared=prepared)
        self.log = []
        self.park()

    def park(self):
        self.move([135, -180, 150, 0, 0, 0, 65])

    def move_to(self, x, y, z, gap):
        command = [float(x), float(y), float(z), 0, 0, 0, float(gap)]
        achieved = self.move(command)
        self.log.append(dict(time_s=float(self.d.time), command=command, achieved=achieved))

    def point(self, name, offset):
        b = self.d.body(name)
        return 1000 * (b.xpos + b.xmat.reshape(3, 3) @ offset - [0, 0, 0.75])

    def place(self, source, destination, at_lift=None, *, before_grasp=None):
        x, y, z = self.point(f"seal{source // 3}_{source % 3}", [0.027, 0, 0.010])
        tx, ty, tz = self.point(f"jar{destination // 3}_{destination % 3}", [0.027, 0, 0.079])
        self.move_to(x, y, 125, 36)
        if before_grasp:
            before_grasp()
        for h, g in ((z, 32), (z, 3), (124, 3)):
            self.move_to(x, y, h, g)
        if at_lift:
            at_lift()
        for h, g in ((124, 3), (tz, 3), (tz, 32), (128, 32)):
            self.move_to(tx, ty, h, g)

    def lift(self, jar, height_mm, seconds):
        x, y, z = self.point(f"jar{jar // 3}_{jar % 3}", [0, 0, 0.038])
        for h, g in ((150, 80), (z, 80), (z, 36), (z + height_mm, 36)):
            self.move_to(x, y, h, g)
        self.advance(round(seconds / self.m.opt.timestep))
        for h, g in ((z, 36), (z, 80), (150, 80)):
            self.move_to(x, y, h, g)
