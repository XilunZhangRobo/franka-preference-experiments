"""Contact-driven implementations of the five original household tasks."""

from importlib import import_module

from .cartesian_pilot import BOUNDS, Table

LIMITS = BOUNDS.copy()
LIMITS[:3] = [[-370, 370], [-300, 275], [2, 275]]
FAMILIES = ("swatches", "labels", "books", "photo", "game")
SEEDS = {"teach": 121, "transfer": 203, "exception": 407}


def family_module(family):
    if family not in FAMILIES:
        raise ValueError(family)
    return import_module(
        ".native_" + ("craft" if family in ("labels", "swatches") else family), __package__
    )


class NativeTable(Table):
    metric_fovy = 48

    def __init__(self, family, phase, seed):
        self.family, self.phase, self.seed = family, phase, seed
        self.module = family_module(family)
        self.history = {}
        if family in ("labels", "swatches"):
            prepared = self.module.build(family, phase, seed)
        else:
            prepared = self.module.build(phase, seed)
        super().__init__(seed, prepared=prepared)
        self.free_bodies = {
            self.m.body(name).id for name in self.names if self.m.body(name).jntnum[0] > 0
        }
        if hasattr(self.module, "observe"):
            self.observe_step = lambda: self.module.observe(self, phase)
            self.observe_step()

    def released(self):
        return not any(
            c.dist <= 0
            and bool(set(self.m.geom_bodyid[[c.geom1, c.geom2]]) & self.free_bodies)
            and bool(set(self.m.geom_bodyid[[c.geom1, c.geom2]]) & self.fingers)
            for c in self.d.contact
        )

    def metrics(self):
        return self.module.metrics(self, self.phase)


def pose_path(
    sim, source, destination, z_grip, *, release_height=None, open_gap=72, yaw=0, lift=80
):
    """Private reachability control only. The policy receives none of these coordinates."""
    x, y = source
    u, v = destination
    h = z_grip if release_height is None else release_height
    for xx, yy, zz, gap in [
        (x, y, lift, open_gap),
        (x, y, z_grip, open_gap),
        (x, y, z_grip, 0),
        (x, y, lift, 0),
        (u, v, lift, 0),
        (u, v, h, 0),
        (u, v, h, open_gap),
        (u, v, lift, open_gap),
    ]:
        sim.move([float(xx), float(yy), float(zz), 0, 0, yaw, gap])
