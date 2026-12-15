"""Coffee service and artwork clearance using broad, centered pinch grips.

Cup mesh, wedding photograph and landscape are existing original/provenanced
project assets. The oak carry yoke, roller grip, trivet and cloth carrier are
new analytic geometry in metres. Every carried object is a dynamic free body.
"""

import random

import numpy as np

from . import native_photo
from .accessible_coffee_clearance import SafeResponse, clearance, footprint
from .cartesian_pilot import Table
from .five_photo_game import print_art, surface, vessel
from .multistep_kitchen import _cup, _free, _setup, _solid
from .multistep_photo_intervention import CoffeeIntervention
from .native_suite_env import NativeTable

COMMANDS = {
    "coffee": "Bring my terracotta cup to the round coaster across from it.",
    "watering": "Put the watering can on the round mat.",
    "cloth": "Put the folded cloth on the round mat.",
}


def scene(kind, seed, *, wedding=True):
    from tools.multistep_watercolor_transfer import artwork

    s = _setup(standing=True)
    z = s.table_z
    rng = random.Random(seed)
    side = 1 if seed % 2 else -1
    x = side * 0.180
    y = rng.uniform(-0.024, 0.018)
    goal = (-x, y + 0.012)
    picture_y = y + 0.004
    if kind == "coffee" and seed in (84, 85):
        x, y, gx, gy, offset = {
            84: (-0.165, -0.053, 0.165, 0.058, 0.013),
            85: (0.170, 0.077, -0.170, -0.047, -0.016),
        }[seed]
        goal = (gx, gy)
        picture_y = (y + gy) / 2 + offset
    if kind == "coffee" and seed == 210:
        x, y = 0.192, 0.095
        goal = (-0.167, 0.101)
        picture_y = 0.106
    s.photo_goal = np.array([*goal, z + 0.003])
    if kind == "coffee":
        b = _cup(s, "cargo", (x, y, z + 0.0003), "#a5563f")
    else:
        b = _free(s, "cargo", (x, y, z + 0.0003))
        if kind == "watering":
            vessel(s, b, True)
            for i, g in enumerate(b.findall("geom")):
                _solid(g, 0.088 if i == 0 else 0.001)
        else:
            for i, tint in enumerate(("#476365", "#607b7b", "#92a5a1")):
                _solid(
                    s.box(b, (0, 0, 0.003 + i * 0.005), (0.079 - i * 0.002, 0.051, 0.006), tint),
                    0.009,
                )
    if kind == "coffee":
        _cup(s, "spare_cup", (x, -0.158, z + 0.0003), "#608480")
        _solid(s.cyl(s.world, (-x, -0.158, z + 0.002), 0.046, 0.004, "#827660"), 0)
    # Rigid serving yoke spans either rim; the dry item rests in a shallow caddy.
    h = 0.074 if kind != "cloth" else 0.026
    for dx in (-0.029, 0.029):
        _solid(s.box(b, (dx, 0, h - 0.008), (0.008, 0.014, 0.024), "#a17d53"), 0.0015)
    _solid(s.box(b, (0, 0, h + 0.001), (0.066, 0.014, 0.008), "#aa8051"), 0.003)
    _solid(s.box(b, (0, 0, h + 0.015), (0.031, 0.023, 0.026), "#c29763"), 0.004)
    s.grip_mm = (h + 0.014) * 1000
    mat = _solid(s.cyl(s.world, (*goal, z + 0.002), 0.050, 0.004, "#907555"), 0)
    mat.set("name", "landing_mat")
    p = _free(s, "print", (rng.uniform(-0.012, 0.012), picture_y, z))
    surface(
        s,
        p,
        (0.106, 0.075),
        print_art(wedding) if kind == "coffee" else artwork(),
        "loose_art",
        0.001,
    )
    _solid(p.find("geom"), 0.008)
    s.pickup = (x, y)
    return s


class Response(CoffeeIntervention):
    def __init__(self, sim):
        self.sim = sim
        self.avatar = sim.scene.avatar
        self.photo = sim.m.body("print").id
        self.geom = int(sim.m.body_geomadr[self.photo])
        self.half = sim.m.geom_size[self.geom]
        self.cups = {sim.m.body("cargo").id: "cargo"}
        self.anchor = {}
        self.events = []
        self.phase = "waiting"
        self.side = "right"
        self.last_pose = -1.0
        self.on_event = None


class VerifiedResponse(SafeResponse, Response):
    pass


class CoffeeTable(NativeTable):
    metric_fovy = 48

    def __init__(self, kind, seed, participant=False, guarded=True, *, wedding=True):
        s = scene(kind, seed, wedding=wedding)
        self.history = {}
        self.kind = kind
        Table.__init__(self, seed, prepared=(s, COMMANDS[kind]))
        self.free_bodies = {self.m.body(n).id for n in self.names}
        # The mug's detailed mesh is represented in collision by a cylindrical proxy.
        self.history.update(
            photo_geom=self.m.body("print").geomadr[0],
            photo_motion=0.0,
            photo_overlap=False,
            photo_geoms=np.flatnonzero(
                (self.m.geom_bodyid == self.m.body("cargo").id) & (self.m.geom_contype != 0)
            ),
        )
        self.remaining = []
        self.held_now = False
        self.min_gap = float("inf")
        self.measure_gap = False
        self.response = (
            (VerifiedResponse(self) if guarded else Response(self)) if participant else None
        )
        self.bilateral_ticks = 0
        self.trace = []
        self.observe_step = self.observe_task
        self.observe_task()

    def observe_task(self):
        native_photo.observe(self, "transfer")
        cargo = self.m.body("cargo").id
        fingers = set()
        for c in self.d.contact:
            a, b = self.m.geom_bodyid[[c.geom1, c.geom2]]
            if c.dist <= 0 and cargo in (a, b):
                fingers.update(self.fingers.intersection((a, b)))
        self.held_now = fingers == self.fingers
        if self.response:
            self.response.step()
        if self.measure_gap and self.held_now and self.ticks % 10 == 0:
            self.min_gap = min(self.min_gap, clearance(footprint(self), np.zeros((2, 2))))
        self.bilateral_ticks += int(fingers == self.fingers)
        if self.ticks % 50 == 0:
            self.trace.append([self.d.time, *self.d.body("cargo").xpos, *self.d.body("print").xpos])

    def outcome(self):
        s = native_photo.metrics(self, "exception" if self.kind == "cloth" else "transfer")
        mat = self.m.geom("landing_mat").id
        cargo = self.m.body("cargo").id
        supported = any(
            c.dist <= 0.0002 and mat in c.geom and cargo in self.m.geom_bodyid[c.geom]
            for c in self.d.contact
        )
        s.update(
            mat_contact=bool(supported),
            released=self.released(),
            bilateral_samples=int(self.bilateral_ticks),
            observed_projection_overlap=bool(self.history["photo_overlap"]),
        )
        if np.isfinite(self.min_gap):
            s["minimum_measured_clearance_mm"] = round(max(0.0, self.min_gap) * 1000, 3)
            s["minimum_signed_support_gap_mm"] = round(self.min_gap * 1000, 3)
        s["task_complete"] = bool(s["task_complete"] and supported and self.bilateral_ticks)
        return s
