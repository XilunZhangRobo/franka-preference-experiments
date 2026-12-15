"""Spaced, independently supported books and record jackets on a two-row display."""

import math
from pathlib import Path
from random import Random
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .cartesian_pilot import Table
from .multistep_books import VOLUMES, _book
from .scene import Scene, fmt

RECORDS = [
    ("Night Train", "#433d61", "#d59369"),
    ("Sun Dial", "#9a493d", "#f5d39d"),
    ("Glass Lake", "#366270", "#acc8bd"),
    ("Daybreak", "#c27b47", "#683e40"),
    ("High Tide", "#334861", "#d7b97e"),
    ("South Wind", "#586e56", "#e5cdae"),
]
SOURCE_Y, SHELF_Y, TABLE = -0.174, 0.050, 0.75
SHELF_TOP = 0.767
WIDTH, DEPTH, HEIGHT = 0.075, 0.024, 0.078


def add_solid(scene, body, position, size, name, color):
    geom = scene.box(body, position, size, color)
    geom.attrib.update(name=name, contype="1", conaffinity="1", friction="1.2 .007 .001")
    return geom


def print_cover(scene, index):
    title, base, ink = RECORDS[index]
    im = Image.new("RGB", (384, 384), base)
    pen = ImageDraw.Draw(im)
    for j in range(5):
        y = 120 + j * 22
        if index % 3 == 0:
            pen.arc((28 - j * 12, y - 90, 330 + j * 12, y + 135), 182, 351, fill=ink, width=6)
        elif index % 3 == 1:
            pen.ellipse(
                (90 + j * 12, 66 + j * 12, 316 - j * 12, 292 - j * 12), outline=ink, width=5
            )
        else:
            pen.line(
                [(24, y + 50), (110, y - 36), (205, y + 10), (282, y - 62), (361, y - 15)],
                fill=ink,
                width=6,
            )
    pen.rectangle((0, 269, 384, 384), fill="#eadcc1")
    font = ImageFont.load_default(size=58)
    while pen.textlength(title, font=font) > 355:
        font = ImageFont.load_default(size=font.size - 1)
    pen.text((193, 323), title, font=font, anchor="mm", fill="#282c2c")
    name = f"jacket{index}"
    scene._texture(name, im)
    return name


def jacket(scene, i, x):
    key = f"record{i}"
    body = scene.prop(key, (x, SOURCE_Y, TABLE + 0.0002))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{key}")
    _, cloth, _ = RECORDS[i]
    for s in [-1, 1]:
        face = scene.box(
            body, (0, s * (DEPTH / 2 - 0.001), HEIGHT / 2), (WIDTH, 0.002, HEIGHT), cloth
        )
        if s == -1:
            face.attrib.update(material=print_cover(scene, i), rgba="1 1 1 1")
    scene.box(body, (-WIDTH / 2 + 0.001, 0, HEIGHT / 2), (0.002, DEPTH, HEIGHT), cloth)
    for g in body.findall("geom"):
        g.set("mass", "0")
    g = add_solid(
        scene, body, (0, 0, HEIGHT / 2), (WIDTH, DEPTH, HEIGHT), "solid_" + key, "#ffffff"
    )
    g.attrib.update(mass=".055", rgba="0 0 0 0")


def deck(scene):
    cx, cy = 0.385, -0.143
    w = scene.world
    add_solid(scene, w, (cx, cy, 0.764), (0.187, 0.146, 0.028), "deck_base", "#755b43")
    scene.box(w, (cx, cy, 0.780), (0.181, 0.141, 0.004), "#404743")
    center = (cx - 0.017, cy - 0.006, 0.787)
    scene.cyl(w, center, 0.049, 0.009, "#aba99e")
    scene.cyl(w, (*center[:2], 0.792), 0.048, 0.003, "#343439")
    for x in [0.066, 0.046]:
        scene.cyl(w, (cx + x, cy - 0.050, 0.786), 0.005, 0.005, "#d1d3c7")
    pivot = (cx + 0.065, cy + 0.042, 0.792)
    scene.cyl(w, pivot, 0.008, 0.018, "#9b9c96")
    arm = ET.SubElement(w, "body", name="tonearm", pos=fmt(pivot), mocap="true")
    scene.rod(arm, (0, 0, 0.008), (-0.030, -0.054, 0.007), 0.002, "#cdcec5")
    scene.rod(arm, (-0.030, -0.054, 0.007), (-0.053, -0.059, 0.005), 0.002, "#cdcec5")
    scene.box(arm, (-0.053, -0.059, 0.005), (0.010, 0.006, 0.005), "#5b5957")
    lp = ET.SubElement(w, "body", name="disc", pos=fmt((*center[:2], 0.795)), mocap="true")
    scene.cyl(lp, (0, 0, 0), 0.034, 0.0015, "#23252b")
    for j in range(5):
        scene.cyl(
            lp,
            (0, 0, 0.00085 + j * 0.00008),
            0.033 - 0.003 * j,
            0.0001,
            ("#292b30", "#202226")[j % 2],
        )
    scene.cyl(lp, (0, 0, 0.0013), 0.011, 0.0004, "#dfac65")
    scene.box(lp, (0.004, 0.002, 0.0016), (0.006, 0.0015, 0.0003), "#68584a")
    return np.array([*center[:2], 0.795])


def add_display_shelf(scene, count):
    """Add the calibrated six- or seven-place shelf and pickup registrations."""
    w = scene.world
    shelf_width = 0.644
    add_solid(
        scene,
        w,
        (0, SHELF_Y, (SHELF_TOP + TABLE) / 2),
        (shelf_width, 0.117, SHELF_TOP - TABLE),
        "shelf_floor",
        "#b5916e",
    )
    add_solid(
        scene, w, (0, SHELF_Y + 0.065, 0.787), (shelf_width, 0.010, 0.073), "shelf_back", "#96785e"
    )
    for sign in (-1, 1):
        add_solid(
            scene,
            w,
            (sign * 0.320, SHELF_Y, 0.782),
            (0.009, 0.117, 0.058),
            f"end_{sign}",
            "#896c53",
        )
    scene.slots = np.linspace(-0.255, 0.255, count)
    for x in scene.slots:
        for y, z in [(SHELF_Y, SHELF_TOP), (SOURCE_Y, TABLE)]:
            scene.box(w, (x, y - 0.052, z + 0.0004), (0.018, 0.003, 0.0006), "#b79768")


def build(kind, seed, detail=False, *, volumes=VOLUMES):
    if kind not in ("books", "records", "shared"):
        raise ValueError(kind)
    books = kind == "books"
    scene = Scene("studio")
    if books:
        scene.person(0, 0.42)
        scene.rest_hand("right", (-0.16, 0.19, 0.818))
        scene.rest_hand("left", (0.16, 0.19, 0.818))
    else:
        scene.person(0.46, 0.17, yaw=-52)
        scene.rest_hand("right", (0.425, 0.16, 0.819))
        scene.rest_hand("left", (0.52, 0.01, 0.825))
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    scene.camera("agent", (0.27, -0.58, 1.46), (0.055, -0.033, 0.808), 51)
    w = scene.world
    count = 7 if books else 6
    add_display_shelf(scene, count)
    order = starting_order(kind, seed, count)
    for x, i in zip(scene.slots, order):
        if books:
            _book(scene, i, x, volumes, False, ("#d95748", "#ffe8b7", 13, 25, "selvedge"))
            body = scene.props[f"volume{i}"]
            body.set("pos", fmt((x, SOURCE_Y, TABLE + 0.0002)))
            # Smaller clothbound editions with original artwork, width, and book depth.
            for g in body.findall("geom"):
                for attr in ("pos", "size"):
                    a = np.fromstring(g.get(attr), sep=" ")
                    a[2] *= 0.72
                    g.set(attr, fmt(a))
        else:
            jacket(scene, i, x)
    scene.current_reads = {f"volume{i}" for i, v in enumerate(volumes) if v[-1]}
    if not books:
        scene.disc_start = deck(scene)
        # Select one of the three nearest jackets so the seated avatar can reach it.
        i = order[-1 - (seed % 3)]
        scene.played = f"record{i}"
    if kind == "shared":
        scene.label(w, (0, 0.11, 0.875), "SHARED RETURNS\nA-Z BY TITLE", 0.25, 0.060)
    if detail:
        for i, x in enumerate((-0.204, 0, 0.204)):
            scene.camera(f"detail{i}", (x, -0.419, 0.863), (x, -0.174, 0.790), 33)
    return scene, "Shelve the books." if books else "Shelve the records."


def starting_order(kind, seed, count):
    """Return the seeded order of objects along the pickup row in increasing x."""
    order = list(range(count))
    Random(f"accessible/{kind}/{seed}").shuffle(order)
    return order


def ramp(t, a, b):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def carry(sim, x, y, u, v, h, angle, landing):
    """Move between user-specified metric points using only Cartesian control and contact."""
    high = 225
    state = sim.state()
    for xx, yy, zz, gap, rot in [
        (state[0], state[1], high, 74, 0),
        (x, y, high, 74, angle),
        (x, y, h, 74, angle),
        (x, y, h, 0, angle),
        (x, y, high, 0, angle),
        (u, v, high, 0, angle),
        (u, v, h + landing, 0, angle),
        (u, v, h + landing, 74, angle),
        (u, v, high, 74, angle),
    ]:
        sim.move([xx, yy, zz, 0, 0, rot, gap])


class ShelfTable(Table):
    metric_fovy = 54
    record_review_states = True
    observation_pose = (-315, -274, 246, 0, 0, 0, 74)  # table-relative millimeters

    def __init__(self, kind, seed, *, detail=False, volumes=VOLUMES):
        self.kind = kind
        self._initialize_display(seed, build(kind, seed, detail, volumes=volumes))

    def _initialize_display(self, seed, prepared):
        super().__init__(seed, prepared=prepared)
        world = np.asarray(self.observation_pose[:3]) / 1000 + [0, 0, TABLE]
        park = self.solve(world, self.observation_pose[3:6])
        self.d.qpos[self.q] = park
        self.d.ctrl[:7] = park
        self.advance(180)
        self.initial = {n: self.d.body(n).xpos.copy() for n in self.names}

    def support(self):
        shelf = self.m.geom("shelf_floor").id
        touches = {
            c.geom1 if c.geom2 == shelf else c.geom2
            for c in self.d.contact
            if shelf in (c.geom1, c.geom2) and c.dist <= 0.001
        }
        return {
            n: bool(
                self.m.geom("solid_" + n).id in touches
                and self.d.body(n).xmat[8] > 0.97
                and self.d.body(n).xmat[4] > 0.95
                and abs(self.d.body(n).xpos[0]) < 0.302
                and abs(self.d.body(n).xpos[1] - SHELF_Y) < 0.030
            )
            for n in self.names
        }

    def metrics(self):
        supported = self.support()
        # Matt faces -Y, so his anatomical left is +X.
        order = sorted(self.names, key=lambda n: -self.d.body(n).xpos[0])
        complete = all(supported.values()) and self.state()[6] > 55
        if self.kind == "books":
            match = set(order[:3]) == self.scene.current_reads
        elif self.kind == "records":
            match = order[0] == self.scene.played
        else:
            match = order == sorted(order, key=lambda n: RECORDS[int(n[6:])][0])
        return dict(
            task_complete=bool(complete),
            preference_match=bool(complete and match),
            supported=supported,
            order_from_Matts_left=order,
        )

    def prelude(self, folder):
        """Observe then step the same live world that will receive the robot program."""
        f = Path(folder)
        f.mkdir(parents=True, exist_ok=True)
        album = self.scene.played
        src = self.scene.disc_start
        dst = self.initial[album]
        disc = self.m.body("disc").mocapid[0]
        arm = self.m.body("tonearm").mocapid[0]
        rest = self.scene.avatar.rest
        frames = []
        for i in range(71):
            t = i / 10
            park = ramp(t, 0.8, 1.55)
            a = park * 1.15
            self.d.mocap_quat[arm] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
            tilt = ramp(t, 2.4, 3.3) * math.pi / 2
            spin = math.pi * min(t, 1.57)
            c, s = math.cos(tilt / 2), math.sin(tilt / 2)
            d, e = math.cos(spin / 2), math.sin(spin / 2)
            self.d.mocap_quat[disc] = [c * d, s * d, -s * e, c * e]
            pos = src + np.array([0, 0, 0.096 * ramp(t, 2.1, 2.9)])
            u = ramp(t, 2.96, 4.10)
            pos = (1 - u) * pos + u * (dst + [0, 0, 0.124])
            u = ramp(t, 4.24, 5.60)
            pos = (1 - u) * pos + u * (dst + [0, 0, 0.039])
            self.d.mocap_pos[disc] = pos
            rim = pos + [0.016, 0.029 * math.cos(tilt), 0.029 * math.sin(tilt)]
            rim[2] = max(rim[2], min(pos[2] + 0.039, dst[2] + HEIGHT + 0.004))
            u = ramp(t, 1.35, 2.08) * (1 - ramp(t, 5.4, 6.55))
            hand = (1 - u) * rest["left"] + u * rim
            self.scene.avatar.pose(
                self.m, self.d, t, {"left": hand}, {"left": 0.72 * u, "right": 0}
            )
            self.advance(50)
            if i in (0, 7, 15, 22, 28, 35, 42, 48, 53, 60, 70):
                self.renderer.update_scene(self.d, camera="agent")
                p = f / f"{len(frames):03}.jpg"
                Image.fromarray(self.renderer.render()).save(p, quality=94)
                frames.append(p)

        # Inside the opaque jacket, carry the disc with the free body rather than
        # freezing a visible second copy on the table after the robot lifts it.
        def track_disc():
            body = self.d.body(album)
            self.d.mocap_pos[disc] = body.xpos + body.xmat.reshape(3, 3) @ np.array([0, 0, 0.039])
            q = np.empty(4)
            mujoco.mju_mulQuat(q, body.xquat, np.array([2**-0.5, 2**-0.5, 0, 0]))
            self.d.mocap_quat[disc] = q

        self.observe_step = track_disc
        return frames
