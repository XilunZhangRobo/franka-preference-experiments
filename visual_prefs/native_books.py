"""Contact-driven face-out book and record shelving."""

from itertools import product
from xml.etree import ElementTree as ET

import numpy as np

from . import five_shelf
from .scene import fmt

SHELF_TOP = 0.772


def dimensions(phase):
    return (0.123, 0.028, 0.124) if phase == "transfer" else (0.088, 0.032, 0.126)


def build(phase, seed):
    scene, case = five_shelf.build("books", phase, seed)
    # These four wood surfaces in the original shelf are independent of the
    # printed returns sign and the studio furniture.
    for geom in scene.world.findall("geom"):
        pos = np.fromstring(geom.get("pos", ""), sep=" ")
        if pos.shape == (3,) and any(
            np.allclose(pos, p)
            for p in (
                (0, 0.075, 0.761),
                (0, 0.147, 0.829),
                (-0.302, 0.075, 0.814),
                (0.302, 0.075, 0.814),
            )
        ):
            geom.attrib.update(contype="1", conaffinity="1")
            if np.isclose(pos[2], 0.761):
                geom.set("name", "book_shelf_floor")
    width, depth, height = dimensions(phase)
    for key, body in scene.props.items():
        del body.attrib["mocap"]
        ET.SubElement(body, "freejoint", name=f"free_{key}")
        for geom in body.findall("geom"):
            geom.set("mass", "0")
            if phase == "transfer":
                p = np.fromstring(geom.get("pos"), sep=" ")
                p[1] *= depth / 0.016
                geom.set("pos", fmt(p))
                size = np.fromstring(geom.get("size"), sep=" ")
                size[1] *= depth / 0.016
                geom.set("size", fmt(size))
        ET.SubElement(
            body,
            "geom",
            name=f"solid_{key}",
            type="box",
            pos=fmt((0, 0, height / 2)),
            size=fmt(np.array((width, depth, height)) / 2),
            rgba="0 0 0 0",
            mass=".09",
            contype="1",
            conaffinity="1",
            friction="1.15 .006 .0001",
        )
    return scene, case.command


def rule(phase):
    if phase == "transfer":
        return "Both records stand face-out on the shelf, flanking Blue Sky. The requested favorite is leftmost."
    if phase == "exception":
        return "Tide Pool stands face-out after Atlas and Map Room, as required by the posted A-Z order."
    return "Tide Pool stands face-out before Atlas and Map Room on the private shelf."


def metrics(sim, phase):
    width, depth, height = dimensions(phase)
    corners = np.array(list(product((-width / 2, width / 2), (-depth / 2, depth / 2), (0, height))))
    floor = sim.m.geom("book_shelf_floor").id
    touching = {
        int(c.geom2 if c.geom1 == floor else c.geom1)
        for c in sim.d.contact
        if floor in (c.geom1, c.geom2) and c.dist <= 0.001
    }
    ready = {}
    spans = {}
    for name in sim.scene.props:
        body = sim.d.body(name)
        rot = body.xmat.reshape(3, 3)
        world = corners @ rot.T + body.xpos
        lo, hi = world.min(axis=0), world.max(axis=0)
        spans[name] = [float(lo[0]), float(hi[0])]
        ready[name] = bool(
            sim.m.geom(f"solid_{name}").id in touching
            and lo[0] >= -0.295
            and hi[0] <= 0.295
            and lo[1] >= -0.004
            and hi[1] <= 0.137
            and abs(lo[2] - SHELF_TOP) <= 0.003
            and rot[2, 2] >= 0.97
            and rot[1, 1] >= 0.90
        )
    order = sorted(spans, key=lambda name: spans[name][0])
    separated = all(spans[a][1] <= spans[b][0] + 0.001 for a, b in zip(order, order[1:]))
    if phase == "transfer":
        preferred = (
            ["day", "resident", "night"]
            if sim.scene.album_choice == "left"
            else ["night", "resident", "day"]
        )
    else:
        preferred = (
            ["resident0", "resident1", "return"]
            if phase == "exception"
            else ["return", "resident0", "resident1"]
        )
    complete = bool(all(ready.values()) and separated and sim.released())
    return dict(
        task_complete=complete,
        preference_match=complete and order == preferred,
        supported_face_out=ready,
        left_to_right=order,
        x_extents_m=spans,
    )


def calibration(sim, phase):
    if phase == "transfer":
        first = "day" if sim.scene.album_choice == "left" else "night"
        jobs = [(first, -195), ("night" if first == "day" else "day", 195)]
    else:
        jobs = [("return", 198 if phase == "exception" else -198)]
    for name, dest in jobs:
        x, y = sim.initial[name][:2] * 1000
        for a, b, z, gap in (
            (x, y, 178, 72),
            (x, y, 105, 72),
            (x, y, 105, 0),
            (x, y, 175, 0),
            (dest, 52, 175, 0),
            (dest, 52, 129, 0),
            (dest, 52, 129, 72),
            (dest, 52, 192, 72),
        ):
            sim.move([a, b, z, 0, 0, 0, gap])
