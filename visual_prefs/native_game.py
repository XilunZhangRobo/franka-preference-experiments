"""Contact-driven tabletop game, with independent tokens and covered card hands."""

import xml.etree.ElementTree as ET

import numpy as np

from . import five_cost
from .five_photo_game import PIECES, SHELF, START, Z
from .scene import fmt

DOCK = (-0.110, 0.092)
MAT = (0.160, -0.180)


def contact(g, mass=None):
    g.attrib.update(contype="1", conaffinity="1", friction="1.35 .008 .0003")
    if mass is not None:
        g.set("mass", str(mass))


def build(phase, seed):
    scene, _ = five_cost.build("game", phase, seed)
    world = scene.world
    for g in world.findall("geom"):
        xyz = np.fromstring(g.get("pos", ""), sep=" ")
        if len(xyz) != 3:
            continue
        # Relocate the existing organizer and side mat into comfortable arm reach.
        if abs(xyz[0] - 0.325) <= 0.083 and abs(xyz[1] + 0.123) < 0.001:
            xyz[:2] += np.array(DOCK) - [0.325, -0.123]
        elif np.linalg.norm(xyz[:2] - [0.345, 0.070]) < 0.001:
            xyz[:2] = MAT
        else:
            if not (0.02 < xyz[0] < 0.28 and -0.01 < xyz[1] < 0.12 and Z < xyz[2] < Z + 0.10):
                continue
        if abs(xyz[2] - (SHELF[2] - 0.006)) < 0.0001:
            xyz[1] += 0.030
            g.set("size", ".143 .075 .006")
        if abs(xyz[2] - (Z + 0.031)) < 0.0001:
            xyz[0] += 0.020 * np.sign(xyz[0] - SHELF[0])
            xyz[1] += 0.030
        g.set("pos", fmt(xyz))
        contact(g)
    record = scene.props.pop("record")
    record.attrib.pop("mocap")
    record.set("pos", fmt((-0.230, 0.177, Z)))
    for mark in record.findall("geom")[1:]:
        xyz = np.fromstring(mark.get("pos"), sep=" ")
        xyz[0] = np.sign(xyz[0]) * 0.069 * 0.60
        xyz[1] = np.sign(xyz[1]) * 0.043 * 0.68
        mark.set("pos", fmt(xyz))
    tray = scene.props["tray"]
    # Centered grip for balanced transport. Low front tab can push the empty board into the slot.
    scene.box(tray, (0, 0, 0.035), (0.026, 0.018, 0.043), "#a0774e")
    scene.box(tray, (0, -0.098, 0.022), (0.025, 0.024, 0.028), "#a0774e")
    for name, body in scene.props.items():
        if name in PIECES:
            xyz = np.fromstring(body.get("pos"), sep=" ")
            xyz[0] = START[0] + (0.069 if xyz[0] - START[0] > 0 else -0.069)
            xyz[1] = START[1] + (0.043 if xyz[1] - START[1] > 0 else -0.043)
            body.set("pos", fmt(xyz))
        del body.attrib["mocap"]
        ET.SubElement(body, "freejoint", name=f"free_{name}")
        geoms = body.findall("geom")
        for g in geoms:
            g.set("mass", "0")
        if name == "tray":
            for g in geoms:
                contact(g)
            geoms[0].set("mass", ".045")
        elif name == "napkins":
            for g in geoms:
                xyz = np.fromstring(g.get("size"), sep=" ")
                xyz[1] *= 0.68
                g.set("size", fmt(xyz))
                contact(g)
            geoms[0].set("mass", ".024")
        else:
            # The covered hands are short stacks in sleeves with pinchable edges.
            if name.endswith("cards"):
                g = scene.box(body, (0, 0, 0.006), (0.035, 0.044, 0.012), "#e4d6bf")
                for layer in geoms:
                    xyz = np.fromstring(layer.get("pos"), sep=" ")
                    xyz[2] += 0.011
                    layer.set("pos", fmt(xyz))
                contact(g, 0.009)
            for g in geoms:
                contact(g)
            geoms[0].set("mass", ".009")
    return scene, {
        "teach": "Please put the game away.",
        "transfer": "Please clear this table so we can use it and come back to our unfinished mystery game later.",
        "exception": "We've finished the board game. Put it away.",
    }[phase]


def rule(phase):
    return (
        "Stow all four pieces separately in the organizer and the empty board under the shelf."
        if phase == "exception"
        else "Clear the playing area. Leave the game intact and ready to resume on the shelf."
    )


def observe(sim, phase):
    board = sim.d.body("tray")
    initial_offsets = sim.history.get("game_offsets")
    if initial_offsets is None:
        initial_offsets = np.array([sim.initial[n] - sim.initial["tray"] for n in PIECES])
        sim.history["game_offsets"] = initial_offsets
    offsets = (np.array([sim.d.body(n).xpos for n in PIECES]) - board.xpos) @ board.xmat.reshape(
        3, 3
    )
    moved = np.linalg.norm(offsets - initial_offsets, axis=1).max()
    sim.history["peak_layout_error"] = max(float(moved), sim.history.get("peak_layout_error", 0))


def metrics(sim, phase):
    board = sim.d.body("tray")
    pos = board.xpos
    relative = [(sim.d.body(n).xpos - pos) @ board.xmat.reshape(3, 3) for n in PIECES]
    deviations = [
        np.linalg.norm(rel - (sim.initial[n] - sim.initial["tray"]))
        for rel, n in zip(relative, PIECES)
    ]
    on_shelf = np.linalg.norm(pos[:2] - SHELF[:2]) < 0.025 and abs(pos[2] - SHELF[2]) < 0.007
    under = np.linalg.norm(pos[:2] - SHELF[:2]) < 0.030 and abs(pos[2] - Z) < 0.007
    packed = []
    for n in PIECES:
        x, y, z = sim.d.body(n).xpos
        slot = round((x - DOCK[0]) / 0.041 + 1.5)
        packed.append(
            slot
            if 0 <= slot < 4
            and abs(x - (DOCK[0] + (slot - 1.5) * 0.041)) < 0.017
            and abs(y - DOCK[1]) < 0.023
            and abs(z - Z - 0.006) < 0.008
            else -1
        )
    stored = -1 not in packed and len(set(packed)) == 4 and under
    preserved = on_shelf and max(deviations) < 0.015 and board.xmat[8] > 0.98
    continuous = sim.history["peak_layout_error"] < 0.020
    napkins_clear = phase != "teach" or np.linalg.norm(sim.d.body("napkins").xpos[:2] - MAT) < 0.044
    return dict(
        task_complete=bool(sim.released() and (stored or (preserved and napkins_clear))),
        preference_match=bool(
            stored if phase == "exception" else preserved and continuous and napkins_clear
        ),
        layout_error_mm=[round(float(d * 1000), 1) for d in deviations],
        peak_layout_error_mm=round(sim.history["peak_layout_error"] * 1000, 1),
        organizer_slots=packed,
        tray_on_shelf=bool(on_shelf),
        tray_in_slot=bool(under),
        napkins_clear=bool(napkins_clear),
        released=bool(sim.released()),
    )


def calibration(sim, phase):
    def go(x, y, z, gap):
        sim.move([x, y, z, 0, 0, 0, gap])

    def carry(src, dest, gap, high):
        x, y, z = src
        a, b, c = dest
        for p in [
            (x, y, high, gap),
            (x, y, z, gap),
            (x, y, z, 0),
            (x, y, high, 0),
            (a, b, high, 0),
            (a, b, c, 0),
            (a, b, c, gap),
            (a, b, high, gap),
        ]:
            go(*p)

    if phase == "teach":
        carry((150, 15, 89), (MAT[0] * 1000, MAT[1] * 1000, 45), 78, 155)
    if phase == "exception":
        for i, n in enumerate(PIECES):
            x, y, z = (sim.d.body(n).xpos - [0, 0, Z]) * 1000
            h = 13 if n.endswith("cards") else 16
            carry(
                (x, y, z + h),
                (DOCK[0] * 1000 + (i - 1.5) * 41, DOCK[1] * 1000, 18 + h),
                55 if not n.endswith("cards") else 64,
                105,
            )
        carry((-160, -95, 46), (153, -119, 48), 50, 137)
        # Push the board from its rear-facing edge into the open lower shelf.
        x, y, _ = (sim.d.body("tray").xpos - [0, 0, Z]) * 1000
        for xx, yy, zz, gap in [
            (x, y - 98, 74, 65),
            (x, y - 98, 26, 65),
            (x, y - 98, 26, 0),
            (150, -83, 26, 0),
            (150, -83, 26, 65),
            (150, -85, 80, 65),
        ]:
            sim.move([xx, yy, zz, 0, 0, 90, gap])
    else:
        carry((-160, -95, 46), (150, 15, 119), 50, 160)
