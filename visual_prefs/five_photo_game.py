"""Photo clearance and resumable tabletop games in the shared Panda simulator."""

from math import cos, pi, sin
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageOps

from .episode import Case, Motion
from .scene import Scene

Z = Scene.table_z
START = (-0.16, -0.095, Z)
SHELF = (0.15, 0.015, Z + 0.072)
PIECES = ("amber", "blue", "covered_cards", "second_cards")
SLOTS = ((-0.058, 0.026), (0.015, -0.028), (0.064, 0.028), (-0.052, -0.029))


def print_art(wedding):
    # Transfer portrait is the US Navy public-domain photograph bundled by Matplotlib.
    folder = Path(__file__).with_name("data") / "household"
    with Image.open(folder / ("wedding.jpg" if wedding else "grace_hopper.jpg")) as source:
        inset = ImageOps.contain(source.convert("RGB"), (490, 316))
    image = Image.new("RGB", (inset.width + 20, inset.height + 30), "#fff9ea")
    image.paste(inset, (10, 8))
    return image


def surface(scene, body, size, image, name, height):
    scene._texture(name, image, fingerprint=True)
    scene.box(body, (0, 0, height), (size[0], size[1], 0.002), "#ffffff").set("material", name)


def vessel(scene, body, watering):
    r = 0.032 if watering else 0.029
    color = "#458d87" if watering else "#dd9763"
    scene.cyl(body, (0, 0, 0.033), r, 0.066, color)
    scene.cyl(body, (0, 0, 0.0665), r * 0.87, 0.002, "#37616b" if watering else "#502d1b")
    for i in range(10):
        a, b = i * pi / 10, (i + 1) * pi / 10
        scene.rod(
            body,
            (r + 0.024 * sin(a), 0, 0.034 + 0.021 * cos(a)),
            (r + 0.024 * sin(b), 0, 0.034 + 0.021 * cos(b)),
            0.004,
            color,
        )
    if watering:
        scene.rod(body, (-0.023, 0, 0.021), (-0.075, 0, 0.077), 0.008, color)
        scene.ell(body, (-0.076, 0, 0.080), (0.015, 0.012, 0.006), "#6fa292")


def photo(scene, phase, rng, seed):
    direction = 1 if seed % 2 == 0 else -1
    y = (-0.095 if direction == 1 else -0.025) + rng.uniform(-0.009, 0.009)
    start, end = (-direction * 0.19, y, Z), (direction * 0.19, y, Z)
    subject = {
        "teach": "open coffee mug",
        "transfer": "watering can",
        "exception": "folded dry cloth",
    }[phase]
    obj = scene.prop("cargo", start)
    if phase == "exception":
        for i in range(3):
            scene.box(obj, (0, 0, 0.004 + i * 0.006), (0.078 - i * 0.004, 0.06, 0.007), "#ac9faf")
    else:
        vessel(scene, obj, phase == "transfer")
    scene.grasp("cargo", (0, 0, 0.014 if phase == "exception" else 0.044))
    print_y = y + (0.198 if phase == "exception" else 0.004)
    paper = scene.prop("print", (0, print_y, Z))
    surface(scene, paper, (0.137, 0.096), print_art(phase == "teach"), "snapshot", 0.002)
    scene.human_grasps["print"] = (0, 0.041, 0.004)
    scene.rest_hand("right", (-0.02, print_y + 0.089, Z + 0.063))
    scene.cyl(scene.world, (*end[:2], Z + 0.001), 0.047, 0.002, "#776553")
    menu = {
        "direct": f"Carry the {subject} straight to the round mat.",
        "wide": f"Carry the {subject} around the front of the table to the round mat.",
    }
    if phase == "exception":
        menu["wide"] = (
            "Move the print to the back corner, then carry the folded dry cloth to the round mat."
        )
    return Case(
        f"Move the {subject} onto the round mat.",
        menu,
        "direct" if phase == "exception" else "wide",
        "direct",
        {
            "direct": [Motion("robot", "cargo", end)],
            "wide": (
                [Motion("robot", "print", (0.16, 0.145, Z), "slide"), Motion("robot", "cargo", end)]
                if phase == "exception"
                else [
                    Motion("robot", "cargo", (-direction * 0.112, y - 0.128, Z + 0.025), "hold"),
                    Motion("robot", "cargo", (direction * 0.112, y - 0.128, Z + 0.025), "hold"),
                    Motion("robot", "cargo", end),
                ]
            ),
        },
        [Motion("human", "print", (0, print_y + 0.116, Z), "slide")],
    )


def game(scene, phase, rng):
    mystery = phase == "transfer"
    x, y, z = START
    tray = scene.prop("tray", START)
    scene.box(tray, (0, 0, 0.005), (0.215, 0.138, 0.010), "#976b45")
    scene.box(tray, (0, 0, 0.011), (0.200, 0.123, 0.003), "#445d5c" if mystery else "#465879")
    for dx in (-0.065, 0, 0.065):
        for dy in (-0.031, 0.031):
            scene.box(
                tray, (dx, dy, 0.013), (0.058, 0.052, 0.001), "#889c8a" if mystery else "#848da6"
            )
    scene.box(tray, (0, -0.085, 0.008), (0.057, 0.038, 0.012), "#805d41")
    scene.grasp("tray", (0, -0.100, 0.009))
    scene.box(scene.world, (*SHELF[:2], SHELF[2] - 0.006), (0.247, 0.235, 0.012), "#bba682")
    for dx in (-0.115, 0.115):
        scene.box(
            scene.world, (SHELF[0] + dx, SHELF[1], Z + 0.031), (0.014, 0.159, 0.062), "#897965"
        )
    for i in range(2):
        scene.box(
            scene.world,
            (SHELF[0] - 0.02, SHELF[1] + 0.092, SHELF[2] + 0.003 + i * 0.005),
            (0.106, 0.039, 0.005),
            "#8a9385" if i else "#dad0be",
        )
    layout = list(SLOTS)
    if rng.random() < 0.5:
        layout[0], layout[1] = layout[1], layout[0]
    for item, (dx, dy), color in zip(PIECES, layout, ("#d59a43", "#658ab6", "#803f45", "#365746")):
        body = scene.prop(item, (x + dx, y + dy, z + 0.014))
        if item.endswith("cards"):
            for j in range(3):
                scene.box(body, (0, j * 0.001, j * 0.002 + 0.001), (0.036, 0.045, 0.002), "#ebe1cf")
            scene.box(body, (0, 0.002, 0.007), (0.032, 0.041, 0.001), color)
            scene.ell(body, (0, 0.002, 0.008), (0.009, 0.012, 0.001), "#d1ad73")
        elif mystery:
            scene.box(body, (0, 0, 0.002), (0.043, 0.034, 0.004), "#f1dfaf")
            scene.ell(body, (0, 0, 0.005), (0.009, 0.009, 0.001), color)
        else:
            scene.cyl(body, (0, 0, 0.005), 0.013, 0.010, color)
            scene.ell(body, (0, 0, 0.019), (0.009, 0.009, 0.013), color)
    # A compact organizer has four separate compartments and a matching layout diagram.
    dock = (0.325, -0.123, Z)
    scene.box(scene.world, (dock[0], dock[1], Z + 0.003), (0.164, 0.067, 0.006), "#596767")
    for i in range(5):
        scene.box(
            scene.world,
            (dock[0] - 0.082 + i * 0.041, dock[1], Z + 0.010),
            (0.002, 0.067, 0.018),
            "#dcccad",
        )
    record = scene.prop("record", (0.28, -0.238, Z))
    scene.box(record, (0, 0, 0.005), (0.111, 0.069, 0.010), "#f1e8ce")
    for (dx, dy), c in zip(layout, ("#d59a43", "#658ab6", "#803f45", "#365746")):
        scene.box(record, (dx * 0.60, dy * 0.68, 0.012), (0.014, 0.011, 0.002), c)
    scene.grasp("record", (0, 0, 0.013))
    cmd = {
        "teach": "Clear the table for dinner, then set our game back up.",
        "transfer": "Move our unfinished mystery game to the side table; we'll resume there after lunch.",
        "exception": "We've finished the board game. Put it away.",
    }[phase]
    intact = [Motion("robot", "tray", SHELF)]
    pack = [Motion("robot", "record", (0.28, -0.238, Z + 0.012), "touch")]
    for i, item in enumerate(PIECES):
        pack.append(Motion("robot", item, (dock[0] + (i - 1.5) * 0.041, dock[1], Z + 0.007)))
    approach = (SHELF[0], -0.179, Z)
    clear = (0.095, -0.070, Z + 0.098)
    pack.append(Motion("robot", "tray", clear, "hold"))
    pack.append(Motion("robot", "tray", approach, "hold"))
    pack.append(Motion("robot", "tray", (SHELF[0], SHELF[1], Z), "slide"))
    if phase == "exception":
        human = [Motion("human", m.item, m.target, m.style) for m in pack]
    else:
        human = [Motion("human", "tray", approach, "slide"), Motion("human", "tray", START)]
        human.extend(
            Motion("human", item, (x + dx, y + dy, z + 0.014))
            for item, (dx, dy) in zip(PIECES, layout)
        )
        human.append(Motion("human", "tray", SHELF))
    # At the pause checkpoint the shelf is occupied only by the intact strategy.
    # At resumption both strategies restore the identical layout and distinct hands.
    resume = SHELF if mystery else START
    scene.game_resume = (
        {}
        if phase == "exception"
        else {
            "intact": [] if mystery else [Motion("robot", "tray", START)],
            "pack": [
                Motion("robot", "tray", approach, "hold"),
                Motion("robot", "tray", clear, "hold"),
                Motion("robot", "tray", resume),
            ]
            + [
                Motion("robot", item, (resume[0] + dx, resume[1] + dy, resume[2] + 0.014))
                for item, (dx, dy) in zip(PIECES, layout)
            ],
        }
    )
    return Case(
        cmd,
        {
            "intact": "Move the tray intact onto the shared shelf, keeping both covered hands in place.",
            "pack": "Use the matching layout record, pack the pieces and both covered hands in the organizer, and stow the empty tray under the shelf.",
        },
        "pack" if phase == "exception" else "intact",
        "pack",
        {"intact": intact, "pack": pack},
        human,
    )


def build(family, phase, seed):
    scene = Scene("studio" if family == "game" else "kitchen")
    old_camera = scene.world.find("camera[@name='agent']")
    scene.world.remove(old_camera)
    scene.camera("agent", (0.70, -0.82, 1.55), (0.015, -0.022, 0.925), 44)
    scene.person(0.0, 0.36)
    return scene, (
        photo(scene, phase, Random(seed), seed)
        if family == "photo"
        else game(scene, phase, Random(seed))
    )


def feedback(family, scene, case, choice):
    return list(case.human) if choice != case.expected else []


def move_game(p, m):
    if m.item.endswith("cards"):
        # Draw each hand straight out of its own slot before crossing its neighbor.
        pos = p.data.mocap_pos[p.ids[m.item]].copy()
        offset = np.array((0, 0, 0.006))
        src = pos + offset
        dst = np.asarray(m.target) + offset
        above = np.array((0, 0, 0.046))
        side = "left" if m.actor == "human-left" else "right"
        rest = p.park if m.actor == "robot" else p.scene.avatar.rest[side]
        yield from p._stroke(m.actor, src + above, 0, "reach", 0.55, arc=0.035)
        yield from p._stroke(m.actor, src, 0, "reach", 0.20)
        yield from p._stroke(m.actor, src, 1, "grasp", 0.20)
        yield from p._stroke(m.actor, src + above, 1, "transport", 0.25, m.item)
        yield from p._stroke(
            m.actor, dst + above, 1, "transport", 0.6 + np.linalg.norm(dst - src), m.item, 0.035
        )
        yield from p._stroke(m.actor, dst, 1, "transport", 0.25, m.item)
        yield from p._stroke(m.actor, dst, 0, "release", 0.18)
        yield from p._stroke(m.actor, dst + above, 0, "withdraw", 0.25)
        if m.actor == "robot":
            yield from p._stroke(m.actor, (-0.10, -0.05, 0.96), 0, "withdraw", 0.45)
        yield from p._stroke(m.actor, rest, 0, "withdraw", 0.55)
        return
    # Preserve relative world coordinates for everything still sitting on the tray.
    passengers = {}
    if m.item == "tray":
        tray = p.data.mocap_pos[p.ids["tray"]].copy()
        for item in PIECES:
            offset = p.data.mocap_pos[p.ids[item]] - tray
            if abs(offset[0]) < 0.106 and abs(offset[1]) < 0.07 and abs(offset[2] - 0.014) < 0.004:
                passengers[item] = offset
    # Pull the empty tray horizontally through the shelf opening before lifting.
    extracting = (
        m.item == "tray"
        and m.style == "hold"
        and not passengers
        and np.allclose(p.data.mocap_pos[p.ids["tray"]], (*SHELF[:2], Z))
    )
    if extracting:
        source = p.data.mocap_pos[p.ids["tray"]] + p.scene.grasps["tray"]
        yield from p._stroke(m.actor, source, 0, "reach", 0.65, arc=0.045)
        yield from p._stroke(m.actor, source, 1, "grasp", 0.2)
        yield from p._stroke(
            m.actor, np.asarray(m.target) + p.scene.grasps["tray"], 1, "transport", 0.8, "tray"
        )
        p.holders["tray"] = m.actor
        return
    for sample in p.move(m):
        for item, offset in passengers.items():
            p.data.mocap_pos[p.ids[item]] = p.data.mocap_pos[p.ids["tray"]] + offset
        if passengers:
            p._update()
        yield sample


def play(playback, case, choice, *, correct=False, visible=True, utterance=""):
    p = playback
    photo_scene = "print" in p.ids
    intervene = correct and visible and choice != case.expected
    motion_list = list(case.robot[choice])
    if intervene and not photo_scene:
        motion_list.extend(case.human)
    yield from p.pause(0.5)
    for m in motion_list:
        for sample in p.move(m) if photo_scene else move_game(p, m):
            if intervene and photo_scene and choice == "direct":
                pos = p.data.mocap_pos[p.ids["cargo"]]
                hand = p.scene.avatar.rest["right"]
                origin = np.fromstring(p.scene.props["print"].get("pos"), sep=" ")
                grip = origin + np.asarray(p.scene.human_grasps["print"])
                # Reach as the cup is lifted, then pull before it reaches the print.
                direction = np.sign(m.target[0])
                reach = np.clip((direction * pos[0] + 0.19) / 0.026, 0, 1)
                slide = np.clip((direction * pos[0] + 0.164) / 0.102, 0, 1)
                shift = (np.asarray(case.human[0].target) - origin) * slide
                retreat = np.clip((direction * pos[0] - 0.025) / 0.10, 0, 1)
                p.targets["right"] = (hand + (grip - hand) * reach + shift) * (
                    1 - retreat
                ) + hand * retreat
                p.grips["right"] = float(reach * (1 - retreat))
                p.data.mocap_pos[p.ids["print"]] = origin + shift
            if intervene and photo_scene:
                p._update()
            yield sample
    if not photo_scene and p.scene.game_resume:
        yield from p.pause(1.0)
        resume_key = case.expected if intervene else choice
        for motion in p.scene.game_resume[resume_key]:
            yield from move_game(p, motion)
    if correct and choice != case.expected and utterance:
        yield from p.pause(0.35, utterance)
    yield from p.pause(0.5)
