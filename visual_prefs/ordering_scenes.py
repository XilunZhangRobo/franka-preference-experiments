"""Household displays for a visual study of how an individual's ordering rule travels."""

import math
from random import Random
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw, ImageFont

from .accessible_shelf import SOURCE_Y, TABLE, ShelfTable, add_display_shelf
from .scene import Scene

COMMANDS = {
    "folders": "File the project folders.",
    "seeds": "Put away the seed packets.",
    "paints": "Put away the paint pots.",
}
FOLDERS = ("Patio", "Lighting", "Storage", "Kitchen", "Windows", "Textiles")
SEEDS = ("Basil", "Peas", "Lettuce", "Parsley", "Dill", "Radish")
COLORS = ("#965545", "#c79852", "#6c8a7a", "#426e86", "#787895", "#6f725a")
PAINTS = ("Clay", "Ochre", "Sage", "Harbor", "Mauve", "Olive")


def panel(scene, body, key, xyz, width, height, image):
    scene._texture(key, image, fingerprint=True)
    geom = scene.box(body, xyz, (width, 0.0007, height), "#ffffff")
    geom.set("material", key)


def text_line(draw, xy, words, size, color):
    draw.text(xy, words, font=ImageFont.load_default(size=size), fill=color, anchor="mm")


def folder(scene, body, i, in_use):
    # Expanding gussets keep lightweight project wallets freestanding during retrieval.
    color = COLORS[i]
    scene.box(body, (0, 0, 0.035), (0.079, 0.026, 0.070), color)
    scene.box(body, (0, 0.011, 0.071), (0.079, 0.002, 0.012), color)
    scene.box(body, (-0.021, 0.011, 0.079), (0.029, 0.002, 0.008), color)
    for sign in (-1, 1):
        scene.box(body, (sign * 0.0393, 0, 0.034), (0.0008, 0.023, 0.061), "#c4b592")
        for y in (-0.006, 0, 0.006):
            scene.box(body, (sign * 0.0398, y, 0.034), (0.0008, 0.0007, 0.058), "#99866c")
    image = Image.new("RGB", (250, 85), "#ede6ce")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((3, 3, 246, 82), 6, outline="#927e61", width=3)
    text_line(draw, (125, 43), FOLDERS[i], 35, "#333937")
    panel(scene, body, f"wallet_{i}", (0, -0.0134, 0.046), 0.052, 0.017, image)
    if in_use:
        # A real worksheet protrudes from the mouth; the lower section is inside.
        image = Image.new("RGB", (400, 300), "#f6f1de")
        draw = ImageDraw.Draw(image)
        text_line(draw, (200, 36), "Project worksheet", 30, "#415865")
        for row in range(4):
            y = 79 + row * 45
            draw.rectangle((21, y, 40, y + 17), outline="#8c9795", width=2)
            draw.line((54, y + 14, 372, y + 14), fill="#b8b8a7", width=2)
            if row <= 1:
                draw.line((23, y + 6, 29, y + 15, 43, y - 4), fill="#355d8c", width=5)
                draw.line(
                    [(55 + j * 9, y + 7 + int(4 * math.sin(j * 1.9))) for j in range(19 + row * 4)],
                    fill="#436d9b",
                    width=3,
                )
        scene.box(body, (0.004, 0, 0.086), (0.062, 0.0015, 0.054), "#ede6d1")
        panel(scene, body, f"sheet_{i}", (0.004, -0.001, 0.086), 0.062, 0.054, image)
    return (0.079, 0.026, 0.074)


def seed_packet(scene, body, i, in_use):
    w, h = 0.066, 0.080
    scene.box(body, (0, 0, h / 2), (w, 0.025, h), "#c5a77b")
    im = Image.new("RGB", (264, 320), "#eee4cd")
    pen = ImageDraw.Draw(im)
    pen.rectangle((7, 7, 257, 313), outline="#6c7154", width=3)
    text_line(pen, (132, 41), "FIELD SEED CO.", 22, "#4d594b")
    pen.line((28, 62, 236, 62), fill="#ac9875", width=2)
    # Botanical packet illustration with folded leaves, lateral veins and a stem.
    ink = ("#69845d", "#59765c", "#758b57", "#526f4c", "#6e8051", "#698858")[i]
    pen.line((120, 225, 145, 88), fill="#656d47", width=5)
    for j in range(6):
        y = 193 - j * 17
        s = 1 if j % 2 else -1
        cx = 124 + (193 - y) // 6
        tip = (cx + s * (49 - j), y - 32)
        pen.polygon([(cx, y), (cx + s * 26, y - 2), tip, (cx + s * 8, y - 29)], fill=ink)
        pen.line([(cx, y), tip], fill="#b3bb85", width=2)
    text_line(pen, (132, 250), SEEDS[i], 43, "#384831")
    text_line(pen, (132, 289), "GARDEN SERIES", 13, "#706858")
    panel(scene, body, f"packet_{i}", (0, -0.0128, h / 2), w, 0.079, im)
    if in_use:
        # The pale reverse of the folded top and a wood clothespin are visible from above.
        scene.box(body, (0, -0.0131, 0.071), (w, 0.002, 0.013), "#d9bd94")
        clip = scene.box(body, (0.013, -0.011, 0.082), (0.012, 0.015, 0.037), "#c29153")
        clip.set("euler", "0 -0.16 0")
        scene.cyl(body, (0.013, -0.011, 0.079), 0.007, 0.003, "#697271").set("euler", "1.5708 0 0")
        scene.box(body, (0.013, -0.015, 0.097), (0.004, 0.002, 0.007), "#7e6041")
    else:
        for y in (-0.011, 0.011):
            scene.box(body, (0, y, 0.083), (w, 0.001, 0.006), "#dfc296")
    return (w, 0.025, h)


def paint_pot(scene, body, i, in_use):
    width, depth, height = 0.051, 0.042, 0.060
    radius = 0.020
    color = COLORS[i]
    scene.box(body, (0, 0, height / 2), (width, depth, height), "#e2d5b9")
    scene.box(body, (0, 0, 0.012), (width + 0.0004, depth + 0.0004, 0.010), color)
    # Paper band wraps a painted sample tin; flattened shop label faces the aisle.
    im = Image.new("RGB", (210, 100), "#eee4ca")
    pen = ImageDraw.Draw(im)
    text_line(pen, (105, 24), "STUDIO PAINT", 17, "#706653")
    text_line(pen, (105, 63), PAINTS[i], 35, "#3a3d37")
    panel(scene, body, f"paint_{i}", (0, -depth / 2 - 0.0004, 0.036), 0.030, 0.019, im)
    scene.cyl(body, (0, 0, 0.058), radius + 0.0007, 0.004, "#a99f89")
    if not in_use:
        scene.cyl(body, (0, 0, 0.061), radius + 0.0007, 0.005, "#9d988d")
        scene.cyl(body, (0, 0, 0.064), radius - 0.002, 0.0015, "#c0bcad")
        scene.cyl(body, (0, 0, 0.065), 0.008, 0.0008, color)
    else:
        scene.cyl(body, (0, 0, 0.060), radius - 0.0010, 0.0013, "#60584f")
        scene.cyl(body, (0, 0, 0.0609), radius - 0.003, 0.0013, color)
        # Sticks and rim marks are fixed to the pot in this rigid grasp fixture.
        stick = scene.box(body, (0.002, 0, 0.078), (0.009, 0.004, 0.056), "#ca9f65")
        stick.set("euler", "0 -.24 0")
        for j in range(2):
            x = (j - 0.5) * 0.015
            scene.rod(
                body, (x, -depth / 2, 0.058), (x, -depth / 2, 0.046 - j * 0.004), 0.0018, color
            )
    return (width, depth, height)


BUILDERS = {"folders": folder, "seeds": seed_packet, "paints": paint_pot}
GRIPS = {"folders": 52, "seeds": 51, "paints": 40}


def build(kind, seed, active_slots):
    if kind not in COMMANDS:
        raise ValueError(f"Unknown ordering fixture {kind!r}")
    if len(set(active_slots)) != len(active_slots) or any(
        type(i) is not int or not 0 <= i < 6 for i in active_slots
    ):
        raise ValueError("active_slots must contain distinct pickup indices 0..5")
    scene = Scene("studio")
    scene.person(0, 0.42)
    scene.rest_hand("right", (-0.16, 0.19, 0.818))
    scene.rest_hand("left", (0.16, 0.19, 0.818))
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    scene.camera("agent", (0.16, -0.54, 1.29), (0, -0.024, 0.81), 52)
    for i, x in enumerate((-0.204, 0, 0.204)):
        scene.camera(f"detail{i}", (x, -0.423, 0.947), (x, SOURCE_Y, 0.80), 38)
    add_display_shelf(scene, 6)
    identities = list(range(6))
    Random(f"household-order/{kind}/{seed}").shuffle(identities)
    scene.current_reads = set()
    for slot, (x, i) in enumerate(zip(scene.slots, identities, strict=True)):
        key = f"item{i}"
        body = scene.prop(key, (x, SOURCE_Y, TABLE + 0.0002))
        del body.attrib["mocap"]
        ET.SubElement(body, "freejoint", name=f"free_{key}")
        in_use = slot in active_slots
        if in_use:
            scene.current_reads.add(key)
        dims = BUILDERS[kind](scene, body, i, in_use)
        for geom in body.findall("geom"):
            geom.set("mass", "0")
        solid = scene.box(body, (0, 0, dims[2] / 2), dims, "#ffffff")
        solid.attrib.update(
            name=f"solid_{key}",
            contype="1",
            conaffinity="1",
            friction="1.2 .007 .001",
            rgba="0 0 0 0",
            mass=".055",
        )
    return scene, COMMANDS[kind]


class OrderingTable(ShelfTable):
    """Free-body ordering fixture with the same calibrated Franka display shelf."""

    grip_yaw = 0

    def __init__(self, kind, seed, *, active_slots):
        self.kind = kind
        self.grip_mm = GRIPS[kind]
        self._initialize_display(seed, build(kind, seed, active_slots))

    def metrics(self):
        supported = self.support()
        order = sorted(self.names, key=lambda n: -self.d.body(n).xpos[0])
        complete = bool(all(supported.values()) and self.state()[6] > 55)
        active = self.scene.current_reads
        return dict(
            task_complete=complete,
            preference_match=complete and set(order[: len(active)]) == active,
            supported=supported,
            order_from_Matts_left=order,
        )
