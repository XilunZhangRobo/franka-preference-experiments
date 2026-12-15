"""Physical teaching setups for serving coffee and inspecting two preserves designs."""

import math
import random
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont

from .five_photo_game import print_art, surface
from .prop_mesh import band, ring, rounded_solid
from .scene import Scene, rgba


def _solid(geom, mass):
    geom.attrib.update(contype="1", conaffinity="1", mass=str(mass), friction="1.1 .005 .0001")
    return geom


def _free(scene, name, xyz):
    body = scene.prop(name, xyz)
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name="free_" + name)
    return body


def _proxy(geom, mass):
    _solid(geom, mass).attrib.update(group="3", rgba="0 0 0 0")


def _setup(*, standing=False):
    s = Scene("kitchen")
    if standing:
        s.person(y=0.40, standing=True)
        s.camera("room", (1.65, -0.95, 1.37), (0, 0.14, 0.92), 51)
    else:
        s.person(y=0.50)
    s.world.remove(s.world.find("camera[@name='agent']"))
    s.camera("agent", (0.62, 0.12, 1.45), (0, 0, 0.785), 36)
    s.camera("detail", (0.16, -0.51, 1.24), (0, 0.04, 0.80), 40)
    return s


def _cup(s, name, xyz, glaze):
    b = _free(s, name, xyz)
    # Closed radial section with foot, curved exterior, lip and inner wall.
    profile = [
        (0.020, 0),
        (0.024, 0.001),
        (0.025, 0.005),
        (0.030, 0.012),
        (0.035, 0.045),
        (0.0358, 0.062),
        (0.0348, 0.064),
        (0.0328, 0.0635),
        (0.0323, 0.061),
        (0.031, 0.046),
        (0.026, 0.016),
        (0.020, 0.009),
    ]
    ring(
        s,
        b,
        name + "_shell",
        (0, 0, 0),
        [(a, h, False) for a, h in profile],
        glaze,
        sides=64,
        finish="enamel",
    )
    _proxy(s.cyl(b, (0, 0, 0.031), 0.034, 0.062, glaze), 0.128)

    def arc(t):
        return (0.031 + 0.024 * math.sin(t), 0, 0.035 + 0.019 * math.cos(t))

    for i in range(16):
        a, c = math.pi * i / 16, math.pi * (i + 1) / 16
        _solid(s.rod(b, arc(a), arc(c), 0.0038, glaze), 0.00075)
    s.cyl(b, (0, 0, 0.052), 0.0312, 0.001, "#422719").set("mass", "0")
    band(s, b, name + "_crema", (0, 0, 0.0526), 0.0312, 0.0298, 0.00035, "#ae8151", finish="matte")
    bubbles = random.Random(name)
    for _ in range(19):
        angle, radius = bubbles.uniform(0.2, 3.2), bubbles.uniform(0.0274, 0.030)
        size = bubbles.uniform(0.00032, 0.00115)
        s.ell(
            b,
            (radius * math.cos(angle), radius * math.sin(angle), 0.05265),
            (size, size * 0.84, 0.00020),
            "#c6a078",
        ).set("mass", "0")
    s.grasp(name, (0, 0, 0.032))
    return b


def coffee(seed):
    s = _setup(standing=True)
    z = s.table_z
    rng = random.Random(seed)
    side = rng.choice((-1, 1))
    tray = _free(s, "serving_tray", (side * 0.192, -0.005, z))
    rounded_solid(s, tray, "serving_tray", (0, 0, 0), 0.145, 0.312, 0.009, 0.014, "#94674b")
    tray.find("geom").set("material", "grain")
    _proxy(s.box(tray, (0, 0, 0.0045), (0.145, 0.312, 0.009), "#94674b"), 0.17)
    for x in (-0.070, 0.070):
        _solid(s.box(tray, (x, 0, 0.0135), (0.004, 0.298, 0.011), "#986f50"), 0.005)
    for y in (-0.151, 0.151):
        _solid(s.box(tray, (0, y, 0.014), (0.138, 0.005, 0.012), "#94674b"), 0.005)
    for i, (y, glaze) in enumerate(zip((-0.100, 0, 0.100), ("#45756f", "#eedbb4", "#a95942"))):
        cup = _cup(s, f"cup{i}", (side * 0.192, y - 0.005, z + 0.0093), glaze)
        if side == 1:
            cup.set("euler", "0 0 3.14159")
        coaster = s.cyl(
            s.world,
            (-side * (0.167 + (i % 2) * 0.060), y + 0.001, z + 0.002),
            0.044,
            0.004,
            "#997953",
        )
        coaster.set("name", f"coffee_coaster{i}")
        _solid(coaster, 0)
        band(
            s,
            s.world,
            f"coaster{i}_edge",
            (-side * (0.167 + (i % 2) * 0.060), y + 0.001, z + 0.0035),
            0.044,
            0.0425,
            0.0013,
            "#b28d62",
            finish="matte",
        )
    photo = _free(s, "wedding_print", (rng.uniform(-0.016, 0.016), rng.uniform(-0.026, 0.026), z))
    surface(s, photo, (0.102, 0.071), print_art(True), "family_print", 0.001)
    _solid(photo.find("geom"), 0.008)
    photo.set("euler", f"0 0 {rng.uniform(-0.25, 0.25):.5f}")
    return s, "Serve the three coffees on the coasters, then place the empty tray at the back."


def _seal_art(title, color, plum):
    image = Image.new("RGB", (384, 384), "#f2e4cb")
    d = ImageDraw.Draw(image)
    d.ellipse((12, 12, 372, 372), outline=color, width=7)
    d.ellipse((22, 22, 362, 362), outline=color, width=2)
    for x, y in ((161, 125), (201, 107), (221, 145)):
        d.ellipse((x - 23, y - 24, x + 23, y + 26), fill=color)
        d.arc((x - 8, y - 32, x + 38, y - 5), 190, 295, fill="#546b46", width=5)
        d.arc((x - 16, y - 18, x + 14, y + 18), 145, 230, fill="#ead9b9", width=3)
    for y, text, size in [
        (196, title, 59),
        (251, "THYME" if plum else "HONEY", 27),
        (293, "KITCHEN PRESERVES", 20),
    ]:
        d.text((192, y), text, font=ImageFont.load_default(size=size), fill=color, anchor="mm")
    return image


def _seal(s, name, xyz, design):
    b = _free(s, name, xyz)
    _solid(s.cyl(b, (0, 0, 0.002), 0.0285, 0.004, "#e5ceaa"), 0.006)
    # Printed square inset on an independent round seal. Its blank carrier has a pinchable rim.
    g = s.box(b, (0, 0, 0.0041), (0.039, 0.039, 0.0003), "#ffffff")
    g.set("material", design + "_art")
    g.set("mass", "0")
    # Folded peel tab on the backing leaves a pinch point above the dispenser.
    _solid(s.box(b, (0.027, 0, 0.009), (0.014, 0.011, 0.015), "#d9bc87"), 0.0006)
    return b


def preserves(seed):
    s = _setup()
    z = s.table_z
    first = random.Random(seed).choice(("FIG", "PLUM"))
    designs = [first, "PLUM" if first == "FIG" else "FIG"]
    for name, tone in (("FIG", "#694436"), ("PLUM", "#5a3d56")):
        s._texture(name + "_art", _seal_art(name, tone, name == "PLUM"), fingerprint=True)
    ET.SubElement(
        s.asset,
        "material",
        name="preserve_glass",
        rgba=".84 .93 .90 .28",
        specular=".85",
        shininess=".85",
        roughness=".10",
    )
    for row, design in enumerate(designs):
        y = 0.12 - row * 0.102
        tone = "#854735" if design == "FIG" else "#5d3343"
        for i, x in enumerate((-0.235, -0.139, -0.043)):
            name = f"jar{row}_{i}"
            jar = _free(s, name, (x, y, z))
            profile = [
                (0.026, 0),
                (0.030, 0.002),
                (0.032, 0.006),
                (0.033, 0.047),
                (0.031, 0.052),
                (0.028, 0.055),
                (0.027, 0.064),
                (0.022, 0.064),
                (0.021, 0.005),
            ]
            ring(
                s,
                jar,
                name + "_glass",
                (0, 0, 0),
                [(a, h, False) for a, h in profile],
                "#e0ebe6",
                sides=56,
                finish="enamel",
            )
            jar.find("geom").set("material", "preserve_glass")
            fill_height = 0.049 + (i % 3) * 0.001
            s.cyl(jar, (0, 0, 0.005 + fill_height / 2), 0.0312, fill_height, tone).set("mass", "0")
            flecks = random.Random(name)
            for _ in range(28):
                a = flecks.uniform(0, math.tau)
                xyz = (0.031 * math.cos(a), 0.031 * math.sin(a), flecks.uniform(0.009, 0.046))
                s.ell(
                    jar, xyz, (0.0009, 0.0009, 0.00055), "#b78858" if design == "FIG" else "#834758"
                ).set("mass", "0")
            _proxy(s.cyl(jar, (0, 0, 0.032), 0.0325, 0.064, tone), 0.120)
            cap = _solid(s.cyl(jar, (0, 0, 0.065), 0.033, 0.007, "#bda275"), 0.008)
            cap.set("material", "cargo_steel_ac9268")
            cap.set("rgba", rgba("#bca77f"))
            band(
                s,
                jar,
                name + "_rim",
                (0, 0, 0.066),
                0.0336,
                0.0324,
                0.0030,
                "#ac9268",
                finish="steel",
            )
            for k in range(32):
                a = k * math.tau / 32
                xx, yy = 0.0331 * math.cos(a), 0.0331 * math.sin(a)
                s.rod(jar, (xx, yy, 0.0627), (xx, yy, 0.0676), 0.00055, "#a28862").set("mass", "0")
            # One completed first jar. Remaining seals rest separately in a two-row dispenser.
            if row == 0 and i == 0:
                location = (x, y, z + 0.0687)
            else:
                location = (0.052 + i * 0.070, y, z + 0.006)
            _seal(s, f"seal{row}_{i}", location, design)
    deck = s.box(s.world, (0.122, 0.07, z + 0.003), (0.219, 0.193, 0.006), "#b7956e")
    _solid(deck, 0)
    # Raised stops register a single jar during application.
    _solid(s.box(s.world, (0, -0.133, z + 0.004), (0.107, 0.102, 0.008), "#54726b"), 0)
    for x in (-0.045, 0.045):
        _solid(s.box(s.world, (x, -0.133, z + 0.011), (0.008, 0.09, 0.014), "#9a886b"), 0)
    return s, "Finish labeling both batches of preserves for the sale."
