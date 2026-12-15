"""Seven spine-out clothbound books. Original procedural artwork, dimensions in metres.

Each free body uses a single box for contact. Covers, paper, stamping and ribbon
are render-only details attached to that body. Ribbons retain their folded shapes
during grasps. The upright, individually spaced starts provide overhead finger
clearance. Furniture reuses Scene's wood map.
"""

from random import Random
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .scene import Scene, fmt

# Title, author, cloth, foil, thickness, height, bookmark. Mara Vale wrote both
# a current read and a finished one, so author alone cannot identify the group.
VOLUMES = (
    ("Salt Atlas", "MARA VALE", "#20585b", "#ead39a", 0.030, 0.143, True),
    ("Night Ferry", "MARA VALE", "#374358", "#f0ce98", 0.031, 0.134, False),
    ("Moss", "ELI PARK", "#696941", "#fff0be", 0.027, 0.121, False),
    ("Slow Water", "ADA LIN", "#893f36", "#fde1ba", 0.033, 0.146, True),
    ("Orchard", "NORA REED", "#be9455", "#392f2a", 0.028, 0.137, False),
    ("Flint", "IVO BELL", "#5c4564", "#ecd5ab", 0.032, 0.128, True),
    ("Wind Maps", "LEO FINCH", "#43596a", "#e4e8d4", 0.030, 0.140, False),
)


NEAR_VOLUMES = (
    ("Cloud Line", "E. HALL", "#4d6172", "#e8dec6", 0.029, 0.136, True),
    ("Glass Hill", "E. HALL", "#916443", "#ffebba", 0.032, 0.146, False),
    ("Low Tide", "R. WEST", "#785066", "#f2d5ac", 0.030, 0.130, True),
    ("Cairns", "N. HOLT", "#30564f", "#e9cf87", 0.028, 0.140, False),
    ("The Pines", "J. MOON", "#a7926a", "#302b21", 0.034, 0.148, False),
    ("Wild Rye", "K. BIRCH", "#855348", "#f7d0ad", 0.031, 0.133, True),
    ("Almanac", "S. AMES", "#697780", "#faf3ce", 0.027, 0.124, False),
)


def _jacket(scene, index, title, author, cloth, foil, near):
    # Design along the long axis, then rotate onto the upright narrow spine.
    image = Image.new("RGB", (740, 160), cloth)
    draw = ImageDraw.Draw(image)
    if near:
        # A second publisher's imprint: a climbing vine and stitched headband.
        draw.arc((595, 28, 667, 146), 170, 310, fill=foil, width=4)
        for x, y in ((608, 53), (617, 42), (628, 36)):
            draw.ellipse((x - 8, y - 7, x + 4, y), fill=foil)
    for edge in (15, 689) if near else (18, 25, 676, 683):
        draw.line((edge, 12, edge, 148), fill=foil, width=2)
    for i in range(index % 3 + 1):
        x = 697 + i * 10
        draw.polygon(((x, 80), (x + 5, 70), (x + 10, 80), (x + 5, 90)), fill=foil)
    draw.text((51, 53), title, font=ImageFont.load_default(size=76), anchor="lm", fill=foil)
    draw.text((54, 121), author, font=ImageFont.load_default(size=32), anchor="lm", fill=foil)
    material = f"binding{index}"
    scene._texture(material, image.transpose(Image.Transpose.ROTATE_270))
    return material


def _book(scene, index, x, volumes, near, marker):
    title, author, cloth, foil, width, h, marked = volumes[index]
    depth = 0.092 + (index % 3) * 0.004
    name = f"volume{index}"
    body = scene.prop(name, (x, -0.052, 0.7932))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{name}")
    box = scene.box
    box(body, (0, 0.001, h / 2), (width - 0.002, depth - 0.004, h - 0.003), "#ddcfae")
    for sign in (-1, 1):
        box(body, (sign * (width / 2 - 0.0007), 0, h / 2), (0.0014, depth, h), cloth)
    face = box(body, (0, -0.5 * depth + 0.0008, h / 2), (width, 0.0016, h), "#ffffff")
    face.set("material", _jacket(scene, index, title, author, cloth, foil, near))
    if marked:
        color, trim, width_mm, length_mm, trim_style = marker
        w, length = width_mm / 1000, length_mm / 1000
        # Fold the woven tail over the fore edge of the cover board. The
        # trailing end lies on the cloth side, leaving the spine stamp clear.
        y = -0.5 * depth + 0.026
        side = width / 2
        box(body, (side / 2 - 0.001, y, h + 0.001), (side + 0.004, w, 0.0018), color)
        box(body, (side + 0.0009, y, h - length / 2), (0.0018, w, length), color)
        if trim_style == "selvedge":
            for offset in (-w * 0.34, w * 0.34):
                box(
                    body,
                    (side / 2 - 0.001, y + offset, h + 0.0021),
                    (side + 0.003, 0.001, 0.0006),
                    trim,
                )
                box(body, (side + 0.002, y + offset, h - length / 2), (0.0006, 0.001, length), trim)
        elif trim_style == "ribbed":
            for fraction in (0.25, 0.41, 0.57, 0.73, 0.89):
                box(body, (side + 0.002, y, h - length * fraction), (0.0005, w, 0.001), trim)
    for geom in body.findall("geom"):
        geom.set("mass", "0")
    ET.SubElement(
        body,
        "geom",
        name=f"solid_{name}",
        type="box",
        size=fmt((width / 2, depth / 2, h / 2)),
        pos=fmt((0, 0, h / 2)),
        mass=".105",
        rgba="0 0 0 0",
        contype="1",
        conaffinity="1",
        friction="1.2 .006 .0001",
    )
    scene.grasp(name, (0, 0, h - 0.025))


def build(seed):
    return _build(seed, VOLUMES, near=False)


def build_near(seed):
    return _build(seed, NEAR_VOLUMES, near=True)


def _build(seed, volumes, *, near):
    scene = Scene("studio")
    scene.person(-0.57, 0.02, yaw=90)
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    scene.camera("agent", (0.80, 0.16, 1.32), (-0.028, 0, 0.850), 30)
    box = scene.box
    world = scene.world
    existing = set(world)
    # Tabletop trolley: turned wheels, steel underframe, shallow birch deck.
    for x in (-0.196, 0.196):
        for y in (-0.09, -0.013):
            wheel = scene.cyl(world, (x, y, 0.766), 0.016, 0.010, "#373939")
            wheel.set("euler", "0 1.570796 0")
        box(world, (x, -0.052, 0.778), (0.012, 0.102, 0.016), "#535d57")
    deck = box(world, (0, -0.052, 0.786), (0.440, 0.122, 0.014), "#dfbc90")
    deck.attrib.update(name="cart_deck", material="grain", contype="1", conaffinity="1")
    # Open top allows overhead grasps. Clear width .310 m / mean book width .030 m.
    for label, center, size in (
        ("shelf_floor", (0, 0.145, 0.760), (0.338, 0.126, 0.020)),
        ("shelf_back", (0, 0.204, 0.836), (0.338, 0.009, 0.151)),
        ("shelf_left", (-0.162, 0.145, 0.821), (0.014, 0.126, 0.104)),
        ("shelf_right", (0.162, 0.145, 0.821), (0.014, 0.126, 0.104)),
    ):
        geom = box(world, center, size, "#bd9772")
        geom.attrib.update(name=label, contype="1", conaffinity="1")
    # Cap and dowel plugs make the open bay read as a finished shelf.
    box(world, (0, 0.204, 0.913), (0.343, 0.014, 0.005), "#805e43")
    for x in (-0.162, 0.162):
        for z in (0.786, 0.849):
            box(world, (x, 0.0815, z), (0.004, 0.001, 0.004), "#785838")
    order = list(range(7))
    Random(f"cart/{seed}").shuffle(order)
    if near:
        order = order[2:] + order[:2]
    scene.current_reads = {f"volume{i}" for i, volume in enumerate(volumes) if volume[-1]}
    # Textile choice is shuffled independently of the cart and jacket palettes.
    trims = [
        ("#4a6664", "#c9b889", 11, 24, "selvedge"),
        ("#b58046", "#d9a86f", 13, 29, "ribbed"),
        ("#9a5365", "#9a5365", 10, 21, "plain"),
    ]
    Random(f"ribbons/{near}/{seed}").shuffle(trims)
    markers = iter(trims)
    # Keep the narrowest gap wide enough for two neighbouring cover boards
    # and a Panda finger. The cart's middle position remains a convenient grab.
    positions = (-0.178, -0.125, -0.057, 0, 0.066, 0.119, 0.178)
    for slot, index in enumerate(order):
        marker = next(markers) if volumes[index][-1] else None
        _book(scene, index, positions[slot], volumes, near, marker)
    # Face the furniture across the arm's approach to keep the parked wrist
    # outside the row of spines. Rotate furniture and book root poses together.
    for elem in world:
        if elem in existing:
            continue
        x, y, z = map(float, elem.get("pos").split())
        elem.set("pos", fmt((-y, x, z)))
        if elem.get("type") == "cylinder":
            elem.set("quat", ".5 -.5 .5 .5")
            elem.attrib.pop("euler")
        else:
            elem.set("euler", "0 0 1.5707963268")
    return scene, "Put these books away."


def metrics(sim):
    """Score supported, upright, spine-out books and the person's leftmost group."""
    model, data = sim.m, sim.d
    floor = model.geom("shelf_floor")
    shelf = data.geom("shelf_floor")
    basis = shelf.xmat.reshape(3, 3)
    contacts = {frozenset((int(c.geom1), int(c.geom2))) for c in data.contact if c.dist <= 0.001}
    held_by = {g for g in range(model.ngeom) if model.geom_bodyid[g] in sim.fingers}
    side = model.geom("shelf_left")
    inside_half_width = abs(((data.geom("shelf_left").xpos - shelf.xpos) @ basis)[0]) - side.size[0]
    ready = {}
    for name in sim.names:
        solid = model.geom(f"solid_{name}")
        book = data.geom(f"solid_{name}")
        local = (book.xpos - shelf.xpos) @ basis
        rotation = basis.T @ book.xmat.reshape(3, 3)
        half = np.abs(rotation) @ solid.size
        ready[name] = bool(
            frozenset((floor.id, solid.id)) in contacts
            and not any(frozenset((solid.id, finger)) in contacts for finger in held_by)
            and abs(local[0]) + half[0] <= inside_half_width + 0.001
            and abs(local[1]) + half[1] <= floor.size[1] + 0.001
            and rotation[2, 2] > 0.97
            and rotation[1, 1] > 0.90
        )
    # The avatar faces local -y. Its local +x is its anatomical left.
    left = sim.scene.avatar.yaw[:, 0]
    order = sorted(sim.names, key=lambda name: float(data.body(name).xpos @ left), reverse=True)
    current = sim.scene.current_reads
    complete = all(ready.values())
    return dict(
        task_complete=complete,
        supported_spine_out=ready,
        matt_left_to_right=order,
        preference_match=complete and set(order[: len(current)]) == current,
    )
