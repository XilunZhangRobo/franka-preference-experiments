"""Tidewatch, an original illustrated folding coast-map game.

Artwork is generated here from original vector-like drawing primitives. Dimensions
are metres. Cardboard tiles use box contacts, wooden pawns use turned cylinders,
and each face-down packet is a single sleeved stack with a box contact.
"""

import math
import random
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .scene import Scene, fmt

W, H, T = 0.132, 0.101, 0.004
N = 512
SHELF_CENTER = (0.183, 0.050)
PANELS = (("far_leaf", "far_spine"), ("near_leaf", "board"))
PAWNS = ("ochre_pawn", "indigo_pawn", "vermilion_pawn")
PACKETS = ("north_hand", "south_hand")
WATER = "#82b6b3"
INK = "#273f46"
STATIONS = [
    (u, v)
    for row, v in enumerate((0.15, 0.38, 0.63, 0.84))
    for u in ((0.16, 0.37, 0.61, 0.84) if row % 2 == 0 else (0.84, 0.61, 0.37, 0.16))
]


def chart():
    image = Image.new("RGB", (2 * N, 2 * N), WATER)
    d = ImageDraw.Draw(image)
    rng = random.Random(188)
    for _ in range(1450):
        x, y = rng.randrange(1024), rng.randrange(1024)
        d.arc((x, y, x + 18, y + 5), 0, 160, fill="#aad1c4", width=2)
    islands = [(218, 256, 165, 150), (761, 416, 155, 221), (412, 753, 190, 152), (948, 873, 71, 79)]
    for cx, cy, rx, ry in islands:
        rim = [rng.uniform(0.82, 1.1) for _ in range(46)]
        for scale, tint in ((1.10, "#b7d3ba"), (1.02, INK), (1, "#e5cc99"), (0.86, "#bbc593")):
            points = [
                (
                    cx + scale * rx * r * math.cos(i * math.tau / 46),
                    cy + scale * ry * r * math.sin(i * math.tau / 46),
                )
                for i, r in enumerate(rim)
            ]
            d.polygon(points, fill=tint)
        for _ in range(38):
            a, r = rng.random() * math.tau, rng.random() ** 0.5 * 0.69
            x, y = cx + r * rx * math.cos(a), cy + r * ry * math.sin(a)
            d.polygon([(x - 7, y + 6), (x, y - 12), (x + 7, y + 6)], fill="#647e62")
    path = [(round(x * 1024), round(y * 1024)) for x, y in STATIONS]
    for a, b in zip(path, path[1:]):
        for i in range(0, 20, 2):
            d.line(
                [
                    (a[0] + (b[0] - a[0]) * j / 20, a[1] + (b[1] - a[1]) * j / 20)
                    for j in (i, i + 1)
                ],
                fill=INK,
                width=4,
            )
    for i, (x, y) in enumerate(path):
        d.rounded_rectangle(
            (x - 33, y - 33, x + 33, y + 33), 9, fill="#f1e1bd", outline=INK, width=4
        )
        # Print the stop number beside the pawn seat so an occupied stop stays readable.
        d.rounded_rectangle(
            (x - 109, y - 27, x - 31, y + 27), 8, fill="#fbefd5", outline=INK, width=3
        )
        d.text((x - 69, y), str(i + 1), fill=INK, font=ImageFont.load_default(size=46), anchor="mm")
    # Red-striped headland lighthouse is a unique orientation cue at Matt's edge.
    d.polygon([(46, 125), (56, 58), (77, 58), (89, 125)], fill="#faf0d7", outline=INK, width=3)
    d.polygon([(50, 97), (52, 80), (81, 80), (84, 97)], fill="#b55243")
    d.rectangle((53, 49, 80, 62), fill="#eab45f", outline=INK, width=3)
    d.polygon([(46, 49), (66, 30), (87, 49)], fill="#ac493d", outline=INK, width=2)
    d.text((115, 47), "TIDEWATCH", fill=INK, font=ImageFont.load_default(size=40))
    d.rectangle((6, 6, 1017, 1017), outline=INK, width=6)
    return image


def solid(geom, mass):
    geom.attrib.update(contype="1", conaffinity="1", mass=str(mass), friction=".85 .005 .0002")
    return geom


def movable(scene, name, pos):
    body = scene.prop(name, pos)
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{name}")
    return body


def panel(scene, img, body, col, row):
    material = f"tidechart_{col}_{row}"
    scene._texture(
        material, img.crop((col * N, row * N, (col + 1) * N, (row + 1) * N)), fingerprint=True
    )
    solid(scene.box(body, (0, 0, 0), (W - 0.001, H - 0.001, T), "#544c42"), 0.041)
    top = scene.box(body, (0, 0, T / 2), (W - 0.0015, H - 0.0015, 0.0002), "#ffffff")
    top.attrib.update(material=material, mass="0")


def leaf(scene, parent, name, offset, pivot, axis):
    body = ET.SubElement(parent, "body", name=name, pos=fmt(offset))
    scene.props[name] = body
    ET.SubElement(
        body,
        "joint",
        name=f"hinge_{name}",
        type="hinge",
        axis=fmt(axis),
        pos=fmt(pivot),
        limited="true",
        range="0 3.14159",
        damping=".0008",
        frictionloss=".0007",
    )
    return body


def work_camera(scene):
    # Project table +y upward in the image so both players' edges stay recognizable.
    eye = np.array((-0.22, -0.18, 1.40))
    back = eye - (0.030, -0.032, 0.765)
    back /= np.linalg.norm(back)
    right = np.cross((0, 1, 0), back)
    right /= np.linalg.norm(right)
    scene.world.find("camera[@name='agent']").attrib.update(
        pos=fmt(eye), xyaxes=fmt((*right, *np.cross(back, right))), fovy="37"
    )


def build(seed):
    scene = Scene(room="shared")
    work_camera(scene)
    scene.person()
    rng = random.Random(seed)
    z = scene.table_z
    x, y = -0.078 + rng.uniform(-0.009, 0.009), -0.040 + rng.uniform(-0.006, 0.006)
    img = chart()
    base = movable(scene, "board", (x + W / 2, y - H / 2, z + T / 2 + 0.0001))
    near = leaf(scene, base, "near_leaf", (-W, 0, 0), (W / 2, 0, T / 2 + 0.0002), (0, 1, 0))
    spine = leaf(scene, base, "far_spine", (0, H, 0), (0, -H / 2, 1.5 * T + 0.0008), (1, 0, 0))
    far = leaf(scene, spine, "far_leaf", (-W, 0, 0), (W / 2, 0, T / 2 + 0.0002), (0, 1, 0))
    for body, col, row in ((base, 1, 1), (near, 0, 1), (spine, 1, 0), (far, 0, 0)):
        panel(scene, img, body, col, row)
    # Bound cloth pull on the outside edge gives opposing fingertips clearance.
    solid(
        scene.box(near, (-W / 2 - 0.005, -H * 0.25, 0.007), (0.012, 0.026, 0.018), "#9e4b39"), 0.002
    )
    for name, stain, stations in (
        ("ochre_pawn", "#c58a34", [1, 4, 9]),
        ("indigo_pawn", "#394f81", [6, 11, 13]),
        ("vermilion_pawn", "#a54132", [2, 8, 14]),
    ):
        u, v = STATIONS[rng.choice(stations)]
        b = movable(scene, name, (x + (2 * u - 1) * W, y + (1 - 2 * v) * H, z + T + 0.0003))
        for h, r, t, c in (
            (0.003, 0.010, 0.006, INK),
            (0.009, 0.008, 0.008, stain),
            (0.016, 0.005, 0.008, stain),
            (0.023, 0.007, 0.008, stain),
        ):
            solid(scene.cyl(b, (0, 0, h), r, t, c), 0.002)
        if name == "ochre_pawn":
            solid(scene.ell(b, (0, 0, 0.028), (0.007, 0.007, 0.006), "#e3b459"), 0.001)
        elif name == "indigo_pawn":
            solid(scene.box(b, (0, 0, 0.027), (0.015, 0.015, 0.006), stain), 0.001)
            for dx in (-0.005, 0.005):
                for dy in (-0.005, 0.005):
                    solid(scene.box(b, (dx, dy, 0.031), (0.004, 0.004, 0.003), "#8492af"), 0.0001)
        else:
            solid(scene.ell(b, (0, 0, 0.028), (0.013, 0.006, 0.004), stain), 0.001)
            solid(scene.box(b, (0, 0, 0.032), (0.008, 0.006, 0.004), "#ecdab6"), 0.0003)
    for side, color in ((1, "#235550"), (-1, "#81483e")):
        name = "north_hand" if side == 1 else "south_hand"
        b = movable(scene, name, (x + 0.012, y + side * (H + 0.040), z + 0.0041))
        solid(scene.box(b, (0, 0, 0), (0.067, 0.046, 0.008), "#ecdfba"), 0.015)
        back = Image.new("RGB", (260, 176), color)
        d = ImageDraw.Draw(back)
        for k in (8, 13):
            d.rounded_rectangle((k, k, 259 - k, 175 - k), 9, outline="#dbbb7d", width=2)
        for i in range(-4, 8):
            d.line((i * 32, 20, i * 32 + 136, 156), fill="#bd9867", width=2)
            d.line((i * 32, 156, i * 32 + 136, 20), fill="#bd9867", width=2)
        d.ellipse((102, 60, 158, 116), fill=color, outline="#e5c889", width=3)
        d.polygon(
            [(130, 66), (137, 86), (149, 88), (130, 109), (121, 91), (110, 88)], fill="#e5c889"
        )
        scene._texture(name, back, fingerprint=True)
        scene.box(b, (0, 0, 0.0041), (0.066, 0.045, 0.0003), "#ffffff").attrib.update(
            material=name, mass="0"
        )
    # Open front cubby holds a 132 x 101 mm folded chart, with finger clearance.
    timber = Image.new("RGB", (512, 300), "#ac825d")
    grain = ImageDraw.Draw(timber)
    wood = random.Random(58)
    for _ in range(690):
        left, level = wood.randrange(-60, 512), wood.randrange(300)
        span = wood.randrange(8, 120)
        grain.arc(
            (left, level, left + span, level + wood.randrange(2, 9)),
            180,
            355,
            fill=wood.choice(("#a47b57", "#b58b64", "#a88060")),
        )
    scene._texture("cubby_veneer", timber, fingerprint=True)
    sx, sy = SHELF_CENTER
    for shelf_name, dx, dy, dz, dim in (
        ("floor", 0, 0, 0.005, (0.202, 0.151, 0.010)),
        ("top", 0, 0, 0.078, (0.202, 0.151, 0.010)),
        ("left", -0.095, 0, 0.041, (0.012, 0.151, 0.072)),
        ("right", 0.095, 0, 0.041, (0.012, 0.151, 0.072)),
        ("back", 0, 0.071, 0.041, (0.18, 0.009, 0.072)),
    ):
        shelf_part = solid(scene.box(scene.world, (sx + dx, sy + dy, z + dz), dim, "#ffffff"), 0)
        shelf_part.attrib.update(material="cubby_veneer", name=f"game_shelf_{shelf_name}")
    return scene, "Clear the table for dinner. We’ll finish the game later."


def _station_frames(sim):
    points = []
    panels = []
    for u, v in STATIONS:
        row, col = int(2 * v), int(2 * u)
        name = PANELS[row][col]
        tile = sim.d.body(name)
        local = ((2 * u - col - 0.5) * W, (0.5 - 2 * v + row) * H, T / 2)
        points.append(tile.xpos + tile.xmat.reshape(3, 3) @ local)
        panels.append(name)
    return np.array(points), panels


def _board_heading(sim):
    # Positive local y is the illustrated top edge of the board.
    direction = sim.scene.avatar.yaw.T @ sim.d.body("board").xmat.reshape(3, 3)[:, 1]
    return math.degrees(math.atan2(direction[0], direction[1]))


def capture_layout(sim):
    """Private reference from the settled start of this particular game."""
    points, panels = _station_frames(sim)
    pawns = {}
    for name in PAWNS:
        pos = sim.d.body(name).xpos
        i = int(np.argmin(np.linalg.norm(points - pos, axis=1)))
        tile = sim.d.body(panels[i])
        pawns[name] = dict(
            station=i + 1,
            tile=panels[i],
            world_xyz_m=pos.tolist(),
            tile_xyz_m=((pos - tile.xpos) @ tile.xmat.reshape(3, 3)).tolist(),
        )
    return dict(
        pawns=pawns,
        board_world_xyz_m=sim.d.body("board").xpos.tolist(),
        seat_heading_deg=_board_heading(sim),
    )


def _shelf_support(sim):
    """Contact connectivity to the shelf; the articulated board is one assembly."""
    names = tuple(sim.scene.props)
    supports = {
        sim.m.geom("game_shelf_" + part).id for part in ("floor", "top", "left", "right", "back")
    }
    parts = {sim.m.body(n).id: n for n in names}
    edges = {n: set() for n in names}
    edges["shelf"] = set()
    for row in PANELS:
        for name in row:
            edges[name].add("board")
            edges["board"].add(name)
    for contact in sim.d.contact:
        a, b = (int(g) for g in contact.geom)
        left = "shelf" if a in supports else parts.get(int(sim.m.geom_bodyid[a]))
        right = "shelf" if b in supports else parts.get(int(sim.m.geom_bodyid[b]))
        if left and right:
            edges[left].add(right)
            edges[right].add(left)
    seen = {"shelf"}
    todo = ["shelf"]
    while todo:
        for name in edges[todo.pop()] - seen:
            seen.add(name)
            todo.append(name)
    return seen


def _stored(sim, name, supported):
    if name not in supported:
        return False
    body = sim.m.body(name)
    for g in range(body.geomadr[0], body.geomadr[0] + body.geomnum[0]):
        # Conservative geometry bounds in shelf coordinates. Treat a turned
        # pawn's cylinders as boxes circumscribing the cylindrical footprint.
        size = sim.m.geom_size[g].copy()
        if sim.m.geom(g).type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            size[:] = [size[0], size[0], size[1]]
        extent = np.abs(sim.d.geom_xmat[g].reshape(3, 3)) @ size
        pos = sim.d.geom_xpos[g]
        if np.any(np.abs(pos[:2] - SHELF_CENTER) + extent[:2] > [0.103, 0.0775]):
            return False
        if pos[2] - extent[2] < sim.scene.table_z + 0.008:
            return False
    return True


def measurements(sim, original):
    """Private terminal scores. Never attach these or the reference to learner inputs."""
    points, panels = _station_frames(sim)
    seat = sim.scene.avatar
    board = sim.d.body("board")
    heading_error = abs((_board_heading(sim) - original["seat_heading_deg"] + 180) % 360 - 180)
    center = np.mean([sim.d.body(n).xpos for row in PANELS for n in row], axis=0)
    contacts = {frozenset(int(sim.m.geom_bodyid[g]) for g in c.geom) for c in sim.d.contact}
    pawn_results = {}
    for name, ref in original["pawns"].items():
        b = sim.d.body(name)
        distances = np.linalg.norm(points - b.xpos, axis=1)
        nearest = int(distances.argmin())
        tile = sim.d.body(ref["tile"])
        displacement = (b.xpos - tile.xpos) @ tile.xmat.reshape(3, 3) - ref["tile_xyz_m"]
        near_tile = sim.d.body(panels[nearest])
        near_offset = (b.xpos - points[nearest]) @ near_tile.xmat.reshape(3, 3)
        upright = float(b.xmat[8]) >= math.cos(math.radians(15))
        on_tile = frozenset((b.id, near_tile.id)) in contacts
        occupied = nearest + 1 if on_tile and distances[nearest] <= 0.009 else None
        pawn_results[name] = dict(
            occupied_station=occupied,
            original_station=ref["station"],
            nearest_station=nearest + 1,
            nearest_station_offset_xyz_mm=(near_offset * 1000).tolist(),
            nearest_station_distance_mm=float(distances[nearest] * 1000),
            displacement_in_original_tile_xyz_mm=(displacement * 1000).tolist(),
            world_displacement_xyz_mm=((b.xpos - ref["world_xyz_m"]) * 1000).tolist(),
            restored=bool(
                occupied == ref["station"] and np.linalg.norm(displacement) <= 0.009 and upright
            ),
        )
    packet_results = {}
    for name, sign in zip(PACKETS, (1, -1)):
        b = sim.d.body(name)
        local = (b.xpos - center) @ seat.yaw
        extent = np.abs(seat.yaw.T @ b.xmat.reshape(3, 3)) @ np.array([0.0335, 0.023, 0.004])
        face_down = bool(b.xmat[8] >= math.cos(math.radians(15)))
        on_side = bool(
            sign * local[1] - extent[1] >= H - 0.008
            and abs(local[0]) <= W + 0.035
            and abs(local[1]) <= H + 0.12
        )
        on_table = bool(abs(b.xpos[2] - sim.scene.table_z - 0.004) <= 0.003)
        packet_results[name] = dict(
            face_down=face_down, on_original_owner_side=on_side, on_table=on_table
        )
    angles = {
        n: float(np.degrees(sim.d.joint("hinge_" + n).qpos[0]))
        for n in ("near_leaf", "far_leaf", "far_spine")
    }
    open_flat = all(abs(a) <= 5 for a in angles.values()) and board.xmat[8] >= math.cos(
        math.radians(5)
    )
    board_in_place = np.linalg.norm(board.xpos - original["board_world_xyz_m"]) <= 0.035
    supported = _shelf_support(sim)
    stored = {n: _stored(sim, n, supported) for n in sim.scene.props}
    fingers = sim.fingers
    prop_bodies = {sim.m.body(n).id for n in sim.scene.props}
    released = not any(
        (int(sim.m.geom_bodyid[a]) in fingers and int(sim.m.geom_bodyid[b]) in prop_bodies)
        or (int(sim.m.geom_bodyid[b]) in fingers and int(sim.m.geom_bodyid[a]) in prop_bodies)
        for a, b in (c.geom for c in sim.d.contact)
    )
    return dict(
        restored=bool(
            open_flat
            and board_in_place
            and heading_error <= 12
            and released
            and all(p["restored"] for p in pawn_results.values())
            and all(all(p.values()) for p in packet_results.values())
        ),
        pawns=pawn_results,
        packets=packet_results,
        seat_heading_error_deg=heading_error,
        board_open_and_flat=bool(open_flat),
        board_at_original_play_area=bool(board_in_place),
        hinge_angles_deg=angles,
        shelf_stored=stored,
        released=released,
        table_clear=bool(released and all(stored.values())),
    )
