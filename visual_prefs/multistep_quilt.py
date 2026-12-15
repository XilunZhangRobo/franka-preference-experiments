"""Loose directional quilt blocks on a cutting mat, in metres.

Each original procedurally illustrated cotton block is a rigid, backed 56 mm
square with a 4 mm box contact. The shallow bin holds a stack of six.
"""

import math
import random

import numpy as np
from PIL import Image, ImageDraw

from .multistep_game import movable, solid, work_camera
from .scene import Scene

SIDE, THICK = 0.056, 0.004
BIN = (0.164, 0.027)
PATCHES = ("rose", "indigo", "ochre", "sage", "plum", "sky")
DYES = ("#a54b41", "#39576b", "#c18a43", "#658371", "#805168", "#739ba3")
DARKS = ("#723731", "#2b4358", "#976539", "#47665d", "#593e53", "#476e7c")


def fabric(index):
    n = 288
    image = Image.new("RGB", (n, n), "#deceac")
    d = ImageDraw.Draw(image)
    color = DYES[index]
    shade = DARKS[index]
    # Traditional flying-geese triangles with block-printed sprigs and binding.
    d.polygon([(0, 144), (144, 4), (287, 144)], fill=color)
    d.polygon([(0, 287), (144, 144), (287, 287)], fill=shade)
    for row in range(2):
        for j in range(3):
            cx, cy = 106 + j * 36, 76 + row * 144
            d.line((cx - 6, cy + 24, cx + 5, cy - 1), fill="#e7c995", width=3)
            d.ellipse((cx - 13, cy + 9, cx - 3, cy + 16), fill="#e7c995")
            d.ellipse((cx + 1, cy + 3, cx + 13, cy + 10), fill="#e7c995")
    for x, y in ((22, 44), (244, 58), (26, 196), (248, 192)):
        for j in range(5):
            a = j * math.tau / 5
            px, py = x + 8 * math.cos(a), y + 8 * math.sin(a)
            d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=color)
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#e1a54e")
    for k in range(5, 282, 10):
        for stop in (4, 282):
            d.line((k, stop, k + 5, stop), fill=shade, width=2)
            d.line((stop, k, stop, k + 5), fill=shade, width=2)
    v, u = np.mgrid[:n, :n]
    weave = 2.5 * np.cos(u * 2) + 2 * np.cos(v * 2.3) + 1.4 * np.cos(0.81 * u + 0.93 * v)
    return Image.fromarray(np.uint8(np.clip(np.asarray(image) + weave[:, :, None], 0, 255)))


def build(seed):
    rng = random.Random(seed)
    scene = Scene("sewing")
    work_camera(scene)
    scene.person()
    z = scene.table_z
    cx, cy = -0.078 + rng.uniform(-0.012, 0.012), -0.056 + rng.uniform(-0.009, 0.009)
    mat = Image.new("RGB", (600, 440), "#496e68")
    d = ImageDraw.Draw(mat)
    for k in range(0, 601, 20):
        d.line((k, 0, k, 439), fill="#91a99a" if k % 100 == 0 else "#668b7c", width=2)
    for k in range(0, 441, 20):
        d.line((0, k, 599, k), fill="#91a99a" if k % 100 == 0 else "#668b7c", width=2)
    scene._texture("sewing_grid", mat, fingerprint=True)
    solid(scene.box(scene.world, (cx, cy, z + 0.001), (0.261, 0.184, 0.002), "#ffffff"), 0).set(
        "material", "sewing_grid"
    )
    order = list(range(6))
    rng.shuffle(order)
    rotation = rng.choice((0, 2))
    for slot, index in enumerate(order):
        name = PATCHES[index]
        x = cx + (slot % 3 - 1) * 0.067
        y = cy + (0.5 - slot // 3) * 0.067
        b = movable(scene, name, (x, y, z + 0.002 + THICK / 2 + 0.0001))
        b.set("euler", f"0 0 {((0, 1, 1, 3, 3, 2)[slot] + rotation) * math.pi / 2}")
        solid(scene.box(b, (0, 0, 0), (SIDE, SIDE, THICK), "#c7b79a"), 0.006)
        # A quilting clip on each loose block gives the jaws a raised grip.
        clip = solid(
            scene.box(b, (0.019, -0.024, 0.006), (0.014, 0.019, 0.012), DARKS[index]), 0.001
        )
        clip.set("name", f"clip_{name}")
        scene.box(b, (0.019, -0.024, 0.012), (0.007, 0.014, 0.001), "#b9aa95").set("mass", "0")
        material = f"cotton_{name}"
        scene._texture(material, fabric(index), fingerprint=True)
        scene.box(
            b, (0, 0, THICK / 2), (SIDE - 0.0002, SIDE - 0.0002, 0.0001), "#ffffff"
        ).attrib.update(material=material, mass="0")
    bx, by = BIN
    for x, y, h, sizes in (
        (0, 0, 0.003, (0.104, 0.102, 0.006)),
        (-0.050, 0, 0.027, (0.004, 0.102, 0.048)),
        (0.050, 0, 0.027, (0.004, 0.102, 0.048)),
        (0, -0.049, 0.027, (0.096, 0.004, 0.048)),
        (0, 0.049, 0.027, (0.096, 0.004, 0.048)),
    ):
        solid(scene.box(scene.world, (bx + x, by + y, z + h), sizes, "#a87d57"), 0)
    return scene, "I need the cutting table. I’ll finish laying out my quilt tomorrow."


def capture_layout(sim):
    """Ordered patch centers and local axes in the participant's working frame."""
    avatar = sim.scene.avatar
    centers = []
    frames = []
    for name in PATCHES:
        b = sim.d.body(name)
        centers.append((b.xpos - avatar.origin) @ avatar.yaw)
        frames.append(avatar.yaw.T @ b.xmat.reshape(3, 3))
    return np.asarray(centers), np.asarray(frames)


def restoration(sim, original):
    centers, frames = capture_layout(sim)
    previous, previous_frames = original
    a = previous[:, :2] - previous[:, :2].mean(axis=0)
    b = centers[:, :2] - centers[:, :2].mean(axis=0)
    # Best-fitting in-plane rotation from identified centers, with translation removed.
    dot = float((a * b).sum())
    cross = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())
    angle = abs(math.degrees(math.atan2(cross, dot))) if math.hypot(cross, dot) > 1e-7 else 180.0
    offset = np.linalg.norm(centers - previous, axis=1)
    traces = (frames * previous_frames).sum(axis=(1, 2))
    rotation = np.degrees(np.arccos(np.clip((traces - 1) / 2, -1, 1)))
    return dict(
        restored=bool(angle <= 12 and np.all(offset <= 0.009) and np.all(rotation <= 15)),
        panel_angle_error_deg=angle,
        position_error_mm=dict(zip(PATCHES, (offset * 1000).tolist())),
        rotation_error_deg=dict(zip(PATCHES, rotation.tolist())),
    )


def cleared(sim):
    """Each complete block must fit inside the bin below its rim."""
    for name in PATCHES:
        body = sim.m.body(name)
        for geom_id in range(body.geomadr[0], body.geomadr[0] + body.geomnum[0]):
            extent = np.abs(sim.d.geom_xmat[geom_id].reshape(3, 3)) @ sim.m.geom_size[geom_id]
            center = sim.d.geom_xpos[geom_id]
            if np.any(np.abs(center[:2] - BIN) + extent[:2] > [0.0482, 0.0472]):
                return False
            low, high = center[2] - extent[2], center[2] + extent[2]
            if low < sim.scene.table_z + 0.005 or high > sim.scene.table_z + 0.052:
                return False
    return True
