"""A sample library with tabbed boards and a three-place comparison tray."""

from xml.etree.ElementTree import SubElement

import mujoco
import numpy as np
from PIL import Image

from . import textile
from .cartesian_pilot import Table
from .five_craft import _print
from .scene import Scene

BRANDS = ["ARCO", "SOLA", "ELM", "BIRCH", "MESA", "LOOM"]
COLORS = [
    (114, 153, 127),
    (185, 117, 100),
    (103, 134, 158),
    (197, 175, 131),
    (150, 124, 157),
    (135, 146, 96),
]
POSITIONS = [(x, y) for y in (-0.152, -0.040) for x in (-0.134, 0, 0.134)]
TRAY_X = [-0.139, 0.0, 0.139]


def solid(geom, name, mass):
    geom.attrib.update(
        name=name, mass=str(mass), contype="1", conaffinity="1", friction="1.5 .045 .001"
    )
    return geom


def fabric(scene, i, paper):
    v, u = np.mgrid[:384, :630]
    warp = u / 2.8 + 0.13 * np.sin(v / 12)
    weft = v / 2.5 + 0.1 * np.cos(u / 17)
    base = np.array(COLORS[(i + 2 * paper) % 6])
    if paper:
        tone = 8 * np.cos(u / (5 + i)) + 5 * np.cos(v / (3 + i))
    else:
        twill = (np.floor(warp) + np.floor(weft) * (-1) ** (i % 2)) % (2 + i % 3)
        yarn = np.where(twill < 1, np.cos(2 * np.pi * warp), np.cos(2 * np.pi * weft))
        tone = 12 * yarn + 13 * ((u // (12 + i * 3) + v // (22 + i * 4)) % 2)
    return textile._texture(scene, f"material_{i}", base + tone[..., None])


def build(seed, paper=False):
    scene = Scene("studio" if paper else "sewing")
    scene.person(x=0, y=0.44)
    for target in scene.avatar.rest.values():
        target[1] += 0.11
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    scene.camera("agent", (0.24, -0.49, 1.38), (0, 0.002, 0.758), 40)
    scene.camera("matt", (0, 0.245, 1.22), (0, 0.05, 0.765), 61)
    z = scene.table_z
    solid(
        scene.box(scene.world, (0, 0.130, z + 0.008), (0.425, 0.158, 0.016), "#ab8b66"),
        "counter",
        0,
    )
    for j, x in enumerate(TRAY_X):
        solid(
            scene.box(scene.world, (x, 0.178, z + 0.032), (0.139, 0.060, 0.003), "#987454"),
            f"rail{j}",
            0,
        )
        for side in (-1,) if j == 0 else (1,) if j == 2 else ():
            solid(
                scene.box(
                    scene.world,
                    (x + side * 0.061, 0.181, z + 0.024),
                    (0.005, 0.036, 0.016),
                    "#75583d",
                ),
                f"rail{j}_{side}",
                0,
            )
    indices = np.random.default_rng(seed).permutation(6)
    for i, xy in enumerate(POSITIONS):
        k = int(indices[i])
        name = f"sample{i}"
        b = scene.prop(name, (*xy, z + 0.001))
        del b.attrib["mocap"]
        SubElement(b, "freejoint", name=f"free_{name}")
        solid(scene.box(b, (0, 0, 0.0025), (0.108, 0.082, 0.005), "#c2ad88"), f"board{i}", 0.054)
        face = scene.box(b, (0, -0.012, 0.0057), (0.100, 0.049, 0.0014), "#ffffff")
        face.attrib.update(name=f"fabric{i}", material=fabric(scene, k, paper), mass="0")
        _print(
            scene,
            b,
            (0, 0.028, 0.0056),
            (0.090, 0.020),
            BRANDS[k],
            f"{k + 2}17",
            "#2a3935",
            "#e6dbc2",
        )
        b.findall("geom")[-1].attrib.update(name=f"label{i}", mass="0")
        solid(
            scene.box(b, (0, -0.016, 0.020), (0.032, 0.019, 0.032), "#956e47"), f"handle{i}", 0.003
        )
        scene.grasp(name, (0, -0.016, 0.025))
    return scene, "Set out three samples on the counter so I can choose between them."


class SampleTable(Table):
    record_review_states = True
    metric_fovy = 47

    def __init__(self, seed, paper=False, *, prepared=None):
        super().__init__(seed, prepared=prepared if prepared is not None else build(seed, paper))
        self.strip_ids = {self.m.body(n).id for n in self.names}
        self.max_lift = dict.fromkeys(self.strip_ids, 0.0)
        self.park()

    def park(self):
        self.move([-215, -220, 125, 0, 0, 0, 70])

    def place_sample(self, sample, position, inset_mm):
        """Pinch a registered board tab, lower onto the tray, and slide to the requested depth."""
        if sample not in range(6) or position not in range(3) or not 0 <= inset_mm <= 38:
            raise ValueError("Invalid board, tray position or insertion depth")
        body = self.d.body(f"sample{sample}")
        x, y, z = 1000 * (body.xpos + body.xmat.reshape(3, 3) @ [0, -0.016, 0.025] - [0, 0, 0.75])
        dx = TRAY_X[position] * 1000
        if body.xpos[1] > 0.060 and abs(body.xpos[0] - TRAY_X[position]) < 0.060:
            # Regrasp across the tab. The fingertip opening is parallel to the rail,
            # so the far finger can reach a board already inserted under the lip.
            yaw = 90 + np.rad2deg(np.arctan2(body.xmat[3], body.xmat[0]))
            moves = []

            def move(tx, ty, tz, gap):
                command = [float(tx), float(ty), float(tz), 0, 0, float(yaw), gap]
                moves.append(dict(command=command, achieved=self.move(command)))

            move(x, y, 110, 60)
            move(x, y, z, 57)
            move(x, y, z, 0)
            tcp = self.state()
            goal = np.array([dx, 106 + inset_mm])
            target = tcp[:2] + goal - 1000 * body.xpos[:2]
            move(*target, tcp[2] + 0.8, 0)
            # Remove slip measured during transport before releasing the card.
            for _ in range(2):
                residual = goal - 1000 * body.xpos[:2]
                if np.linalg.norm(residual) <= 1:
                    break
                target = self.state()[:2] + residual
                move(*target, tcp[2] + 0.8, 0)
            move(*target, tcp[2], 0)
            move(*target, tcp[2], 60)
            move(*target, 110, 60)
            return moves
        targets = [
            (x, y, 110, 58),
            (x, y, z, 56),
            (x, y, z, 0),
            (x, y, 115, 0),
            (dx, 72, 115, 0),
            (dx, 72, 42, 0),
            (dx, 90 + inset_mm, 42, 0),
            (dx, 90 + inset_mm, 42, 54),
            (dx, 90 + inset_mm, 115, 54),
        ]
        moves = []
        for tx, ty, tz, gap in targets:
            command = [float(tx), float(ty), float(tz), 0, 0, 0, gap]
            moves.append(dict(command=command, achieved=self.move(command)))
        return moves

    def evaluate(self, folder):
        self.park()
        self.advance(100)
        with mujoco.Renderer(self.m, height=480, width=640) as cam:
            cam.update_scene(self.d, camera="matt")
            Image.fromarray(cam.render()).save(folder / "observer.png")
            cam.enable_segmentation_rendering()
            cam.update_scene(self.d, camera="matt")
            ids = cam.render()[..., 0]
        counter = self.m.geom("counter").id
        hits = {
            self.m.geom_bodyid[c.geom2 if c.geom1 == counter else c.geom1]
            for c in self.d.contact
            if counter in (c.geom1, c.geom2) and c.dist <= 0.0005
        }
        return [
            dict(
                sample=i,
                on_counter=self.m.body(n).id in hits,
                position=self.d.body(n).xpos.tolist(),
                pinched=self.m.body(n).id in self.bilateral,
                label_px=int((ids == self.m.geom(f"label{i}").id).sum()),
                face_px=int((ids == self.m.geom(f"fabric{i}").id).sum()),
            )
            for i, n in enumerate(self.names)
        ]
