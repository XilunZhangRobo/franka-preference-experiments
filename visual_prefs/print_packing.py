"""Three equally graspable display mounts and a tray with one padded bay."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .accessible_shelf import SHELF_TOP, SHELF_Y, SOURCE_Y, TABLE, ShelfTable, add_display_shelf
from .multistep_kitchen import _free, _solid
from .ordering_scenes import panel
from .scene import Scene

ART = ("wedding.jpg", "grace_hopper.jpg", "coastal_postcard.png")
DIR = Path(__file__).parent / "data/household"


class PrintTray(ShelfTable):
    def __init__(
        self,
        arrangement,
        padded,
        packed=False,
        *,
        artwork=None,
        sleeve=False,
        sleeve_contacts=False,
    ):
        if sorted(arrangement) != [0, 1, 2] or padded not in range(3):
            raise ValueError("Invalid three-print layout")
        self.kind = "prints"
        self.padded = padded
        s = Scene("studio")
        s.person(0, 0.42)
        s.rest_hand("right", (-0.16, 0.19, 0.818))
        s.rest_hand("left", (0.16, 0.19, 0.818))
        s.world.remove(s.world.find("camera[@name='agent']"))
        s.camera("agent", (0.11, -0.58, 1.19), (0, 0.004, 0.806), 50)
        add_display_shelf(s, 3)
        x_pad = float(s.slots[padded])
        walls = []
        for side in (-1, 1):
            walls.append(
                s.box(
                    s.world,
                    (x_pad + side * 0.050, SHELF_Y, SHELF_TOP + 0.023),
                    (0.009, 0.097, 0.046),
                    "#3b6264",
                )
            )
        walls.append(s.box(s.world, (x_pad, 0.098, 0.809), (0.107, 0.012, 0.078), "#3b6264"))
        if sleeve:
            # Fixed open-top rigid sleeve. The Franka lowers a mount into it vertically.
            walls.append(
                s.box(
                    s.world,
                    (x_pad, SHELF_Y - 0.031, SHELF_TOP + 0.020),
                    (0.107, 0.004, 0.040),
                    "#bdab86",
                )
            )
            if sleeve_contacts:
                for i, wall in enumerate(walls):
                    wall.attrib.update(
                        name=f"sleeve_wall_{i}",
                        contype="1",
                        conaffinity="1",
                        friction="1.2 .007 .001",
                    )
            s.label(s.world, (x_pad, 0.089, 0.870), "RIGID SLEEVE", 0.115, 0.026)
        else:
            s.label(s.world, (x_pad, 0.089, 0.870), "PADDED BAY", 0.115, 0.026)
        for j, (x, identity) in enumerate(zip(s.slots, arrangement, strict=True)):
            s.camera(f"detail{j}", (x, -0.39, 0.875), (x, SOURCE_Y, 0.799), 35)
            s.camera(f"packed{j}", (x, -0.18, 0.923), (x, SHELF_Y, 0.812), 40)
            y, z = (SHELF_Y, SHELF_TOP) if packed else (SOURCE_Y, TABLE)
            key = f"item{identity}"
            mount = _free(s, key, (x, y, z + 0.0002))
            s.box(mount, (0, 0, 0.036), (0.083, 0.026, 0.072), "#ded8c6")
            if artwork is None:
                with Image.open(DIR / ART[identity]) as im:
                    picture = ImageOps.pad(im.convert("RGB"), (470, 340), color="#faf7ef")
            else:
                picture = artwork[identity]
            panel(s, mount, f"image{identity}", (0, -0.0136, 0.038), 0.079, 0.062, picture)
            for geom in mount.findall("geom"):
                geom.set("mass", "0")
            proxy = _solid(s.box(mount, (0, 0, 0.036), (0.083, 0.026, 0.072), "#ffffff"), 0.055)
            proxy.attrib.update(name="solid_" + key, rgba="0 0 0 0")
        self._initialize_display(0, (s, "Pack the prints."))

    def metrics(self):
        supported = self.support()
        row = sorted(self.names, key=lambda name: self.d.body(name).xpos[0])
        xs = np.asarray([self.d.body(name).xpos[0] for name in row])
        complete = (
            all(supported.values())
            and self.state()[6] > 55
            and np.max(np.abs(xs - self.scene.slots)) < 0.030
        )
        return dict(
            task_complete=bool(complete),
            supported=supported,
            order=row,
            padded=int(self.padded),
            protected=row[self.padded] if complete else None,
            preference_match=bool(complete and row[self.padded] == "item0"),
        )
