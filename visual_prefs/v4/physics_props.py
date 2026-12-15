"""Physically realistic MuJoCo 4.0.1 household props: hollow vessels & gravity-driven particle pouring.

Instead of faking pouring or containment with software flags:
  - Hollow vessels (stockpots, mugs, ramekins, vases, terracotta pots, bowls) are built from
    a real colliding floor + N-sided perimeter walls so objects and poured particles fall
    through the open top, bounce off inner walls, and physically settle inside.
  - Pourable substances (chili/spice flakes, creamer droplets, soy sauce, water beads, soil pebbles)
    are real MuJoCo `<freejoint>` sphere bodies that stream out of the tilted container spout under
    9.81 m/s^2 gravity during `pour_into(src, dst, amount=...)`, and evaluators score their actual
    final 3D physical coordinates!
"""

from __future__ import annotations

import math
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from visual_prefs.accessible_shelf import add_solid
from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene, fmt


def add_hollow_vessel(
    scene: Scene,
    name: str,
    xy: tuple[float, float],
    radius_m: float,
    height_m: float,
    wall_color: str,
    *,
    floor_color: str | None = None,
    wall_thick: float = 0.005,
    n_sides: int = 10,
    dynamic: bool = False,
    mass: float = 0.12,
    rim_accent: str | None = None,
    liquid_level: float = 0.0,
    liquid_color: str | None = None,
) -> ET.Element:
    """Build a true hollow cylindrical-polygon vessel with colliding floor + open-top walls."""
    if dynamic:
        parent = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
        del parent.attrib["mocap"]
        ET.SubElement(parent, "freejoint", name=f"free_{name}")
        base_z = 0.0
    else:
        parent = ET.SubElement(scene.world, "body", name=name, pos=fmt((xy[0], xy[1], Z)))
        base_z = 0.0

    # Solid colliding bottom floor
    floor_h = max(0.006, wall_thick)
    fcol = floor_color or wall_color
    fl = add_solid(scene, parent, (0, 0, base_z + floor_h / 2), (2 * radius_m * 0.96, 2 * radius_m * 0.96, floor_h), f"{name}_floor", fcol)
    fl.attrib.update(friction="1.2 0.008 0.001")
    if dynamic:
        fl.set("mass", f"{mass * 0.5:.4f}")

    # N-sided colliding perimeter walls so particles/stems physically fall INSIDE and collide!
    seg_w = 2.0 * radius_m * math.tan(math.pi / n_sides) + wall_thick * 0.6
    wall_h = max(0.012, height_m - floor_h)
    for i in range(n_sides):
        ang = 2.0 * math.pi * i / n_sides
        wx = radius_m * math.cos(ang)
        wy = radius_m * math.sin(ang)
        w = add_solid(
            scene,
            parent,
            (wx, wy, base_z + floor_h + wall_h / 2),
            (wall_thick, seg_w, wall_h),
            f"{name}_w{i}",
            wall_color,
        )
        w.set("euler", f"0 0 {ang:.6f}")
        w.attrib.update(friction="1.0 0.006 0.001")
        if dynamic:
            w.set("mass", f"{(mass * 0.5) / n_sides:.4f}")

    if rim_accent:
        for i in range(n_sides):
            ang = 2.0 * math.pi * i / n_sides
            wx = radius_m * math.cos(ang)
            wy = radius_m * math.sin(ang)
            r = scene.box(parent, (wx, wy, base_z + height_m + 0.001), (wall_thick * 1.15, seg_w, 0.003), rim_accent)
            r.set("euler", f"0 0 {ang:.6f}")
            if dynamic:
                r.set("mass", "0")

    if liquid_level > 0.0 and liquid_color:
        lh = min(height_m - floor_h - 0.006, height_m * liquid_level)
        if lh > 0.002:
            # Make the liquid surface a gently colliding inner cylinder so floating creamer/spices sit visibly on top!
            c = liquid_color.lstrip("#")
            rgba = f"{int(c[0:2],16)/255:.3f} {int(c[2:4],16)/255:.3f} {int(c[4:6],16)/255:.3f} 1"
            rad_liq = max(0.008, radius_m - wall_thick * 1.15)
            liq = ET.SubElement(
                parent,
                "geom",
                name=f"{name}_liquid",
                type="cylinder",
                pos=fmt((0, 0, base_z + floor_h + lh / 2)),
                size=f"{rad_liq:.5f} {lh / 2:.5f}",
                rgba=rgba,
                friction="0.8 0.005 0.001",
            )
            if dynamic:
                liq.set("mass", "0.005")

    return parent


def add_hollow_box(
    scene: Scene,
    name: str,
    xy: tuple[float, float],
    size: tuple[float, float, float],
    wall_color: str,
    *,
    floor_color: str | None = None,
    wall_thick: float = 0.006,
    dynamic: bool = False,
    mass: float = 0.08,
) -> ET.Element:
    """Build a true 4-walled hollow open-top box (silicone divider cup, suitcase, tray, bin)."""
    sx, sy, sz = size
    if dynamic:
        parent = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
        del parent.attrib["mocap"]
        ET.SubElement(parent, "freejoint", name=f"free_{name}")
    else:
        parent = ET.SubElement(scene.world, "body", name=name, pos=fmt((xy[0], xy[1], Z)))

    fh = max(0.005, wall_thick)
    fcol = floor_color or wall_color
    fl = add_solid(scene, parent, (0, 0, fh / 2), (sx, sy, fh), f"{name}_fl", fcol)
    fl.attrib.update(friction="1.3 0.008 0.001")
    if dynamic:
        fl.set("mass", f"{mass * 0.45:.4f}")

    wh = max(0.008, sz - fh)
    walls = [
        ("n", (0, sy / 2 - wall_thick / 2, fh + wh / 2), (sx, wall_thick, wh)),
        ("s", (0, -sy / 2 + wall_thick / 2, fh + wh / 2), (sx, wall_thick, wh)),
        ("e", (sx / 2 - wall_thick / 2, 0, fh + wh / 2), (wall_thick, sy, wh)),
        ("w", (-sx / 2 + wall_thick / 2, 0, fh + wh / 2), (wall_thick, sy, wh)),
    ]
    for tag, pos, dims in walls:
        w = add_solid(scene, parent, pos, dims, f"{name}_{tag}", wall_color)
        w.attrib.update(friction="1.2 0.008 0.001")
        if dynamic:
            w.set("mass", f"{(mass * 0.55) / 4.0:.4f}")
    return parent


def add_pourable_particles(
    scene: Scene,
    source_name: str,
    *,
    n_particles: int = 12,
    radius_m: float = 0.0055,
    color: str = "#d93b26",
    mass: float = 0.0018,
) -> list[str]:
    """Add real MuJoCo dynamic sphere particles parked below table until poured from `source_name`."""
    names: list[str] = []
    for i in range(n_particles):
        nm = f"ptcl_{source_name}_{i:02d}"
        # Park cleanly in a non-colliding grid well below the tabletop until released from spout
        px = -0.45 + (i % 6) * 0.035
        py = -0.45 - (i // 6) * 0.035
        pz = 0.06
        body = ET.SubElement(scene.world, "body", name=nm, pos=fmt((px, py, pz)))
        ET.SubElement(body, "freejoint", name=f"free_{nm}")
        # Parse hex color to rgba
        c = color.lstrip("#")
        rgba = f"{int(c[0:2],16)/255:.3f} {int(c[2:4],16)/255:.3f} {int(c[4:6],16)/255:.3f} 1"
        ET.SubElement(
            body,
            "geom",
            name=f"g_{nm}",
            type="sphere",
            size=f"{radius_m:.5f}",
            mass=f"{mass:.5f}",
            rgba=rgba,
            friction="1.4 0.02 0.004",
            solimp="0.9 0.95 0.001",
            solref="0.030 1.6",
        )
        names.append(nm)
    return names


def count_particles_in_region(
    sim: Any,
    particle_names: list[str],
    center_xy: tuple[float, float],
    radius_m: float,
    *,
    min_z: float | None = None,
    max_z: float | None = None,
) -> int:
    """Count how many poured physical MuJoCo particles actually settled inside a 3D vessel region."""
    cx, cy = center_xy
    lo_z = (Z - 0.005) if min_z is None else min_z
    hi_z = (Z + 0.16) if max_z is None else max_z
    n = 0
    for nm in particle_names:
        p = sim.d.body(nm).xpos
        if lo_z <= float(p[2]) <= hi_z and math.hypot(float(p[0]) - cx, float(p[1]) - cy) <= radius_m:
            n += 1
    return n
