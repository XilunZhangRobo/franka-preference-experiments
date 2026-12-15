"""Viral Episode 6: Fresh Floral Centerpiece Arrangement.

Request: "Arrange these fresh flowers into a centerpiece vase for the dining table."

4 strictly fundamental cross-domain aesthetic/functional branching points (taught strictly via
interactive robot-attempt -> human-correction visits on desk/shelf decor — NOT passive home observation!):
  1. Visual Density (`t_density`):
       a = Minimalist sculptural negative space (`2 <= n_stems_in_vase <= 3`)
       b = Lush abundant full bouquet (`n_stems_in_vase >= 4`)
  2. Dining Sightline Protection (`t_sight`):
       a = Low sightline-safe centerpiece (`0` tall stems inside vase; keeps eye-line across table open!)
       b = Tall dramatic focal centerpiece (`>= 1` tall stem inside vase)
  3. Chromatic Harmony (`t_palette`):
       a = Calm tonal neutral palette (ivory / blush / sage stems > bold stems in vase)
       b = Bold high-contrast palette (cobalt / amber / scarlet stems > tonal stems in vase)
  4. Spatial Balance (`t_sym`):
       a = Centered symmetric balance (`|mean_x_in_vase - vase_x| <= 14 mm`)
       b = Asymmetric Ikebana off-center sculptural cluster (`|mean_x_in_vase - vase_x| >= 18 mm`)
"""

from __future__ import annotations

import math
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from visual_prefs.accessible_shelf import add_solid
from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene, fmt
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable
from visual_prefs.v4.physics_props import add_hollow_vessel

FLOWER_SPECS: list[dict[str, Any]] = [
    # Tonal low stems (height 68 mm)
    {"name": "stem_ivory_low", "palette": "tonal", "tall": False, "height": 0.068, "bloom": "#f5efe0", "stem": "#4f7a4b"},
    {"name": "stem_blush_low", "palette": "tonal", "tall": False, "height": 0.068, "bloom": "#e8b8b8", "stem": "#4f7a4b"},
    {"name": "stem_sage_low", "palette": "tonal", "tall": False, "height": 0.068, "bloom": "#a3bfa1", "stem": "#476e43"},
    # Bold low stems (height 68 mm)
    {"name": "stem_cobalt_low", "palette": "bold", "tall": False, "height": 0.068, "bloom": "#2554b8", "stem": "#3d6e39"},
    {"name": "stem_amber_low", "palette": "bold", "tall": False, "height": 0.068, "bloom": "#e8981a", "stem": "#3d6e39"},
    {"name": "stem_scarlet_low", "palette": "bold", "tall": False, "height": 0.068, "bloom": "#cf2525", "stem": "#3d6e39"},
    # Tall focal stems (height 104 mm — visually dramatic & stable!)
    {"name": "stem_ivory_tall", "palette": "tonal", "tall": True, "height": 0.104, "bloom": "#faf4e3", "stem": "#4f7a4b"},
    {"name": "stem_scarlet_tall", "palette": "bold", "tall": True, "height": 0.104, "bloom": "#d91e2b", "stem": "#3d6e39"},
]

FLOWER_LAYOUTS: list[dict[str, Any]] = [
    {
        "vase_xy": (0.0, 0.08),
        "positions": [
            (-0.24, -0.10), (-0.16, -0.10), (-0.08, -0.10), (0.00, -0.10),
            (0.08, -0.10), (0.16, -0.10), (-0.18, -0.18), (0.18, -0.18),
        ],
    },
    {
        "vase_xy": (0.0, 0.08),
        "positions": [
            (0.24, -0.10), (0.16, -0.10), (0.08, -0.10), (0.00, -0.10),
            (-0.08, -0.10), (-0.16, -0.10), (0.18, -0.18), (-0.18, -0.18),
        ],
    },
]


def _add_flower_stem(scene: Scene, spec: dict[str, Any], xy: tuple[float, float]) -> None:
    """Create a realistic 3D standing flower stem (weighted base + slender green stalk + colorful multi-petal bloom)."""
    name = spec["name"]
    h = float(spec["height"])
    body = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{name}")

    # Weighted compact floral frog base (26 mm diam) so stems stand upright cleanly inside the hollow vase!
    bmass = "0.12" if spec["tall"] else "0.08"
    base = add_solid(scene, body, (0, 0, 0.009), (0.026, 0.026, 0.018), f"{name}_base", "#3b5938")
    base.attrib.update(mass=bmass, friction="1.5 0.01 0.002")
    # Slender vertical green stalk
    stalk_h = h - 0.028
    stalk = add_solid(scene, body, (0, 0, 0.018 + stalk_h / 2), (0.015, 0.015, stalk_h), f"{name}_stalk", spec["stem"])
    stalk.attrib.update(mass="0.006", friction="1.1 0.008 0.001")
    # Vivid sculpted floral bloom head (center + 4 petals)
    bz = h - 0.008
    c = spec["bloom"].lstrip("#")
    rgba = f"{int(c[0:2],16)/255:.3f} {int(c[2:4],16)/255:.3f} {int(c[4:6],16)/255:.3f} 1"
    ET.SubElement(body, "geom", name=f"{name}_bloom", type="sphere", pos=fmt((0, 0, bz)), size="0.0155", rgba=rgba, contype="0", conaffinity="0", mass="0")
    for ang in (0.0, 1.5708, 3.1416, 4.7124):
        px, py = 0.011 * math.cos(ang), 0.011 * math.sin(ang)
        ET.SubElement(body, "geom", name=f"{name}_p{int(ang*10)}", type="sphere", pos=fmt((px, py, bz - 0.003)), size="0.0105", rgba=rgba, contype="0", conaffinity="0", mass="0")
    # Bright stamen core
    ET.SubElement(body, "geom", name=f"{name}_core", type="sphere", pos=fmt((0, 0, bz + 0.008)), size="0.0065", rgba="0.95 0.82 0.25 1", contype="0", conaffinity="0", mass="0")


def build_flower_arrange_env(layout: int) -> ContinuousTable:
    cfg = FLOWER_LAYOUTS[layout % len(FLOWER_LAYOUTS)]
    scene = Scene("dining")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Woven dining table runner
    scene.box(scene.world, (0.0, 0.08, Z + 0.0015), (0.34, 0.16, 0.003), "#d4c8b4")

    # True hollow wide-mouth matte ceramic centerpiece bowl-vase (116 mm inner diam, 42 mm rim height)
    vx, vy = cfg["vase_xy"]
    add_hollow_vessel(
        scene,
        "centerpiece_vase",
        (vx, vy),
        radius_m=0.064,
        height_m=0.042,
        wall_color="#e8e3d8",
        floor_color="#c7c2b6",
        wall_thick=0.006,
        n_sides=12,
        dynamic=False,
        rim_accent="#b8ae9c",
    )

    for spec, pos in zip(FLOWER_SPECS, cfg["positions"]):
        _add_flower_stem(scene, spec, pos)

    cmd = "Arrange these fresh flowers into a centerpiece vase for the dining table."
    sim = ContinuousTable(1000 + layout, (scene, cmd), human)
    for spec in FLOWER_SPECS:
        kind = "tall focal" if spec["tall"] else "low"
        gz = 44.0 if spec["tall"] else 30.0
        sim.register_graspable(
            spec["name"],
            regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": gz}},
            description=f"Fresh {kind} cut flower stem ({spec['name'].replace('_', ' ')}).",
        )
    sim.register_landmark(
        "centerpiece_vase",
        cfg["vase_xy"],
        z_mm=20.0,
        description="Hollow wide-mouth matte ceramic centerpiece vase (116 mm open diameter, centered at x=0, y=80 mm).",
    )
    sim.layout_cfg = cfg
    return sim


def oracle_flower_arrange_program(layout: int, t_density: str, t_sight: str, t_palette: str, t_sym: str) -> str:
    spd, rel = 0.22, 0.08
    # Select stems matching (t_density, t_sight, t_palette)
    if t_palette == "a":
        lows = ["stem_ivory_low", "stem_blush_low", "stem_sage_low"]
        tall = "stem_ivory_tall"
        extra_low = "stem_amber_low"  # 4th low stem only needed if lush+low
    else:
        lows = ["stem_cobalt_low", "stem_amber_low", "stem_scarlet_low"]
        tall = "stem_scarlet_tall"
        extra_low = "stem_sage_low"

    if t_density == "a":  # Minimalist (3 stems)
        chosen = [lows[0], lows[1], tall] if t_sight == "b" else [lows[0], lows[1], lows[2]]
    else:  # Lush (4 stems)
        chosen = [lows[0], lows[1], lows[2], tall] if t_sight == "b" else [lows[0], lows[1], lows[2], extra_low]

    # Spatial coordinates INSIDE the 116 mm hollow vase (center (0, 80 mm), radius 58 mm)
    if t_sym == "a":
        slots_3 = [(-26.0, 80.0), (26.0, 80.0), (0.0, 80.0)]
        slots_4 = [(-28.0, 80.0), (28.0, 80.0), (0.0, 106.0), (0.0, 54.0)]
    else:
        # Asymmetric Ikebana sculptural cluster shifted to +x side of the wide hollow bowl-vase (well inside 58 mm inner rim!)
        slots_3 = [(32.0, 80.0), (12.0, 108.0), (12.0, 52.0)]
        slots_4 = [(33.0, 96.0), (33.0, 64.0), (8.0, 106.0), (8.0, 54.0)]

    slots = slots_3 if len(chosen) == 3 else slots_4
    lines: list[str] = []
    for nm, (sx, sy) in zip(chosen, slots):
        lines += [
            f'grasp_object("{nm}", speed_mps={spd:.2f})',
            f"place_at({sx:.1f}, {sy:.1f}, 8.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    return "\n".join(lines)


def score_flower_arrange(sim: ContinuousTable, t_density: str, t_sight: str, t_palette: str, t_sym: str) -> dict[str, Any]:
    vx, vy = sim.layout_cfg["vase_xy"]
    in_vase: list[tuple[dict[str, Any], np.ndarray]] = []
    for spec in FLOWER_SPECS:
        p = sim.d.body(spec["name"]).xpos.copy()
        upright = float(sim.d.body(spec["name"]).xmat[8]) > 0.72
        if upright and math.hypot(float(p[0]) - vx, float(p[1]) - vy) <= 0.064:
            in_vase.append((spec, p))

    n_in = len(in_vase)
    task_complete = bool(n_in >= 2)

    # 1. Density
    density_match = bool((2 <= n_in <= 3) if t_density == "a" else (n_in >= 4))

    # 2. Sightline protection
    n_tall = sum(1 for spec, _ in in_vase if spec["tall"])
    sight_match = bool((n_tall == 0) if t_sight == "a" else (n_tall >= 1))

    # 3. Chromatic harmony
    n_tonal = sum(1 for spec, _ in in_vase if spec["palette"] == "tonal")
    n_bold = sum(1 for spec, _ in in_vase if spec["palette"] == "bold")
    palette_match = bool((n_tonal > n_bold) if t_palette == "a" else (n_bold > n_tonal))

    # 4. Symmetry vs asymmetric Ikebana
    mean_dx_mm = float(np.mean([p[0] - vx for _, p in in_vase]) * 1000.0) if in_vase else 0.0
    sym_match = bool((abs(mean_dx_mm) <= 14.0) if t_sym == "a" else (abs(mean_dx_mm) >= 16.0))

    per_pref = {
        "density_match": density_match,
        "sight_match": sight_match,
        "palette_match": palette_match,
        "sym_match": sym_match,
    }
    n_matched = sum(int(v) for v in per_pref.values())
    joint_match = bool(task_complete and all(per_pref.values()))
    return {
        "task_complete": task_complete,
        "preference_match": joint_match,
        "joint_match": joint_match,
        "n_prefs_matched": n_matched,
        "n_prefs_total": 4,
        **per_pref,
        "n_stems_in_vase": n_in,
        "n_tall_in_vase": n_tall,
        "n_tonal": n_tonal,
        "n_bold": n_bold,
        "mean_dx_mm": round(mean_dx_mm, 1),
        "telemetry": sim.telemetry.summary(),
    }
