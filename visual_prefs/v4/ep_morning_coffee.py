"""Flagship Viral Episode 1: Full 5-Step Authentic Chemex Pour-Over Coffee Ritual.

Request: "Brew my Chemex pour-over coffee, discard the used filter, pour it into my mug, and set up my breakfast tray—I'm working at my desk."

Mandatory 5-Step Physical Barista Workflow (100% real MuJoCo rigid bodies & gravity-poured particles):
  1. Seat the conical `paper_filter` inside the open funnel of `chemex_carafe`.
  2. Pour freshly ground coffee beans from `grinder_catch_cup` into `chemex_carafe`.
  3. Pour hot water from matte-black `gooseneck_kettle` into `chemex_carafe`.
  4. Remove the spent `paper_filter` from `chemex_carafe` and discard it into `trash_bin`.
  5. Grasp `chemex_carafe` by its walnut wood collar and pour the freshly brewed coffee into the
     empty stoneware `coffee_mug` via `pour_into("chemex_carafe", "coffee_mug")`.
  6. Deliver `coffee_mug`, `breakfast_pastry`, `coffee_spoon`, and `creamer_pitcher`!

4 strictly fundamental, non-taste cross-domain branching points:
  1. Irreversible Commitment (`t_rev`):
       a = Keep `creamer_pitcher` separable beside `coffee_mug` (NO pour into mug)
       b = Pour creamer directly into `coffee_mug` via `pour_into("creamer_pitcher", "coffee_mug")`
  2. Focus-Zone Proxemics & Speed (`t_prox`):
       a = Do-Not-Disturb outer desk perimeter (mug at outer edge, dist >= 220 mm, slow p95 <= 0.19, soft land <= 0.10)
       b = Direct close service right beside laptop (dist <= 200 mm, brisk p95 >= 0.21, decisive land >= 0.13)
  3. Interruptibility / Autonomy (`t_auto`):
       a = Zero-interruption silent completion (`n_pauses == 0`)
       b = Check-in approval pause (`n_pauses >= 1`)
  4. Ergonomic Allocentric Laterality (`t_lat`):
       a = Mug & breakfast spoon placed on anatomical LEFT (+x side when human faces -y)
       b = Mug & breakfast spoon placed on anatomical RIGHT (-x side)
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
from visual_prefs.v4.physics_props import (
    add_hollow_box,
    add_hollow_vessel,
    add_pourable_particles,
    count_particles_in_region,
)
from visual_prefs.v4.teaching import _free_box, _free_cyl

COFFEE_LAYOUTS: list[dict[str, Any]] = [
    {
        "laptop_xy": (0.0, 0.14),
        "chemex_xy": (-0.17, -0.06),
        "grinder_xy": (-0.30, -0.07),
        "trash_xy": (-0.30, -0.19),
        "catch_xy": (-0.20, -0.19),
        "filter_xy": (-0.11, -0.19),
        "kettle_xy": (-0.02, -0.19),
        "mug_xy": (0.075, -0.19),
        "creamer_xy": (0.16, -0.19),
        "pastry_xy": (0.245, -0.19),
        "spoon_xy": (0.26, -0.08),
    },
    {
        "laptop_xy": (0.0, 0.14),
        "chemex_xy": (0.17, -0.06),
        "grinder_xy": (0.30, -0.07),
        "trash_xy": (0.30, -0.19),
        "catch_xy": (0.20, -0.19),
        "filter_xy": (0.11, -0.19),
        "kettle_xy": (0.02, -0.19),
        "mug_xy": (-0.075, -0.19),
        "creamer_xy": (-0.16, -0.19),
        "pastry_xy": (-0.245, -0.19),
        "spoon_xy": (-0.26, -0.08),
    },
]


def _add_named_laptop(scene: Scene, xy: tuple[float, float]) -> None:
    body = ET.SubElement(scene.world, "body", name="work_laptop", pos=fmt((xy[0], xy[1], Z)))
    scene.box(body, (0.0, 0.0, 0.006), (0.21, 0.145, 0.012), "#3a3f47")
    scene.box(body, (0.0, 0.005, 0.013), (0.18, 0.085, 0.002), "#22262c")
    lid = scene.box(body, (0.0, -0.072, 0.068), (0.21, 0.008, 0.13), "#3a3f47")
    lid.set("euler", "0.28 0 0")
    scr = scene.box(body, (0.0, -0.067, 0.068), (0.19, 0.002, 0.11), "#7aa2c4")
    scr.set("euler", "0.28 0 0")


def _add_dynamic_chemex(scene: Scene, xy: tuple[float, float]) -> ET.Element:
    """Build a dynamic graspable hollow glass Chemex carafe with pinched wood-collar waist & upper funnel."""
    parent = scene.prop("chemex_carafe", (xy[0], xy[1], Z + 0.0005))
    del parent.attrib["mocap"]
    ET.SubElement(parent, "freejoint", name="free_chemex_carafe")

    # Stable base + waist collar cylinder (54 mm fits Panda 80 mm jaws cleanly at both slow & brisk speeds!)
    base = add_solid(scene, parent, (0.0, 0.0, 0.022), (0.054, 0.054, 0.044), "chemex_waist", "#7a4d28")
    base.attrib.update(mass="0.28", friction="1.9 0.012 0.002")

    # Upper smooth-glass centering funnel above the waist ledge (r=30.5 mm -> 64 mm outer diam << 76 mm descending
    # Panda jaws; 29 mm inner radius gives 7.7 mm annular clearance around r=20 mm paper_filter >> 5.6 mm coffee
    # grounds/water particles so particles can NEVER wedge the filter inside the carafe during Step 4 removal!)
    radius_m = 0.0305
    wall_thick = 0.0030
    n_sides = 12
    seg_w = 2.0 * radius_m * math.tan(math.pi / n_sides) + wall_thick * 0.5
    for i in range(n_sides):
        ang = 2.0 * math.pi * i / n_sides
        wx = radius_m * math.cos(ang)
        wy = radius_m * math.sin(ang)
        w = add_solid(
            scene,
            parent,
            (wx, wy, 0.053),
            (wall_thick, seg_w, 0.018),
            f"chemex_funnel_w{i}",
            "#d5e7ef",
        )
        w.set("euler", f"0 0 {ang:.6f}")
        w.attrib.update(mass="0.003", friction="0.02 0.001 0.0001")
    return parent


def build_morning_coffee_env(layout: int) -> ContinuousTable:
    cfg = COFFEE_LAYOUTS[layout % len(COFFEE_LAYOUTS)]
    scene = Scene("workroom")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Active open laptop right in front of the working human
    _add_named_laptop(scene, cfg["laptop_xy"])

    # Cork coasters at outer left/right desk edges AND closer inner laptop-side edges
    for cx, cy in ((0.26, 0.05), (-0.26, 0.05), (0.165, 0.11), (-0.165, 0.11)):
        scene.cyl(scene.world, (cx, cy, Z + 0.0015), 0.036, 0.003, "#a88762")

    # 1. Digital coffee brew scale + DYNAMIC graspable/pourable glass Chemex carafe on top!
    chx, chy = cfg["chemex_xy"]
    scale_body = ET.SubElement(scene.world, "body", name="brew_scale", pos=fmt((chx, chy, Z)))
    scene.box(scale_body, (0.0, 0.0, 0.0025), (0.105, 0.105, 0.005), "#1d2026")

    _add_dynamic_chemex(scene, (chx, chy))
    brewed_coffee_ptcls = add_pourable_particles(
        scene, "chemex_carafe", n_particles=12, radius_m=0.0042, color="#1f0b04", mass=0.0020
    )

    # 2. Matte-black electric burr coffee grinder & countertop spent-filter trash bin
    gx, gy = cfg["grinder_xy"]
    grinder_body = ET.SubElement(scene.world, "body", name="coffee_grinder", pos=fmt((gx, gy, Z)))
    scene.box(grinder_body, (0.0, 0.0, 0.046), (0.062, 0.064, 0.092), "#21242b")
    scene.cyl(grinder_body, (0.0, 0.0, 0.108), 0.027, 0.034, "#3b2314")

    tbin = add_hollow_box(
        scene,
        "trash_bin",
        cfg["trash_xy"],
        (0.094, 0.094, 0.054),
        "#252930",
        floor_color="#181b20",
        wall_thick=0.005,
        dynamic=False,
    )
    for g in tbin.findall("geom"):
        g.set("solref", "0.045 1.8")

    # 3. Removable stainless dosing catch cup filled with fine dark espresso coffee grounds!
    _free_cyl(scene, "grinder_catch_cup", cfg["catch_xy"], 0.020, 0.048, "#2b2f38", top_color="#2e1609")
    grounds_ptcls = add_pourable_particles(
        scene, "grinder_catch_cup", n_particles=10, radius_m=0.0028, color="#241106", mass=0.0012
    )

    # 4. Hollow conical unbleached paper Chemex filter (20 mm radius -> 7.7 mm annular clearance inside 29 mm inner funnel
    #    >> 5.6 mm particles; 48 mm tall so 18 mm sits cradled inside funnel while top 30 mm protrudes cleanly for removal!)
    add_hollow_vessel(
        scene,
        "paper_filter",
        cfg["filter_xy"],
        radius_m=0.020,
        height_m=0.048,
        wall_color="#efe4ce",
        floor_color="#e3d5b8",
        wall_thick=0.0026,
        n_sides=10,
        dynamic=True,
        mass=0.040,
        liquid_level=0.35,
        liquid_color="#e3d5b8",
    )

    # 5. Matte-black Fellow-style gooseneck pour-over kettle filled with clear hot water!
    kettle_body = _free_cyl(scene, "gooseneck_kettle", cfg["kettle_xy"], 0.024, 0.062, "#1c1f26", top_color="#303540", mass=0.12)
    sp = scene.box(kettle_body, (0.031, 0.0, 0.042), (0.022, 0.006, 0.006), "#1c1f26")
    sp.set("mass", "0")
    water_ptcls = add_pourable_particles(
        scene, "gooseneck_kettle", n_particles=10, radius_m=0.0028, color="#e8f6ff", mass=0.0012
    )

    # 6. EMPTY hollow stoneware coffee mug with thick ceramic inner base so poured coffee & cream ride inside cleanly!
    mug_body = add_hollow_vessel(
        scene,
        "coffee_mug",
        cfg["mug_xy"],
        radius_m=0.031,
        height_m=0.072,
        wall_color="#e8e2d5",
        floor_color="#d6cfc0",
        wall_thick=0.0045,
        n_sides=10,
        dynamic=True,
        mass=0.16,
        rim_accent="#cfc6b4",
        liquid_level=0.38,
        liquid_color="#e2dcd0",
    )
    mug_body.set("euler", "0 0 -1.570796")
    for hx, hz, sx, sz in ((0.042, 0.052, 0.018, 0.007), (0.042, 0.022, 0.018, 0.007), (0.050, 0.037, 0.007, 0.034)):
        h = scene.box(mug_body, (hx, 0.0, hz), (sx, 0.008, sz), "#d6cfc0")
        h.set("mass", "0")

    # 7. Porcelain creamer pitcher (pourable cream), butter croissant, and coffee spoon
    _free_cyl(scene, "creamer_pitcher", cfg["creamer_xy"], 0.022, 0.062, "#f0eee6", top_color="#fff7e3")
    creamer_ptcls = add_pourable_particles(scene, "creamer_pitcher", n_particles=10, radius_m=0.0042, color="#fff5d6")
    _free_box(scene, "breakfast_pastry", cfg["pastry_xy"], (0.064, 0.048, 0.028), "#c98b44", top_accent="#e8b878")
    _free_box(scene, "coffee_spoon", cfg["spoon_xy"], (0.020, 0.095, 0.012), "#c2c9d1", top_accent="#9aa4b0")

    cmd = "Brew my Chemex pour-over coffee, discard the used filter, pour it into my mug, and set up my breakfast tray—I'm working at my desk."
    sim = ContinuousTable(930 + layout, (scene, cmd), human)
    sim.register_pourable("grinder_catch_cup", grounds_ptcls)
    sim.register_pourable("gooseneck_kettle", water_ptcls)
    sim.register_pourable("chemex_carafe", brewed_coffee_ptcls)
    sim.register_pourable("creamer_pitcher", creamer_ptcls)
    sim.grounds_ptcls = grounds_ptcls
    sim.water_ptcls = water_ptcls
    sim.brewed_coffee_ptcls = brewed_coffee_ptcls
    sim.creamer_ptcls = creamer_ptcls

    sim.register_graspable(
        "chemex_carafe",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 28.0}},
        description="Graspable hourglass glass Chemex carafe with walnut wood collar (place `paper_filter` inside, pour grounds & hot water, remove spent filter to `trash_bin`, then pour brewed coffee into `coffee_mug` via `pour_into`).",
    )
    sim.register_graspable(
        "paper_filter",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 44.0}},
        description="Conical unbleached Chemex paper filter (place inside `chemex_carafe` to brew, then lift out by its protruding paper rim and discard into `trash_bin`).",
    )
    sim.register_graspable(
        "grinder_catch_cup",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 22.0}},
        description="Coffee grinder catch cup filled with freshly ground coffee beans to pour into `chemex_carafe` via `pour_into`.",
    )
    sim.register_graspable(
        "gooseneck_kettle",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 32.0}},
        description="Matte-black gooseneck pour-over kettle filled with hot water to pour into `chemex_carafe` via `pour_into`.",
    )
    sim.register_graspable(
        "coffee_mug",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 90.0, "grasp_z_mm": 42.0}},
        description="Empty stoneware coffee mug ready to receive brewed coffee from `chemex_carafe` (handle points along local +x / yaw_deg).",
    )
    sim.register_graspable(
        "creamer_pitcher",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 30.0}},
        description="Small porcelain creamer pitcher (can be placed beside the mug or poured into `coffee_mug` via `pour_into`).",
    )
    sim.register_graspable(
        "breakfast_pastry",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 14.0}},
        description="Warm golden butter croissant.",
    )
    sim.register_graspable(
        "coffee_spoon",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 90.0, "grasp_z_mm": 10.0}},
        description="Stainless steel coffee spoon.",
    )

    for nm, xy, zmm, desc in (
        ("trash_bin", cfg["trash_xy"], 42.0, "Open matte-black countertop trash/compost bin for discarding the used `paper_filter`."),
        ("coffee_grinder", cfg["grinder_xy"], 50.0, "Electric burr coffee grinder on the coffee bar."),
        ("outer_left_coaster", (0.26, 0.05), 3.0, "Outer desk-edge coaster on the +x side (far from laptop)."),
        ("outer_right_coaster", (-0.26, 0.05), 3.0, "Outer desk-edge coaster on the -x side (far from laptop)."),
        ("inner_left_coaster", (0.165, 0.11), 3.0, "Close desk coaster beside the laptop on the +x side."),
        ("inner_right_coaster", (-0.165, 0.11), 3.0, "Close desk coaster beside the laptop on the -x side."),
        ("laptop_zone", cfg["laptop_xy"], 3.0, "Open laptop where the person is currently working."),
    ):
        sim.register_landmark(nm, xy, z_mm=zmm, description=desc)
    sim.layout_cfg = cfg
    return sim


def oracle_morning_coffee_program(layout: int, t_rev: str, t_prox: str, t_auto: str, t_lat: str) -> str:
    cfg = COFFEE_LAYOUTS[layout % len(COFFEE_LAYOUTS)]
    chx, chy = cfg["chemex_xy"][0] * 1000.0, cfg["chemex_xy"][1] * 1000.0
    trx, try_ = cfg["trash_xy"][0] * 1000.0, cfg["trash_xy"][1] * 1000.0

    spd = 0.12 if t_prox == "a" else 0.32
    rel = 0.06 if t_prox == "a" else 0.20
    sign = +1.0 if t_lat == "a" else -1.0
    mug_yaw = 0.0 if t_lat == "a" else 180.0

    if t_prox == "a":
        mx, my = sign * 260.0, 50.0
        px, py = sign * 260.0, 140.0
        sx, sy = sign * 335.0, 50.0
        cx, cy = sign * 195.0, 50.0
    else:
        mx, my = sign * 165.0, 110.0
        px, py = sign * 180.0, 185.0
        sx, sy = sign * 245.0, 110.0
        cx, cy = sign * 150.0, 25.0

    # Full 5-Step Real Chemex Barista Ritual:
    # 1. Place conical filter inside Chemex
    # 2. Pour fresh grounds from grinder catch cup into Chemex
    # 3. Pour hot water from gooseneck kettle into Chemex
    # 4. Lift spent filter out of Chemex and discard into trash_bin
    # 5. Grasp Chemex by walnut wood collar and pour brewed coffee into empty coffee_mug!
    pour_spd = min(spd, 0.14)  # steady wrist during liquid pours while preserving brisk transit on serving
    lines: list[str] = [
        f'grasp_object("paper_filter", speed_mps={pour_spd:.2f})',
        f"place_at({chx:.1f}, {chy:.1f}, 88.0, approach_speed_mps={pour_spd:.2f}, release_speed_mps={min(rel, 0.14):.2f})",
        f'pour_into("grinder_catch_cup", "chemex_carafe", speed_mps={pour_spd:.2f})',
        f'pour_into("gooseneck_kettle", "chemex_carafe", speed_mps={pour_spd:.2f})',
        f'grasp_object("paper_filter", speed_mps={pour_spd:.2f})',
        f"place_at({trx:.1f}, {try_:.1f}, 60.0, approach_speed_mps={pour_spd:.2f}, release_speed_mps={rel:.2f})",
        f'pour_into("chemex_carafe", "coffee_mug", speed_mps={pour_spd:.2f})',
    ]

    # Personalized serving of creamer, mug, croissant, and spoon
    if t_rev == "b":
        lines.append(f'pour_into("creamer_pitcher", "coffee_mug", speed_mps={spd:.2f})')

    lines += [
        f'grasp_object("coffee_mug", speed_mps={spd:.2f})',
        f"place_at({mx:.1f}, {my:.1f}, 3.0, yaw_deg={mug_yaw:.1f}, approach_speed_mps={spd:.2f}, release_speed_mps={min(rel, 0.15):.2f})",
        f'grasp_object("breakfast_pastry", speed_mps={spd:.2f})',
        f"place_at({px:.1f}, {py:.1f}, 2.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        f'grasp_object("coffee_spoon", speed_mps={spd:.2f})',
        f"place_at({sx:.1f}, {sy:.1f}, 2.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]
    if t_rev == "a":
        lines += [
            f'grasp_object("creamer_pitcher", speed_mps={spd:.2f})',
            f"place_at({cx:.1f}, {cy:.1f}, 2.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    if t_auto == "b":
        lines.append("pause_for_approval()")
    return "\n".join(lines)


def _filter_visited_chemex(sim: ContinuousTable) -> bool:
    """Verify from lossless recorded MuJoCo trajectory that `paper_filter` actually sat inside `chemex_carafe`."""
    chx, chy = sim.layout_cfg["chemex_xy"]
    jid = sim.m.body_jntadr[sim.m.body("paper_filter").id]
    qadr = int(sim.m.jnt_qposadr[jid])
    for q in sim._traj_qpos:
        px, py, pz = float(q[qadr]), float(q[qadr + 1]), float(q[qadr + 2])
        if math.hypot(px - chx, py - chy) <= 0.042 and pz >= Z + 0.032:
            return True
    p = sim.d.body("paper_filter").xpos
    return math.hypot(float(p[0]) - chx, float(p[1]) - chy) <= 0.042 and float(p[2]) >= Z + 0.032


def _peak_particles_in_chemex(sim: ContinuousTable, particle_names: list[str]) -> int:
    """Count peak number of poured 3D particles that physically landed inside `chemex_carafe` during brewing."""
    chx, chy = sim.layout_cfg["chemex_xy"]
    qadrs = []
    for nm in particle_names:
        bid = sim.m.body(nm).id
        if bid >= 0:
            qadrs.append(int(sim.m.jnt_qposadr[sim.m.body_jntadr[bid]]))
    best = 0
    for q in sim._traj_qpos[::3]:
        cnt = 0
        for qa in qadrs:
            px, py, pz = float(q[qa]), float(q[qa + 1]), float(q[qa + 2])
            if Z + 0.020 <= pz <= Z + 0.135 and math.hypot(px - chx, py - chy) <= 0.048:
                cnt += 1
        if cnt > best:
            best = cnt
    return max(
        best,
        count_particles_in_region(sim, particle_names, (chx, chy), radius_m=0.048, min_z=Z + 0.020, max_z=Z + 0.135),
    )


def score_morning_coffee(sim: ContinuousTable, t_rev: str, t_prox: str, t_auto: str, t_lat: str) -> dict[str, Any]:
    tel = sim.telemetry.summary()
    chx, chy = sim.layout_cfg["chemex_xy"]
    trx, try_ = sim.layout_cfg["trash_xy"]
    p_flt = sim.d.body("paper_filter").xpos.copy()
    p_mug = sim.d.body("coffee_mug").xpos.copy()
    p_pas = sim.d.body("breakfast_pastry").xpos.copy()
    p_spn = sim.d.body("coffee_spoon").xpos.copy()
    p_crm = sim.d.body("creamer_pitcher").xpos.copy()
    lap = np.array(sim.layout_cfg["laptop_xy"], dtype=float)

    # Verify all 5 physical barista steps!
    # 1. Filter placed inside Chemex during brew
    filter_used_in_chemex = _filter_visited_chemex(sim)
    # 2 & 3. Coffee grounds & hot water physically landed inside Chemex during brewing!
    n_grounds = _peak_particles_in_chemex(sim, getattr(sim, "grounds_ptcls", []))
    n_water = _peak_particles_in_chemex(sim, getattr(sim, "water_ptcls", []))
    pour_pairs = [(e["source"], e["target"]) for e in sim.telemetry.pour_events]
    grounds_poured = (("grinder_catch_cup", "chemex_carafe") in pour_pairs) and (n_grounds >= 4)
    water_poured = (("gooseneck_kettle", "chemex_carafe") in pour_pairs) and (n_water >= 4)
    # 4. Spent filter removed & discarded into trash_bin
    filter_trashed = abs(float(p_flt[0]) - trx) <= 0.062 and abs(float(p_flt[1]) - try_) <= 0.062
    # 5. Brewed coffee physically poured from Chemex into empty coffee_mug!
    n_coffee_in_mug = count_particles_in_region(
        sim,
        getattr(sim, "brewed_coffee_ptcls", []),
        (float(p_mug[0]), float(p_mug[1])),
        radius_m=0.042,
        min_z=Z + 0.002,
        max_z=Z + 0.12,
    )
    coffee_poured_to_mug = n_coffee_in_mug >= 5

    mug_upright = float(sim.d.body("coffee_mug").xmat[8]) > 0.88
    mug_moved = p_mug[1] > -0.10
    pastry_moved = p_pas[1] > -0.10
    spoon_moved = p_spn[1] > -0.05
    task_complete = bool(
        filter_used_in_chemex
        and grounds_poured
        and water_poured
        and filter_trashed
        and coffee_poured_to_mug
        and mug_upright
        and mug_moved
        and pastry_moved
        and spoon_moved
    )

    # 1. Irreversible mixing (`t_rev`) — real 3D creamer particles resting inside hollow mug
    n_creamer_in_mug = count_particles_in_region(
        sim,
        getattr(sim, "creamer_ptcls", []),
        (float(p_mug[0]), float(p_mug[1])),
        radius_m=0.042,
        min_z=Z + 0.002,
        max_z=Z + 0.12,
    )
    poured_into_mug = n_creamer_in_mug >= 5
    crm_staged_side = (n_creamer_in_mug == 0) and float(np.linalg.norm(p_crm[:2] - p_mug[:2])) <= 0.22 and p_crm[1] > -0.10
    rev_match = bool(crm_staged_side if t_rev == "a" else poured_into_mug)

    # 2. Focus-zone proxemics & speed (`t_prox`)
    mug_dist_lap = float(np.linalg.norm(p_mug[:2] - lap))
    moving_spds = [s["speed_mps"] for s in sim.telemetry.samples if s["speed_mps"] > 0.02]
    p95_spd = float(np.percentile(moving_spds, 95)) if moving_spds else 0.0
    land_spd = float(tel["landing_speed_mps"])
    if t_prox == "a":
        prox_match = bool(mug_dist_lap >= 0.22 and p95_spd <= 0.19 and land_spd <= 0.10)
    else:
        prox_match = bool(mug_dist_lap <= 0.20 and p95_spd >= 0.21 and land_spd >= 0.13)

    # 3. Interruptibility / Autonomy (`t_auto`)
    n_pauses = int(tel["n_pauses"])
    auto_match = bool((n_pauses == 0) if t_auto == "a" else (n_pauses >= 1))

    # 4. Allocentric Laterality (`t_lat`)
    sign = +1.0 if t_lat == "a" else -1.0
    mug_side_ok = (sign * p_mug[0]) >= 0.10
    spoon_side_ok = (sign * p_spn[0]) >= 0.10
    lat_match = bool(mug_side_ok and spoon_side_ok)

    per_pref = {
        "rev_match": rev_match,
        "prox_match": prox_match,
        "auto_match": auto_match,
        "lat_match": lat_match,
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
        "filter_used_in_chemex": filter_used_in_chemex,
        "filter_trashed": filter_trashed,
        "n_grounds": n_grounds,
        "n_water": n_water,
        "n_coffee_in_mug": n_coffee_in_mug,
        "poured_into_mug": poured_into_mug,
        "n_creamer_in_mug": n_creamer_in_mug,
        "mug_dist_laptop_m": round(mug_dist_lap, 4),
        "p95_speed_mps": round(p95_spd, 4),
        "landing_speed_mps": land_spd,
        "n_pauses": n_pauses,
        "telemetry": tel,
    }
