"""Viral Episode 2: Custom Bento Lunch Box ("Foods Don't Touch!").

Request: "Assemble my lunch tray."

4 strictly fundamental, non-taste cross-domain branching points:
  1. Wet/Dry Physical Segregation (`t_seg` — "Foods Don't Touch!"):
       a = Place `silicone_cup` into the bento tray and place `glazed_protein` inside `silicone_cup`,
           strictly separated from dry `rice_triangle` (sep >= 75 mm)
       b = Skip silicone divider (leave outside tray) and plate `glazed_protein` directly beside `rice_triangle`
  2. Sauce on Side vs. Drizzled Directly (`t_rev`):
       a = Pour `sauce_cruet` into `side_ramekin` (keep separable!)
       b = Pour `sauce_cruet` directly over `glazed_protein` via `pour_into("sauce_cruet", "glazed_protein")`
  3. Pre-Portioned Ready-to-Eat vs. Whole-Fresh + Knife (`t_prep`):
       a = Plate `sliced_fruit` into the bento tray (leaving `whole_fruit` & `paring_knife` unused)
       b = Plate `whole_fruit` + `paring_knife` onto/beside the lunch tray
  4. Utensil Laterality (`t_lat`):
       a = Place `lunch_fork` on anatomical LEFT (+x side of tray when human faces -y)
       b = Place `lunch_fork` on anatomical RIGHT (-x side of tray)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable
from visual_prefs.v4.physics_props import (
    add_hollow_box,
    add_hollow_vessel,
    add_pourable_particles,
    count_particles_in_region,
)
from visual_prefs.v4.teaching import _free_box, _free_cyl

BENTO_LAYOUTS: list[dict[str, Any]] = [
    {
        "tray_xy": (0.0, 0.06),
        "ramekin_xy": (0.20, 0.06),
        "cup_xy": (-0.21, 0.06),
        "protein_xy": (-0.22, -0.16),
        "rice_xy": (-0.12, -0.16),
        "sliced_xy": (-0.02, -0.16),
        "whole_xy": (0.08, -0.16),
        "knife_xy": (0.16, -0.16),
        "sauce_xy": (0.24, -0.16),
        "fork_xy": (-0.25, -0.06),
    },
    {
        "tray_xy": (0.0, 0.06),
        "ramekin_xy": (-0.20, 0.06),
        "cup_xy": (0.21, 0.06),
        "protein_xy": (0.22, -0.16),
        "rice_xy": (0.12, -0.16),
        "sliced_xy": (0.02, -0.16),
        "whole_xy": (-0.08, -0.16),
        "knife_xy": (-0.16, -0.16),
        "sauce_xy": (-0.24, -0.16),
        "fork_xy": (0.25, -0.06),
    },
]


def build_bento_lunch_env(layout: int) -> ContinuousTable:
    cfg = BENTO_LAYOUTS[layout % len(BENTO_LAYOUTS)]
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # True hollow 4-walled oak bento lunch tray (260 x 150 mm)
    tx, ty = cfg["tray_xy"]
    add_hollow_box(scene, "bento_tray_body", (tx, ty), (0.26, 0.15, 0.022), "#9e7b52", floor_color="#c8a57a", wall_thick=0.007, dynamic=False)
    # True hollow porcelain dipping ramekin
    rx, ry = cfg["ramekin_xy"]
    add_hollow_vessel(scene, "side_ramekin_body", (rx, ry), radius_m=0.032, height_m=0.026, wall_color="#f2f0e8", floor_color="#dcd8ce", wall_thick=0.0045, n_sides=10, dynamic=False)

    # True hollow 4-walled teal silicone separator cup (68 x 68 x 15 mm low-rimmed cup never snags jaws on drop-in!)
    add_hollow_box(scene, "silicone_cup", cfg["cup_xy"], (0.068, 0.068, 0.015), "#2b8a80", floor_color="#1b5d56", wall_thick=0.0045, dynamic=True, mass=0.09)
    # Lunch items (glazed_protein 46 x 46 mm drops physically INSIDE the hollow silicone cup!)
    _free_box(scene, "glazed_protein", cfg["protein_xy"], (0.046, 0.046, 0.024), "#8f3b22", top_accent="#c95b36")
    _free_box(scene, "rice_triangle", cfg["rice_xy"], (0.052, 0.052, 0.026), "#f5f4ee", top_accent="#222529")
    _free_box(scene, "sliced_fruit", cfg["sliced_xy"], (0.056, 0.044, 0.020), "#5ca864", top_accent="#d9f2cc")
    _free_cyl(scene, "whole_fruit", cfg["whole_xy"], 0.026, 0.046, "#c93838", top_color="#6aa84f")
    _free_box(scene, "paring_knife", cfg["knife_xy"], (0.018, 0.095, 0.012), "#3b414a", top_accent="#c8cfd6")
    _free_cyl(scene, "sauce_cruet", cfg["sauce_xy"], 0.020, 0.064, "#3b2316", top_color="#d9a441")
    sauce_ptcls = add_pourable_particles(scene, "sauce_cruet", n_particles=10, radius_m=0.0046, color="#3a1c0d")
    _free_box(scene, "lunch_fork", cfg["fork_xy"], (0.020, 0.100, 0.012), "#c2c9d1", top_accent="#8c96a3")

    cmd = "Assemble my lunch tray."
    sim = ContinuousTable(950 + layout, (scene, cmd), human)
    sim.register_pourable("sauce_cruet", sauce_ptcls)
    sim.sauce_ptcls = sauce_ptcls
    for nm, gz, yoff, desc in (
        ("silicone_cup", 14.0, 0.0, "Removable teal silicone separator cup (68 x 68 mm) that fits inside the bento tray."),
        ("glazed_protein", 14.0, 0.0, "Saucy glazed chicken/tofu portion (wet item)."),
        ("rice_triangle", 14.0, 0.0, "Crisp dry rice block wrapped with nori (dry item)."),
        ("sliced_fruit", 12.0, 0.0, "Pre-sliced bite-size apple wedges ready to eat."),
        ("whole_fruit", 22.0, 0.0, "Whole uncut red apple."),
        ("paring_knife", 10.0, 90.0, "Small paring knife for slicing fresh fruit."),
        ("sauce_cruet", 30.0, 0.0, "Dark soy/teriyaki sauce cruet (can pour via `pour_into` into `side_ramekin` or `glazed_protein`)."),
        ("lunch_fork", 10.0, 90.0, "Stainless steel lunch fork."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}}, description=desc)

    sim.register_landmark("bento_tray", cfg["tray_xy"], z_mm=10.0, description="Main open wooden bento lunch tray (260 x 150 mm, x in [-130, +130], y in [-15, +135]).")
    sim.register_landmark("side_ramekin", cfg["ramekin_xy"], z_mm=18.0, description="Small white side dipping ramekin beside the bento tray.")
    sim.layout_cfg = cfg
    return sim


def oracle_bento_lunch_program(layout: int, t_seg: str, t_rev: str, t_prep: str, t_lat: str) -> str:
    spd, rel = 0.22, 0.10
    lines: list[str] = []
    if t_seg == "a":
        # Strict segregation: place silicone cup on left side of tray, put wet glazed_protein INSIDE it, dry rice far right!
        lines += [
            f'grasp_object("silicone_cup", speed_mps={spd:.2f})',
            f"place_at(-80.0, 60.0, 10.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("glazed_protein", speed_mps={spd:.2f})',
            f"place_at(-80.0, 60.0, 32.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("rice_triangle", speed_mps={spd:.2f})',
            f"place_at(20.0, 60.0, 10.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    else:
        # Rustic mingling: skip silicone cup, plate glazed_protein right beside rice_triangle directly on tray!
        lines += [
            f'grasp_object("glazed_protein", speed_mps={spd:.2f})',
            f"place_at(-32.0, 60.0, 10.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("rice_triangle", speed_mps={spd:.2f})',
            f"place_at(28.0, 60.0, 10.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    if t_prep == "a":
        lines += [
            f'grasp_object("sliced_fruit", speed_mps={spd:.2f})',
            f"place_at(92.0, 60.0, 10.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    else:
        lines += [
            f'grasp_object("whole_fruit", speed_mps={spd:.2f})',
            f"place_at(92.0, 60.0, 10.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("paring_knife", speed_mps={spd:.2f})',
            f"place_at(160.0, -5.0, 2.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    if t_rev == "a":
        lines.append(f'pour_into("sauce_cruet", "side_ramekin", speed_mps={spd:.2f})')
    else:
        lines.append(f'pour_into("sauce_cruet", "glazed_protein", speed_mps={spd:.2f})')

    # Fork on anatomical left (+x) vs right (-x) of bento tray
    fork_x = 175.0 if t_lat == "a" else -175.0
    lines += [
        f'grasp_object("lunch_fork", speed_mps={spd:.2f})',
        f"place_at({fork_x:.1f}, 60.0, 2.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]
    return "\n".join(lines)


def score_bento_lunch(sim: ContinuousTable, t_seg: str, t_rev: str, t_prep: str, t_lat: str) -> dict[str, Any]:
    tx, ty = sim.layout_cfg["tray_xy"]
    p_cup = sim.d.body("silicone_cup").xpos.copy()
    p_pro = sim.d.body("glazed_protein").xpos.copy()
    p_ric = sim.d.body("rice_triangle").xpos.copy()
    p_sli = sim.d.body("sliced_fruit").xpos.copy()
    p_who = sim.d.body("whole_fruit").xpos.copy()
    p_kni = sim.d.body("paring_knife").xpos.copy()
    p_frk = sim.d.body("lunch_fork").xpos.copy()

    def _in_tray(p: np.ndarray) -> bool:
        return abs(p[0] - tx) <= 0.135 and abs(p[1] - ty) <= 0.080

    pro_in = _in_tray(p_pro)
    ric_in = _in_tray(p_ric)
    sli_in = _in_tray(p_sli)
    who_in = _in_tray(p_who)
    fork_placed = p_frk[1] > -0.05
    task_complete = bool(pro_in and ric_in and (sli_in or who_in) and fork_placed)

    # 1. Sensory segregation ("Foods Don't Touch!")
    cup_in = _in_tray(p_cup)
    pro_in_cup = cup_in and float(np.linalg.norm(p_pro[:2] - p_cup[:2])) <= 0.045
    wet_dry_sep_mm = float(np.linalg.norm(p_pro[:2] - p_ric[:2]) * 1000.0)
    if t_seg == "a":
        seg_match = bool(pro_in_cup and wet_dry_sep_mm >= 64.0)
    else:
        seg_match = bool((not cup_in) and pro_in and ric_in)

    # 2. Sauce commitment (`t_rev`) — scored by REAL physical 3D soy droplets resting inside side_ramekin vs inside bento tray on food!
    rx, ry = sim.layout_cfg["ramekin_xy"]
    ptcls = getattr(sim, "sauce_ptcls", [])
    n_in_ramekin = count_particles_in_region(sim, ptcls, (rx, ry), radius_m=0.045, min_z=Z - 0.002, max_z=Z + 0.08)
    n_on_food = sum(
        1
        for nm in ptcls
        if (Z - 0.002 <= float(sim.d.body(nm).xpos[2]) <= Z + 0.09)
        and (
            abs(float(sim.d.body(nm).xpos[0]) - tx) <= 0.135
            and abs(float(sim.d.body(nm).xpos[1]) - ty) <= 0.080
        )
    )
    poured_side = n_in_ramekin >= 3
    poured_food = n_on_food >= 3
    rev_match = bool((poured_side and not poured_food) if t_rev == "a" else poured_food)

    # 3. Pre-sliced vs whole + knife (`t_prep`)
    knife_staged = p_kni[1] > -0.08
    if t_prep == "a":
        prep_match = bool(sli_in and (not who_in))
    else:
        prep_match = bool(who_in and knife_staged and (not sli_in))

    # 4. Utensil Laterality (`t_lat`)
    sign = +1.0 if t_lat == "a" else -1.0
    lat_match = bool(fork_placed and (sign * p_frk[0]) >= 0.11)

    per_pref = {
        "seg_match": seg_match,
        "rev_match": rev_match,
        "prep_match": prep_match,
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
        "cup_in_tray": bool(cup_in),
        "protein_in_cup": bool(pro_in_cup),
        "wet_dry_sep_mm": round(wet_dry_sep_mm, 1),
        "poured_side": poured_side,
        "poured_food": poured_food,
        "n_sauce_in_ramekin": n_in_ramekin,
        "n_sauce_on_food": n_on_food,
        "telemetry": sim.telemetry.summary(),
    }
