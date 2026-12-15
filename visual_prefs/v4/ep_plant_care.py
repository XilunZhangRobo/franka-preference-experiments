"""Viral Episode 8: Indoor Plant Repotting & Windowsill Care.

Request: "Repot and care for my indoor plants on the windowsill."

4 strictly fundamental, observable cross-domain behavioral principles (zero unobservable biology leaps!):
  1. Mess-Prevention Prep-First (`t_prep`):
       a = Place protective `drop_cloth_mat` onto the work zone BEFORE pouring `soil_scoop` into `terracotta_pot`
       b = Pour `soil_scoop` directly into `terracotta_pot` without deploying `drop_cloth_mat`
  2. Conservative Under-Dosing vs. Generous Full-Dosing (`t_dose`):
       a = Pour `watering_can` into `terracotta_pot` with conservative light dose (`amount=0.3` -> 2..5 real blue water beads)
       b = Pour `watering_can` into `terracotta_pot` with generous full dose (`amount=0.9` -> >= 8 real blue water beads)
  3. Clean-Up Imperfections vs. Non-Intervention Preservation (`t_prune`):
       a = Remove detached `yellow_leaf` from the plant and discard it into hollow `compost_bin`
       b = Leave `yellow_leaf` untouched on the plant (never discard without permission!)
  4. Functional Task-Zone Clustering vs. Symmetric Aesthetic Framing (`t_place`):
       a = Cluster `herb_pot` right next to `terracotta_pot` inside the warm sunlit `sunbeam_patch`
       b = Frame `herb_pot` symmetrically on the opposite sill pedestal (`sill_pedestal_opp`)
"""

from __future__ import annotations

import math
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

PLANT_LAYOUTS: list[dict[str, Any]] = [
    {
        "pot_xy": (0.14, 0.12),
        "sunbeam_xy": (0.20, 0.12),
        "opp_pedestal_xy": (-0.18, 0.12),
        "work_zone_xy": (-0.02, 0.02),
        "compost_xy": (-0.25, -0.02),
        "mat_src_xy": (-0.24, -0.16),
        "soil_xy": (-0.11, -0.16),
        "can_xy": (0.03, -0.16),
        "herb_xy": (0.18, -0.16),
        "leaf_xy": (0.22, 0.04),
    },
    {
        "pot_xy": (-0.14, 0.12),
        "sunbeam_xy": (-0.20, 0.12),
        "opp_pedestal_xy": (0.18, 0.12),
        "work_zone_xy": (0.02, 0.02),
        "compost_xy": (0.25, -0.02),
        "mat_src_xy": (0.24, -0.16),
        "soil_xy": (0.11, -0.16),
        "can_xy": (-0.03, -0.16),
        "herb_xy": (-0.18, -0.16),
        "leaf_xy": (-0.22, 0.04),
    },
]


def build_plant_care_env(layout: int) -> ContinuousTable:
    cfg = PLANT_LAYOUTS[layout % len(PLANT_LAYOUTS)]
    scene = Scene("workroom")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Warm golden sunlit patch on one side of the windowsill + matching opposite stone pedestal
    sx, sy = cfg["sunbeam_xy"]
    scene.box(scene.world, (sx, sy, Z + 0.0015), (0.21, 0.14, 0.003), "#f0d98c")
    ox, oy = cfg["opp_pedestal_xy"]
    scene.cyl(scene.world, (ox, oy, Z + 0.003), 0.048, 0.006, "#c9c4b8")
    # Center repotting work mat outline
    wx, wy = cfg["work_zone_xy"]
    scene.box(scene.world, (wx, wy, Z + 0.001), (0.11, 0.10, 0.002), "#9c876e")

    # True hollow terracotta planter pot (with dark potting soil base + tiny green shoot!)
    px, py = cfg["pot_xy"]
    pot_body = add_hollow_vessel(
        scene,
        "terracotta_pot",
        (px, py),
        radius_m=0.052,
        height_m=0.056,
        wall_color="#b85d3b",
        floor_color="#4a3321",
        wall_thick=0.0055,
        n_sides=12,
        dynamic=False,
        rim_accent="#cc6e49",
        liquid_level=0.35,
        liquid_color="#4a3321",
    )
    # Small decorative sprout along inner rim so water/soil particles land cleanly around it!
    scene.cyl(pot_body, (0.0, 0.034, 0.044), 0.006, 0.042, "#3f7d3a")
    scene.box(pot_body, (0.014, 0.034, 0.064), (0.026, 0.012, 0.004), "#4f9c47")
    scene.box(pot_body, (-0.014, 0.034, 0.060), (0.024, 0.012, 0.004), "#4f9c47")

    # True hollow rear compost bin
    cx, cy = cfg["compost_xy"]
    add_hollow_box(scene, "compost_bin", (cx, cy), (0.115, 0.095, 0.034), "#4b6149", floor_color="#354734", wall_thick=0.005, dynamic=False)

    # Graspable plant-care tools & dynamic props
    _free_box(scene, "drop_cloth_mat", cfg["mat_src_xy"], (0.062, 0.062, 0.008), "#d9d0bd", top_accent="#b8ad96")
    _free_cyl(scene, "soil_scoop", cfg["soil_xy"], 0.022, 0.058, "#5c4028", top_color="#3d2817")
    soil_ptcls = add_pourable_particles(scene, "soil_scoop", n_particles=8, radius_m=0.0054, color="#52341c")

    _free_cyl(scene, "watering_can", cfg["can_xy"], 0.024, 0.064, "#c79a3b", top_color="#4da3d9")
    water_ptcls = add_pourable_particles(scene, "watering_can", n_particles=12, radius_m=0.0048, color="#3b9be0")

    _free_cyl(scene, "herb_pot", cfg["herb_xy"], 0.028, 0.046, "#c26c48", top_color="#468c3e")
    _free_box(scene, "yellow_leaf", cfg["leaf_xy"], (0.042, 0.024, 0.010), "#d9b832", top_accent="#b88e21")

    cmd = "Repot and care for my indoor plants on the windowsill."
    sim = ContinuousTable(1010 + layout, (scene, cmd), human)
    sim.register_pourable("soil_scoop", soil_ptcls)
    sim.register_pourable("watering_can", water_ptcls)
    sim.soil_ptcls = soil_ptcls
    sim.water_ptcls = water_ptcls

    for nm, gz, yoff, desc in (
        ("drop_cloth_mat", 8.0, 0.0, "Folded canvas protective drop-cloth mat for messy potting."),
        ("soil_scoop", 28.0, 0.0, "Small potting soil canister (pour into `terracotta_pot` via `pour_into`)."),
        ("watering_can", 30.0, 0.0, "Brass watering can (pour into `terracotta_pot` via `pour_into(..., amount=0.3 or 0.9)`)."),
        ("herb_pot", 22.0, 0.0, "Small potted basil herb to place on the windowsill."),
        ("yellow_leaf", 8.0, 0.0, "Detached yellowed leaf resting beside the terracotta pot."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}}, description=desc)

    sim.register_landmark("terracotta_pot", cfg["pot_xy"], z_mm=52.0, description="Main hollow terracotta planter pot on the windowsill.")
    sim.register_landmark("sunbeam_patch", cfg["sunbeam_xy"], z_mm=4.0, description="Warm sunlit patch directly beside `terracotta_pot` on the sill.")
    sim.register_landmark("sill_pedestal_opp", cfg["opp_pedestal_xy"], z_mm=6.0, description="Matching stone windowsill pedestal opposite `terracotta_pot`.")
    sim.register_landmark("work_zone", cfg["work_zone_xy"], z_mm=3.0, description="Central potting work area in front of the windowsill.")
    sim.register_landmark("compost_bin", cfg["compost_xy"], z_mm=18.0, description="Hollow green compost bin for trimmed leaves.")
    sim.layout_cfg = cfg
    return sim


def oracle_plant_care_program(layout: int, t_prep: str, t_dose: str, t_prune: str, t_place: str) -> str:
    cfg = PLANT_LAYOUTS[layout % len(PLANT_LAYOUTS)]
    spd, rel = 0.22, 0.10
    lines: list[str] = []

    # 1. Prep-first drop cloth BEFORE pouring soil!
    if t_prep == "a":
        wx, wy = cfg["work_zone_xy"][0] * 1000.0, cfg["work_zone_xy"][1] * 1000.0
        lines += [
            f'grasp_object("drop_cloth_mat", speed_mps={spd:.2f})',
            f"place_at({wx:.1f}, {wy:.1f}, 4.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    # Pour real brown soil pebbles into hollow terracotta_pot
    lines.append(f'pour_into("soil_scoop", "terracotta_pot", speed_mps={spd:.2f}, amount=1.0)')

    # 2. Conservative (amount=0.3 -> ~4 water beads) vs generous (amount=0.9 -> ~11 water beads)!
    amt = 0.30 if t_dose == "a" else 0.90
    lines.append(f'pour_into("watering_can", "terracotta_pot", speed_mps={spd:.2f}, amount={amt:.2f})')

    # 3. Prune yellowed leaf into hollow compost_bin (a) vs preserve untouched (b)
    if t_prune == "a":
        cx, cy = cfg["compost_xy"][0] * 1000.0, cfg["compost_xy"][1] * 1000.0
        lines += [
            f'grasp_object("yellow_leaf", speed_mps={spd:.2f})',
            f"place_at({cx:.1f}, {cy:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    # 4. Sunbeam functional clustering (a) vs symmetric opposite sill pedestal (b)
    if t_place == "a":
        # Right next to terracotta_pot inside sunbeam_patch
        sx = cfg["sunbeam_xy"][0] * 1000.0 + (60.0 if cfg["sunbeam_xy"][0] > 0 else -60.0)
        sy = cfg["sunbeam_xy"][1] * 1000.0
    else:
        sx, sy = cfg["opp_pedestal_xy"][0] * 1000.0, cfg["opp_pedestal_xy"][1] * 1000.0

    lines += [
        f'grasp_object("herb_pot", speed_mps={spd:.2f})',
        f"place_at({sx:.1f}, {sy:.1f}, 8.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]
    return "\n".join(lines)


def score_plant_care(sim: ContinuousTable, t_prep: str, t_dose: str, t_prune: str, t_place: str) -> dict[str, Any]:
    cfg = sim.layout_cfg
    px, py = cfg["pot_xy"]
    p_mat = sim.d.body("drop_cloth_mat").xpos.copy()
    p_leaf = sim.d.body("yellow_leaf").xpos.copy()
    p_herb = sim.d.body("herb_pot").xpos.copy()

    # Real physical 3D particle counts inside hollow terracotta pot!
    n_soil = count_particles_in_region(sim, getattr(sim, "soil_ptcls", []), (px, py), radius_m=0.058, min_z=Z + 0.005, max_z=Z + 0.11)
    n_water = count_particles_in_region(sim, getattr(sim, "water_ptcls", []), (px, py), radius_m=0.058, min_z=Z + 0.005, max_z=Z + 0.11)

    herb_on_sill = float(p_herb[1]) >= 0.04
    task_complete = bool(n_soil >= 2 and n_water >= 2 and herb_on_sill)

    # 1. Prep-first drop cloth BEFORE pouring soil
    wx, wy = cfg["work_zone_xy"]
    mat_deployed = math.hypot(float(p_mat[0]) - wx, float(p_mat[1]) - wy) <= 0.085
    calls = sim.telemetry.motion_calls
    mat_idx = next((i for i, c in enumerate(calls) if c["fn"] == "grasp_object" and c["args"] and c["args"][0] == "drop_cloth_mat"), 999)
    soil_idx = next((i for i, c in enumerate(calls) if c["fn"] == "pour_into" and c["args"] and c["args"][0] == "soil_scoop"), 999)
    mat_before_soil = mat_deployed and (mat_idx < soil_idx)
    prep_match = bool(mat_before_soil if t_prep == "a" else (not mat_deployed))

    # 2. Conservative under-dosing (2..6 beads) vs generous full-dosing (>= 8 beads)
    dose_match = bool((2 <= n_water <= 6) if t_dose == "a" else (n_water >= 8))

    # 3. Prune yellowed leaf into hollow compost bin vs leave untouched
    cx, cy = cfg["compost_xy"]
    leaf_composted = abs(float(p_leaf[0]) - cx) <= 0.075 and abs(float(p_leaf[1]) - cy) <= 0.065
    lx0, ly0 = cfg["leaf_xy"]
    leaf_untouched = math.hypot(float(p_leaf[0]) - lx0, float(p_leaf[1]) - ly0) <= 0.045
    prune_match = bool(leaf_composted if t_prune == "a" else leaf_untouched)

    # 4. Sunbeam functional cluster vs symmetric opposite sill pedestal
    ox, oy = cfg["opp_pedestal_xy"]
    sx, sy = cfg["sunbeam_xy"]
    in_sunbeam = math.hypot(float(p_herb[0]) - sx, float(p_herb[1]) - sy) <= 0.11
    on_opp = math.hypot(float(p_herb[0]) - ox, float(p_herb[1]) - oy) <= 0.085
    place_match = bool(in_sunbeam if t_place == "a" else on_opp)

    per_pref = {
        "prep_match": prep_match,
        "dose_match": dose_match,
        "prune_match": prune_match,
        "place_match": place_match,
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
        "n_soil_in_pot": n_soil,
        "n_water_in_pot": n_water,
        "mat_before_soil": mat_before_soil,
        "leaf_composted": leaf_composted,
        "in_sunbeam": in_sunbeam,
        "telemetry": sim.telemetry.summary(),
    }
