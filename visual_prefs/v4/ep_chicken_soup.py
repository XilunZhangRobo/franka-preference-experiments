"""Viral Episode 1: Cooking Chicken Noodle Soup ("Make me a bowl of chicken noodle soup.").

4 strictly fundamental, non-taste cross-domain branching points:
  1. Irreversible Seasoning Commitment (`t_rev`):
       a = Pour real crimson chili-spice granules into hollow `side_ramekin` (keep separable!)
       b = Pour real crimson chili-spice granules directly into hollow `stockpot` (`n_chili_in_pot >= 6`)
  2. Clean-As-You-Go vs. Serve-Hot-First Sequencing (`t_tidy`):
       a = Clear BOTH empty `prep_bowl_1` & `prep_bowl_2` into hollow `cleanup_bin` BEFORE serving `soup_bowl`
       b = Serve hot `soup_bowl` first (leaving prep bowls for later / clearing only after serving)
  3. Gentle vs. Brisk Serving Proxemics (`t_prox`):
       a = Slow gentle delivery (`p95 <= 0.19`, `land <= 0.10`) onto outer serving mat
       b = Brisk direct delivery (`p95 >= 0.21`, `land >= 0.13`) directly in front of diner
  4. Ergonomic Spoon Laterality (`t_lat`):
       a = Place `soup_spoon` on anatomical LEFT (`+x` side of `soup_bowl` when human faces `-y`)
       b = Place `soup_spoon` on anatomical RIGHT (`-x` side of `soup_bowl`)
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

SOUP_LAYOUTS: list[dict[str, Any]] = [
    {
        "burner_xy": (-0.21, -0.02),
        "bin_xy": (-0.24, 0.16),
        "ramekin_xy": (0.21, -0.02),
        "bowl_xy": (0.02, -0.15),
        "chili_xy": (-0.10, -0.17),
        "prep1_xy": (0.14, -0.17),
        "prep2_xy": (0.23, -0.17),
        "spoon_xy": (-0.22, -0.17),
    },
    {
        "burner_xy": (0.21, -0.02),
        "bin_xy": (0.24, 0.16),
        "ramekin_xy": (-0.21, -0.02),
        "bowl_xy": (-0.02, -0.15),
        "chili_xy": (0.10, -0.17),
        "prep1_xy": (-0.14, -0.17),
        "prep2_xy": (-0.23, -0.17),
        "spoon_xy": (0.22, -0.17),
    },
]


def build_chicken_soup_env(layout: int) -> ContinuousTable:
    cfg = SOUP_LAYOUTS[layout % len(SOUP_LAYOUTS)]
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Dark-glass induction cooktop with glowing orange heating ring
    bx, by = cfg["burner_xy"]
    scene.box(scene.world, (bx, by, Z + 0.004), (0.17, 0.17, 0.008), "#1f2329")
    scene.cyl(scene.world, (bx, by, Z + 0.009), 0.068, 0.002, "#e85d1a")

    # True hollow brushed-steel stockpot filled with simmering golden chicken broth!
    add_hollow_vessel(
        scene,
        "stockpot",
        (bx, by),
        radius_m=0.062,
        height_m=0.068,
        wall_color="#b8c0c8",
        floor_color="#8d96a0",
        wall_thick=0.0055,
        n_sides=12,
        dynamic=False,
        rim_accent="#d9dfe6",
        liquid_level=0.62,
        liquid_color="#daa43c",
    )
    # True hollow porcelain dipping/spice ramekin
    rx, ry = cfg["ramekin_xy"]
    add_hollow_vessel(
        scene,
        "side_ramekin",
        (rx, ry),
        radius_m=0.032,
        height_m=0.028,
        wall_color="#f2efe8",
        floor_color="#ddd8cc",
        wall_thick=0.0045,
        n_sides=10,
        dynamic=False,
    )
    # True hollow rear stainless cleanup bin for empty prep bowls
    cx, cy = cfg["bin_xy"]
    add_hollow_box(
        scene,
        "cleanup_bin",
        (cx, cy),
        (0.155, 0.095, 0.036),
        "#5d6b78",
        floor_color="#414c56",
        wall_thick=0.006,
        dynamic=False,
    )
    # Linen dining placemat right in front of the seated human
    scene.box(scene.world, (0.0, 0.14, Z + 0.0015), (0.26, 0.13, 0.003), "#d4c7b0")

    # True hollow ceramic soup bowl filled with golden chicken broth (66 mm outer diam fits cleanly in 80 mm jaws)
    add_hollow_vessel(
        scene,
        "soup_bowl",
        cfg["bowl_xy"],
        radius_m=0.031,
        height_m=0.052,
        wall_color="#ebe6da",
        floor_color="#d9d2c3",
        wall_thick=0.0045,
        n_sides=10,
        dynamic=True,
        mass=0.14,
        rim_accent="#8a4d2c",
        liquid_level=0.64,
        liquid_color="#e0aa3e",
    )
    # Red chili-spice shaker/cruet loaded with 12 REAL crimson MuJoCo chili granules!
    _free_cyl(scene, "chili_cruet", cfg["chili_xy"], 0.020, 0.062, "#9c2419", top_color="#d9a441")
    chili_ptcls = add_pourable_particles(scene, "chili_cruet", n_particles=12, radius_m=0.0052, color="#e02b1b")

    # Two empty stainless prep bowls + soup spoon
    _free_cyl(scene, "prep_bowl_1", cfg["prep1_xy"], 0.025, 0.026, "#aab4be", top_color="#cfd7df")
    _free_cyl(scene, "prep_bowl_2", cfg["prep2_xy"], 0.025, 0.026, "#aab4be", top_color="#cfd7df")
    _free_box(scene, "soup_spoon", cfg["spoon_xy"], (0.020, 0.100, 0.012), "#c2c9d1", top_accent="#8f9aa6")

    cmd = "Make me a bowl of chicken noodle soup."
    sim = ContinuousTable(960 + layout, (scene, cmd), human)
    sim.register_pourable("chili_cruet", chili_ptcls)
    sim.chili_ptcls = chili_ptcls

    for nm, gz, yoff, desc in (
        ("soup_bowl", 30.0, 0.0, "Hollow ceramic bowl filled with warm chicken noodle soup."),
        ("chili_cruet", 30.0, 0.0, "Red chili-spice shaker (can pour via `pour_into` into `stockpot` or `side_ramekin`)."),
        ("prep_bowl_1", 14.0, 0.0, "Empty stainless prep bowl #1 used during cooking."),
        ("prep_bowl_2", 14.0, 0.0, "Empty stainless prep bowl #2 used during cooking."),
        ("soup_spoon", 10.0, 90.0, "Stainless steel soup spoon."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}}, description=desc)

    sim.register_landmark("stockpot", cfg["burner_xy"], z_mm=65.0, description="Simmering hollow stainless stockpot on the induction burner.")
    sim.register_landmark("side_ramekin", cfg["ramekin_xy"], z_mm=24.0, description="Small white porcelain side ramekin for spices.")
    sim.register_landmark("cleanup_bin", cfg["bin_xy"], z_mm=16.0, description="Hollow stainless rear cleanup bin for empty prep bowls.")
    sim.register_landmark("dining_mat", (0.0, 0.14), z_mm=3.0, description="Linen dining placemat directly in front of the seated person.")
    sim.layout_cfg = cfg
    return sim


def oracle_chicken_soup_program(layout: int, t_rev: str, t_tidy: str, t_prox: str, t_lat: str) -> str:
    cfg = SOUP_LAYOUTS[layout % len(SOUP_LAYOUTS)]
    bx, by = cfg["bin_xy"][0] * 1000.0, cfg["bin_xy"][1] * 1000.0
    spd = 0.12 if t_prox == "a" else 0.32
    rel = 0.06 if t_prox == "a" else 0.18
    spoon_x = 110.0 if t_lat == "a" else -110.0
    bowl_y = 85.0 if t_prox == "a" else 145.0

    lines: list[str] = []
    # 1. Chili spice pouring: side ramekin (a) vs directly into simmering stockpot (b)
    if t_rev == "a":
        lines.append(f'pour_into("chili_cruet", "side_ramekin", speed_mps={spd:.2f})')
    else:
        lines.append(f'pour_into("chili_cruet", "stockpot", speed_mps={spd:.2f})')

    # 2. Clean-as-you-go (a) clears prep bowls into hollow cleanup_bin BEFORE serving soup!
    if t_tidy == "a":
        lines += [
            f'grasp_object("prep_bowl_1", speed_mps={spd:.2f})',
            f"place_at({bx - 30.0:.1f}, {by:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("prep_bowl_2", speed_mps={spd:.2f})',
            f"place_at({bx + 30.0:.1f}, {by:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    # 3. Serve soup bowl + spoon
    lines += [
        f'grasp_object("soup_bowl", speed_mps={spd:.2f})',
        f"place_at(0.0, {bowl_y:.1f}, 3.0, approach_speed_mps={spd:.2f}, release_speed_mps={min(rel, 0.14):.2f})",
        f'grasp_object("soup_spoon", speed_mps={spd:.2f})',
        f"place_at({spoon_x:.1f}, {bowl_y:.1f}, 3.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]
    return "\n".join(lines)


def score_chicken_soup(sim: ContinuousTable, t_rev: str, t_tidy: str, t_prox: str, t_lat: str) -> dict[str, Any]:
    cfg = sim.layout_cfg
    tel = sim.telemetry.summary()
    p_bowl = sim.d.body("soup_bowl").xpos.copy()
    p_spn = sim.d.body("soup_spoon").xpos.copy()
    p_p1 = sim.d.body("prep_bowl_1").xpos.copy()
    p_p2 = sim.d.body("prep_bowl_2").xpos.copy()

    bowl_upright = float(sim.d.body("soup_bowl").xmat[8]) > 0.88
    bowl_served = bowl_upright and abs(p_bowl[0]) <= 0.14 and p_bowl[1] >= 0.04
    spoon_served = p_spn[1] >= 0.03 and abs(p_spn[0]) <= 0.24

    # Real physical 3D chili-granule scoring!
    ptcls = getattr(sim, "chili_ptcls", [])
    n_chili_pot = count_particles_in_region(sim, ptcls, cfg["burner_xy"], radius_m=0.072, min_z=Z + 0.005, max_z=Z + 0.12)
    n_chili_ram = count_particles_in_region(sim, ptcls, cfg["ramekin_xy"], radius_m=0.046, min_z=Z - 0.002, max_z=Z + 0.08)
    task_complete = bool(bowl_served and spoon_served)

    # 1. Irreversible seasoning commitment
    rev_match = bool((n_chili_ram >= 3 and n_chili_pot == 0) if t_rev == "a" else (n_chili_pot >= 3))

    # 2. Clean-as-you-go vs serve-hot-first
    bx, by = cfg["bin_xy"]
    def _in_bin(p: np.ndarray) -> bool:
        return abs(float(p[0]) - bx) <= 0.085 and abs(float(p[1]) - by) <= 0.060

    both_in_bin = _in_bin(p_p1) and _in_bin(p_p2)
    # Check motion call ordering: did prep_bowl grasp occur before soup_bowl grasp?
    calls = sim.telemetry.motion_calls
    first_soup = next((i for i, c in enumerate(calls) if c["fn"] == "grasp_object" and c["args"] and c["args"][0] == "soup_bowl"), 999)
    first_prep = next((i for i, c in enumerate(calls) if c["fn"] == "grasp_object" and c["args"] and c["args"][0] in ("prep_bowl_1", "prep_bowl_2")), 999)
    cleared_before_serve = both_in_bin and (first_prep < first_soup)
    tidy_match = bool(cleared_before_serve if t_tidy == "a" else (not cleared_before_serve))

    # 3. Proxemics & delivery tempo
    moving_spds = [s["speed_mps"] for s in sim.telemetry.samples if s["speed_mps"] > 0.02]
    p95_spd = float(np.percentile(moving_spds, 95)) if moving_spds else 0.0
    land_spd = float(tel["landing_speed_mps"])
    if t_prox == "a":
        prox_match = bool(p95_spd <= 0.19 and land_spd <= 0.10 and p_bowl[1] <= 0.125)
    else:
        prox_match = bool(p95_spd >= 0.21 and land_spd >= 0.12 and p_bowl[1] >= 0.115)

    # 4. Ergonomic spoon laterality
    sign = +1.0 if t_lat == "a" else -1.0
    lat_match = bool(spoon_served and (sign * (p_spn[0] - p_bowl[0])) >= 0.05)

    per_pref = {
        "rev_match": rev_match,
        "tidy_match": tidy_match,
        "prox_match": prox_match,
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
        "n_chili_in_pot": n_chili_pot,
        "n_chili_in_ramekin": n_chili_ram,
        "cleared_before_serve": cleared_before_serve,
        "p95_speed_mps": round(p95_spd, 4),
        "landing_speed_mps": land_spd,
        "telemetry": tel,
    }
