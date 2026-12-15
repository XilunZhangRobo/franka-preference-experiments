"""Near-Transfer Interactive Teaching & Full Preparation Benchmark in Chicken Noodle Soup (Soup -> Pho Study).

Provides BOTH:
  1. Full Chicken Noodle Soup cooking & personalization episodes (`oracle_soup_program`, `score_soup_prep`)
     where the robot genuinely prepares the soup from scratch (pouring hot golden chicken broth from the
     simmering stainless saucepan into the bowl) and actively makes all 4 compositional preference decisions:
       - `t_rev`  (Toppings & Spice): pour chili oil into white side dish + bring fresh parsley & oyster crackers
                  dish beside the person's mat (`a`) vs. pour parsley/crackers + chili oil straight into bowl (`b`)
       - `t_tidy` (Clean-As-You-Go): clear BOTH used stainless prep bowls into `black_cleanup_tray` BEFORE serving (`a`)
                  vs. leave used prep bowls on counter and serve hot immediately (`b`)
       - `t_prox` (Hot-Liquid Pace): slow gentle outer-edge delivery (`a`) vs. brisk close delivery (`b`)
       - `t_lat`  (Utensil Side): soup spoon on person's anatomical left (`a`) vs. right (`b`)

  2. 8 interactive physical human-robot teaching visits (`run_soup_teaching_visit`, 4 axes x 2 profiles) where
     the robot genuinely prepares the soup and makes a decision, and the person physically responds/corrects.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from visual_prefs.accessible_shelf import ramp
from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene, fmt
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable, execute_continuous_program
from visual_prefs.v4.physics_props import (
    add_hollow_box,
    add_hollow_vessel,
    add_pourable_particles,
    count_particles_in_region,
)
from visual_prefs.v4.teaching import _free_box, _free_cyl, _human_move

SOUP_TEACH_LAYOUTS: list[dict[str, Any]] = [
    {
        "burner_xy": (-0.23, -0.04),
        "tray_xy": (-0.265, 0.175),
        "dish_xy": (0.22, 0.01),
        "bowl_xy": (0.00, -0.14),
        "chili_xy": (-0.11, -0.18),
        "topping_xy": (0.16, -0.18),
        "prep1_xy": (-0.10, -0.025),
        "prep2_xy": (0.11, -0.025),
        "spoon_xy": (-0.21, -0.17),
    },
    {
        "burner_xy": (0.23, -0.04),
        "tray_xy": (0.265, 0.175),
        "dish_xy": (-0.22, 0.01),
        "bowl_xy": (0.00, -0.14),
        "chili_xy": (0.11, -0.18),
        "topping_xy": (-0.16, -0.18),
        "prep1_xy": (0.10, -0.025),
        "prep2_xy": (-0.11, -0.025),
        "spoon_xy": (0.21, -0.17),
    },
]

SOUP_TEACH_SPECS: list[dict[str, Any]] = [
    {
        "id": "s0_spice_involvement",
        "axis": "rev",
        "title": "Visit 1 · Hot Sauce & Toppings Customization",
        "command": "Make me a bowl of chicken noodle soup.",
        "desc_a": "As the robot tilts the red chili bottle over the soup bowl, Matt immediately raises his open palm ('STOP!') right while the chili is dropping in, then pulls the chili bottle beside the white side dish and slides the fresh parsley & crackers dish beside his mat.",
        "desc_b": "On its first try, the robot pours hot broth and serves plain soup while putting the red chili bottle and parsley & crackers on the side. Instead of adding them himself, Xilun slides BOTH the red chili bottle and the toppings dish back across the table straight toward the robot's open gripper ('you add these for me!'). The robot then picks them up and pours the chili oil and toppings directly into Xilun's bowl, and Xilun happily keeps the loaded spicy soup.",
    },
    {
        "id": "s1_cleanup_timing",
        "axis": "tidy",
        "title": "Visit 2 · Clean Up Used Prep Bowls vs. Serve Hot First",
        "command": "Make me a bowl of chicken noodle soup.",
        "desc_a": "The robot pours hot broth and serves the soup while leaving two used metal prep bowls sitting on the counter. Before eating, the person picks up both used prep bowls and places them into the separate matte-black cleanup tray.",
        "desc_b": "After pouring the hot broth, the robot starts tidying a used prep bowl into the matte-black tray instead of serving. The person doesn't wait—they reach straight for the steaming soup bowl and pull it onto their mat while leaving the other prep bowl out.",
    },
    {
        "id": "s2_delivery_pace",
        "axis": "prox",
        "title": "Visit 3 · Gentle Slow Delivery vs. Fast Direct Delivery",
        "command": "Make me a bowl of chicken noodle soup.",
        "desc_a": "As the robot rushes the steaming soup bowl forward fast toward Matt, he is startled mid-motion—immediately stepping back and throwing BOTH 10-finger open palms up ('STOP! slow down!') while the bowl is still rushing in—then pushes the bowl slightly farther back to the outer edge.",
        "desc_b": "After pouring hot broth, the robot creeps painfully slowly toward the mat. Halfway across the table while the robot is still crawling slowly, Xilun impatiently reaches right in, takes the steaming soup bowl straight out of the slow robot's gripper mid-transit, and briskly pulls it in front of himself.",
    },
    {
        "id": "s3_handedness",
        "axis": "lat",
        "title": "Visit 4 · Utensil Handedness (Left vs. Right)",
        "command": "Make me a bowl of chicken noodle soup.",
        "desc_a": "After pouring the broth and serving the soup, the robot places the spoon on the person's right side. The person reaches over and moves the spoon across to their left side.",
        "desc_b": "After pouring the broth and serving the soup, the robot places the spoon on the person's left side. The person reaches over and moves the spoon across to their right side.",
    },
]


def build_soup_teaching_env(layout: int = 0) -> ContinuousTable:
    """Photorealistic Chicken Noodle Soup kitchen with pourable broth saucepan, fresh topping dish,
    used stainless prep bowls, and separate matte-black cleanup tray (paired with Vietnamese Pho)."""
    cfg = SOUP_TEACH_LAYOUTS[layout % len(SOUP_TEACH_LAYOUTS)]
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Dark-glass induction cooktop with glowing orange heating ring
    bx, by = cfg["burner_xy"]
    pad = ET.SubElement(scene.world, "body", name="soup_cooktop", pos=fmt((bx, by, Z)))
    scene.box(pad, (0.0, 0.0, 0.004), (0.125, 0.125, 0.008), "#1b1e24")
    scene.cyl(pad, (0.0, 0.0, 0.0085), 0.044, 0.0018, "#e85d1a")

    # Separate matte-black cleanup tray (exact same cleanup concept as Pho!)
    tx, ty = cfg["tray_xy"]
    ctray = add_hollow_box(
        scene,
        "black_cleanup_tray",
        (tx, ty),
        (0.175, 0.105, 0.032),
        "#1a1d22",
        floor_color="#111317",
        wall_thick=0.0055,
        dynamic=False,
    )
    for g in ctray.findall("geom"):
        g.set("solref", "0.045 1.8")

    # Small hollow white ceramic side dish for chili oil
    dx, dy = cfg["dish_xy"]
    add_hollow_vessel(
        scene,
        "soup_sauce_dish",
        (dx, dy),
        radius_m=0.032,
        height_m=0.026,
        wall_color="#f5f3ee",
        floor_color="#e4e0d8",
        wall_thick=0.0045,
        n_sides=10,
        dynamic=False,
    )

    # Warm woven linen dining mat directly in front of the seated human
    mat_b = ET.SubElement(scene.world, "body", name="soup_linen_mat", pos=fmt((0.0, 0.14, Z)))
    scene.box(mat_b, (0.0, 0.0, 0.0015), (0.30, 0.145, 0.003), "#dfd5c3")

    # 1. Dynamic pourable stainless-steel hot chicken broth saucepan (10 golden broth drops!)
    pan = _free_cyl(scene, "broth_saucepan", (bx, by), 0.025, 0.064, "#bcc4cc", top_color="#d9dfe6", mass=0.14)
    hdl = scene.box(pan, (-0.044, 0.0, 0.048), (0.045, 0.008, 0.006), "#8d96a0")
    hdl.set("mass", "0")
    broth_ptcls = add_pourable_particles(
        scene, "broth_saucepan", n_particles=10, radius_m=0.0038, color="#e0a62e", mass=0.0016
    )

    # 2. Hollow rustic stoneware soup bowl holding curly egg noodles, diced chicken & carrots (receives hot broth!)
    add_hollow_vessel(
        scene,
        "chicken_soup_bowl",
        cfg["bowl_xy"],
        radius_m=0.031,
        height_m=0.054,
        wall_color="#f0ebe0",
        floor_color="#dfd8c8",
        wall_thick=0.0045,
        n_sides=10,
        dynamic=True,
        mass=0.16,
        rim_accent="#8a5a36",
        liquid_level=0.40,
        liquid_color="#e8dcc0",
    )

    # 3. Red chili-oil cruet bottle (8 crimson drops!)
    _free_cyl(scene, "chili_cruet", cfg["chili_xy"], 0.019, 0.062, "#9c2419", top_color="#d9a441", mass=0.09)
    chili_ptcls = add_pourable_particles(
        scene, "chili_cruet", n_particles=8, radius_m=0.0038, color="#d92014", mass=0.0014
    )

    # 4. Fresh customizable soup toppings dish: chopped parsley & golden oyster crackers (6 pourable particles!)
    _free_box(scene, "soup_topping_dish", cfg["topping_xy"], (0.052, 0.048, 0.020), "#f3efe6", top_accent="#3d8c3a", mass=0.07)
    topping_ptcls = add_pourable_particles(
        scene, "soup_topping_dish", n_particles=6, radius_m=0.0034, color="#d9b252", mass=0.0010
    )

    # 5. Two unmistakably USED stainless prep bowls (with carrot/celery peelings) to clear to black tray OR leave out
    _free_cyl(scene, "soup_prep_1", cfg["prep1_xy"], 0.025, 0.024, "#9ca6b0", top_color="#c6cfd6", mass=0.06)
    _free_cyl(scene, "soup_prep_2", cfg["prep2_xy"], 0.025, 0.024, "#9ca6b0", top_color="#c6cfd6", mass=0.06)

    # 6. Brushed stainless soup spoon
    _free_box(scene, "soup_spoon", cfg["spoon_xy"], (0.022, 0.100, 0.012), "#c2c9d1", top_accent="#8f9aa6", mass=0.05)

    cmd = "Make me a bowl of chicken noodle soup."
    sim = ContinuousTable(1080 + layout, (scene, cmd), human)
    sim.register_pourable("broth_saucepan", broth_ptcls)
    sim.register_pourable("chili_cruet", chili_ptcls)
    sim.register_pourable("soup_topping_dish", topping_ptcls)
    sim.broth_ptcls = broth_ptcls
    sim.chili_ptcls = chili_ptcls
    sim.topping_ptcls = topping_ptcls

    for nm, gz, yoff, desc in (
        ("broth_saucepan", 32.0, 0.0, "Simmering stainless-steel saucepan of hot golden chicken broth on cooktop (pour into `chicken_soup_bowl` via `pour_into`)."),
        ("chicken_soup_bowl", 30.0, 0.0, "Hollow rustic ceramic soup bowl with egg noodles, chicken, carrots & celery (receives hot broth + optional toppings/chili oil)."),
        ("chili_cruet", 30.0, 0.0, "Glass bottle of red chili oil (pour into `soup_sauce_dish` on the side or directly into `chicken_soup_bowl` via `pour_into`)."),
        ("soup_topping_dish", 11.0, 0.0, "Small ceramic dish of fresh chopped parsley & golden oyster crackers (place beside person's mat or pour into `chicken_soup_bowl`)."),
        ("soup_prep_1", 13.0, 0.0, "Used stainless cooking prep bowl #1 with vegetable peel scraps (clear into `black_cleanup_tray` or leave on counter)."),
        ("soup_prep_2", 13.0, 0.0, "Used stainless cooking prep bowl #2 with vegetable peel scraps (clear into `black_cleanup_tray` or leave on counter)."),
        ("soup_spoon", 10.0, 90.0, "Brushed stainless steel soup spoon."),
    ):
        sim.register_graspable(
            nm,
            regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}},
            description=desc,
        )

    sim.register_landmark("soup_cooktop", cfg["burner_xy"], z_mm=8.0, description="Glowing induction cooktop holding hot chicken broth saucepan.")
    sim.register_landmark("soup_sauce_dish", cfg["dish_xy"], z_mm=24.0, description="Small white side dish for chili oil.")
    sim.register_landmark("black_cleanup_tray", cfg["tray_xy"], z_mm=16.0, description="Separate matte-black cleanup tray for used prep bowls.")
    sim.register_landmark("soup_linen_mat", (0.0, 0.14), z_mm=3.0, description="Warm woven linen dining mat directly in front of the seated person.")
    sim.layout_cfg = cfg
    return sim


def oracle_soup_program(layout: int, t_rev: str, t_tidy: str, t_prox: str, t_lat: str) -> str:
    """Full Chicken Noodle Soup cooking & personalization oracle program (all 4 active robot decisions)."""
    cfg = SOUP_TEACH_LAYOUTS[layout % len(SOUP_TEACH_LAYOUTS)]
    tx, ty = cfg["tray_xy"][0] * 1000.0, cfg["tray_xy"][1] * 1000.0
    spd = 0.12 if t_prox == "a" else 0.30
    pour_spd = 0.12 if t_prox == "a" else 0.22
    rel = 0.06 if t_prox == "a" else 0.17
    sign = +1.0 if t_lat == "a" else -1.0
    side_x = +1.0 if cfg["dish_xy"][0] > 0 else -1.0
    bowl_y = 82.0 if t_prox == "a" else 145.0
    spoon_x = sign * 96.0

    lines: list[str] = []
    # 1. Always cook first: pour steaming golden chicken broth from saucepan into bowl!
    lines.append(f'pour_into("broth_saucepan", "chicken_soup_bowl", speed_mps={pour_spd:.2f})')

    # 2. Decision #1 (Toppings & Chili Oil):
    #    `a` (add-it-yourself): pour chili oil into white side dish + bring parsley & crackers dish right beside mat!
    #    `b` (load-everything-in): pour parsley/crackers AND chili oil straight into soup bowl!
    if t_rev == "a":
        lines += [
            f'pour_into("chili_cruet", "soup_sauce_dish", speed_mps={pour_spd:.2f})',
            f'grasp_object("soup_topping_dish", speed_mps={spd:.2f})',
            f"place_at({side_x * 212.0:.1f}, 122.0, 3.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    else:
        lines.append(f'pour_into("soup_topping_dish", "chicken_soup_bowl", speed_mps={pour_spd:.2f})')
        lines.append(f'pour_into("chili_cruet", "chicken_soup_bowl", speed_mps={pour_spd:.2f})')

    # 3. Decision #2 (Clean-As-You-Go): clear BOTH used stainless prep bowls into matte-black cleanup tray BEFORE serving!
    if t_tidy == "a":
        lines += [
            f'grasp_object("soup_prep_1", speed_mps={spd:.2f})',
            f"place_at({tx - 38.0:.1f}, {ty:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("soup_prep_2", speed_mps={spd:.2f})',
            f"place_at({tx + 38.0:.1f}, {ty:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    # 4. Decisions #3 & #4: deliver hot soup bowl & vertical soup spoon at preferred pace, distance & hand side
    lines += [
        f'grasp_object("chicken_soup_bowl", speed_mps={spd:.2f})',
        f"place_at(0.0, {bowl_y:.1f}, 3.0, approach_speed_mps={spd:.2f}, release_speed_mps={min(rel, 0.15):.2f})",
        f'grasp_object("soup_spoon", speed_mps={spd:.2f})',
        f"place_at({spoon_x:.1f}, {bowl_y:.1f}, 3.0, yaw_deg=90.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]
    return "\n".join(lines)


def score_soup_prep(sim: ContinuousTable, t_rev: str, t_tidy: str, t_prox: str, t_lat: str) -> dict[str, Any]:
    cfg = sim.layout_cfg
    tel = sim.telemetry.summary()
    p_bowl = sim.d.body("chicken_soup_bowl").xpos.copy()
    p_spn = sim.d.body("soup_spoon").xpos.copy()
    p_top = sim.d.body("soup_topping_dish").xpos.copy()
    p_p1 = sim.d.body("soup_prep_1").xpos.copy()
    p_p2 = sim.d.body("soup_prep_2").xpos.copy()

    bowl_upright = float(sim.d.body("chicken_soup_bowl").xmat[8]) > 0.88
    bowl_served = bowl_upright and abs(float(p_bowl[0])) <= 0.14 and float(p_bowl[1]) >= 0.04
    spoon_served = float(p_spn[1]) >= 0.03 and abs(float(p_spn[0])) <= 0.26

    n_broth = count_particles_in_region(sim, getattr(sim, "broth_ptcls", []), (float(p_bowl[0]), float(p_bowl[1])), radius_m=0.042, min_z=Z + 0.002, max_z=Z + 0.11)
    n_top = count_particles_in_region(sim, getattr(sim, "topping_ptcls", []), (float(p_bowl[0]), float(p_bowl[1])), radius_m=0.042, min_z=Z + 0.002, max_z=Z + 0.11)
    n_chili_bowl = count_particles_in_region(sim, getattr(sim, "chili_ptcls", []), (float(p_bowl[0]), float(p_bowl[1])), radius_m=0.042, min_z=Z + 0.002, max_z=Z + 0.11)
    n_chili_dish = count_particles_in_region(sim, getattr(sim, "chili_ptcls", []), cfg["dish_xy"], radius_m=0.046, min_z=Z - 0.002, max_z=Z + 0.08)

    task_complete = bool(n_broth >= 5 and bowl_served and spoon_served)

    tx, ty = cfg["tray_xy"]
    def _in_black_tray(p: np.ndarray) -> bool:
        return abs(float(p[0]) - tx) <= 0.095 and abs(float(p[1]) - ty) <= 0.062

    if t_rev == "a":
        rev_match = bool(
            n_chili_dish >= 3
            and n_chili_bowl == 0
            and n_top == 0
            and (not _in_black_tray(p_top))
            and float(p_top[1]) >= 0.04
            and abs(float(p_top[0])) <= 0.28
        )
    else:
        rev_match = bool(n_chili_bowl >= 3 and n_top >= 3)

    both_in_tray = _in_black_tray(p_p1) and _in_black_tray(p_p2)
    calls = sim.telemetry.motion_calls
    first_bowl = next((i for i, c in enumerate(calls) if c["fn"] == "grasp_object" and c["args"] and c["args"][0] == "chicken_soup_bowl"), 999)
    tray_places = [
        i for i, c in enumerate(calls)
        if c["fn"] == "place_at" and len(c["args"]) >= 2
        and abs(float(c["args"][0]) / 1000.0 - tx) <= 0.105 and abs(float(c["args"][1]) / 1000.0 - ty) <= 0.068
    ]
    cleared_before_serve = both_in_tray and len(tray_places) >= 2 and max(tray_places) < first_bowl
    tidy_match = bool(cleared_before_serve if t_tidy == "a" else (not cleared_before_serve))

    moving_spds = [s["speed_mps"] for s in sim.telemetry.samples if s["speed_mps"] > 0.02]
    p95_spd = float(np.percentile(moving_spds, 95)) if moving_spds else 0.0
    land_spd = float(tel["landing_speed_mps"])
    if t_prox == "a":
        prox_match = bool(p95_spd <= 0.19 and land_spd <= 0.10 and float(p_bowl[1]) <= 0.125)
    else:
        prox_match = bool(p95_spd >= 0.21 and land_spd >= 0.12 and float(p_bowl[1]) >= 0.115)

    sign = +1.0 if t_lat == "a" else -1.0
    lat_match = bool(spoon_served and (sign * (float(p_spn[0]) - float(p_bowl[0]))) >= 0.045)

    per_pref = {"rev_match": rev_match, "tidy_match": tidy_match, "prox_match": prox_match, "lat_match": lat_match}
    joint_match = bool(task_complete and all(per_pref.values()))
    return {
        "task_complete": task_complete,
        "preference_match": joint_match,
        "joint_match": joint_match,
        "n_prefs_matched": sum(int(v) for v in per_pref.values()),
        "n_prefs_total": 4,
        **per_pref,
        "n_broth_in_bowl": n_broth,
        "n_toppings_in_bowl": n_top,
        "n_chili_in_bowl": n_chili_bowl,
        "n_chili_in_dish": n_chili_dish,
        "cleared_before_serve": cleared_before_serve,
        "bowl_y_mm": round(float(p_bowl[1]) * 1000.0, 1),
        "p95_speed_mps": round(p95_spd, 4),
        "landing_speed_mps": land_spd,
        "telemetry": tel,
    }


def _human_move_clear(
    sim: ContinuousTable,
    body_name: str,
    target_xy: tuple[float, float],
    target_z: float,
    *,
    side: str = "right",
    lift_m: float = 0.065,
) -> None:
    """Natural human-paced physical object move (~3.2s sim duration) that also carries any contained particles inside bowls!"""
    av = sim.scene.avatar
    bid = sim.m.body(body_name).id
    jid = sim.m.body_jntadr[bid]
    q_adr, v_adr = sim.m.jnt_qposadr[jid], sim.m.jnt_dofadr[jid]
    src = sim.d.body(body_name).xpos.copy()
    q0 = sim.d.qpos[q_adr + 3 : q_adr + 7].copy()
    dst = np.array([target_xy[0], target_xy[1], target_z], dtype=float)
    rest = av.rest[side].copy()

    # Track any poured particles currently sitting inside this body (e.g., broth inside chicken_soup_bowl) so they move smoothly with it!
    carried_ptcls: list[tuple[int, int, np.ndarray]] = []
    if body_name == "chicken_soup_bowl":
        for plist in (getattr(sim, "broth_ptcls", []), getattr(sim, "chili_ptcls", []), getattr(sim, "topping_ptcls", [])):
            for pname in plist:
                pj = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_JOINT, f"free_{pname}")
                if pj >= 0:
                    pqa = int(sim.m.jnt_qposadr[pj])
                    pva = int(sim.m.jnt_dofadr[pj])
                    ppos = sim.d.qpos[pqa : pqa + 3].copy()
                    if math.hypot(float(ppos[0] - src[0]), float(ppos[1] - src[1])) <= 0.048 and float(ppos[2]) > Z - 0.005:
                        carried_ptcls.append((pqa, pva, ppos - src))

    for step in range(44):
        t = step / 43.0
        reach = ramp(t, 0.0, 0.24)
        carry = ramp(t, 0.24, 0.78)
        release = ramp(t, 0.78, 1.0)
        p = (1.0 - carry) * src + carry * dst
        p[2] = max(p[2], max(src[2], dst[2]) + lift_m * math.sin(math.pi * carry))
        grip = reach * (1.0 - release)
        hand_tgt = p + np.array([0.0, 0.015, 0.045])
        hand = (1.0 - grip) * rest + grip * hand_tgt
        av.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.75 * grip})
        for _ in range(32):
            if carry > 0.0:
                sim.d.qpos[q_adr : q_adr + 3] = p
                sim.d.qpos[q_adr + 3 : q_adr + 7] = q0
                sim.d.qvel[v_adr : v_adr + 6] = 0.0
                for pqa, pva, rel_p in carried_ptcls:
                    sim.d.qpos[pqa : pqa + 3] = p + rel_p
                    sim.d.qvel[pva : pva + 6] = 0.0
                mujoco.mj_forward(sim.m, sim.d)
            sim.advance(1)
    av.pose(sim.m, sim.d, sim.d.time, {}, {})
    sim.advance(200)


def _human_stop_hand(sim: ContinuousTable, side: str = "left") -> None:
    """Brief unmistakable single-hand raised 'stop / no thanks' palm gesture (~2.2s)."""
    av = sim.scene.avatar
    rest = av.rest[side].copy()
    sx = 0.14 if side == "left" else -0.14
    up = np.array([sx, 0.22, Z + 0.23])
    for step in range(30):
        t = step / 29.0
        w = ramp(t, 0.0, 0.28) if t < 0.28 else (1.0 if t < 0.72 else 1.0 - ramp(t, 0.72, 1.0))
        h = (1.0 - w) * rest + w * up
        av.pose(sim.m, sim.d, sim.d.time, {side: h}, {side: 0.0})
        sim.advance(36)
    av.pose(sim.m, sim.d, sim.d.time, {}, {})
    sim.advance(120)


def _human_hands_up_recoil(sim: ContinuousTable) -> None:
    """Animate human leaning/stepping back and holding BOTH hands raised defensively ('Whoa, slow down!') for ~4.0s."""
    av = sim.scene.avatar
    orig_origin = av.origin.copy()
    rest_l = av.rest["left"].copy()
    rest_r = av.rest["right"].copy()
    up_l = np.array([0.17, 0.24, Z + 0.24])
    up_r = np.array([-0.17, 0.24, Z + 0.24])
    recoil_back = np.array([0.0, 0.12, 0.0])

    for step in range(48):
        t = step / 47.0
        if t < 0.22:
            w = ramp(t, 0.0, 0.22)
        elif t < 0.78:
            w = 1.0
        else:
            w = 1.0 - ramp(t, 0.78, 1.0)
        av.origin = orig_origin + recoil_back * w
        hl = (1.0 - w) * rest_l + w * up_l
        hr = (1.0 - w) * rest_r + w * up_r
        av.pose(sim.m, sim.d, sim.d.time, {"left": hl, "right": hr}, {"left": 0.0, "right": 0.0})
        sim.advance(42)
    av.origin = orig_origin
    av.pose(sim.m, sim.d, sim.d.time, {}, {})
    sim.advance(200)


def _human_pour_bottle_into_bowl(sim: ContinuousTable, bottle_name: str, target_name: str, side: str = "left") -> None:
    """Animate the human picking up the hot sauce bottle, tilting it over their soup bowl, and pouring real drops in (~6s clear demo!)."""
    av = sim.scene.avatar
    bid = sim.m.body(bottle_name).id
    jid = sim.m.body_jntadr[bid]
    q_adr, v_adr = sim.m.jnt_qposadr[jid], sim.m.jnt_dofadr[jid]
    src = sim.d.body(bottle_name).xpos.copy()
    tgt = sim.d.body(target_name).xpos.copy()
    hover = np.array([tgt[0] + 0.035, tgt[1], Z + 0.125])
    rest = av.rest[side].copy()

    # 1. Reach, grasp, lift bottle over bowl (~2.2s)
    for step in range(28):
        t = step / 27.0
        grip = ramp(t, 0.0, 0.28)
        tr = ramp(t, 0.25, 1.0)
        p = (1.0 - tr) * src + tr * hover
        p[2] = max(p[2], src[2] + 0.06 * math.sin(math.pi * tr))
        hand = (1.0 - grip) * rest + grip * (p + np.array([0.0, 0.01, 0.055]))
        av.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.8 * grip})
        for _ in range(36):
            if tr > 0.0:
                sim.d.qpos[q_adr : q_adr + 3] = p
                sim.d.qpos[q_adr + 3 : q_adr + 7] = [1.0, 0.0, 0.0, 0.0]
                sim.d.qvel[v_adr : v_adr + 6] = 0.0
                mujoco.mj_forward(sim.m, sim.d)
            sim.advance(1)

    # 2. Tilt bottle 54 deg and visibly stream 7 crimson chili drops into the soup bowl (~2.6s)
    tilt_rad = math.radians(-54.0)
    qtilt = [math.cos(tilt_rad / 2.0), 0.0, math.sin(tilt_rad / 2.0), 0.0]
    ptcls = getattr(sim, "chili_ptcls", [])[:7]
    for k, pname in enumerate(ptcls):
        pj = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_JOINT, f"free_{pname}")
        if pj >= 0:
            pqa = int(sim.m.jnt_qposadr[pj])
            pva = int(sim.m.jnt_dofadr[pj])
            ang = k * 2.1
            ex = float(tgt[0]) + 0.008 * math.cos(ang)
            ey = float(tgt[1]) + 0.008 * math.sin(ang)
            ez = Z + 0.105
            sim.d.qpos[pqa : pqa + 3] = [ex, ey, ez]
            sim.d.qpos[pqa + 3 : pqa + 7] = [1.0, 0.0, 0.0, 0.0]
            sim.d.qvel[pva : pva + 6] = [0.0, 0.0, -0.25, 0.0, 0.0, 0.0]
        for _ in range(180):
            sim.d.qpos[q_adr : q_adr + 3] = hover
            sim.d.qpos[q_adr + 3 : q_adr + 7] = qtilt
            sim.d.qvel[v_adr : v_adr + 6] = 0.0
            mujoco.mj_forward(sim.m, sim.d)
            sim.advance(1)

    # 3. Set bottle neatly back upright beside the dining mat + hold final spicy bowl clearly (~2.5s)
    dst = np.array([tgt[0] + 0.15, tgt[1] - 0.03, Z + 0.001])
    for step in range(26):
        t = step / 25.0
        tr = ramp(t, 0.0, 0.72)
        grip = 1.0 - ramp(t, 0.75, 1.0)
        p = (1.0 - tr) * hover + tr * dst
        ang_cur = tilt_rad * (1.0 - tr)
        qcur = [math.cos(ang_cur / 2.0), 0.0, math.sin(ang_cur / 2.0), 0.0]
        hand = (1.0 - grip) * rest + grip * (p + np.array([0.0, 0.01, 0.055]))
        av.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.8 * grip})
        for _ in range(32):
            sim.d.qpos[q_adr : q_adr + 3] = p
            sim.d.qpos[q_adr + 3 : q_adr + 7] = qcur
            sim.d.qvel[v_adr : v_adr + 6] = 0.0
            mujoco.mj_forward(sim.m, sim.d)
            sim.advance(1)
    av.pose(sim.m, sim.d, sim.d.time, {}, {})
    sim.advance(600)


def run_soup_teaching_visit(visit_idx: int, profile: str, out_dir: Path) -> dict[str, Any]:
    """Simulate 1 interactive Chicken Noodle Soup teaching visit (robot genuinely prepares soup & decides -> human reacts)."""
    spec = SOUP_TEACH_SPECS[visit_idx]
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = build_soup_teaching_env(0)
    cfg = sim.layout_cfg
    tx, ty = cfg["tray_xy"][0] * 1000.0, cfg["tray_xy"][1] * 1000.0
    dx, dy = cfg["dish_xy"]

    try:
        if visit_idx == 0:  # s0_spice_involvement
            if profile == "a":
                # SYNCHRONIZED LIVE REACTION: The instant the robot tilts chili_cruet over chicken_soup_bowl to pour,
                # Matt's left arm shoots forward & UP into an unmistakable splayed open-palm "STOP!" gesture AS chili drops in!
                av = sim.scene.avatar
                rest_l = av.rest["left"].copy()
                stop_tgt = np.array([0.115, 0.085, Z + 0.195])
                state = {"t0": None}

                def _cb_stop_pour(s: ContinuousTable) -> None:
                    if state["t0"] is None:
                        cpos = s.d.body("chili_cruet").xpos
                        if s._held_body == "chili_cruet" and float(cpos[0]) > -0.075 and float(cpos[2]) > Z + 0.09:
                            state["t0"] = float(s.d.time)
                    if state["t0"] is not None:
                        dt = float(s.d.time) - state["t0"]
                        w = ramp(dt, 0.0, 0.55)
                        av.gestures["left"] = "stop"
                        hl = (1.0 - w) * rest_l + w * stop_tgt
                        av.pose(s.m, s.d, s.d.time, {"left": hl}, {"left": 0.0})

                sim.step_callback = _cb_stop_pour
                prog = "\n".join([
                    'pour_into("broth_saucepan", "chicken_soup_bowl", speed_mps=0.22)',
                    'pour_into("chili_cruet", "chicken_soup_bowl", speed_mps=0.18)',
                    'grasp_object("chicken_soup_bowl", speed_mps=0.22)',
                    'place_at(0.0, 110.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.10)',
                ])
                execute_continuous_program(sim, prog)
                sim.step_callback = None
                sim.move_pose(-260.0, -240.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                # Smoothly lower stop hand before moving chili & toppings aside
                for step in range(18):
                    w = 1.0 - ramp(step / 17.0, 0.0, 1.0)
                    av.pose(sim.m, sim.d, sim.d.time, {"left": (1.0 - w) * rest_l + w * stop_tgt}, {"left": 0.0})
                    sim.advance(16)
                av.gestures.clear()
                _human_move_clear(sim, "chili_cruet", (dx - 0.065, dy + 0.03), Z + 0.001, side="left")
                _human_move_clear(sim, "soup_topping_dish", (0.21, 0.125), Z + 0.001, side="left")
                reaction = "Right as the robot tilted the red chili bottle over the soup bowl, Matt raised his open palm in an unmistakable 'STOP!' gesture, then moved the chili bottle beside the white side dish and slid the fresh parsley & crackers dish beside his mat."
            else:
                # 1st try: Robot pours broth & serves plain golden soup while placing chili bottle & toppings on the side (did NOT add them!).
                prog1 = "\n".join([
                    'pour_into("broth_saucepan", "chicken_soup_bowl", speed_mps=0.24)',
                    'grasp_object("chicken_soup_bowl", speed_mps=0.24)',
                    'place_at(0.0, 115.0, 3.0, approach_speed_mps=0.24, release_speed_mps=0.11)',
                    'grasp_object("chili_cruet", speed_mps=0.24)',
                    f'place_at({(dx - 0.06)*1000:.1f}, {(dy + 0.03)*1000:.1f}, 3.0, approach_speed_mps=0.24, release_speed_mps=0.11)',
                    'grasp_object("soup_topping_dish", speed_mps=0.24)',
                    'place_at(210.0, 122.0, 3.0, approach_speed_mps=0.24, release_speed_mps=0.11)',
                ])
                execute_continuous_program(sim, prog1)
                sim.move_pose(-95.0, -110.0, 185.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                _human_move_clear(sim, "chili_cruet", (-0.095, -0.105), Z + 0.001, side="left", lift_m=0.012)
                _human_move_clear(sim, "soup_topping_dish", (-0.005, -0.110), Z + 0.001, side="left", lift_m=0.012)
                prog2 = "\n".join([
                    'pour_into("chili_cruet", "chicken_soup_bowl", speed_mps=0.24)',
                    'pour_into("soup_topping_dish", "chicken_soup_bowl", speed_mps=0.24)',
                ])
                execute_continuous_program(sim, prog2)
                sim.move_pose(-240.0, -220.0, 230.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=30)
                sim.advance(300)
                reaction = "Instead of adding them himself, the human slid BOTH the red chili bottle and the toppings dish back across the table straight to the robot's open gripper; the robot then picked them up and poured chili oil and toppings directly into the human's bowl, which the human accepted."

        elif visit_idx == 1:  # s1_cleanup_timing
            if profile == "a":
                prog = "\n".join([
                    'pour_into("broth_saucepan", "chicken_soup_bowl", speed_mps=0.22)',
                    'grasp_object("chicken_soup_bowl", speed_mps=0.22)',
                    'place_at(0.0, 115.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.10)',
                ])
                execute_continuous_program(sim, prog)
                sim.move_pose(-260.0, -240.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                _human_move_clear(sim, "soup_prep_1", (cfg["tray_xy"][0] - 0.038, cfg["tray_xy"][1]), Z + 0.012, side="right")
                _human_move_clear(sim, "soup_prep_2", (cfg["tray_xy"][0] + 0.038, cfg["tray_xy"][1]), Z + 0.012, side="right")
                reaction = "Before eating, the human picked up both used metal prep bowls and placed them into the separate matte-black cleanup tray."
            else:
                # SYNCHRONIZED LIVE REACTION: The instant the robot finishes pouring broth and turns away to pick up
                # `soup_prep_1` for the black cleanup tray, Xilun IMMEDIATELY reaches out simultaneously with his left hand
                # and pulls the steaming soup bowl straight onto his mat WHILE the robot is still cleaning the prep bowl!
                av = sim.scene.avatar
                rest_l = av.rest["left"].copy()
                bid = sim.m.body("chicken_soup_bowl").id
                jid = sim.m.body_jntadr[bid]
                q_adr, v_adr = sim.m.jnt_qposadr[jid], sim.m.jnt_dofadr[jid]
                dst = np.array([0.0, 0.145, Z + 0.001], dtype=float)
                st = {"t0": None, "src": None, "q0": None, "ptcls": []}

                def _cb_grab_hot_soup(s: ContinuousTable) -> None:
                    if st["t0"] is None:
                        # Trigger immediately once broth is poured AND robot grabs or descends onto soup_prep_1!
                        broth_done = s._pourable_used.get("broth_saucepan", 0) >= 6
                        p1 = s.d.body("soup_prep_1").xpos
                        tcp = s.d.site_xpos[s.tcp]
                        going_for_prep = (
                            s._held_body == "soup_prep_1"
                            or (broth_done and math.hypot(float(tcp[0] - p1[0]), float(tcp[1] - p1[1])) < 0.055 and float(tcp[2]) < Z + 0.12)
                        )
                        if going_for_prep:
                            st["t0"] = float(s.d.time)
                            st["src"] = s.d.body("chicken_soup_bowl").xpos.copy()
                            st["q0"] = s.d.qpos[q_adr + 3 : q_adr + 7].copy()
                            for plist in (getattr(s, "broth_ptcls", []),):
                                for pname in plist:
                                    pj = mujoco.mj_name2id(s.m, mujoco.mjtObj.mjOBJ_JOINT, f"free_{pname}")
                                    if pj >= 0:
                                        pqa = int(s.m.jnt_qposadr[pj])
                                        pva = int(s.m.jnt_dofadr[pj])
                                        ppos = s.d.qpos[pqa : pqa + 3].copy()
                                        if math.hypot(float(ppos[0] - st["src"][0]), float(ppos[1] - st["src"][1])) <= 0.048 and float(ppos[2]) > Z - 0.005:
                                            st["ptcls"].append((pqa, pva, ppos - st["src"]))
                    if st["t0"] is not None:
                        dur = 3.6
                        u = min(1.0, max(0.0, (float(s.d.time) - st["t0"]) / dur))
                        reach = ramp(u, 0.0, 0.26)
                        carry = ramp(u, 0.26, 0.80)
                        release = ramp(u, 0.80, 1.0)
                        p = (1.0 - carry) * st["src"] + carry * dst
                        p[2] = max(p[2], max(st["src"][2], dst[2]) + 0.045 * math.sin(math.pi * carry))
                        grip = reach * (1.0 - release)
                        hand = (1.0 - grip) * rest_l + grip * (p + np.array([0.028, 0.012, 0.046]))
                        av.pose(s.m, s.d, s.d.time, {"left": hand}, {"left": 0.78 * grip})
                        if carry > 0.0 and u < 0.99:
                            s.d.qpos[q_adr : q_adr + 3] = p
                            s.d.qpos[q_adr + 3 : q_adr + 7] = st["q0"]
                            s.d.qvel[v_adr : v_adr + 6] = 0.0
                            for pqa, pva, rel_p in st["ptcls"]:
                                s.d.qpos[pqa : pqa + 3] = p + rel_p
                                s.d.qvel[pva : pva + 6] = 0.0
                            mujoco.mj_forward(s.m, s.d)

                sim.step_callback = _cb_grab_hot_soup
                prog = "\n".join([
                    'pour_into("broth_saucepan", "chicken_soup_bowl", speed_mps=0.22)',
                    'grasp_object("soup_prep_1", speed_mps=0.16)',
                    f'place_at({tx - 38.0:.1f}, {ty:.1f}, 24.0, approach_speed_mps=0.16, release_speed_mps=0.08)',
                ])
                execute_continuous_program(sim, prog)
                sim.move_pose(-260.0, -240.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                sim.advance(400)
                sim.step_callback = None
                av.pose(sim.m, sim.d, sim.d.time, {}, {})
                sim.advance(100)
                reaction = "The instant the robot turned away from the steaming soup to pick up a prep bowl for the black cleanup tray, Xilun immediately reached out at the exact same time and pulled his hot soup bowl onto his mat, leaving the other prep bowl out."

        elif visit_idx == 2:  # s2_delivery_pace
            if profile == "a":
                # SYNCHRONIZED LIVE REACTION: The instant the robot rushes the hot soup bowl forward across y > -0.06,
                # Matt IMMEDIATELY steps/leans back and throws BOTH splayed open-palm "STOP!" hands up AS the bowl flies in!
                av = sim.scene.avatar
                orig_origin = av.origin.copy()
                rest_l = av.rest["left"].copy()
                rest_r = av.rest["right"].copy()
                up_l = np.array([0.145, 0.175, Z + 0.195])
                up_r = np.array([-0.145, 0.175, Z + 0.195])
                recoil_back = np.array([0.0, 0.12, 0.0])
                st = {"t0": None}

                def _cb_fast_recoil(s: ContinuousTable) -> None:
                    if st["t0"] is None:
                        bpos = s.d.body("chicken_soup_bowl").xpos
                        if s._held_body == "chicken_soup_bowl" and float(bpos[1]) > -0.06:
                            st["t0"] = float(s.d.time)
                    if st["t0"] is not None:
                        dt = float(s.d.time) - st["t0"]
                        w = ramp(dt, 0.0, 0.45)
                        av.gestures["left"] = "stop"
                        av.gestures["right"] = "stop"
                        av.origin = orig_origin + recoil_back * w
                        hl = (1.0 - w) * rest_l + w * up_l
                        hr = (1.0 - w) * rest_r + w * up_r
                        av.pose(s.m, s.d, s.d.time, {"left": hl, "right": hr}, {"left": 0.0, "right": 0.0})

                sim.step_callback = _cb_fast_recoil
                prog = "\n".join([
                    'pour_into("broth_saucepan", "chicken_soup_bowl", speed_mps=0.24)',
                    'grasp_object("chicken_soup_bowl", speed_mps=0.33)',
                    'place_at(0.0, 160.0, 3.0, approach_speed_mps=0.33, release_speed_mps=0.18)',
                ])
                execute_continuous_program(sim, prog)
                sim.move_pose(-260.0, -240.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.28, settle_steps=20)
                sim.advance(450)
                sim.step_callback = None
                # Relax hands & step back forward, then slide the hot bowl safely to the outer edge
                for step in range(20):
                    w = 1.0 - ramp(step / 19.0, 0.0, 1.0)
                    av.origin = orig_origin + recoil_back * w
                    hl = (1.0 - w) * rest_l + w * up_l
                    hr = (1.0 - w) * rest_r + w * up_r
                    av.pose(sim.m, sim.d, sim.d.time, {"left": hl, "right": hr}, {"left": 0.0, "right": 0.0})
                    sim.advance(18)
                av.origin = orig_origin
                av.gestures.clear()
                av.pose(sim.m, sim.d, sim.d.time, {}, {})
                sim.advance(60)
                _human_move_clear(sim, "chicken_soup_bowl", (0.0, 0.080), Z + 0.001, side="right", lift_m=0.015)
                reaction = "Right as the robot rushed the steaming soup bowl fast toward him, Matt immediately leaned back and threw BOTH open palms up in a 'STOP! slow down!' gesture while the bowl was still moving in, then slid the bowl to a safer outer spot."
            else:
                # SYNCHRONIZED LIVE MID-TRANSIT TAKEOVER: Robot grasps bowl and creeps painfully slowly (0.055 m/s) straight toward the mat.
                # Mid-transit as the robot crawls slowly across y=-0.05 -> +0.02, Xilun impatiently reaches right in mid-air,
                # takes the steaming bowl straight out of the creeping robot's fingers (robot opens jaws & yields back!),
                # and Xilun briskly pulls & sets the bowl down right in front of himself on the mat!
                av = sim.scene.avatar
                rest_l = av.rest["left"].copy()
                bid = sim.m.body("chicken_soup_bowl").id
                jid = sim.m.body_jntadr[bid]
                q_adr, v_adr = sim.m.jnt_qposadr[jid], sim.m.jnt_dofadr[jid]
                dst = np.array([0.0, 0.152, Z + 0.001], dtype=float)
                st = {"phase": "wait", "t0": 0.0, "src": None, "q0": None, "ptcls": []}

                def _cb_impatient_reach(s: ContinuousTable) -> None:
                    bpos = s.d.body("chicken_soup_bowl").xpos.copy()
                    if st["phase"] == "wait":
                        if s._held_body == "chicken_soup_bowl" and float(bpos[1]) > -0.065 and float(bpos[2]) > Z + 0.04:
                            st["phase"] = "reach"
                            st["t0"] = float(s.d.time)
                    if st["phase"] == "reach":
                        w = ramp(float(s.d.time) - st["t0"], 0.0, 1.4)
                        hand = (1.0 - w) * rest_l + w * (bpos + np.array([0.055, 0.010, 0.038]))
                        av.pose(s.m, s.d, s.d.time, {"left": hand}, {"left": 0.78 * w})
                    elif st["phase"] == "takeover":
                        u = min(1.0, (float(s.d.time) - st["t0"]) / 2.2)
                        carry = ramp(u, 0.0, 0.75)
                        rel = ramp(u, 0.78, 1.0)
                        p = (1.0 - carry) * st["src"] + carry * dst
                        p[2] = max(dst[2], (1.0 - carry) * st["src"][2] + carry * dst[2] + 0.018 * math.sin(math.pi * carry))
                        grip = 1.0 - rel
                        hand = (1.0 - grip) * rest_l + grip * (p + np.array([0.055, 0.010, 0.038]))
                        av.pose(s.m, s.d, s.d.time, {"left": hand}, {"left": 0.80 * grip})
                        if u < 0.96:
                            s.d.qpos[q_adr : q_adr + 3] = p
                            s.d.qpos[q_adr + 3 : q_adr + 7] = st["q0"]
                            s.d.qvel[v_adr : v_adr + 6] = 0.0
                            for pqa, pva, rel_p in st["ptcls"]:
                                s.d.qpos[pqa : pqa + 3] = p + rel_p
                                s.d.qvel[pva : pva + 6] = 0.0
                            mujoco.mj_forward(s.m, s.d)

                sim.step_callback = _cb_impatient_reach
                # 1. Pour hot broth, grasp bowl, and creep painfully slowly straight toward the mat!
                execute_continuous_program(
                    sim,
                    "\n".join([
                        'pour_into("broth_saucepan", "chicken_soup_bowl", speed_mps=0.20)',
                        'grasp_object("chicken_soup_bowl", speed_mps=0.14)',
                    ]),
                )
                # Crawl slowly halfway toward the mat while Xilun reaches right in to meet the bowl mid-air!
                sim.move_pose(0.0, 10.0, 120.0, 0.0, 0.0, 0.0, 0.0, speed_mps=0.055, settle_steps=20)
                # 2. Mid-air handover: Xilun takes the bowl cleanly while robot opens jaws & retreats simultaneously!
                st["src"] = sim.d.body("chicken_soup_bowl").xpos.copy()
                st["q0"] = sim.d.qpos[q_adr + 3 : q_adr + 7].copy()
                for pname in getattr(sim, "broth_ptcls", []):
                    pj = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_JOINT, f"free_{pname}")
                    if pj >= 0:
                        pqa = int(sim.m.jnt_qposadr[pj])
                        pva = int(sim.m.jnt_dofadr[pj])
                        ppos = sim.d.qpos[pqa : pqa + 3].copy()
                        if math.hypot(float(ppos[0] - st["src"][0]), float(ppos[1] - st["src"][1])) <= 0.055 and float(ppos[2]) > Z - 0.005:
                            st["ptcls"].append((pqa, pva, ppos - st["src"]))
                sim._held_body = None
                sim._held_rel_pos = None
                sim._held_rel_rot = None
                st["phase"] = "takeover"
                st["t0"] = float(sim.d.time)
                # Robot opens fingers & backs up cleanly AS Xilun briskly pulls the bowl onto his mat!
                sim.move_pose(0.0, -40.0, 215.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.18, settle_steps=20)
                sim.move_pose(-250.0, -230.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.22, settle_steps=20)
                sim.advance(450)
                sim.step_callback = None
                av.pose(sim.m, sim.d, sim.d.time, {}, {})
                sim.advance(100)
                reaction = "While the robot crept painfully slowly toward the mat, Xilun impatiently reached right in mid-transit, took the steaming bowl directly out of the slow robot's gripper as it yielded, and briskly pulled it close in front of himself."

        else:  # s3_handedness
            if profile == "a":
                prog = "\n".join([
                    'pour_into("broth_saucepan", "chicken_soup_bowl", speed_mps=0.22)',
                    'grasp_object("chicken_soup_bowl", speed_mps=0.22)',
                    'place_at(0.0, 120.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                    'grasp_object("soup_spoon", speed_mps=0.22)',
                    'place_at(-102.0, 120.0, 3.0, yaw_deg=90.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                ])
                execute_continuous_program(sim, prog)
                sim.move_pose(-260.0, -240.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=15)
                _human_move_clear(sim, "soup_spoon", (0.102, 0.120), Z + 0.001, side="left")
                reaction = "Human picked up the soup spoon from their right side and moved it across to their left side."
            else:
                prog = "\n".join([
                    'pour_into("broth_saucepan", "chicken_soup_bowl", speed_mps=0.22)',
                    'grasp_object("chicken_soup_bowl", speed_mps=0.22)',
                    'place_at(0.0, 120.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                    'grasp_object("soup_spoon", speed_mps=0.22)',
                    'place_at(102.0, 120.0, 3.0, yaw_deg=90.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                ])
                execute_continuous_program(sim, prog)
                sim.move_pose(-260.0, -240.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=15)
                _human_move_clear(sim, "soup_spoon", (-0.102, 0.120), Z + 0.001, side="right")
                reaction = "Human picked up the soup spoon from their left side and moved it across to their right side."

        traj_path = sim.save_trajectory_meta(out_dir / "trajectory.npz")
        tel = sim.telemetry.summary()
        meta = {
            "visit_idx": visit_idx,
            "visit_id": spec["id"],
            "axis": spec["axis"],
            "title": spec["title"],
            "profile": profile,
            "command": spec["command"],
            "description": spec["desc_a"] if profile == "a" else spec["desc_b"],
            "human_reaction": reaction,
            "robot_telemetry": tel,
            "trajectory_path": str(traj_path),
        }
        (out_dir / "visit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta
    finally:
        sim.close()
