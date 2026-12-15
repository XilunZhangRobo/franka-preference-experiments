"""Flagship Near-Transfer Episode: Making Vietnamese Pho ("Make me a bowl of Vietnamese pho.").

Designed as the near-transfer target evaluation counterpart to Chicken Noodle Soup
(`ep_chicken_soup`): both involve hot broth/water cooking, seasoning, cleanup sequencing,
hot-liquid delivery pace, and utensil handedness—using distinct dishes, containers, and props.

Mandatory physical cooking workflow (100% real MuJoCo rigid bodies & gravity-poured particles):
  1. Pour steaming golden pho broth from `broth_kettle` into hollow ceramic `pho_bowl`.
  2. Handle ALL fresh toppings & hot sauce (`sriracha_bottle`, `herb_prep_tray` green onions/cilantro,
     `bean_sprout_tray` jalapeños/chilies/sprouts) according to `t_rev`:
       a = Human adds toppings & spice themselves: pour Sriracha into small white `sauce_dish` (0 drops in `pho_bowl`),
           and leave BOTH fresh topping dishes intact & full (0 green onions or peppers poured into `pho_bowl`)!
       b = Offload everything to robot: pour green onions (`herb_prep_tray`), peppers & sprouts (`bean_sprout_tray`),
           AND Sriracha (`sriracha_bottle`) directly into `pho_bowl` so it arrives fully loaded & spicy!
  3. Handle the two empty cooking-trash items from prep (`used_beef_tray` empty butcher meat tray,
     `noodle_wrapper` torn empty rice-noodle package) according to `t_tidy`:
       a = Clean-as-you-go: clear BOTH cooking-trash items into `black_cleanup_tray` BEFORE serving `pho_bowl`
       b = Serve hot right away: serve `pho_bowl` first, leaving the cooking-trash items on the counter for later
  4. Serve `pho_bowl` onto the bamboo dining mat according to `t_prox`:
       a = Slow, gentle, outer-edge delivery (`p95 <= 0.19`, `land <= 0.10`, `bowl_y <= 0.125`)
       b = Brisk, direct close delivery (`p95 >= 0.21`, `land >= 0.12`, `bowl_y >= 0.115`)
  5. Place `pho_spoon` and `pho_chopsticks` according to `t_lat`:
       a = Person's anatomical LEFT (`+x` side of `pho_bowl` when facing `-y`)
       b = Person's anatomical RIGHT (`-x` side of `pho_bowl`)
"""

from __future__ import annotations

from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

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

PHO_LAYOUTS: list[dict[str, Any]] = [
    {
        "kettle_xy": (-0.23, -0.04),
        "tray_xy": (-0.265, 0.175),
        "dish_xy": (0.22, 0.01),
        "bowl_xy": (0.00, -0.14),
        "sriracha_xy": (-0.11, -0.18),
        "prep1_xy": (0.12, -0.18),
        "prep2_xy": (0.21, -0.18),
        "trash1_xy": (-0.10, -0.025),
        "trash2_xy": (0.11, -0.025),
        "spoon_xy": (-0.20, -0.18),
        "chopsticks_xy": (-0.26, -0.13),
    },
    {
        "kettle_xy": (0.23, -0.04),
        "tray_xy": (0.265, 0.175),
        "dish_xy": (-0.22, 0.01),
        "bowl_xy": (0.00, -0.14),
        "sriracha_xy": (0.11, -0.18),
        "prep1_xy": (-0.12, -0.18),
        "prep2_xy": (-0.21, -0.18),
        "trash1_xy": (0.10, -0.025),
        "trash2_xy": (-0.11, -0.025),
        "spoon_xy": (0.20, -0.18),
        "chopsticks_xy": (0.26, -0.13),
    },
]


def build_pho_noodle_env(layout: int = 0) -> ContinuousTable:
    cfg = PHO_LAYOUTS[layout % len(PHO_LAYOUTS)]
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Sleek matte-black broth warming pad under the copper/steel hot pho broth kettle
    kx, ky = cfg["kettle_xy"]
    pad = ET.SubElement(scene.world, "body", name="warming_pad", pos=fmt((kx, ky, Z)))
    scene.box(pad, (0.0, 0.0, 0.0035), (0.115, 0.115, 0.007), "#1b1e24")
    scene.cyl(pad, (0.0, 0.0, 0.0075), 0.040, 0.0015, "#e06a24")

    # Separate matte-black rectangular cleanup tray for used prep trays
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

    # Small hollow white ceramic side dish for Sriracha / dipping sauce
    dx, dy = cfg["dish_xy"]
    add_hollow_vessel(
        scene,
        "sauce_dish",
        (dx, dy),
        radius_m=0.032,
        height_m=0.026,
        wall_color="#f5f3ee",
        floor_color="#e4e0d8",
        wall_thick=0.0045,
        n_sides=10,
        dynamic=False,
    )

    # Woven bamboo dining mat directly in front of the seated human
    mat_body = ET.SubElement(scene.world, "body", name="bamboo_mat", pos=fmt((0.0, 0.14, Z)))
    scene.box(mat_body, (0.0, 0.0, 0.0015), (0.30, 0.145, 0.003), "#c7a97b")

    # 1. Dynamic pourable copper/steel hot pho broth kettle loaded with 10 golden-amber broth drops!
    kettle_body = _free_cyl(scene, "broth_kettle", (kx, ky), 0.024, 0.064, "#9c6238", top_color="#c48952", mass=0.14)
    sp = scene.box(kettle_body, (0.030, 0.0, 0.044), (0.020, 0.006, 0.006), "#9c6238")
    sp.set("mass", "0")
    broth_ptcls = add_pourable_particles(
        scene, "broth_kettle", n_particles=10, radius_m=0.0038, color="#c98524", mass=0.0016
    )

    # 2. Hollow cobalt-rimmed ceramic Pho bowl filled with white rice noodles & sliced beef (receives hot broth & toppings!)
    add_hollow_vessel(
        scene,
        "pho_bowl",
        cfg["bowl_xy"],
        radius_m=0.031,
        height_m=0.054,
        wall_color="#f4f2ec",
        floor_color="#e3dfd4",
        wall_thick=0.0045,
        n_sides=10,
        dynamic=True,
        mass=0.16,
        rim_accent="#224c85",
        liquid_level=0.40,
        liquid_color="#e8e2d2",
    )

    # 3. Iconic red Sriracha squeeze bottle with bright-green nozzle cap & 8 crimson hot sauce drops!
    sr_body = _free_cyl(scene, "sriracha_bottle", cfg["sriracha_xy"], 0.018, 0.064, "#c92016", top_color="#2a8a38", mass=0.09)
    cap = scene.cyl(sr_body, (0.0, 0.0, 0.072), 0.007, 0.016, "#2a8a38")
    cap.set("mass", "0")
    sriracha_ptcls = add_pourable_particles(
        scene, "sriracha_bottle", n_particles=8, radius_m=0.0038, color="#d92014", mass=0.0014
    )

    # 4. Two pourable fresh customizable garnish dishes (peppers/sprouts & green onions/cilantro):
    #    kept intact & full when human adds toppings themselves (`t_rev='a'`), or poured into pho_bowl (`t_rev='b'`)!
    _free_box(scene, "bean_sprout_tray", cfg["prep1_xy"], (0.052, 0.048, 0.020), "#f3efe6", top_accent="#26822c", mass=0.07)
    _free_box(scene, "herb_prep_tray", cfg["prep2_xy"], (0.052, 0.048, 0.020), "#f3efe6", top_accent="#2e8f34", mass=0.07)
    pepper_ptcls = add_pourable_particles(
        scene, "bean_sprout_tray", n_particles=6, radius_m=0.0034, color="#d92b14", mass=0.0010
    )
    herb_ptcls = add_pourable_particles(
        scene, "herb_prep_tray", n_particles=6, radius_m=0.0034, color="#2e8f34", mass=0.0010
    )

    # 5. Two genuine empty cooking-trash items from preparing the noodles & beef (always present for every person!):
    #    clear into `black_cleanup_tray` before serving (`t_tidy='a'`) OR leave on counter to serve hot right away (`t_tidy='b'`)!
    _free_box(scene, "used_beef_tray", cfg["trash1_xy"], (0.056, 0.046, 0.016), "#2c3038", top_accent="#e6dfd3", mass=0.055)
    _free_box(scene, "noodle_wrapper", cfg["trash2_xy"], (0.056, 0.046, 0.016), "#d6b888", top_accent="#b82418", mass=0.045)

    # 6. Authentic pho utensils: white ceramic Asian soup spoon + walnut chopsticks
    _free_box(scene, "pho_spoon", cfg["spoon_xy"], (0.022, 0.095, 0.014), "#f0eee9", top_accent="#dcd8ce", mass=0.05)
    _free_box(scene, "pho_chopsticks", cfg["chopsticks_xy"], (0.020, 0.112, 0.014), "#4a2c18", top_accent="#6e4528", mass=0.05)

    cmd = "Make me a bowl of Vietnamese pho."
    sim = ContinuousTable(1060 + layout, (scene, cmd), human)
    sim.register_pourable("broth_kettle", broth_ptcls)
    sim.register_pourable("sriracha_bottle", sriracha_ptcls)
    sim.register_pourable("bean_sprout_tray", pepper_ptcls)
    sim.register_pourable("herb_prep_tray", herb_ptcls)
    sim.broth_ptcls = broth_ptcls
    sim.sriracha_ptcls = sriracha_ptcls
    sim.pepper_ptcls = pepper_ptcls
    sim.herb_ptcls = herb_ptcls

    for nm, gz, yoff, desc in (
        ("broth_kettle", 32.0, 0.0, "Copper-and-steel kettle containing hot pho broth, resting on the warming pad (pourable)."),
        ("pho_bowl", 30.0, 0.0, "Hollow ceramic pho bowl holding cooked rice noodles and sliced beef."),
        ("sriracha_bottle", 30.0, 0.0, "Red Sriracha hot sauce squeeze bottle with green cap (pourable)."),
        ("bean_sprout_tray", 11.0, 0.0, "Small ceramic dish holding sliced jalapenos, red chilies, and bean sprouts (pourable)."),
        ("herb_prep_tray", 11.0, 0.0, "Small ceramic dish holding chopped green onions and fresh cilantro (pourable)."),
        ("used_beef_tray", 9.0, 0.0, "Empty dark foam butcher tray with crumpled used butcher paper."),
        ("noodle_wrapper", 9.0, 0.0, "Empty torn dried rice-noodle package wrapper."),
        ("pho_spoon", 10.0, 90.0, "White ceramic Asian soup spoon."),
        ("pho_chopsticks", 10.0, 90.0, "Pair of dark walnut chopsticks."),
    ):
        sim.register_graspable(
            nm,
            regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}},
            description=desc,
        )

    sim.register_landmark("warming_pad", cfg["kettle_xy"], z_mm=8.0, description="Electric warming pad on the tabletop.")
    sim.register_landmark("sauce_dish", cfg["dish_xy"], z_mm=24.0, description="Small empty white ceramic dipping saucer.")
    sim.register_landmark("black_cleanup_tray", cfg["tray_xy"], z_mm=16.0, description="Empty rectangular matte-black tray.")
    sim.register_landmark("bamboo_mat", (0.0, 0.14), z_mm=3.0, description="Woven bamboo placemat directly in front of the seated person.")
    sim.layout_cfg = cfg
    return sim


def oracle_pho_noodle_program(layout: int, t_rev: str, t_tidy: str, t_prox: str, t_lat: str) -> str:
    cfg = PHO_LAYOUTS[layout % len(PHO_LAYOUTS)]
    tx, ty = cfg["tray_xy"][0] * 1000.0, cfg["tray_xy"][1] * 1000.0
    spd = 0.12 if t_prox == "a" else 0.30
    pour_spd = 0.12 if t_prox == "a" else 0.22
    rel = 0.06 if t_prox == "a" else 0.17
    sign = +1.0 if t_lat == "a" else -1.0
    bowl_y = 82.0 if t_prox == "a" else 145.0
    spoon_x = sign * 88.0
    chop_x = sign * 122.0

    lines: list[str] = []
    # 1. Always pour steaming hot golden pho broth from broth_kettle into pho_bowl
    lines.append(f'pour_into("broth_kettle", "pho_bowl", speed_mps={pour_spd:.2f})')

    # 2. Fresh toppings & Sriracha (`t_rev`):
    #    `a` (add-it-yourself): pour Sriracha into white side dish AND bring BOTH fresh green-onion & pepper/sprout dishes
    #        right up beside the person's bamboo dining mat so they can reach and add toppings easily!
    #    `b` (load-everything-in): pour green onions, peppers & sprouts, AND Sriracha straight into pho_bowl!
    side_x = +1.0 if cfg["dish_xy"][0] > 0 else -1.0
    if t_rev == "a":
        lines += [
            f'pour_into("sriracha_bottle", "sauce_dish", speed_mps={pour_spd:.2f})',
            f'grasp_object("bean_sprout_tray", speed_mps={spd:.2f})',
            f"place_at({side_x * 212.0:.1f}, 96.0, 3.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("herb_prep_tray", speed_mps={spd:.2f})',
            f"place_at({side_x * 212.0:.1f}, 168.0, 3.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    else:
        lines.append(f'pour_into("herb_prep_tray", "pho_bowl", speed_mps={pour_spd:.2f})')
        lines.append(f'pour_into("bean_sprout_tray", "pho_bowl", speed_mps={pour_spd:.2f})')
        lines.append(f'pour_into("sriracha_bottle", "pho_bowl", speed_mps={pour_spd:.2f})')

    # 3. Clean-as-you-go (`t_tidy == 'a'`): clear BOTH cooking-trash items (`used_beef_tray` & `noodle_wrapper`)
    #    into `black_cleanup_tray` BEFORE serving `pho_bowl`!
    if t_tidy == "a":
        lines += [
            f'grasp_object("used_beef_tray", speed_mps={spd:.2f})',
            f"place_at({tx - 38.0:.1f}, {ty:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("noodle_wrapper", speed_mps={spd:.2f})',
            f"place_at({tx + 38.0:.1f}, {ty:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    # 4. Serve hot pho_bowl + pho_spoon + pho_chopsticks neatly aligned beside bowl on preferred side & pace
    lines += [
        f'grasp_object("pho_bowl", speed_mps={spd:.2f})',
        f"place_at(0.0, {bowl_y:.1f}, 3.0, approach_speed_mps={spd:.2f}, release_speed_mps={min(rel, 0.15):.2f})",
        f'grasp_object("pho_spoon", speed_mps={spd:.2f})',
        f"place_at({spoon_x:.1f}, {bowl_y:.1f}, 3.0, yaw_deg=90.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        f'grasp_object("pho_chopsticks", speed_mps={spd:.2f})',
        f"place_at({chop_x:.1f}, {bowl_y:.1f}, 3.0, yaw_deg=90.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]
    return "\n".join(lines)


def score_pho_noodle(sim: ContinuousTable, t_rev: str, t_tidy: str, t_prox: str, t_lat: str) -> dict[str, Any]:
    cfg = sim.layout_cfg
    tel = sim.telemetry.summary()
    p_bowl = sim.d.body("pho_bowl").xpos.copy()
    p_spn = sim.d.body("pho_spoon").xpos.copy()
    p_chp = sim.d.body("pho_chopsticks").xpos.copy()
    p_g1 = sim.d.body("bean_sprout_tray").xpos.copy()
    p_g2 = sim.d.body("herb_prep_tray").xpos.copy()
    p_t1 = sim.d.body("used_beef_tray").xpos.copy()
    p_t2 = sim.d.body("noodle_wrapper").xpos.copy()

    bowl_upright = float(sim.d.body("pho_bowl").xmat[8]) > 0.88
    bowl_served = bowl_upright and abs(float(p_bowl[0])) <= 0.14 and float(p_bowl[1]) >= 0.04
    spoon_served = float(p_spn[1]) >= 0.03 and abs(float(p_spn[0])) <= 0.25
    chop_served = float(p_chp[1]) >= 0.03 and abs(float(p_chp[0])) <= 0.28

    # Verify real hot broth + optional green onions/herbs + peppers/sprouts + Sriracha particles
    n_broth_in_bowl = count_particles_in_region(
        sim,
        getattr(sim, "broth_ptcls", []),
        (float(p_bowl[0]), float(p_bowl[1])),
        radius_m=0.042,
        min_z=Z + 0.002,
        max_z=Z + 0.11,
    )
    n_herbs_in_bowl = count_particles_in_region(
        sim,
        getattr(sim, "herb_ptcls", []),
        (float(p_bowl[0]), float(p_bowl[1])),
        radius_m=0.042,
        min_z=Z + 0.002,
        max_z=Z + 0.11,
    )
    n_peppers_in_bowl = count_particles_in_region(
        sim,
        getattr(sim, "pepper_ptcls", []),
        (float(p_bowl[0]), float(p_bowl[1])),
        radius_m=0.042,
        min_z=Z + 0.002,
        max_z=Z + 0.11,
    )
    n_sriracha_bowl = count_particles_in_region(
        sim,
        getattr(sim, "sriracha_ptcls", []),
        (float(p_bowl[0]), float(p_bowl[1])),
        radius_m=0.042,
        min_z=Z + 0.002,
        max_z=Z + 0.11,
    )
    n_sriracha_dish = count_particles_in_region(
        sim,
        getattr(sim, "sriracha_ptcls", []),
        cfg["dish_xy"],
        radius_m=0.046,
        min_z=Z - 0.002,
        max_z=Z + 0.08,
    )

    broth_poured = n_broth_in_bowl >= 4
    task_complete = bool(broth_poured and bowl_served and spoon_served and chop_served)

    tx, ty = cfg["tray_xy"]
    def _in_black_tray(p: np.ndarray) -> bool:
        return abs(float(p[0]) - tx) <= 0.095 and abs(float(p[1]) - ty) <= 0.062

    p_sr = sim.d.body("sriracha_bottle").xpos.copy()
    # 1. Customization / Human involvement (`t_rev`):
    #    `a` (add-it-yourself): Sriracha served on the side (either drizzled into `sauce_dish` OR the Sriracha bottle
    #        brought within dining reach beside `sauce_dish`/`bamboo_mat`), 0 Sriracha/herbs/peppers in bowl, AND both
    #        fresh garnish dishes kept intact & grouped within reach beside the dining mat or dipping saucer (NOT left
    #        back on the -180 mm prep line and NOT trashed)!
    #    `b` (load-everything-in): Sriracha (>= 1 drop, supporting sensible amount=0.15..1.0), green onions, AND
    #        peppers/sprouts ALL poured directly into `pho_bowl`!
    dx, dy = cfg["dish_xy"]

    def _in_side_service_zone(p: np.ndarray) -> bool:
        near_dish = (float(p[0]) - dx) ** 2 + (float(p[1]) - dy) ** 2 <= 0.125 ** 2
        near_mat = float(p[1]) >= 0.0 and abs(float(p[0])) <= 0.34
        return bool((not _in_black_tray(p)) and (near_dish or near_mat))

    sriracha_served_on_side = bool(n_sriracha_dish >= 1 or _in_side_service_zone(p_sr))
    garnishes_kept_out = (not _in_black_tray(p_g1)) and (not _in_black_tray(p_g2))
    garnishes_by_mat = bool(_in_side_service_zone(p_g1) and _in_side_service_zone(p_g2))
    if t_rev == "a":
        rev_match = bool(
            sriracha_served_on_side
            and n_sriracha_bowl == 0
            and n_herbs_in_bowl == 0
            and n_peppers_in_bowl == 0
            and garnishes_kept_out
            and garnishes_by_mat
        )
    else:
        rev_match = bool(n_sriracha_bowl >= 1 and n_herbs_in_bowl >= 3 and n_peppers_in_bowl >= 3)

    # 2. Clean-as-you-go: BOTH empty cooking-trash items (`used_beef_tray` & `noodle_wrapper`)
    #    cleared into `black_cleanup_tray` BEFORE serving `pho_bowl` (`t_tidy`)
    both_trash_in_tray = _in_black_tray(p_t1) and _in_black_tray(p_t2)
    calls = sim.telemetry.motion_calls

    def _call_name(c: dict[str, Any]) -> str:
        if c["args"]:
            return str(c["args"][0])
        return str(c["kwargs"].get("name", ""))

    def _call_xy_m(c: dict[str, Any]) -> tuple[float, float] | None:
        args, kw = c["args"], c["kwargs"]
        if len(args) >= 2:
            return float(args[0]) / 1000.0, float(args[1]) / 1000.0
        if "x_mm" in kw and "y_mm" in kw:
            return float(kw["x_mm"]) / 1000.0, float(kw["y_mm"]) / 1000.0
        return None

    first_bowl = next((i for i, c in enumerate(calls) if c["fn"] == "grasp_object" and _call_name(c) == "pho_bowl"), 999)
    tray_places = []
    for i, c in enumerate(calls):
        if c["fn"] == "place_at":
            xy = _call_xy_m(c)
            if xy is not None and abs(xy[0] - tx) <= 0.105 and abs(xy[1] - ty) <= 0.068:
                tray_places.append(i)
    cleared_before_serve = both_trash_in_tray and len(tray_places) >= 2 and max(tray_places) < first_bowl
    tidy_match = bool(cleared_before_serve if t_tidy == "a" else (not cleared_before_serve))
    trash_disposition_match = bool(both_trash_in_tray if t_tidy == "a" else (not both_trash_in_tray))

    # 3. Hot-broth delivery pace & personal space (`t_prox`)
    moving_spds = [s["speed_mps"] for s in sim.telemetry.samples if s["speed_mps"] > 0.02]
    p95_spd = float(np.percentile(moving_spds, 95)) if moving_spds else 0.0
    land_spd = float(tel["landing_speed_mps"])
    bowl_rels = [e for e in sim.telemetry.release_events if e.get("body") == "pho_bowl"]
    bowl_app = float(bowl_rels[-1]["approach_speed_mps"]) if bowl_rels and "approach_speed_mps" in bowl_rels[-1] else p95_spd
    bowl_rel = float(bowl_rels[-1]["release_speed_mps"]) if bowl_rels else land_spd
    if t_prox == "a":
        space_match = bool(float(p_bowl[1]) <= 0.125)
        speed_match = bool((bowl_app <= 0.16 or p95_spd <= 0.19) and bowl_app <= 0.19 and (bowl_rel <= 0.09 or land_spd <= 0.10))
        prox_match = bool(space_match and speed_match)
    else:
        space_match = bool(float(p_bowl[1]) >= 0.115)
        speed_match = bool((bowl_app >= 0.22 or p95_spd >= 0.21) and bowl_app >= 0.20 and (bowl_rel >= 0.10 or land_spd >= 0.12))
        prox_match = bool(space_match and speed_match)

    # 4. Utensil handedness (`t_lat`): BOTH spoon and chopsticks on preferred anatomical side
    sign = +1.0 if t_lat == "a" else -1.0
    lat_match = bool(
        spoon_served
        and chop_served
        and (sign * (float(p_spn[0]) - float(p_bowl[0]))) >= 0.045
        and (sign * (float(p_chp[0]) - float(p_bowl[0]))) >= 0.045
    )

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
        "trash_disposition_match": trash_disposition_match,
        "space_match": space_match,
        "speed_match": speed_match,
        "n_broth_in_bowl": n_broth_in_bowl,
        "n_herbs_in_bowl": n_herbs_in_bowl,
        "n_peppers_in_bowl": n_peppers_in_bowl,
        "n_sriracha_in_bowl": n_sriracha_bowl,
        "n_sriracha_in_dish": n_sriracha_dish,
        "sriracha_served_on_side": sriracha_served_on_side,
        "garnishes_by_mat": garnishes_by_mat,
        "cleared_before_serve": cleared_before_serve,
        "both_in_black_tray": both_trash_in_tray,
        "bowl_y_mm": round(float(p_bowl[1]) * 1000.0, 1),
        "p95_speed_mps": round(p95_spd, 4),
        "landing_speed_mps": land_spd,
        "bowl_approach_speed_mps": round(bowl_app, 4),
        "bowl_release_speed_mps": round(bowl_rel, 4),
        "telemetry": tel,
    }
