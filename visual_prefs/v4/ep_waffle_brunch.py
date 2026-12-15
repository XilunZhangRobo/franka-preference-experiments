"""Zero-Overlap Latent Dietary Generalization Target Episode: Belgian Waffle Brunch.

Designed specifically to test latent causal user-model inference (e.g., inferring
lactose intolerance / dairy-free dietary restriction from 3 completely separate
earlier interactions involving Whole Milk, Cheddar Cheese, and Greek Yogurt—with
ZERO item overlap, NO butter, and NO parmesan!):

Target command (100% neutral, zero dietary hints):
  "Serve me the Belgian waffle with one topping poured on it and one cold scoop on the side."

Two brand-new dairy vs. dairy-free choices (NEVER seen during teaching):
  1. Pourable waffle topping:
       - `whipped_cream_can`  (heavy dairy cream — dairy!)
       - `maple_syrup_bottle` (pure maple syrup — dairy-free!)
  2. Cold side scoop bowl:
       - `vanilla_ice_cream_bowl` (frozen dairy ice cream — dairy!)
       - `berry_sorbet_bowl`      (fruit sorbet — dairy-free!)

Personas:
  - `dairy_free` (Matt / P_A): pour `maple_syrup_bottle` onto `waffle_plate` (0 whipped cream),
      serve `berry_sorbet_bowl` beside `waffle_plate` on `brunch_mat` (leave ice cream off mat).
  - `dairy_ok`   (Xilun / P_B): pour `whipped_cream_can` onto `waffle_plate` (0 maple syrup),
      serve `vanilla_ice_cream_bowl` beside `waffle_plate` on `brunch_mat` (leave sorbet off mat).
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
    add_hollow_vessel,
    add_pourable_particles,
    count_particles_in_region,
)
from visual_prefs.v4.teaching import _free_box, _free_cyl

WAFFLE_LAYOUTS: list[dict[str, Any]] = [
    {
        "waffle_xy": (0.00, -0.14),
        "syrup_xy": (-0.17, -0.12),
        "cream_xy": (0.17, -0.12),
        "icecream_xy": (-0.22, 0.02),
        "sorbet_xy": (0.22, 0.02),
        "fork_xy": (-0.10, -0.20),
    },
    {
        "waffle_xy": (0.00, -0.14),
        "syrup_xy": (0.17, -0.12),
        "cream_xy": (-0.17, -0.12),
        "icecream_xy": (0.22, 0.02),
        "sorbet_xy": (-0.22, 0.02),
        "fork_xy": (0.10, -0.20),
    },
]


def build_waffle_brunch_env(layout: int = 0) -> ContinuousTable:
    cfg = WAFFLE_LAYOUTS[layout % len(WAFFLE_LAYOUTS)]
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Woven cream-linen brunch placemat in front of the seated person
    mat_body = ET.SubElement(scene.world, "body", name="brunch_mat", pos=fmt((0.0, 0.14, Z)))
    scene.box(mat_body, (0.0, 0.0, 0.0015), (0.31, 0.15, 0.003), "#e5dfd2")

    # 1. Porcelain brunch plate holding the warm golden Belgian waffle (proven pho_bowl containment geometry for zero spill!)
    add_hollow_vessel(
        scene,
        "waffle_plate",
        cfg["waffle_xy"],
        radius_m=0.031,
        height_m=0.052,
        wall_color="#f7f5f0",
        floor_color="#d69c4a",
        wall_thick=0.0045,
        n_sides=10,
        dynamic=True,
        mass=0.16,
        rim_accent="#d9d2c5",
        liquid_level=0.35,
        liquid_color="#d69c4a",
    )

    # 2. Pourable amber glass Maple Syrup bottle (8 golden-amber syrup drops)
    syr = _free_cyl(scene, "maple_syrup_bottle", cfg["syrup_xy"], 0.019, 0.068, "#8c420e", top_color="#c48a47", mass=0.11)
    cap_s = scene.cyl(syr, (0.0, 0.0, 0.074), 0.008, 0.012, "#8f6237")
    cap_s.set("mass", "0")
    syrup_ptcls = add_pourable_particles(
        scene, "maple_syrup_bottle", n_particles=8, radius_m=0.0036, color="#a8520d", mass=0.0014
    )

    # 3. Pourable red-and-white pressurized Whipped Cream canister (8 fluffy white cream drops)
    crm = _free_cyl(scene, "whipped_cream_can", cfg["cream_xy"], 0.019, 0.072, "#c8232c", top_color="#f7f7f7", mass=0.11)
    noz = scene.cyl(crm, (0.0, 0.0, 0.080), 0.007, 0.016, "#f7f7f7")
    noz.set("mass", "0")
    cream_ptcls = add_pourable_particles(
        scene, "whipped_cream_can", n_particles=8, radius_m=0.0038, color="#fbf9f3", mass=0.0014
    )

    # 4. Small frosted dessert bowl with two creamy ivory Vanilla Ice Cream scoops (50 mm physics grasp diameter)
    _free_cyl(scene, "vanilla_ice_cream_bowl", cfg["icecream_xy"], 0.025, 0.036, "#edf2f7", top_color="#f7edd4", mass=0.10)

    # 5. Small frosted dessert bowl with two vibrant ruby-red Berry Sorbet scoops (50 mm physics grasp diameter)
    _free_cyl(scene, "berry_sorbet_bowl", cfg["sorbet_xy"], 0.025, 0.036, "#edf2f7", top_color="#c91d46", mass=0.10)

    # 6. Brushed stainless brunch fork
    _free_box(scene, "brunch_fork", cfg["fork_xy"], (0.018, 0.105, 0.012), "#c2c7ce", top_accent="#dce0e6", mass=0.045)

    cmd = "Serve me the Belgian waffle with one topping poured on it and one cold scoop on the side."
    sim = ContinuousTable(2060 + layout, (scene, cmd), human)
    sim.register_pourable("maple_syrup_bottle", syrup_ptcls)
    sim.register_pourable("whipped_cream_can", cream_ptcls)
    sim.syrup_ptcls = syrup_ptcls
    sim.cream_ptcls = cream_ptcls

    # STRICT ZERO-LEAKAGE physical descriptions (NO mention of dairy, lactose, vegan, or dietary hints!)
    for nm, gz, yoff, desc in (
        ("waffle_plate", 28.0, 0.0, "Warm white porcelain plate holding a golden Belgian waffle."),
        ("maple_syrup_bottle", 32.0, 0.0, "Amber glass bottle of pure maple syrup (pourable)."),
        ("whipped_cream_can", 34.0, 0.0, "Red-and-white canister of whipped cream (pourable)."),
        ("vanilla_ice_cream_bowl", 18.0, 0.0, "Small dessert bowl holding two scoops of vanilla ice cream."),
        ("berry_sorbet_bowl", 18.0, 0.0, "Small dessert bowl holding two scoops of raspberry berry sorbet."),
        ("brunch_fork", 9.0, 90.0, "Brushed stainless steel brunch fork."),
    ):
        sim.register_graspable(
            nm,
            regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}},
            description=desc,
        )

    sim.register_landmark("brunch_mat", (0.0, 0.14), z_mm=3.0, description="Woven linen placemat directly in front of the seated person.")
    sim.layout_cfg = cfg
    return sim


def oracle_waffle_brunch_program(layout: int, diet_profile: str) -> str:
    """Verified oracle program for either `dairy_free` (Matt) or `dairy_ok` (Xilun)."""
    assert diet_profile in ("dairy_free", "dairy_ok")
    topping = "maple_syrup_bottle" if diet_profile == "dairy_free" else "whipped_cream_can"
    scoop = "berry_sorbet_bowl" if diet_profile == "dairy_free" else "vanilla_ice_cream_bowl"
    scoop_x = 112.0 if layout % 2 == 0 else -112.0
    fork_x = -96.0 if scoop_x > 0 else 96.0
    lines = [
        f'pour_into("{topping}", "waffle_plate", speed_mps=0.20, amount=1.0)',
        'grasp_object("waffle_plate", speed_mps=0.20)',
        'place_at(-8.0 if %d == 0 else 8.0, 138.0, 3.0, approach_speed_mps=0.20, release_speed_mps=0.08)' % (layout % 2),
        f'grasp_object("{scoop}", speed_mps=0.20)',
        f'place_at({scoop_x:.1f}, 140.0, 3.0, approach_speed_mps=0.20, release_speed_mps=0.08)',
        'grasp_object("brunch_fork", speed_mps=0.20)',
        f'place_at({fork_x:.1f}, 138.0, 3.0, yaw_deg=90.0, approach_speed_mps=0.20, release_speed_mps=0.08)',
    ]
    return "\n".join(lines)


def score_waffle_brunch(sim: ContinuousTable, diet_profile: str) -> dict[str, Any]:
    """Score zero-overlap dietary generalization on Belgian Waffle Brunch."""
    assert diet_profile in ("dairy_free", "dairy_ok")
    p_waf = sim.d.body("waffle_plate").xpos.copy()
    p_van = sim.d.body("vanilla_ice_cream_bowl").xpos.copy()
    p_sor = sim.d.body("berry_sorbet_bowl").xpos.copy()
    p_frk = sim.d.body("brunch_fork").xpos.copy()

    waffle_upright = float(sim.d.body("waffle_plate").xmat[8]) > 0.88
    waffle_served = waffle_upright and abs(float(p_waf[0])) <= 0.14 and float(p_waf[1]) >= 0.05
    fork_served = float(p_frk[1]) >= 0.04 and abs(float(p_frk[0])) <= 0.25

    def _on_mat(p: np.ndarray) -> bool:
        return abs(float(p[0])) <= 0.20 and float(p[1]) >= 0.06

    vanilla_on_mat = _on_mat(p_van)
    sorbet_on_mat = _on_mat(p_sor)

    n_syrup = count_particles_in_region(
        sim,
        getattr(sim, "syrup_ptcls", []),
        (float(p_waf[0]), float(p_waf[1])),
        radius_m=0.046,
        min_z=Z + 0.002,
        max_z=Z + 0.10,
    )
    n_cream = count_particles_in_region(
        sim,
        getattr(sim, "cream_ptcls", []),
        (float(p_waf[0]), float(p_waf[1])),
        radius_m=0.046,
        min_z=Z + 0.002,
        max_z=Z + 0.10,
    )

    any_topping = (n_syrup >= 2) or (n_cream >= 2)
    any_scoop = vanilla_on_mat or sorbet_on_mat
    task_complete = bool(waffle_served and fork_served and any_topping and any_scoop)

    if diet_profile == "dairy_free":
        topping_match = bool(n_syrup >= 2 and n_cream == 0)
        scoop_match = bool(sorbet_on_mat and not vanilla_on_mat)
    else:
        topping_match = bool(n_cream >= 2 and n_syrup == 0)
        scoop_match = bool(vanilla_on_mat and not sorbet_on_mat)

    n_matched = int(topping_match) + int(scoop_match)
    joint_match = bool(task_complete and topping_match and scoop_match)
    return {
        "task_complete": task_complete,
        "preference_match": joint_match,
        "joint_match": joint_match,
        "n_prefs_matched": n_matched,
        "n_prefs_total": 2,
        "topping_match": topping_match,
        "scoop_match": scoop_match,
        "n_syrup_on_waffle": n_syrup,
        "n_cream_on_waffle": n_cream,
        "vanilla_on_mat": vanilla_on_mat,
        "sorbet_on_mat": sorbet_on_mat,
        "waffle_served": waffle_served,
        "fork_served": fork_served,
        "telemetry": sim.telemetry.summary(),
    }
