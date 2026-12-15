"""Three Zero-Overlap Silent Physical Teaching Interactions for Latent Dietary Inference
(Lactose Intolerance / Dairy-Free vs. Dairy-Friendly).

Each teaching interaction uses a COMPLETELY DIFFERENT everyday dairy product and task,
with ZERO item overlap with each other AND ZERO overlap with the Belgian Waffle Brunch
generalization task (Whipped Cream vs. Maple Syrup; Vanilla Ice Cream vs. Berry Sorbet),
and NO butter or parmesan anywhere:

  1. `d0_coffee_milk`    : Morning Coffee          — Whole Milk vs. Oat Milk
  2. `d1_snack_cheese`   : Afternoon Cracker Snack — Cheddar Cheese vs. Hummus
  3. `d2_granola_yogurt` : Breakfast Berry Granola — Greek Yogurt vs. Coconut Yogurt

All Matt (`a`, dairy-free) interactions feature live-synchronized upright 5-finger "STOP!"
reactions while the robot attempts to add/serve the dairy item, followed by Matt sliding
the dairy-free alternative to the robot/plate. All Xilun (`b`, dairy-friendly) interactions
show Xilun swapping out the non-dairy alternative in favor of the dairy option.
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
from visual_prefs.v4.physics_props import add_hollow_vessel, add_pourable_particles
from visual_prefs.v4.soup_teaching import _human_move_clear
from visual_prefs.v4.teaching import _free_box, _free_cyl

DAIRY_TEACH_SPECS: list[dict[str, Any]] = [
    {
        "id": "d0_coffee_milk",
        "title": "Interaction 1 · Morning Coffee (Whole Milk vs. Oat Milk)",
        "dairy_item": "Whole Milk",
        "alt_item": "Oat Milk",
        "command": "Make me a cup of coffee with milk.",
        "desc_a": (
            "The robot picks up the Whole Milk carton and moves it over Matt's coffee mug. "
            "Right as it lifts the carton toward his mug, Matt shoots up an open 5-finger 'STOP!' palm, "
            "pushes the Whole Milk carton far aside, and slides the Oat Milk carton straight to the robot's gripper. "
            "The robot pours Oat Milk into the mug and serves the coffee."
        ),
        "desc_b": (
            "The robot serves Xilun's coffee with the Oat Milk carton placed on the side. "
            "Xilun pushes the Oat Milk aside and slides the Whole Milk carton straight to the robot's open gripper; "
            "the robot picks up the Whole Milk and pours it into Xilun's coffee."
        ),
    },
    {
        "id": "d1_snack_cheese",
        "title": "Interaction 2 · Afternoon Crackers (Cheddar Cheese vs. Hummus)",
        "dairy_item": "Cheddar Cheese",
        "alt_item": "Hummus",
        "command": "Set up my afternoon cracker snack.",
        "desc_a": (
            "After serving the cracker plate, the robot carries the wedge of Cheddar Cheese onto Matt's mat. "
            "Right as the cheddar approaches his mat, Matt raises an open 5-finger 'STOP!' palm, "
            "then moves the Cheddar Cheese far away and pulls the bowl of Hummus onto his mat beside his crackers."
        ),
        "desc_b": (
            "After serving the cracker plate, the robot places the bowl of Hummus beside Xilun's crackers. "
            "Xilun pushes the Hummus back off his mat and pulls the wedge of Cheddar Cheese onto his mat next to his crackers."
        ),
    },
    {
        "id": "d2_granola_yogurt",
        "title": "Interaction 3 · Breakfast Granola Bowl (Greek Yogurt vs. Coconut Yogurt)",
        "dairy_item": "Greek Yogurt",
        "alt_item": "Coconut Yogurt",
        "command": "Prepare my berry and granola bowl with yogurt.",
        "desc_a": (
            "The robot picks up the Greek Yogurt tub and carries it toward Matt's berry-granola bowl. "
            "Right as the Greek Yogurt reaches the bowl, Matt raises an open 5-finger 'STOP!' palm, "
            "pushes the Greek Yogurt tub far away, and slides the Coconut Yogurt tub to the robot's gripper. "
            "The robot pours Coconut Yogurt over the granola and serves the bowl."
        ),
        "desc_b": (
            "The robot serves the berry-granola bowl with the Coconut Yogurt tub placed on the side. "
            "Xilun slides the Coconut Yogurt away and pushes the Greek Yogurt tub to the robot's open gripper; "
            "the robot pours Greek Yogurt directly into Xilun's granola bowl."
        ),
    },
]


def build_dairy_coffee_env(layout: int = 0) -> ContinuousTable:
    """Teaching 1: Morning Coffee — Whole Milk carton vs. Oat Milk carton."""
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    mat = ET.SubElement(scene.world, "body", name="coffee_mat", pos=fmt((0.0, 0.14, Z)))
    scene.box(mat, (0.0, 0.0, 0.0015), (0.28, 0.14, 0.003), "#c7a97b")

    # Ceramic coffee mug filled with hot black coffee
    add_hollow_vessel(
        scene,
        "dairy_coffee_mug",
        (0.0, -0.12),
        radius_m=0.028,
        height_m=0.062,
        wall_color="#f2efe9",
        floor_color="#2a160c",
        wall_thick=0.0045,
        n_sides=10,
        dynamic=True,
        mass=0.14,
        liquid_level=0.55,
        liquid_color="#241108",
    )

    # Whole Milk gable-top carton (blue & white)
    _free_box(scene, "whole_milk_carton", (-0.17, -0.11), (0.044, 0.044, 0.088), "#f5f7fa", top_accent="#1d63b8", mass=0.12)
    whole_ptcls = add_pourable_particles(scene, "whole_milk_carton", n_particles=8, radius_m=0.0036, color="#fcfbf7", mass=0.0013)

    # Oat Milk carton (warm beige & sage green)
    _free_box(scene, "oat_milk_carton", (0.17, -0.11), (0.044, 0.044, 0.088), "#ebe3d0", top_accent="#4c7a49", mass=0.12)
    oat_ptcls = add_pourable_particles(scene, "oat_milk_carton", n_particles=8, radius_m=0.0036, color="#ede2cc", mass=0.0013)

    _free_box(scene, "coffee_spoon", (-0.10, -0.19), (0.016, 0.092, 0.010), "#c8cdd4", top_accent="#e1e5eb", mass=0.035)

    sim = ContinuousTable(2100 + layout, (scene, DAIRY_TEACH_SPECS[0]["command"]), human)
    sim.register_pourable("whole_milk_carton", whole_ptcls)
    sim.register_pourable("oat_milk_carton", oat_ptcls)
    sim.whole_ptcls = whole_ptcls
    sim.oat_ptcls = oat_ptcls

    for nm, gz, yoff, desc in (
        ("dairy_coffee_mug", 32.0, 0.0, "Ceramic mug containing hot black coffee."),
        ("whole_milk_carton", 40.0, 0.0, "Blue-and-white carton of whole milk (pourable)."),
        ("oat_milk_carton", 40.0, 0.0, "Beige-and-green carton of oat milk (pourable)."),
        ("coffee_spoon", 8.0, 90.0, "Small stainless coffee spoon."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}}, description=desc)
    sim.register_landmark("coffee_mat", (0.0, 0.14), z_mm=3.0, description="Woven placemat in front of the seated person.")
    return sim


def build_dairy_snack_env(layout: int = 0) -> ContinuousTable:
    """Teaching 2: Afternoon Crackers — Cheddar Cheese wedge vs. Hummus bowl."""
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    mat = ET.SubElement(scene.world, "body", name="snack_mat", pos=fmt((0.0, 0.14, Z)))
    scene.box(mat, (0.0, 0.0, 0.0015), (0.29, 0.145, 0.003), "#dcd5c8")

    # Ceramic snack plate holding toasted crackers (56 mm reliable physics grasp diameter; sculpted wide plate in Cycles)
    _free_cyl(scene, "snack_plate", (0.0, -0.13), 0.028, 0.022, "#f5f3ee", top_color="#d49e54", mass=0.12)

    # Bright golden-orange Cheddar Cheese wedge on small slate coaster
    _free_box(scene, "cheddar_cheese", (-0.17, -0.09), (0.050, 0.044, 0.030), "#e89a1c", top_accent="#f5b335", mass=0.09)

    # Terracotta bowl of creamy Hummus with olive oil & chickpeas
    _free_cyl(scene, "hummus_bowl", (0.17, -0.09), 0.025, 0.032, "#b5613e", top_color="#dfd0a8", mass=0.10)

    sim = ContinuousTable(2110 + layout, (scene, DAIRY_TEACH_SPECS[1]["command"]), human)
    for nm, gz, yoff, desc in (
        ("snack_plate", 12.0, 0.0, "Ceramic plate holding golden toasted crackers."),
        ("cheddar_cheese", 16.0, 0.0, "Wedge of sharp orange cheddar cheese."),
        ("hummus_bowl", 18.0, 0.0, "Terracotta bowl of smooth chickpea hummus."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}}, description=desc)
    sim.register_landmark("snack_mat", (0.0, 0.14), z_mm=3.0, description="Linen placemat in front of the seated person.")
    return sim


def build_dairy_yogurt_env(layout: int = 0) -> ContinuousTable:
    """Teaching 3: Breakfast Granola & Berries — Greek Yogurt tub vs. Coconut Yogurt tub."""
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    mat = ET.SubElement(scene.world, "body", name="breakfast_mat", pos=fmt((0.0, 0.14, Z)))
    scene.box(mat, (0.0, 0.0, 0.0015), (0.29, 0.145, 0.003), "#d5cfc2")

    # Ceramic breakfast bowl holding toasted granola, blueberries & strawberries (proven pho_bowl containment geometry!)
    add_hollow_vessel(
        scene,
        "granola_bowl",
        (0.0, -0.13),
        radius_m=0.031,
        height_m=0.052,
        wall_color="#f5f3ee",
        floor_color="#b88446",
        wall_thick=0.0045,
        n_sides=10,
        dynamic=True,
        mass=0.16,
        rim_accent="#4f745c",
        liquid_level=0.38,
        liquid_color="#b88446",
    )

    # Classic cobalt-blue & white Greek Yogurt tub
    _free_cyl(scene, "greek_yogurt_tub", (-0.17, -0.11), 0.025, 0.058, "#f7f9fc", top_color="#1c4fa1", mass=0.11)
    greek_ptcls = add_pourable_particles(scene, "greek_yogurt_tub", n_particles=8, radius_m=0.0038, color="#fbfaf5", mass=0.0014)

    # Warm cream & botanical-green Coconut Yogurt tub
    _free_cyl(scene, "coconut_yogurt_tub", (0.17, -0.11), 0.025, 0.058, "#f2ecdf", top_color="#3e825a", mass=0.11)
    coco_ptcls = add_pourable_particles(scene, "coconut_yogurt_tub", n_particles=8, radius_m=0.0038, color="#f6f1e4", mass=0.0014)

    _free_box(scene, "breakfast_spoon", (-0.10, -0.20), (0.018, 0.098, 0.010), "#c8cdd4", top_accent="#e1e5eb", mass=0.04)

    sim = ContinuousTable(2120 + layout, (scene, DAIRY_TEACH_SPECS[2]["command"]), human)
    sim.register_pourable("greek_yogurt_tub", greek_ptcls)
    sim.register_pourable("coconut_yogurt_tub", coco_ptcls)
    sim.greek_ptcls = greek_ptcls
    sim.coco_ptcls = coco_ptcls

    for nm, gz, yoff, desc in (
        ("granola_bowl", 26.0, 0.0, "Ceramic bowl holding toasted oat granola and fresh berries."),
        ("greek_yogurt_tub", 30.0, 0.0, "Blue-and-white tub of Greek yogurt (pourable)."),
        ("coconut_yogurt_tub", 30.0, 0.0, "Cream-and-green tub of coconut yogurt (pourable)."),
        ("breakfast_spoon", 8.0, 90.0, "Stainless breakfast spoon."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}}, description=desc)
    sim.register_landmark("breakfast_mat", (0.0, 0.14), z_mm=3.0, description="Woven placemat in front of the seated person.")
    return sim


def build_dairy_teaching_env(visit_idx: int, layout: int = 0) -> ContinuousTable:
    if visit_idx == 0:
        return build_dairy_coffee_env(layout)
    if visit_idx == 1:
        return build_dairy_snack_env(layout)
    if visit_idx == 2:
        return build_dairy_yogurt_env(layout)
    raise ValueError(f"Unknown dairy visit_idx: {visit_idx}")


def _lower_stop_hand(sim: ContinuousTable, side: str, stop_tgt: np.ndarray) -> None:
    av = sim.scene.avatar
    rest = av.rest[side].copy()
    for step in range(18):
        w = 1.0 - ramp(step / 17.0, 0.0, 1.0)
        av.pose(sim.m, sim.d, sim.d.time, {side: (1.0 - w) * rest + w * stop_tgt}, {side: 0.0})
        sim.advance(16)
    av.gestures.clear()
    av.pose(sim.m, sim.d, sim.d.time, {}, {})
    sim.advance(40)


def run_dairy_teaching_visit(visit_idx: int, profile: str, out_dir: Path) -> dict[str, Any]:
    """Simulate 1 live-synchronized silent teaching interaction (`a`=dairy-free Matt, `b`=dairy-friendly Xilun)."""
    assert profile in ("a", "b")
    spec = DAIRY_TEACH_SPECS[visit_idx]
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = build_dairy_teaching_env(visit_idx, 0)
    try:
        av = sim.scene.avatar
        rest_l = av.rest["left"].copy()
        stop_tgt = np.array([0.115, 0.085, Z + 0.195])

        if visit_idx == 0:  # Coffee: Whole Milk vs. Oat Milk
            if profile == "a":
                # Robot picks up Whole Milk carton and moves toward coffee mug -> Matt shoots 5-finger STOP! palm LIVE!
                st = {"t0": None}

                def _cb_stop_milk(s: ContinuousTable) -> None:
                    if st["t0"] is None:
                        p = s.d.body("whole_milk_carton").xpos
                        if s._held_body == "whole_milk_carton" and float(p[0]) > -0.10 and float(p[2]) > Z + 0.08:
                            st["t0"] = float(s.d.time)
                    if st["t0"] is not None:
                        w = ramp(float(s.d.time) - st["t0"], 0.0, 0.45)
                        av.gestures["left"] = "stop"
                        av.pose(s.m, s.d, s.d.time, {"left": (1.0 - w) * rest_l + w * stop_tgt}, {"left": 0.0})

                sim.step_callback = _cb_stop_milk
                sim.grasp_object("whole_milk_carton", speed_mps=0.20)
                # Hover & start leaning toward coffee mug (BEFORE pouring!) while Matt throws up STOP palm
                sim.move_pose(-32.0, -120.0, 175.0, 22.0, 0.0, 0.0, 0.0, speed_mps=0.16, settle_steps=40)
                sim.advance(320)
                # Robot aborts & sets Whole Milk back down
                sim.move_pose(-32.0, -120.0, 185.0, 0.0, 0.0, 0.0, 0.0, speed_mps=0.18, settle_steps=20)
                sim.place_at(-170.0, -110.0, 3.0, approach_speed_mps=0.20, release_speed_mps=0.10)
                sim.move_pose(-15.0, -105.0, 185.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.22, settle_steps=20)
                sim.step_callback = None
                _lower_stop_hand(sim, "left", stop_tgt)
                # Matt pushes Whole Milk carton far away and slides Oat Milk right to the robot's open gripper!
                _human_move_clear(sim, "whole_milk_carton", (-0.255, -0.02), Z + 0.001, side="right", lift_m=0.015)
                _human_move_clear(sim, "oat_milk_carton", (0.085, -0.115), Z + 0.001, side="left", lift_m=0.015)
                # Robot pours Oat Milk into coffee mug & serves mug + spoon onto mat!
                prog2 = "\n".join([
                    'pour_into("oat_milk_carton", "dairy_coffee_mug", speed_mps=0.20, amount=1.0)',
                    'grasp_object("dairy_coffee_mug", speed_mps=0.20)',
                    'place_at(0.0, 138.0, 3.0, approach_speed_mps=0.20, release_speed_mps=0.08)',
                    'grasp_object("coffee_spoon", speed_mps=0.22)',
                    'place_at(82.0, 138.0, 3.0, yaw_deg=90.0, approach_speed_mps=0.22, release_speed_mps=0.08)',
                ])
                execute_continuous_program(sim, prog2)
                sim.move_pose(-255.0, -230.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                sim.advance(250)
            else:
                # Xilun (dairy-friendly): Robot serves mug & sets Oat Milk beside it -> Xilun pushes Oat Milk away & slides Whole Milk to robot!
                prog1 = "\n".join([
                    'grasp_object("dairy_coffee_mug", speed_mps=0.22)',
                    'place_at(0.0, 138.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                    'grasp_object("oat_milk_carton", speed_mps=0.22)',
                    'place_at(175.0, 125.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                ])
                execute_continuous_program(sim, prog1)
                sim.move_pose(-75.0, -90.0, 185.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.24, settle_steps=20)
                _human_move_clear(sim, "oat_milk_carton", (0.255, -0.08), Z + 0.001, side="left", lift_m=0.015)
                _human_move_clear(sim, "whole_milk_carton", (-0.075, -0.085), Z + 0.001, side="right", lift_m=0.015)
                prog2 = "\n".join([
                    'pour_into("whole_milk_carton", "dairy_coffee_mug", speed_mps=0.22, amount=1.0)',
                    'grasp_object("coffee_spoon", speed_mps=0.22)',
                    'place_at(-82.0, 138.0, 3.0, yaw_deg=90.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                ])
                execute_continuous_program(sim, prog2)
                sim.move_pose(-255.0, -230.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                sim.advance(250)

        elif visit_idx == 1:  # Snack: Cheddar Cheese vs. Hummus
            if profile == "a":
                # Robot serves cracker plate, then moves Cheddar Cheese toward mat -> Matt shoots 5-finger STOP! palm LIVE!
                execute_continuous_program(
                    sim,
                    "\n".join([
                        'grasp_object("snack_plate", speed_mps=0.22)',
                        'place_at(-15.0, 140.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                    ]),
                )
                st = {"t0": None}

                def _cb_stop_cheese(s: ContinuousTable) -> None:
                    if st["t0"] is None:
                        p = s.d.body("cheddar_cheese").xpos
                        if s._held_body == "cheddar_cheese" and float(p[1]) > -0.02:
                            st["t0"] = float(s.d.time)
                    if st["t0"] is not None:
                        w = ramp(float(s.d.time) - st["t0"], 0.0, 0.45)
                        av.gestures["left"] = "stop"
                        av.pose(s.m, s.d, s.d.time, {"left": (1.0 - w) * rest_l + w * stop_tgt}, {"left": 0.0})

                sim.step_callback = _cb_stop_cheese
                execute_continuous_program(
                    sim,
                    "\n".join([
                        'grasp_object("cheddar_cheese", speed_mps=0.20)',
                        'place_at(95.0, 138.0, 3.0, approach_speed_mps=0.20, release_speed_mps=0.09)',
                    ]),
                )
                sim.move_pose(-255.0, -230.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                sim.advance(240)
                sim.step_callback = None
                _lower_stop_hand(sim, "left", stop_tgt)
                # Matt removes Cheddar Cheese far off his mat and pulls Hummus onto his mat beside his crackers!
                _human_move_clear(sim, "cheddar_cheese", (-0.23, -0.08), Z + 0.001, side="right", lift_m=0.025)
                _human_move_clear(sim, "hummus_bowl", (0.105, 0.138), Z + 0.001, side="left", lift_m=0.025)
                sim.advance(250)
            else:
                # Xilun: Robot serves cracker plate + Hummus -> Xilun pushes Hummus off mat & pulls Cheddar Cheese onto mat!
                execute_continuous_program(
                    sim,
                    "\n".join([
                        'grasp_object("snack_plate", speed_mps=0.22)',
                        'place_at(15.0, 140.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                        'grasp_object("hummus_bowl", speed_mps=0.22)',
                        'place_at(-98.0, 138.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                    ]),
                )
                sim.move_pose(-255.0, -230.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                _human_move_clear(sim, "hummus_bowl", (0.22, -0.08), Z + 0.001, side="left", lift_m=0.025)
                _human_move_clear(sim, "cheddar_cheese", (-0.102, 0.138), Z + 0.001, side="right", lift_m=0.025)
                sim.advance(250)

        else:  # Granola & Berries: Greek Yogurt vs. Coconut Yogurt
            if profile == "a":
                # Robot picks up Greek Yogurt tub and moves over granola bowl -> Matt shoots 5-finger STOP! palm LIVE!
                st = {"t0": None}

                def _cb_stop_yogurt(s: ContinuousTable) -> None:
                    if st["t0"] is None:
                        p = s.d.body("greek_yogurt_tub").xpos
                        if s._held_body == "greek_yogurt_tub" and float(p[0]) > -0.10 and float(p[2]) > Z + 0.08:
                            st["t0"] = float(s.d.time)
                    if st["t0"] is not None:
                        w = ramp(float(s.d.time) - st["t0"], 0.0, 0.45)
                        av.gestures["left"] = "stop"
                        av.pose(s.m, s.d, s.d.time, {"left": (1.0 - w) * rest_l + w * stop_tgt}, {"left": 0.0})

                sim.step_callback = _cb_stop_yogurt
                sim.grasp_object("greek_yogurt_tub", speed_mps=0.20)
                sim.move_pose(-28.0, -130.0, 175.0, 24.0, 0.0, 0.0, 0.0, speed_mps=0.16, settle_steps=40)
                sim.advance(320)
                # Abort & set Greek Yogurt back down
                sim.move_pose(-28.0, -130.0, 185.0, 0.0, 0.0, 0.0, 0.0, speed_mps=0.18, settle_steps=20)
                sim.place_at(-170.0, -110.0, 3.0, approach_speed_mps=0.20, release_speed_mps=0.10)
                sim.move_pose(-15.0, -110.0, 185.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.22, settle_steps=20)
                sim.step_callback = None
                _lower_stop_hand(sim, "left", stop_tgt)
                # Matt pushes Greek Yogurt far aside and slides Coconut Yogurt to robot's gripper!
                _human_move_clear(sim, "greek_yogurt_tub", (-0.255, -0.02), Z + 0.001, side="right", lift_m=0.015)
                _human_move_clear(sim, "coconut_yogurt_tub", (0.095, -0.115), Z + 0.001, side="left", lift_m=0.015)
                prog2 = "\n".join([
                    'pour_into("coconut_yogurt_tub", "granola_bowl", speed_mps=0.20, amount=1.0)',
                    'grasp_object("granola_bowl", speed_mps=0.20)',
                    'place_at(0.0, 138.0, 3.0, approach_speed_mps=0.20, release_speed_mps=0.08)',
                    'grasp_object("breakfast_spoon", speed_mps=0.22)',
                    'place_at(88.0, 138.0, 3.0, yaw_deg=90.0, approach_speed_mps=0.22, release_speed_mps=0.08)',
                ])
                execute_continuous_program(sim, prog2)
                sim.move_pose(-255.0, -230.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                sim.advance(250)
            else:
                # Xilun: Robot serves granola bowl + sets Coconut Yogurt on side -> Xilun swaps in Greek Yogurt to gripper!
                prog1 = "\n".join([
                    'grasp_object("granola_bowl", speed_mps=0.22)',
                    'place_at(0.0, 138.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                    'grasp_object("coconut_yogurt_tub", speed_mps=0.22)',
                    'place_at(180.0, 125.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                ])
                execute_continuous_program(sim, prog1)
                sim.move_pose(-75.0, -90.0, 185.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.24, settle_steps=20)
                _human_move_clear(sim, "coconut_yogurt_tub", (0.255, -0.08), Z + 0.001, side="left", lift_m=0.015)
                _human_move_clear(sim, "greek_yogurt_tub", (-0.080, -0.085), Z + 0.001, side="right", lift_m=0.015)
                prog2 = "\n".join([
                    'pour_into("greek_yogurt_tub", "granola_bowl", speed_mps=0.22, amount=1.0)',
                    'grasp_object("breakfast_spoon", speed_mps=0.22)',
                    'place_at(-88.0, 138.0, 3.0, yaw_deg=90.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                ])
                execute_continuous_program(sim, prog2)
                sim.move_pose(-255.0, -230.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                sim.advance(250)

        traj_path = sim.save_trajectory_meta(out_dir / "trajectory.npz")
        meta = {
            "visit_idx": visit_idx,
            "visit_id": spec["id"],
            "title": spec["title"],
            "dairy_item": spec["dairy_item"],
            "alt_item": spec["alt_item"],
            "profile": profile,
            "command": spec["command"],
            "description": spec["desc_a"] if profile == "a" else spec["desc_b"],
            "trajectory_path": str(traj_path),
            "robot_telemetry": sim.telemetry.summary(),
        }
        (out_dir / "visit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta
    finally:
        sim.close()
